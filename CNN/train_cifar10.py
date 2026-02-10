from __future__ import annotations

# ---- (Optional) helps fragmentation on some CUDA setups ----
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

try:
    from torchvision import datasets, transforms
except Exception as e:  # pragma: no cover
    datasets = None
    transforms = None

from src.cnn.data.probe import sample_indices, gather_samples, ProbeSpec
from src.cnn.hooks.gates import GateCapture, GateSketchConfig
from src.cnn.kernels.gate_kernels import GateKernelConfig, compute_gate_kernel_matrix, compute_pairwise_gate_kernel
from src.cnn.metrics.ode import compute_ode_metrics_from_layer_kernels
from src.metrics.ode import compute_ode_metrics
from src.cnn.metrics.target_alignment import TargetAlignmentConfig, kernel_target_alignment
from src.metrics.kta import (
    compute_path_alignment_velocity,
    compute_rank_budget_allocation,
    kernel_target_alignment as kta_fn,
)
from src.metrics.grokking import (
    compute_topological_info_ratio,
    compute_gate_readout_score,
    compute_gate_separation,
)
from src.cnn.metrics.higher_order import (
    compute_higher_order_metrics,
    compute_label_relevance_decomposition,
    compute_top_pair_kta,
    flatten_higher_order_metrics,
)
from src.cnn.metrics.higher_order_plots import (
    plot_interaction_heatmap,
    plot_alignment_heatmap,
    plot_top_interactions_over_time,
    plot_all_higher_order_timeseries,
)
from src.cnn.models.resnet import ResNetConfig, build_resnet18
from src.kernels.path_kernel import center_kernel
from src.metrics.rank import RankConfig, kernel_rank_metrics
from src.metrics.velocity import VelocityConfig, kernel_velocity_metrics
from src.utils.config import apply_overrides, load_json, save_json
from src.utils.device import get_device
from src.utils.logging import CSVLogger
from src.utils.plots import plot_run_timeseries
from src.utils.seed import seed_all
from tqdm import tqdm
import numpy as np


class FeatureCapture:
    """Capture the output of a module via a forward hook."""

    def __init__(self, module: nn.Module):
        self._feat = None
        self._hook = module.register_forward_hook(self._fn)

    def _fn(self, module: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
        self._feat = out

    def pop(self) -> torch.Tensor:
        if self._feat is None:
            raise RuntimeError("FeatureCapture: no features captured")
        f = self._feat
        self._feat = None
        return f

    def close(self):
        self._hook.remove()


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(dim=1) == y).float().mean().item())


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_scale: float = 1.0,
    loss_fn: str = "cross_entropy",
    num_classes: int = 10,
    use_amp: bool = False,
) -> Dict[str, float]:
    # inference_mode is stronger than no_grad (and uses less memory)
    with torch.inference_mode():
        model.eval()
        total_loss = 0.0
        total_acc = 0.0
        n = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if use_amp and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(x) / output_scale
                    if loss_fn == "mse":
                        y_one_hot = F.one_hot(y, num_classes=num_classes).float()
                        loss = F.mse_loss(logits, y_one_hot)
                    else:
                        loss = F.cross_entropy(logits, y)
            else:
                logits = model(x) / output_scale
                if loss_fn == "mse":
                    y_one_hot = F.one_hot(y, num_classes=num_classes).float()
                    loss = F.mse_loss(logits, y_one_hot)
                else:
                    loss = F.cross_entropy(logits, y)

            bs = x.shape[0]
            total_loss += loss.item() * bs
            total_acc += _accuracy(logits, y) * bs
            n += bs

        return {"loss": total_loss / max(1, n), "acc": total_acc / max(1, n)}


def _apply_transform_batch(t, X: torch.Tensor) -> torch.Tensor:
    """Apply a torchvision transform to a batch, image-by-image."""
    if t is None:
        return X
    xs = [t(img) for img in X]  # type: ignore
    return torch.stack(xs, dim=0)


@torch.no_grad()
def count_gate_flips(gates_prev: List[torch.Tensor], gates_curr: List[torch.Tensor]) -> Dict[str, float]:
    """
    Count the number of gate flips between two epochs.
    A gate flip occurs when sign(preact) changes from one epoch to the next.
    """
    if len(gates_prev) != len(gates_curr):
        return {
            "gate_flips_total": float("nan"),
            "gate_flips_per_sample": float("nan"),
            "gate_flip_rate": float("nan"),
        }

    total_flips = 0
    total_gates = 0
    result = {}

    for l, (g_prev, g_curr) in enumerate(zip(gates_prev, gates_curr)):
        # gates are uint8/bool on CPU now
        flips_l = (g_prev != g_curr).sum().item()
        n_gates_l = g_prev.numel()
        total_flips += flips_l
        total_gates += n_gates_l
        result[f"gate_flips_layer_{l}"] = flips_l

    n_samples = int(gates_curr[0].shape[0]) if gates_curr else 1

    result["gate_flips_total"] = float(total_flips)
    result["gate_flips_per_sample"] = float(total_flips) / n_samples
    result["gate_flip_rate"] = float(total_flips) / max(1, total_gates)

    return result


def pairwise_cosine(X: torch.Tensor, Xp: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Cosine similarity between paired inputs (x_i, x'_i)."""
    x = X.reshape(X.shape[0], -1)
    xp = Xp.reshape(Xp.shape[0], -1)
    num = (x * xp).sum(dim=1)
    denom = torch.sqrt((x * x).sum(dim=1) * (xp * xp).sum(dim=1)).clamp_min(eps)
    return num / denom


def _within_class_offdiag_mean(K: torch.Tensor, labels: Optional[torch.Tensor]) -> float:
    if labels is None:
        return float("nan")
    if K.numel() == 0:
        return float("nan")
    labels = labels.to(device=K.device)
    valid = labels >= 0
    if valid.sum() < 2:
        return float("nan")
    y = labels[valid]
    K_sub = K[valid][:, valid]
    same = y.unsqueeze(0) == y.unsqueeze(1)
    offdiag = ~torch.eye(y.shape[0], dtype=torch.bool, device=K.device)
    mask = same & offdiag
    if mask.sum() == 0:
        return float("nan")
    return float(K_sub[mask].mean().item())


@torch.no_grad()
def _select_probe_subset(
    X: torch.Tensor,
    y: torch.Tensor,
    max_samples: Optional[int],
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if max_samples is None or max_samples <= 0 or X.shape[0] <= max_samples:
        return X, y
    g = torch.Generator(device=X.device)
    g.manual_seed(int(seed))
    idx = torch.randperm(X.shape[0], generator=g, device=X.device)[:max_samples]
    return X[idx], y[idx]


def _within_class_grad_cosine(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    loss_fn: str,
    num_classes: int,
    max_samples: Optional[int],
    seed: int,
) -> float:
    X_sub, y_sub = _select_probe_subset(X, y, max_samples, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or X_sub.numel() == 0:
        return float("nan")
    grads = []
    model.eval()
    for i in range(X_sub.shape[0]):
        model.zero_grad(set_to_none=True)
        out = model(X_sub[i:i + 1])
        logits = out[0] if isinstance(out, (list, tuple)) else out
        if loss_fn == "mse":
            y_onehot = F.one_hot(y_sub[i:i + 1], num_classes=num_classes).to(dtype=logits.dtype)
            loss = F.mse_loss(logits, y_onehot)
        else:
            loss = F.cross_entropy(logits, y_sub[i:i + 1])
        grad_tensors = torch.autograd.grad(loss, params, retain_graph=False, create_graph=False, allow_unused=False)
        grads.append(torch.cat([g.reshape(-1) for g in grad_tensors]))
    G = torch.stack(grads, dim=0)
    norms = torch.linalg.norm(G, dim=1)
    valid = norms > 0
    if valid.sum() < 2:
        return float("nan")
    G_norm = G / norms.clamp_min(1e-12).unsqueeze(1)
    sim = G_norm @ G_norm.T
    labels = y_sub.clone()
    labels[~valid] = -1
    return _within_class_offdiag_mean(sim, labels)


def compute_geometric_mean_kernel(layer_kernels: List[torch.Tensor], eps: float = 1e-12) -> torch.Tensor:
    """
    Compute geometric mean kernel from per-layer kernels.
    K_geo(i,j) = exp(1/L * sum_l log(K_l(i,j) + eps))
    """
    if not layer_kernels:
        raise ValueError("layer_kernels cannot be empty")

    L = len(layer_kernels)
    device = layer_kernels[0].device
    dtype = layer_kernels[0].dtype
    N = layer_kernels[0].shape[0]

    log_sum = torch.zeros((N, N), device=device, dtype=dtype)
    for K_l in layer_kernels:
        log_sum = log_sum + torch.log(torch.clamp(K_l, min=eps))

    K_geo = torch.exp(log_sum / L)
    return K_geo


@torch.no_grad()
def compute_geometric_gate_stability_cnn(
    model: nn.Module,
    gate_hook: Any,
    X1: torch.Tensor,
    X2: torch.Tensor,
    sketch_cfg: Any,
    eps: float = 1e-12,
    return_per_layer: bool = False,
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    """
    Compute depth-normalized gate stability using geometric mean for CNN.
    stability = exp(mean_l log(cos_l + eps))
    """
    _, preacts1 = gate_hook.forward_and_capture(X1)
    _, preacts2 = gate_hook.forward_and_capture(X2)

    from src.cnn.hooks.gates import preacts_to_gate_vectors
    gates1 = preacts_to_gate_vectors(preacts1, sketch_cfg)
    gates2 = preacts_to_gate_vectors(preacts2, sketch_cfg)

    N = X1.shape[0]
    per_layer_cos = []

    for g1, g2 in zip(gates1, gates2):
        g1_flat = g1.float().reshape(N, -1)
        g2_flat = g2.float().reshape(N, -1)

        dot = (g1_flat * g2_flat).sum(dim=1)
        norm1 = torch.sqrt((g1_flat * g1_flat).sum(dim=1)).clamp_min(eps)
        norm2 = torch.sqrt((g2_flat * g2_flat).sum(dim=1)).clamp_min(eps)
        cos_sim = dot / (norm1 * norm2)
        per_layer_cos.append(cos_sim)

    num_layers = len(per_layer_cos)
    if num_layers == 0:
        stability = torch.ones(N, device=X1.device, dtype=torch.float32)
    else:
        cos_stack = torch.stack(per_layer_cos, dim=0)  # (L, N)
        log_cos = torch.log(cos_stack + eps)
        mean_log_cos = log_cos.mean(dim=0)
        stability = torch.exp(mean_log_cos)

    if return_per_layer:
        return stability, per_layer_cos
    return stability, None


@torch.no_grad()
def compute_stability_gap_cnn(
    model: nn.Module,
    gate_hook: Any,
    X_pos1: torch.Tensor,
    X_pos2: torch.Tensor,
    X_neg1: torch.Tensor,
    X_neg2: torch.Tensor,
    sketch_cfg: Any,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """
    Compute stability gap: positive pairs (same sample, different aug) vs negative pairs (different samples).
    """
    S_pos, _ = compute_geometric_gate_stability_cnn(model, gate_hook, X_pos1, X_pos2, sketch_cfg, eps=eps)
    S_neg, _ = compute_geometric_gate_stability_cnn(model, gate_hook, X_neg1, X_neg2, sketch_cfg, eps=eps)
    gap = S_pos - S_neg

    return {"S_pos": S_pos, "S_neg": S_neg, "gap": gap}


# -------------------- OOM-SAFE HELPERS --------------------

def _cpu(x: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    if dtype is None:
        return x.detach().to("cpu")
    return x.detach().to("cpu", dtype=dtype)


def _maybe_empty_cache(device: torch.device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _sample_gate_features_cpu(
    gates: List[torch.Tensor],
    max_features: int,
    seed: int = 0,
) -> torch.Tensor:
    """
    gates: list of (N, ...) tensors (binary/float). Returns (N, M') float32 on CPU.
    We subsample columns across layers to keep feature dimension bounded.
    """
    rng = torch.Generator(device="cpu").manual_seed(seed)

    flats: List[torch.Tensor] = []
    sizes: List[int] = []
    for g in gates:
        g_cpu = _cpu(g)  # keep original dtype for now
        gf = g_cpu.reshape(g_cpu.shape[0], -1)
        flats.append(gf)
        sizes.append(gf.shape[1])

    total = int(sum(sizes))
    if total == 0:
        return torch.empty((flats[0].shape[0], 0), dtype=torch.float32)

    max_features = int(max(1, max_features))
    if total <= max_features:
        return torch.cat([f.to(torch.float32) for f in flats], dim=1)

    # allocate per-layer budget proportional to size, at least 1
    budgets = [max(1, int(round(max_features * (s / total)))) for s in sizes]
    # fix rounding drift
    while sum(budgets) > max_features:
        i = int(np.argmax(budgets))
        if budgets[i] > 1:
            budgets[i] -= 1
        else:
            break
    while sum(budgets) < max_features:
        i = int(np.argmax(sizes))
        budgets[i] += 1

    parts: List[torch.Tensor] = []
    for f, b in zip(flats, budgets):
        D = f.shape[1]
        if D <= b:
            parts.append(f)
        else:
            idx = torch.randperm(D, generator=rng)[:b]
            parts.append(f[:, idx])
    return torch.cat([p.to(torch.float32) for p in parts], dim=1)


def _dual_ridge_readout_cpu(
    Gtr: torch.Tensor,  # (N, M) float32 CPU
    ytr: torch.Tensor,  # (N,) long CPU
    Gte: torch.Tensor,  # (Nt, M) float32 CPU
    yte: torch.Tensor,  # (Nt,) long CPU
    num_classes: int,
    lam: float = 1.0,
) -> Dict[str, float]:
    """
    Dual ridge: solves (K + lam I) A = Y, where K = G G^T (N×N).
    Avoids M×M explosion.
    """
    N = Gtr.shape[0]
    Nt = Gte.shape[0]
    if N < 2 or Nt < 1 or Gtr.shape[1] == 0:
        return {"train_acc": float("nan"), "test_acc": float("nan"), "frac_active": 0.0}

    # Active rows check
    tr_norm = torch.linalg.norm(Gtr, dim=1)
    te_norm = torch.linalg.norm(Gte, dim=1)
    keep_tr = tr_norm > 1e-8
    keep_te = te_norm > 1e-8
    frac_active = float(keep_tr.float().mean().item())

    if keep_tr.sum() < 10 or keep_te.sum() < 5:
        return {"train_acc": float("nan"), "test_acc": float("nan"), "frac_active": frac_active}

    Gtr = Gtr[keep_tr]
    ytr = ytr[keep_tr]
    Gte = Gte[keep_te]
    yte = yte[keep_te]

    N = Gtr.shape[0]
    Y = F.one_hot(ytr, num_classes=num_classes).to(torch.float32)  # (N, C)

    # K = Gtr Gtr^T
    K = (Gtr @ Gtr.T).to(torch.float32)
    K = K + float(lam) * torch.eye(N, dtype=K.dtype)

    A = torch.linalg.solve(K, Y)  # (N, C)

    # Train scores: K @ A
    pred_tr = (K @ A).argmax(dim=1)
    train_acc = float((pred_tr == ytr).float().mean().item())

    # Test scores: (Gte Gtr^T) @ A
    Kte = (Gte @ Gtr.T).to(torch.float32)  # (Nt, N)
    pred_te = (Kte @ A).argmax(dim=1)
    test_acc = float((pred_te == yte).float().mean().item())

    return {"train_acc": train_acc, "test_acc": test_acc, "frac_active": frac_active}


def _coerce_seeds(seed_value: Any) -> List[int]:
    if isinstance(seed_value, (list, tuple)):
        return [int(s) for s in seed_value]
    return [int(seed_value)]


def _run_seed_subprocesses(args: argparse.Namespace, seeds: List[int], parallel: bool) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    base_cmd = [sys.executable, str(Path(__file__).resolve()), "--config", args.config]
    for item in args.set:
        base_cmd += ["--set", item]

    if parallel:
        procs = []
        for idx, seed in enumerate(seeds):
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
            env["CUDA_VISIBLE_DEVICES"] = str(idx)
            cmd = base_cmd + ["--set", f"seed={seed}"]
            procs.append(subprocess.Popen(cmd, env=env, cwd=str(repo_root)))
        codes = [p.wait() for p in procs]
        if any(code != 0 for code in codes):
            raise RuntimeError(f"One or more seed runs failed: {codes}")
    else:
        for seed in seeds:
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
            cmd = base_cmd + ["--set", f"seed={seed}"]
            ret = subprocess.call(cmd, env=env, cwd=str(repo_root))
            if ret != 0:
                raise RuntimeError(f"Seed run failed with exit code {ret} (seed={seed})")


# -------------------- MAIN --------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--set", action="append", default=[], help="Override like key=value (dot paths). Can repeat.")
    args = p.parse_args()

    overrides: List[Tuple[str, str]] = []
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        k, v = item.split("=", 1)
        overrides.append((k.strip(), v.strip()))

    cfg = apply_overrides(load_json(args.config), overrides)
    seeds = _coerce_seeds(cfg.get("seed", 0))
    if len(seeds) > 1:
        tr_cfg = cfg.get("training", {})
        device_str = str(tr_cfg.get("device", "cuda")).lower()
        parallel = False
        if device_str in ("cuda", "gpu") and torch.cuda.is_available():
            n_gpus = torch.cuda.device_count()
            if n_gpus >= len(seeds):
                parallel = True

        if parallel:
            print(f"[INFO] Running {len(seeds)} seeds in parallel across {len(seeds)} GPUs")
        else:
            if device_str in ("cuda", "gpu"):
                print("[INFO] Running seeds serially (insufficient GPUs or non-parallel device)")
            else:
                print("[INFO] Running seeds serially (device is not CUDA)")
        _run_seed_subprocesses(args, seeds, parallel=parallel)
        return

    if datasets is None or transforms is None:
        raise RuntimeError("torchvision is required for CIFAR-10. Please install torchvision.")

    # Grokking mode detection
    grokking_cfg = cfg.get("grokking", {})
    grokking_enabled = bool(grokking_cfg.get("enabled", False))
    output_scale = float(grokking_cfg.get("output_scale", 1.0))
    if grokking_enabled:
        print("[INFO] Grokking mode enabled - using Omnigrok settings")
        print("[INFO] This will: disable BN, rescale init, subsample data, use AdamW with high WD")
        if output_scale != 1.0:
            print(f"[INFO] Output scaling enabled: logits will be divided by {output_scale}")

    # Experiment
    exp = cfg.get("experiment", {})
    exp_name = exp.get("name", "cifar10_resnet18")
    runs_dir = Path(exp.get("runs_dir", "runs"))
    run_tag = exp.get("tag", "")

    seed = int(cfg.get("seed", 0))
    seed_all(seed, deterministic=bool(cfg.get("deterministic", False)))

    device = get_device(cfg.get("training", {}).get("device", "cuda"))
    torch.set_float32_matmul_precision("high")

    # Data
    data_cfg = cfg.get("data", {})
    root = str(data_cfg.get("root", "./data"))
    download = bool(data_cfg.get("download", True))
    num_workers = int(data_cfg.get("num_workers", 4))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and (device.type == "cuda")

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    # Data augmentation flag
    use_augment = bool(data_cfg.get("augment", True)) and not grokking_enabled
    if grokking_enabled and data_cfg.get("augment", True):
        print("[INFO] Grokking mode: forcing augmentation to False (required for grokking)")
    if use_augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    else:
        print("[INFO] Data augmentation disabled")
        train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    # Separate dataset for probes (no normalization yet; we'll normalize manually)
    probe_base_transform = transforms.ToTensor()

    train_ds = datasets.CIFAR10(root=root, train=True, download=download, transform=train_transform)
    test_ds = datasets.CIFAR10(root=root, train=False, download=download, transform=test_transform)

    # Dataset subsampling for grokking mode
    train_ds_original = train_ds
    if grokking_enabled:
        subsample_size = int(grokking_cfg.get("subsample_size", 1000))
        if subsample_size < len(train_ds):
            print(f"[INFO] Subsampling training dataset from {len(train_ds)} to {subsample_size} samples")
            rng = torch.Generator().manual_seed(seed + 888)
            subset_indices = torch.randperm(len(train_ds), generator=rng)[:subsample_size].tolist()
            train_ds = Subset(train_ds, subset_indices)
            print(f"[INFO] Training dataset size: {len(train_ds)} samples")
        else:
            print(f"[INFO] Subsample size {subsample_size} >= full dataset size {len(train_ds)}, using full dataset")

    # Label shuffling (for memorization experiments)
    shuffle_labels = bool(data_cfg.get("shuffle_labels", False))
    if shuffle_labels and not isinstance(train_ds, Subset):
        print("[INFO] Shuffling training labels (memorization experiment)")
        rng = torch.Generator().manual_seed(seed + 999)
        n_train = len(train_ds.targets)
        perm = torch.randperm(n_train, generator=rng).tolist()
        original_targets = list(train_ds.targets)
        train_ds.targets = [original_targets[perm[i]] for i in range(n_train)]
        print(f"[INFO] Original labels (first 10): {original_targets[:10]}")
        print(f"[INFO] Shuffled labels (first 10): {train_ds.targets[:10]}")
    elif shuffle_labels and isinstance(train_ds, Subset):
        print("[WARNING] Label shuffling requested but skipped because dataset is subsampled (Subset doesn't expose .targets)")

    tr_cfg = cfg.get("training", {})
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg.get("batch_size", 128)),
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(tr_cfg.get("eval_batch_size", 512)),
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # Probe base images (store as float tensors in [0,1])
    train_base = datasets.CIFAR10(root=root, train=True, download=download, transform=probe_base_transform)
    test_base = datasets.CIFAR10(root=root, train=False, download=download, transform=probe_base_transform)

    # ---- Probe config (OOM-safe clamping) ----
    probe_cfg = cfg.get("metrics", {}).get("probe", {})
    probe_n_train = int(probe_cfg.get("train", 128))
    probe_n_test = int(probe_cfg.get("test", 128))

    # Add optional clamps to avoid huge gate-capture allocations:
    # You can set these in JSON: metrics.probe.max_train / max_test
    max_train = int(probe_cfg.get("max_train", probe_n_train))
    max_test = int(probe_cfg.get("max_test", probe_n_test))
    probe_n_train = min(probe_n_train, max_train)
    probe_n_test = min(probe_n_test, max_test)

    # If user didn't set clamps and we're on CUDA, default to safer numbers for gate-capture kernels.
    if device.type == "cuda":
        if "max_train" not in probe_cfg:
            probe_n_train = min(probe_n_train, 512)
        if "max_test" not in probe_cfg:
            probe_n_test = min(probe_n_test, 512)

    probe = ProbeSpec(
        n_train=probe_n_train,
        n_test=probe_n_test,
        seed=int(probe_cfg.get("seed", seed + 12345)),
    )
    if (probe_cfg.get("train", probe.n_train) != probe.n_train) or (probe_cfg.get("test", probe.n_test) != probe.n_test):
        print(f"[INFO] Probe sizes clamped for stability: train={probe.n_train}, test={probe.n_test}")

    idx_train = sample_indices(len(train_base), probe.n_train, probe.seed)
    idx_test = sample_indices(len(test_base), probe.n_test, probe.seed + 1)
    X_train_base, y_train_probe = gather_samples(train_base, idx_train)
    X_test_base, y_test_probe = gather_samples(test_base, idx_test)

    # Probe transforms
    eval_norm = transforms.Normalize(mean, std)
    aug_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.Normalize(mean, std),
        ]
    )

    # Model
    model_cfg = cfg.get("model", {})
    res_cfg = ResNetConfig(
        num_classes=int(model_cfg.get("num_classes", 10)),
        use_bn=bool(model_cfg.get("use_bn", True)),
        use_cifar_stem=bool(grokking_enabled),
    )
    if grokking_enabled:
        print("[INFO] Using CIFAR-10 optimized stem: 3x3 conv (stride=1, padding=1), no maxpool")
    model = build_resnet18(res_cfg).to(device)

    # Grokking mode: rescale initialization
    if grokking_enabled:
        from src.cnn.models.resnet import scale_init_
        init_alpha = float(grokking_cfg.get("init_alpha", 8.0))
        print(f"[INFO] Rescaling model initialization by alpha={init_alpha} (forcing lazy regime)")
        scale_init_(model, init_alpha)
        print("[INFO] Initialization rescaling complete")

    # Optional compile
    if bool(tr_cfg.get("compile", False)) and hasattr(torch, "compile"):
        model = torch.compile(model)

    # Optim
    lr = float(tr_cfg.get("lr", 0.1))
    weight_decay = float(tr_cfg.get("weight_decay", 5e-4))
    opt_name = str(tr_cfg.get("optimizer", "sgd")).lower()
    if opt_name == "sgd":
        momentum = float(tr_cfg.get("momentum", 0.9))
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    elif opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    # Scheduler (read from cfg["schedule"] first)
    scheduler = None
    sched_cfg = cfg.get("schedule", {})
    sched_name = str(sched_cfg.get("type", tr_cfg.get("scheduler", "cosine"))).lower()
    epochs = int(tr_cfg.get("epochs", 200))
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    elif sched_name == "step":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[100, 150], gamma=0.1)

    use_amp = bool(tr_cfg.get("amp", True)) and (device.type == "cuda")
    # new API
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))
    loss_fn = str(tr_cfg.get("loss_fn", "cross_entropy")).lower()
    num_classes = int(model_cfg.get("num_classes", 10))

    # Run dir
    import datetime
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:20]

    # Extract regularization parameters for run naming
    reg_cfg = cfg.get("regularization", {})
    gs_cfg = reg_cfg.get("gate_stability", {})
    cb_cfg = reg_cfg.get("contribution_balance", {})

    lambda_stab = float(gs_cfg.get("lambda_stab", 0.0))
    lambda_bal = float(cb_cfg.get("lambda_bal", 0.0))

    run_id = f"seed{seed}_bn{int(res_cfg.use_bn)}_wd{weight_decay:g}"
    run_id += f"_lstab{lambda_stab:g}_lbal{lambda_bal:g}"

    if grokking_enabled:
        init_alpha = float(grokking_cfg.get("init_alpha", 8.0))
        subsample_size = int(grokking_cfg.get("subsample_size", 1000))
        run_id += f"_grok_alpha{init_alpha:g}_n{subsample_size}"

    if run_tag:
        run_id = f"{run_tag}_{ts}_{run_id}"
    else:
        run_id = f"{ts}_{run_id}"
    run_dir = runs_dir / exp_name / run_id
    plots_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg_resolved = dict(cfg)
    cfg_resolved["resolved"] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "device": str(device),
        "train_size": len(train_ds),
        "test_size": len(test_ds),
    }
    save_json(cfg_resolved, run_dir / "config.resolved.json")

    # Metric configs
    met_cfg = cfg.get("metrics", {})
    metrics_enabled = bool(met_cfg.get("enabled", True))
    every_epochs = int(met_cfg.get("every_epochs", 1))

    grad_cos_cfg = met_cfg.get("grad_cosine", {})
    grad_cos_enabled = bool(grad_cos_cfg.get("enabled", True))
    grad_cos_max_samples = int(grad_cos_cfg.get("max_samples", 1024))
    grad_cos_seed = int(grad_cos_cfg.get("seed", seed + 4567))

    sketch_cfg = GateSketchConfig(
        spatial_pool=int(met_cfg.get("gates", {}).get("spatial_pool", 4)),
        flatten_order=str(met_cfg.get("gates", {}).get("flatten_order", "NCHW")),
        dtype=str(met_cfg.get("gates", {}).get("dtype", "float16")),
    )

    gate_kernel_cfg = GateKernelConfig(
        include_input=False,
        per_layer_normalize=True,
        global_center_for_rank=True,
        eps=float(met_cfg.get("kernel", {}).get("eps", 1e-12)),
        sketch=sketch_cfg,
    )
    full_kernel_cfg = GateKernelConfig(
        include_input=True,
        per_layer_normalize=True,
        global_center_for_rank=True,
        eps=float(met_cfg.get("kernel", {}).get("eps", 1e-12)),
        sketch=sketch_cfg,
    )

    vel_cfg = VelocityConfig(
        eps=float(met_cfg.get("velocity", {}).get("eps", 1e-12)),
        use_centering=bool(met_cfg.get("velocity", {}).get("use_centering", True)),
    )
    rank_cfg = RankConfig(
        tol=float(met_cfg.get("rank", {}).get("tol", 1e-6)),
        eps=float(met_cfg.get("rank", {}).get("eps", 1e-12)),
    )
    ta_cfg = TargetAlignmentConfig(
        eps=float(met_cfg.get("target_alignment", {}).get("eps", 1e-12)),
        use_centering=bool(met_cfg.get("target_alignment", {}).get("use_centering", True)),
        one_hot=bool(met_cfg.get("target_alignment", {}).get("one_hot", True)),
    )

    # Probes (normalized eval versions)
    X_train_eval = _apply_transform_batch(eval_norm, X_train_base).to(device)
    X_test_eval = _apply_transform_batch(eval_norm, X_test_base).to(device)
    y_train_probe = y_train_probe.to(device)
    y_test_probe = y_test_probe.to(device)

    X_kernel = torch.cat([X_train_eval, X_test_eval], dim=0)

    # Hooks were removed from here to prevent memory leaks

    # Logger fields (unchanged)
    fields = [
        "epoch",
        "train_loss", "train_acc",
        "test_loss", "test_acc",
        "G_V_cka", "G_V_fro",
        "G_S_train", "G_S_test", "G_S_gap",
        "gate_rank", "gate_effective_rank",
        "gate_rank_centered", "gate_effective_rank_centered",
        "G_KTA_train", "G_KTA_test",
        "gate_geo_rank", "gate_geo_effective_rank",
        "G_S_train_perlayer", "G_S_test_perlayer", "G_S_gap_perlayer",
        "S_train_perlayer", "S_test_perlayer", "S_gap_perlayer",
        "G_S_geo_train", "G_S_geo_test", "G_S_geo_gap",
        "G_S_geo_pos_train", "G_S_geo_neg_train", "G_S_geo_gap_train",
        "G_S_geo_pos_test", "G_S_geo_neg_test", "G_S_geo_gap_test",
        "V_cka", "V_fro",
        "S_train", "S_test", "S_gap",
        "path_rank", "path_effective_rank",
        "H_V_cka", "H_V_fro",
        "hidden_rank", "hidden_effective_rank",
        "grad_within_class_cos",
        "ode_mobility_mean", "ode_mobility_max", "ode_bottleneck",
        "ode_bottleneck_cent", "ode_bottleneck_off", "ode_bottleneck_norm",
        "ode_r_PR_min", "ode_r_PR_min_norm",
        "ode_E_min",
        "ode_remainder", "ode_coherence", "ode_coherence_corr",
        "ode_delta_norm", "ode_second_order_frac",
        "n_layers",
        "gate_flips_total", "gate_flips_per_sample", "gate_flip_rate",
        "gate_hamming_gap", "gate_nn_acc",
        "gate_within_class_hamming", "gate_between_class_hamming",
        "gate_readout_acc", "gate_readout_train_acc", "gate_probe_frac_active",
        "tau", "tau_signed", "tau_abs", "tau_kta_gate", "tau_kta_path",
        "reynolds_number", "circuit_lambda",
    ]

    max_layers = 32
    for l in range(max_layers):
        fields.append(f"ode_mobility_{l}")
        fields.append(f"ode_contribution_{l}")
        fields.append(f"ode_context_norm_{l}")
        fields.append(f"ode_context_norm_cent_{l}")
        fields.append(f"ode_context_norm_off_{l}")
        fields.append(f"ode_context_energy_{l}")
        fields.append(f"ode_context_concentration_{l}")
        fields.append(f"ode_bottleneck_norm_{l}")

    fields.extend([
        "ho_rho_1", "ho_rho_2", "ho_rho_higher",
        "ho_mean_alignment", "ho_frac_neg_alignment",
        "ho_kta_linear", "ho_kta_pairwise", "ho_kta_higher_order",
        "ho_interaction_dominance", "ho_effective_num_pairs",
        "ho_layer_contrib_entropy", "ho_layer_contrib_max", "ho_layer_contrib_max_idx",
    ])
    for i in range(10):
        fields.append(f"ho_top_interaction_{i}_layers")
        fields.append(f"ho_top_interaction_{i}_value")
    for i in range(5):
        fields.append(f"ho_kta_top_pair_{i}")
        fields.append(f"ho_kta_top_pair_{i}_layers")

    fields.extend([
        "pav_path_train", "pav_gate_train",
        "rba_path_train", "rba_path_train_overlap", "rba_path_train_eff_rank",
        "rba_gate_train", "rba_gate_train_overlap", "rba_gate_train_eff_rank",
        "pav_path_test", "pav_gate_test",
        "rba_path_test", "rba_path_test_overlap", "rba_path_test_eff_rank",
        "rba_gate_test", "rba_gate_test_overlap", "rba_gate_test_eff_rank",
    ])

    logger = CSVLogger(run_dir / "metrics.csv", fieldnames=fields)

    # ---- store PREV STATES ON CPU to avoid VRAM accumulation ----
    prev_gate_global = None
    prev_full_kernel = None
    prev_hidden_gram = None
    prev_layer_kernels = None
    prev_gates_binary = None
    prev_gates_for_ode = None  # For advanced ODE metrics (centered, normalized, etc.)

    prev_kta_path_train = None
    prev_kta_gate_train = None
    prev_kta_path_test = None
    prev_kta_gate_test = None

    ho_top_interactions_over_time: List[List[Tuple[int, int, float]]] = []
    ho_epochs: List[int] = []

    heatmap_epochs = sorted(set([
        1,
        max(1, epochs // 4),
        max(1, epochs // 2),
        max(1, 3 * epochs // 4),
        epochs,
    ]))
    heatmaps_dir = plots_dir / "heatmaps"

    metrics_rows: List[Dict[str, float]] = []

    # Gate readout/separation feature cap (configurable)
    max_gate_features = int(probe_cfg.get("max_gate_features", 8192))

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        n = 0

        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            if use_amp and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(x) / output_scale
                    if loss_fn == "mse":
                        y_one_hot = F.one_hot(y, num_classes=num_classes).float()
                        loss = F.mse_loss(logits, y_one_hot)
                    else:
                        loss = F.cross_entropy(logits, y)
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(opt)
                scaler.update()
            else:
                logits = model(x) / output_scale
                if loss_fn == "mse":
                    y_one_hot = F.one_hot(y, num_classes=num_classes).float()
                    loss = F.mse_loss(logits, y_one_hot)
                else:
                    loss = F.cross_entropy(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()

            bs = x.shape[0]
            total_loss += loss.item() * bs
            total_acc += _accuracy(logits, y) * bs
            n += bs

        if scheduler is not None:
            scheduler.step()

        train_loss = total_loss / max(1, n)
        train_acc = total_acc / max(1, n)

        is_metrics_epoch = metrics_enabled and (epoch % every_epochs == 0 or epoch == 1)

        # Always eval (but OOM-safe)
        test_stats = evaluate(
            model, test_loader, device,
            output_scale, loss_fn, num_classes,
            use_amp=use_amp
        )
        test_loss = test_stats["loss"]
        test_acc = test_stats["acc"]

        # If metrics epoch, recompute train stats (still cheap)
        if is_metrics_epoch:
            train_stats = evaluate(
                model,
                DataLoader(train_ds, batch_size=int(tr_cfg.get("eval_batch_size", 512)), shuffle=False, num_workers=num_workers, pin_memory=pin_memory),
                device, output_scale, loss_fn, num_classes,
                use_amp=use_amp
            )
            train_loss = train_stats["loss"]
            train_acc = train_stats["acc"]

        row: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
        }

        if is_metrics_epoch:
            model.eval()
            if grad_cos_enabled:
                grad_cos = _within_class_grad_cosine(
                    model,
                    X_train_eval,
                    y_train_probe,
                    loss_fn,
                    num_classes,
                    grad_cos_max_samples,
                    grad_cos_seed + epoch,
                )
                row["grad_within_class_cos"] = float(grad_cos)
            else:
                row["grad_within_class_cos"] = float("nan")

            # ---- HEAVY METRICS IN INFERENCE MODE ----
            # FIX: Empty cache and init hooks HERE
            _maybe_empty_cache(device)
            
            try:
                with torch.inference_mode():
                    model.eval()
                    
                    # === 1. INITIALIZE HOOKS LOCALLY ===
                    base_model = model.module if hasattr(model, "module") else model
                    gate_hook = GateCapture(base_model)
                    feat_hook = FeatureCapture(getattr(base_model, "avgpool"))

                    # ---- Gate-only kernels (union set) ----
                    gate_out = compute_gate_kernel_matrix(model, gate_hook, X_kernel, gate_kernel_cfg)
                    K_gate = gate_out["K"]
                    layer_kernels = gate_out["layer_kernels"]
                    curr_gates_binary = gate_out.get("gates", None)
                    n_layers = len(layer_kernels)
                    row["n_layers"] = float(n_layers)

                    # Move heavy persistent things to CPU immediately
                    K_gate_cpu = _cpu(K_gate, dtype=torch.float32)
                    layer_kernels_cpu = [_cpu(K, dtype=torch.float16) for K in layer_kernels]

                    # Rank on uncentered gate kernel (primary) + centered variant
                    rank_uncentered = kernel_rank_metrics(K_gate_cpu, rank_cfg)
                    row["gate_rank"] = rank_uncentered["rank"]
                    row["gate_effective_rank"] = rank_uncentered["effective_rank"]
                    rank_centered = kernel_rank_metrics(center_kernel(K_gate_cpu), rank_cfg)
                    row["gate_rank_centered"] = rank_centered["rank"]
                    row["gate_effective_rank_centered"] = rank_centered["effective_rank"]

                    # Geometric mean kernel rank
                    if n_layers > 0:
                        K_geo = compute_geometric_mean_kernel([K.to(torch.float32) for K in layer_kernels_cpu], eps=gate_kernel_cfg.eps)
                        rank_geo = kernel_rank_metrics(center_kernel(K_geo), rank_cfg)
                        row["gate_geo_rank"] = rank_geo["rank"]
                        row["gate_geo_effective_rank"] = rank_geo["effective_rank"]
                    else:
                        row["gate_geo_rank"] = float("nan")
                        row["gate_geo_effective_rank"] = float("nan")

                    # Velocity (CPU)
                    if prev_gate_global is None:
                        row["G_V_cka"] = float("nan")
                        row["G_V_fro"] = float("nan")
                    else:
                        vel_m = kernel_velocity_metrics(prev_gate_global, K_gate_cpu, vel_cfg)
                        row["G_V_cka"] = vel_m["V_cka"]
                        row["G_V_fro"] = vel_m["V_fro"]
                    prev_gate_global = K_gate_cpu  # CPU

                    # Gate flips (store CPU uint8)
                    if curr_gates_binary is None:
                        row["gate_flips_total"] = float("nan")
                        row["gate_flips_per_sample"] = float("nan")
                        row["gate_flip_rate"] = float("nan")
                    else:
                        curr_gates_cpu = [_cpu(g, dtype=torch.uint8) for g in curr_gates_binary]
                        if prev_gates_binary is None:
                            row["gate_flips_total"] = float("nan")
                            row["gate_flips_per_sample"] = float("nan")
                            row["gate_flip_rate"] = float("nan")
                        else:
                            flip_metrics = count_gate_flips(prev_gates_binary, curr_gates_cpu)
                            row.update(flip_metrics)
                        prev_gates_binary = curr_gates_cpu

                    # ---- Stability via two random augmentations per probe image ----
                    Xtr_a1 = _apply_transform_batch(aug_transform, X_train_base).to(device)
                    Xtr_a2 = _apply_transform_batch(aug_transform, X_train_base).to(device)
                    Xte_a1 = _apply_transform_batch(aug_transform, X_test_base).to(device)
                    Xte_a2 = _apply_transform_batch(aug_transform, X_test_base).to(device)

                    s_tr = compute_pairwise_gate_kernel(model, gate_hook, Xtr_a1, Xtr_a2, gate_kernel_cfg)
                    s_te = compute_pairwise_gate_kernel(model, gate_hook, Xte_a1, Xte_a2, gate_kernel_cfg)
                    row["G_S_train"] = float(s_tr.mean().item())
                    row["G_S_test"] = float(s_te.mean().item())
                    row["G_S_gap"] = float(row["G_S_train"] - row["G_S_test"])

                    # Per-layer-root stability
                    if n_layers > 0:
                        s_tr_perlayer = torch.pow(torch.clamp(s_tr, min=gate_kernel_cfg.eps), 1.0 / n_layers)
                        s_te_perlayer = torch.pow(torch.clamp(s_te, min=gate_kernel_cfg.eps), 1.0 / n_layers)
                        row["G_S_train_perlayer"] = float(s_tr_perlayer.mean().item())
                        row["G_S_test_perlayer"] = float(s_te_perlayer.mean().item())
                        row["G_S_gap_perlayer"] = float(row["G_S_train_perlayer"] - row["G_S_test_perlayer"])
                    else:
                        row["G_S_train_perlayer"] = float("nan")
                        row["G_S_test_perlayer"] = float("nan")
                        row["G_S_gap_perlayer"] = float("nan")

                    # Full path stability
                    in_tr = pairwise_cosine(Xtr_a1, Xtr_a2, eps=gate_kernel_cfg.eps)
                    in_te = pairwise_cosine(Xte_a1, Xte_a2, eps=gate_kernel_cfg.eps)
                    row["S_train"] = float((in_tr * s_tr).mean().item())
                    row["S_test"] = float((in_te * s_te).mean().item())
                    row["S_gap"] = float(row["S_train"] - row["S_test"])

                    # Per-layer-root full path stability
                    if n_layers > 0:
                        full_tr = in_tr * s_tr
                        full_te = in_te * s_te
                        full_tr_perlayer = torch.pow(torch.clamp(torch.abs(full_tr), min=gate_kernel_cfg.eps), 1.0 / n_layers) * torch.sign(full_tr)
                        full_te_perlayer = torch.pow(torch.clamp(torch.abs(full_te), min=gate_kernel_cfg.eps), 1.0 / n_layers) * torch.sign(full_te)
                        row["S_train_perlayer"] = float(full_tr_perlayer.mean().item())
                        row["S_test_perlayer"] = float(full_te_perlayer.mean().item())
                        row["S_gap_perlayer"] = float(row["S_train_perlayer"] - row["S_test_perlayer"])
                    else:
                        row["S_train_perlayer"] = float("nan")
                        row["S_test_perlayer"] = float("nan")
                        row["S_gap_perlayer"] = float("nan")

                    # Geometric mean stability (depth-normalized)
                    G_S_geo_train, _ = compute_geometric_gate_stability_cnn(model, gate_hook, Xtr_a1, Xtr_a2, sketch_cfg, return_per_layer=False)
                    row["G_S_geo_train"] = float(G_S_geo_train.mean().item())

                    G_S_geo_test, _ = compute_geometric_gate_stability_cnn(model, gate_hook, Xte_a1, Xte_a2, sketch_cfg, return_per_layer=False)
                    row["G_S_geo_test"] = float(G_S_geo_test.mean().item())
                    row["G_S_geo_gap"] = row["G_S_geo_train"] - row["G_S_geo_test"]

                    # Positive vs negative pairs
                    N_train = Xtr_a1.shape[0]
                    N_test = Xte_a1.shape[0]
                    perm_train = torch.randperm(N_train, device=device)
                    perm_test = torch.randperm(N_test, device=device)
                    stab_gap_train = compute_stability_gap_cnn(model, gate_hook, Xtr_a1, Xtr_a2, Xtr_a1, Xtr_a1[perm_train], sketch_cfg)
                    stab_gap_test = compute_stability_gap_cnn(model, gate_hook, Xte_a1, Xte_a2, Xte_a1, Xte_a1[perm_test], sketch_cfg)

                    row["G_S_geo_pos_train"] = float(stab_gap_train["S_pos"].mean().item())
                    row["G_S_geo_neg_train"] = float(stab_gap_train["S_neg"].mean().item())
                    row["G_S_geo_gap_train"] = float(stab_gap_train["gap"].mean().item())
                    row["G_S_geo_pos_test"] = float(stab_gap_test["S_pos"].mean().item())
                    row["G_S_geo_neg_test"] = float(stab_gap_test["S_neg"].mean().item())
                    row["G_S_geo_gap_test"] = float(stab_gap_test["gap"].mean().item())

                    # Target alignment (compute small kernels; move to CPU fast)
                    K_train_gate = _cpu(compute_gate_kernel_matrix(model, gate_hook, X_train_eval, gate_kernel_cfg)["K"], dtype=torch.float32)
                    K_test_gate = _cpu(compute_gate_kernel_matrix(model, gate_hook, X_test_eval, gate_kernel_cfg)["K"], dtype=torch.float32)
                    curr_kta_gate_train = float(kernel_target_alignment(K_train_gate, _cpu(y_train_probe), ta_cfg))
                    curr_kta_gate_test = float(kernel_target_alignment(K_test_gate, _cpu(y_test_probe), ta_cfg))
                    row["G_KTA_train"] = curr_kta_gate_train
                    row["G_KTA_test"] = curr_kta_gate_test

                    # Full path kernel (optional; still CPU-persisted)
                    full_out = compute_gate_kernel_matrix(model, gate_hook, X_kernel, full_kernel_cfg)
                    K_full = _cpu(full_out["K"], dtype=torch.float32)
                    rank_full = kernel_rank_metrics(center_kernel(K_full), rank_cfg)
                    row["path_rank"] = rank_full["rank"]
                    row["path_effective_rank"] = rank_full["effective_rank"]

                    if prev_full_kernel is None:
                        row["V_cka"] = float("nan")
                        row["V_fro"] = float("nan")
                    else:
                        vel_full = kernel_velocity_metrics(prev_full_kernel, K_full, vel_cfg)
                        row["V_cka"] = vel_full["V_cka"]
                        row["V_fro"] = vel_full["V_fro"]
                    prev_full_kernel = K_full  # CPU

                    # ===== PAV & RBA =====
                    K_train_path = _cpu(compute_gate_kernel_matrix(model, gate_hook, X_train_eval, full_kernel_cfg)["K"], dtype=torch.float32)
                    K_test_path = _cpu(compute_gate_kernel_matrix(model, gate_hook, X_test_eval, full_kernel_cfg)["K"], dtype=torch.float32)

                    curr_kta_path_train = float(kernel_target_alignment(K_train_path, _cpu(y_train_probe), ta_cfg))
                    curr_kta_path_test = float(kernel_target_alignment(K_test_path, _cpu(y_test_probe), ta_cfg))

                    if prev_kta_path_train is None:
                        row["pav_path_train"] = float("nan")
                        row["pav_gate_train"] = float("nan")
                        row["pav_path_test"] = float("nan")
                        row["pav_gate_test"] = float("nan")
                    else:
                        row["pav_path_train"] = compute_path_alignment_velocity(curr_kta_path_train, prev_kta_path_train)
                        row["pav_gate_train"] = compute_path_alignment_velocity(curr_kta_gate_train, prev_kta_gate_train)
                        row["pav_path_test"] = compute_path_alignment_velocity(curr_kta_path_test, prev_kta_path_test)
                        row["pav_gate_test"] = compute_path_alignment_velocity(curr_kta_gate_test, prev_kta_gate_test)

                    prev_kta_path_train = curr_kta_path_train
                    prev_kta_gate_train = curr_kta_gate_train
                    prev_kta_path_test = curr_kta_path_test
                    prev_kta_gate_test = curr_kta_gate_test

                    rba_path_train = compute_rank_budget_allocation(K_train_path, _cpu(y_train_probe))
                    row["rba_path_train"] = rba_path_train["rank_budget_allocation"]
                    row["rba_path_train_overlap"] = rba_path_train["top_eig_label_overlap"]
                    row["rba_path_train_eff_rank"] = rba_path_train["effective_rank_in_label_subspace"]

                    rba_gate_train = compute_rank_budget_allocation(K_train_gate, _cpu(y_train_probe))
                    row["rba_gate_train"] = rba_gate_train["rank_budget_allocation"]
                    row["rba_gate_train_overlap"] = rba_gate_train["top_eig_label_overlap"]
                    row["rba_gate_train_eff_rank"] = rba_gate_train["effective_rank_in_label_subspace"]

                    rba_path_test = compute_rank_budget_allocation(K_test_path, _cpu(y_test_probe))
                    row["rba_path_test"] = rba_path_test["rank_budget_allocation"]
                    row["rba_path_test_overlap"] = rba_path_test["top_eig_label_overlap"]
                    row["rba_path_test_eff_rank"] = rba_path_test["effective_rank_in_label_subspace"]

                    rba_gate_test = compute_rank_budget_allocation(K_test_gate, _cpu(y_test_probe))
                    row["rba_gate_test"] = rba_gate_test["rank_budget_allocation"]
                    row["rba_gate_test_overlap"] = rba_gate_test["top_eig_label_overlap"]
                    row["rba_gate_test_eff_rank"] = rba_gate_test["effective_rank_in_label_subspace"]

                    # ---- Hidden Gram (avgpool features on union set) ----
                    _ = model(X_kernel)
                    H = feat_hook.pop()
                    H = torch.flatten(H, 1)
                    Hc = H - H.mean(dim=0, keepdim=True)
                    G = _cpu(Hc @ Hc.T, dtype=torch.float32)

                    rank_h = kernel_rank_metrics(G, rank_cfg)
                    row["hidden_rank"] = rank_h["rank"]
                    row["hidden_effective_rank"] = rank_h["effective_rank"]

                    if prev_hidden_gram is None:
                        row["H_V_cka"] = float("nan")
                        row["H_V_fro"] = float("nan")
                    else:
                        vel_h = kernel_velocity_metrics(prev_hidden_gram, G, vel_cfg)
                        row["H_V_cka"] = vel_h["V_cka"]
                        row["H_V_fro"] = vel_h["V_fro"]
                    prev_hidden_gram = G  # CPU

                    # ---- ODE metrics (use gates for full metrics including centered/normalized/off-diagonal) ----
                    # Extract gates from kernel probe set for ODE metrics
                    curr_gates_for_ode = gate_out.get("gates", None)
                    
                    if prev_gates_for_ode is None or curr_gates_for_ode is None or len(curr_gates_for_ode) == 0:
                        row["ode_mobility_mean"] = float("nan")
                        row["ode_mobility_max"] = float("nan")
                        row["ode_bottleneck"] = float("nan")
                        row["ode_bottleneck_cent"] = float("nan")
                        row["ode_bottleneck_off"] = float("nan")
                        row["ode_bottleneck_norm"] = float("nan")
                        row["ode_r_PR_min"] = float("nan")
                        row["ode_r_PR_min_norm"] = float("nan")
                        row["ode_E_min"] = float("nan")
                        row["ode_remainder"] = float("nan")
                        row["ode_coherence"] = float("nan")
                        row["ode_coherence_corr"] = float("nan")
                        row["ode_delta_norm"] = float("nan")
                        row["ode_second_order_frac"] = float("nan")
                        for l in range(max_layers):
                            row[f"ode_mobility_{l}"] = float("nan")
                            row[f"ode_context_norm_{l}"] = float("nan")
                            row[f"ode_context_norm_cent_{l}"] = float("nan")
                            row[f"ode_context_norm_off_{l}"] = float("nan")
                            row[f"ode_context_energy_{l}"] = float("nan")
                            row[f"ode_context_concentration_{l}"] = float("nan")
                            row[f"ode_bottleneck_norm_{l}"] = float("nan")
                            row[f"ode_contribution_{l}"] = float("nan")
                    else:
                        # Check that we have the same number of layers
                        if len(prev_gates_for_ode) != len(curr_gates_for_ode):
                            print(f"[WARN] Mismatched gate layer counts: prev={len(prev_gates_for_ode)}, curr={len(curr_gates_for_ode)} at epoch {epoch}")
                            # Set ODE metrics to NaN
                            for l in range(max_layers):
                                row[f"ode_mobility_{l}"] = float("nan")
                                row[f"ode_context_norm_{l}"] = float("nan")
                                row[f"ode_context_norm_cent_{l}"] = float("nan")
                                row[f"ode_context_norm_off_{l}"] = float("nan")
                                row[f"ode_context_energy_{l}"] = float("nan")
                                row[f"ode_context_concentration_{l}"] = float("nan")
                                row[f"ode_bottleneck_norm_{l}"] = float("nan")
                                row[f"ode_contribution_{l}"] = float("nan")
                            row["ode_mobility_mean"] = float("nan")
                            row["ode_mobility_max"] = float("nan")
                            row["ode_bottleneck"] = float("nan")
                            row["ode_bottleneck_cent"] = float("nan")
                            row["ode_bottleneck_off"] = float("nan")
                            row["ode_bottleneck_norm"] = float("nan")
                            row["ode_r_PR_min"] = float("nan")
                            row["ode_r_PR_min_norm"] = float("nan")
                            row["ode_E_min"] = float("nan")
                            row["ode_remainder"] = float("nan")
                            row["ode_coherence"] = float("nan")
                            row["ode_coherence_corr"] = float("nan")
                            row["ode_delta_norm"] = float("nan")
                            row["ode_second_order_frac"] = float("nan")
                        else:
                            # Ensure gates are in the correct format (float32, binary 0/1)
                            # Convert gates to CPU and ensure float32 dtype for compute_ode_metrics
                            prev_gates_cpu = []
                            for g in prev_gates_for_ode:
                                g_cpu = _cpu(g, dtype=torch.float32)
                                # Ensure binary (0/1) - clamp to [0, 1]
                                g_cpu = torch.clamp(g_cpu, 0.0, 1.0)
                                prev_gates_cpu.append(g_cpu)
                            
                            curr_gates_cpu = []
                            for g in curr_gates_for_ode:
                                g_cpu = _cpu(g, dtype=torch.float32)
                                # Ensure binary (0/1) - clamp to [0, 1]
                                g_cpu = torch.clamp(g_cpu, 0.0, 1.0)
                                curr_gates_cpu.append(g_cpu)
                            
                            try:
                                ode = compute_ode_metrics(
                                    prev_gates_cpu, 
                                    curr_gates_cpu, 
                                    eps=gate_kernel_cfg.eps
                                )
                                row.update({k: float(v) for k, v in ode.items()})
                                
                                # Check if advanced metrics are NaN and investigate
                                if epoch <= 3:  # Check first few epochs
                                    bottleneck_cent = ode.get("ode_bottleneck_cent")
                                    bottleneck_norm = ode.get("ode_bottleneck_norm")
                                    E_min = ode.get("ode_E_min")
                                    is_any_nan = (bottleneck_cent is not None and math.isnan(bottleneck_cent)) or \
                                                 (bottleneck_norm is not None and math.isnan(bottleneck_norm)) or \
                                                 (E_min is not None and math.isnan(E_min))
                                    if is_any_nan:
                                        print(f"\n[DEBUG] Epoch {epoch}: Advanced ODE metrics are NaN")
                                        print(f"  ode_bottleneck_cent: {bottleneck_cent}")
                                        print(f"  ode_bottleneck_norm: {bottleneck_norm}")
                                        print(f"  ode_E_min: {E_min}")
                                        print(f"  ode_bottleneck_off: {ode.get('ode_bottleneck_off')} (should work)")
                                        print(f"  ode_coherence_corr: {ode.get('ode_coherence_corr')} (should work)")
                                        print(f"  ode_context_norm_cent_0: {ode.get('ode_context_norm_cent_0')}")
                                        print(f"  ode_context_energy_0: {ode.get('ode_context_energy_0')}")
                                        print(f"  Gate info: {len(prev_gates_cpu)} layers, first gate shape: {prev_gates_cpu[0].shape if prev_gates_cpu else 'N/A'}")
                                        print()
                            except Exception as e:
                                print(f"[WARN] ODE metrics computation failed at epoch {epoch}: {e}")
                                import traceback
                                traceback.print_exc()
                                # Set all ODE metrics to NaN on error
                                row["ode_mobility_mean"] = float("nan")
                                row["ode_mobility_max"] = float("nan")
                                row["ode_bottleneck"] = float("nan")
                                row["ode_bottleneck_cent"] = float("nan")
                                row["ode_bottleneck_off"] = float("nan")
                                row["ode_bottleneck_norm"] = float("nan")
                                row["ode_r_PR_min"] = float("nan")
                                row["ode_r_PR_min_norm"] = float("nan")
                                row["ode_E_min"] = float("nan")
                                row["ode_remainder"] = float("nan")
                                row["ode_coherence"] = float("nan")
                                row["ode_coherence_corr"] = float("nan")
                                row["ode_delta_norm"] = float("nan")
                                row["ode_second_order_frac"] = float("nan")
                                for l in range(max_layers):
                                    row[f"ode_mobility_{l}"] = float("nan")
                                    row[f"ode_context_norm_{l}"] = float("nan")
                                    row[f"ode_context_norm_cent_{l}"] = float("nan")
                                    row[f"ode_context_norm_off_{l}"] = float("nan")
                                    row[f"ode_context_energy_{l}"] = float("nan")
                                    row[f"ode_context_concentration_{l}"] = float("nan")
                                    row[f"ode_bottleneck_norm_{l}"] = float("nan")
                                    row[f"ode_contribution_{l}"] = float("nan")
                    
                    # Store current gates for next epoch (convert to CPU and float32 for consistency)
                    if curr_gates_for_ode is not None and len(curr_gates_for_ode) > 0:
                        # Store as CPU float32 for next epoch
                        prev_gates_for_ode = []
                        for g in curr_gates_for_ode:
                            g_stored = _cpu(g, dtype=torch.float32)
                            # Ensure binary (0/1)
                            g_stored = torch.clamp(g_stored, 0.0, 1.0)
                            prev_gates_for_ode.append(g_stored)

                    # Higher-order metrics on CPU (separate from ODE metrics, uses layer kernels)
                    if prev_layer_kernels is None:
                        # First epoch: set HO metrics to NaN
                        for field in ["ho_rho_1", "ho_rho_2", "ho_rho_higher",
                                      "ho_mean_alignment", "ho_frac_neg_alignment",
                                      "ho_kta_linear", "ho_kta_pairwise", "ho_kta_higher_order",
                                      "ho_interaction_dominance", "ho_effective_num_pairs",
                                      "ho_layer_contrib_entropy", "ho_layer_contrib_max", "ho_layer_contrib_max_idx"]:
                            row[field] = float("nan")
                        for i in range(10):
                            row[f"ho_top_interaction_{i}_layers"] = float("nan")
                            row[f"ho_top_interaction_{i}_value"] = float("nan")
                        for i in range(5):
                            row[f"ho_kta_top_pair_{i}"] = float("nan")
                            row[f"ho_kta_top_pair_{i}_layers"] = float("nan")
                    else:
                        ho_metrics = compute_higher_order_metrics(prev_layer_kernels, [K.to(torch.float32) for K in layer_kernels_cpu], eps=gate_kernel_cfg.eps)
                        ho_flat = flatten_higher_order_metrics(ho_metrics)
                        row.update(ho_flat)

                        ho_top_interactions_over_time.append(ho_metrics.top_interactions)
                        ho_epochs.append(epoch)

                        y_kernel = torch.cat([_cpu(y_train_probe), _cpu(y_test_probe)], dim=0)
                        label_kta = compute_label_relevance_decomposition(ho_metrics, y_kernel, eps=gate_kernel_cfg.eps)
                        row["ho_kta_linear"] = label_kta["kta_linear"]
                        row["ho_kta_pairwise"] = label_kta["kta_pairwise"]
                        row["ho_kta_higher_order"] = label_kta["kta_higher_order"]

                        top_pair_kta = compute_top_pair_kta(ho_metrics, y_kernel, eps=gate_kernel_cfg.eps)
                        for k, v in top_pair_kta.items():
                            if k.startswith("kta_top_pair_"):
                                row[f"ho_{k}"] = v

                        if epoch in heatmap_epochs:
                            heatmaps_dir.mkdir(parents=True, exist_ok=True)
                            M_np = ho_metrics.M_lm.cpu().numpy()
                            A_np = ho_metrics.A_lm.cpu().numpy()
                            plot_interaction_heatmap(M_np, epoch, heatmaps_dir / f"interaction_matrix_epoch{epoch:04d}.png")
                            plot_alignment_heatmap(A_np, epoch, heatmaps_dir / f"alignment_matrix_epoch{epoch:04d}.png")

                    prev_layer_kernels = [K.to(torch.float32) for K in layer_kernels_cpu]  # CPU

                    # ---- Grokking Metrics ----
                    y_combined = torch.cat([_cpu(y_train_probe), _cpu(y_test_probe)], dim=0)
                    tau_metrics = compute_topological_info_ratio(K_gate_cpu, K_full, y_combined)
                    row.update(tau_metrics)

                    # ---- Gate Readout (OOM-safe): CPU + feature subsample + dual ridge ----
                    try:
                        _, preacts_train = gate_hook.forward_and_capture(X_train_eval)
                        _, preacts_test = gate_hook.forward_and_capture(X_test_eval)
                        from src.cnn.hooks.gates import preacts_to_gate_vectors
                        gates_train = preacts_to_gate_vectors(preacts_train, sketch_cfg)
                        gates_test = preacts_to_gate_vectors(preacts_test, sketch_cfg)

                        # Feature subsample on CPU
                        G_train = _sample_gate_features_cpu(gates_train, max_features=max_gate_features, seed=seed + 111)
                        G_test = _sample_gate_features_cpu(gates_test, max_features=max_gate_features, seed=seed + 222)

                        # Limit samples further for CPU speed
                        max_samples = 1024
                        ntr = min(G_train.shape[0], max_samples)
                        nte = min(G_test.shape[0], max_samples)
                        idx_tr = torch.randperm(G_train.shape[0])[:ntr]
                        idx_te = torch.randperm(G_test.shape[0])[:nte]

                        readout = _dual_ridge_readout_cpu(
                            G_train[idx_tr], _cpu(y_train_probe)[idx_tr],
                            G_test[idx_te], _cpu(y_test_probe)[idx_te],
                            num_classes=num_classes,
                            lam=1.0
                        )
                        row["gate_readout_acc"] = float(readout["test_acc"])
                        row["gate_readout_train_acc"] = float(readout["train_acc"])
                        row["gate_probe_frac_active"] = float(readout["frac_active"])
                    except Exception:
                        row["gate_readout_acc"] = float("nan")
                        row["gate_readout_train_acc"] = float("nan")
                        row["gate_probe_frac_active"] = float("nan")

                    # ---- Gate Separation (OOM-safe): CPU + feature subsample ----
                    try:
                        X_combined = torch.cat([X_train_eval, X_test_eval], dim=0)
                        y_combined_long = torch.cat([y_train_probe, y_test_probe], dim=0)

                        _, preacts_combined = gate_hook.forward_and_capture(X_combined)
                        from src.cnn.hooks.gates import preacts_to_gate_vectors
                        gates_combined = preacts_to_gate_vectors(preacts_combined, sketch_cfg)

                        G = _sample_gate_features_cpu(gates_combined, max_features=max_gate_features, seed=seed + 333)
                        y_cpu = _cpu(y_combined_long)

                        # Limit samples
                        max_samples = 512
                        if G.shape[0] > max_samples:
                            idx = torch.randperm(G.shape[0])[:max_samples]
                            G = G[idx]
                            y_cpu = y_cpu[idx]

                        row_norm = torch.linalg.norm(G, dim=1)
                        keep = row_norm > 1e-8
                        n_keep = int(keep.sum().item())
                        
                        if n_keep < 10:
                            # Not enough active samples
                            row["gate_hamming_gap"] = float("nan")
                            row["gate_nn_acc"] = float("nan")
                            row["gate_within_class_hamming"] = float("nan")
                            row["gate_between_class_hamming"] = float("nan")
                        else:
                            G = G[keep]
                            y_cpu = y_cpu[keep]
                            N = int(G.shape[0])

                            # Binarize gates (they should already be binary, but ensure it)
                            G_binary = (G > 0.5).to(torch.float32)
                            Mdim = int(G_binary.shape[1])
                            
                            if Mdim == 0:
                                row["gate_hamming_gap"] = float("nan")
                                row["gate_nn_acc"] = float("nan")
                                row["gate_within_class_hamming"] = float("nan")
                                row["gate_between_class_hamming"] = float("nan")
                            else:
                                # Compute pairwise Hamming distances
                                # For binary vectors: d_H(i,j) = ||g_i - g_j||^2 / M
                                G_sq = (G_binary ** 2).sum(dim=1)  # (N,)
                                hamming_matrix = G_sq.unsqueeze(0) + G_sq.unsqueeze(1) - 2.0 * (G_binary @ G_binary.T)
                                hamming_matrix = hamming_matrix / float(Mdim)  # Normalize to [0,1]

                                # Create same-class and different-class masks
                                same_class = (y_cpu.unsqueeze(0) == y_cpu.unsqueeze(1))
                                diff_class = ~same_class
                                diag_mask = torch.eye(N, dtype=torch.bool, device=y_cpu.device)
                                same_class = same_class & ~diag_mask
                                diff_class = diff_class & ~diag_mask

                                # Compute mean Hamming distances
                                n_same = int(same_class.sum().item())
                                n_diff = int(diff_class.sum().item())
                                
                                if n_same > 0:
                                    within = float(hamming_matrix[same_class].mean().item())
                                else:
                                    within = float("nan")
                                
                                if n_diff > 0:
                                    between = float(hamming_matrix[diff_class].mean().item())
                                else:
                                    between = float("nan")
                                
                                # Hamming gap
                                if not (math.isnan(within) or math.isnan(between)):
                                    gap = float(between - within)
                                else:
                                    gap = float("nan")

                                # NN accuracy
                                n_neighbors = 5
                                nn_correct = 0
                                for i in range(N):
                                    dists = hamming_matrix[i].clone()
                                    dists[i] = float("inf")
                                    k = min(n_neighbors, N - 1)
                                    if k > 0:
                                        _, nn_idx = torch.topk(dists, k, largest=False)
                                        nn_labels = y_cpu[nn_idx]
                                        if len(nn_labels) > 0:
                                            pred_label = int(nn_labels.mode().values.item())
                                            if pred_label == int(y_cpu[i].item()):
                                                nn_correct += 1
                                
                                row["gate_nn_acc"] = float(nn_correct / max(1, N))
                                row["gate_hamming_gap"] = gap
                                row["gate_within_class_hamming"] = within
                                row["gate_between_class_hamming"] = between
                    except Exception as e:
                        # Log error for debugging
                        if epoch == 1 or epoch % 50 == 0:
                            print(f"[WARN] Gate separation computation failed at epoch {epoch}: {e}")
                            import traceback
                            traceback.print_exc()
                        row["gate_hamming_gap"] = float("nan")
                        row["gate_nn_acc"] = float("nan")
                        row["gate_within_class_hamming"] = float("nan")
                        row["gate_between_class_hamming"] = float("nan")

                    # Reynolds number and Circuit Lambda (unchanged logic)
                    coherence = row.get("ode_coherence", float("nan"))
                    remainder = row.get("ode_remainder", float("nan"))
                    mobility = row.get("ode_mobility_mean", float("nan"))
                    eps = 1e-12
                    if (not (math.isnan(coherence) or math.isnan(remainder) or math.isnan(mobility)) and abs(remainder) + eps > 0):
                        row["reynolds_number"] = (coherence / (abs(remainder) + eps)) * mobility
                    else:
                        row["reynolds_number"] = float("nan")

                    rho_1 = row.get("ho_rho_1", float("nan"))
                    rho_2 = row.get("ho_rho_2", float("nan"))
                    rho_higher = row.get("ho_rho_higher", float("nan"))
                    mobility_lambda = row.get("ode_mobility_mean", float("nan"))
                    eps_lambda = 1e-12
                    if (not (math.isnan(rho_1) or math.isnan(rho_2) or math.isnan(rho_higher) or math.isnan(mobility_lambda)) and rho_higher + eps_lambda > 0):
                        signal = rho_1 + rho_2
                        noise = rho_higher + eps_lambda
                        row["circuit_lambda"] = float((signal / noise) * np.tanh(mobility_lambda))
                    else:
                        row["circuit_lambda"] = float("nan")

                    # ---- Clean up large GPU temporaries ----
                    del gate_out, K_gate, layer_kernels, full_out, Xtr_a1, Xtr_a2, Xte_a1, Xte_a2, s_tr, s_te, in_tr, in_te
                    _maybe_empty_cache(device)
            
            except torch.cuda.OutOfMemoryError as e:
                print(f"[WARN] CUDA OOM during metrics at epoch {epoch}. Skipping metrics this epoch. Error: {e}")
                _maybe_empty_cache(device)
                # Fill metrics fields with NaNs (handled below)
            
            finally:
                # === 2. CLOSE HOOKS HERE ===
                # IMPORTANT: This prevents memory leaks into the next epoch
                if 'gate_hook' in locals() and gate_hook is not None:
                    gate_hook.remove()
                if 'feat_hook' in locals() and feat_hook is not None:
                    feat_hook.close()

        # Fill missing
        for k in fields:
            row.setdefault(k, float("nan"))

        logger.log(row)
        metrics_rows.append(row)

        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(
                f"[{run_id}] epoch={epoch:4d} train_acc={train_acc:.3f} test_acc={test_acc:.3f} "
                f"G_S_train={row.get('G_S_train', float('nan')):.3f} G_V_cka={row.get('G_V_cka', float('nan')):.4f}"
            )

    logger.close()

    # Plots
    plot_run_timeseries(metrics_rows, plots_dir)
    plot_all_higher_order_timeseries(metrics_rows, plots_dir)

    if ho_epochs and ho_top_interactions_over_time:
        plot_top_interactions_over_time(
            ho_epochs, ho_top_interactions_over_time,
            plots_dir / "ho_top_interactions_over_time.png"
        )

    print(f"\nSaved run to: {run_dir}\n")


if __name__ == "__main__":
    main()
