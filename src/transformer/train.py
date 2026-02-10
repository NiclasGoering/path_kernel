"""
Training script for Transformer grokking experiments with tournament gates.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.modular_addition import ModularAdditionSpec, make_splits
from src.kernels.path_kernel import center_kernel
from src.metrics.kta import kernel_target_alignment, compute_path_alignment_velocity, compute_rank_budget_allocation
from src.metrics.ode import compute_ode_metrics, compute_gram
from src.metrics.rank import RankConfig, kernel_rank_metrics
from src.metrics.velocity import VelocityConfig, kernel_velocity_metrics
from src.transformer.data import TransformerModularAdditionDataset
from src.transformer.kernels import (
    TransformerPathKernelConfig,
    compute_transformer_path_kernel_matrix,
    compute_transformer_pairwise_path_kernel,
)
from src.transformer.model import TransformerConfig, TinyTransformer
from src.utils.config import load_json, apply_overrides, save_json
from src.utils.device import get_device
from src.utils.logging import CSVLogger
from src.utils.plots import plot_run_timeseries
from src.utils.seed import seed_all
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
from tqdm import tqdm


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return float((preds == y).float().mean().item())


def _kernel_class_similarity_stats(
    K: torch.Tensor,
    y: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute diagonal/within/between means and signal ratios for a kernel."""
    B = K.shape[0]
    if B == 0:
        return {"d": float("nan"), "w": float("nan"), "b": float("nan"), "s": float("nan"), "rho": float("nan")}
    diag = torch.diag(K)
    d = diag.mean()
    y_col = y.view(-1, 1)
    same = y_col == y_col.T
    eye = torch.eye(B, dtype=torch.bool, device=K.device)
    same_off = same & ~eye
    diff = ~same

    def masked_mean(mask: torch.Tensor) -> torch.Tensor:
        if mask.any():
            return K[mask].mean()
        return torch.tensor(float("nan"), device=K.device)

    w = masked_mean(same_off)
    b = masked_mean(diff)
    denom = d - w
    if torch.isfinite(denom) and torch.isfinite(w) and torch.isfinite(b) and torch.abs(denom) > eps:
        s = (w - b) / denom
    else:
        s = torch.tensor(float("nan"), device=K.device)
    if torch.isfinite(w) and torch.isfinite(b) and torch.abs(b) > eps:
        rho = w / b
    else:
        rho = torch.tensor(float("nan"), device=K.device)
    return {
        "d": float(d.item()),
        "w": float(w.item()),
        "b": float(b.item()),
        "s": float(s.item()),
        "rho": float(rho.item()),
    }


def _two_block_fit(
    K: torch.Tensor,
    y: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Least-squares two-block fit and residual ratio."""
    B = K.shape[0]
    if B == 0:
        return {"d": float("nan"), "w": float("nan"), "b": float("nan"), "r2": float("nan"), "resid": float("nan")}
    eye = torch.eye(B, dtype=torch.bool, device=K.device)
    y_col = y.view(-1, 1)
    same = y_col == y_col.T
    diag_mask = eye
    within_mask = same & ~eye
    between_mask = ~same

    d = K[diag_mask].mean()
    w = K[within_mask].mean() if within_mask.any() else d
    b = K[between_mask].mean() if between_mask.any() else torch.tensor(0.0, device=K.device, dtype=K.dtype)

    J = torch.ones((B, B), device=K.device, dtype=K.dtype)
    S = same.to(dtype=K.dtype)
    I = eye.to(dtype=K.dtype)
    Khat = b * J + (w - b) * S + (d - w) * I

    froK = torch.norm(K, p="fro") + eps
    froR = torch.norm(K - Khat, p="fro")
    r2 = 1.0 - (froR * froR) / (froK * froK)
    resid = froR / froK
    return {
        "d": float(d.item()),
        "w": float(w.item()),
        "b": float(b.item()),
        "r2": float(r2.item()),
        "resid": float(resid.item()),
    }


@torch.no_grad()
def evaluate(
    model: TinyTransformer,
    loader: DataLoader,
    device: torch.device,
    loss_fn: str = "cross_entropy",
    num_classes: int = 10,
) -> Dict[str, float]:
    """Evaluate model on a dataset."""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for tokens, y in loader:
        tokens = tokens.to(device)
        y = y.to(device)
        logits, _ = model(tokens)
        
        if loss_fn == "mse":
            y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=logits.dtype)
            loss = F.mse_loss(logits, y_onehot)
        else:
            loss = F.cross_entropy(logits, y)
        
        bs = tokens.shape[0]
        total_loss += loss.item() * bs
        total_acc += _accuracy(logits, y) * bs
        n += bs
    return {"loss": total_loss / max(1, n), "acc": total_acc / max(1, n)}


def sample_probe_tokens(dataset: TransformerModularAdditionDataset, n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample probe tokens along with their labels."""
    n = min(n, len(dataset))
    g = torch.Generator()
    g.manual_seed(int(seed))
    idx = torch.randperm(len(dataset), generator=g)[:n]
    tokens_list = []
    labels_list = []
    for i in idx.tolist():
        tokens, label = dataset[i]
        tokens_list.append(tokens)
        labels_list.append(label)
    return torch.stack(tokens_list, dim=0), torch.tensor(labels_list, dtype=torch.long)


def _coerce_seeds(seed_value: Any) -> List[int]:
    if isinstance(seed_value, (list, tuple)):
        return [int(s) for s in seed_value]
    return [int(seed_value)]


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
    model: TinyTransformer,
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


def _run_seed_subprocesses(args: argparse.Namespace, seeds: List[int], parallel: bool) -> None:
    repo_root = Path(__file__).resolve().parents[2]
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


@torch.no_grad()
def compute_transformer_stability_discrete(
    model: TinyTransformer,
    tokens: torch.Tensor,
    p: int,
    kernel_cfg: TransformerPathKernelConfig,
    neighbor_deltas: List[int] = [1, 2],
) -> float:
    """
    Compute discrete stability for transformer: average kernel similarity to neighbors.
    
    For modular addition, neighbors are (a+δ, b), (a, b+δ), etc.
    
    FIXED: Now computes pairwise kernel between x and neighbors (O(BK)), not neighbor-to-neighbor (O((BK)^2)).
    """
    B, L = tokens.shape
    device = tokens.device
    
    # Decode tokens to (a, b) pairs
    # Token format: [BOS, a+1, b+1, EQ]
    a_tokens = tokens[:, 1] - 1  # Subtract 1 to get a in [0, p-1]
    b_tokens = tokens[:, 2] - 1
    
    # Generate neighbors - handle variable sequence lengths
    neighbors_list = []
    for delta in neighbor_deltas:
        for sign in [1, -1]:
            d = sign * delta
            if L == 4:
                # [BOS, a, b, EQ]
                # (a+d, b)
                neighbors_list.append(torch.stack([
                    tokens[:, 0],  # BOS
                    ((a_tokens + d) % p) + 1,  # a+1
                    b_tokens + 1,  # b+1
                    tokens[:, 3],  # EQ
                ], dim=1))
                # (a, b+d)
                neighbors_list.append(torch.stack([
                    tokens[:, 0],
                    a_tokens + 1,
                    ((b_tokens + d) % p) + 1,
                    tokens[:, 3],
                ], dim=1))
            elif L == 5:
                # [BOS, a, SEP, b, EQ]
                # (a+d, b)
                neighbors_list.append(torch.stack([
                    tokens[:, 0],  # BOS
                    ((a_tokens + d) % p) + 1,  # a+1
                    tokens[:, 2],  # SEP
                    b_tokens + 1,  # b+1
                    tokens[:, 4],  # EQ
                ], dim=1))
                # (a, b+d)
                neighbors_list.append(torch.stack([
                    tokens[:, 0],
                    a_tokens + 1,
                    tokens[:, 2],  # SEP
                    ((b_tokens + d) % p) + 1,
                    tokens[:, 4],
                ], dim=1))
            elif L == 6:
                # [BOS, a, SEP, b, SEP, EQ]
                # (a+d, b)
                neighbors_list.append(torch.stack([
                    tokens[:, 0],  # BOS
                    ((a_tokens + d) % p) + 1,  # a+1
                    tokens[:, 2],  # SEP
                    b_tokens + 1,  # b+1
                    tokens[:, 4],  # SEP
                    tokens[:, 5],  # EQ
                ], dim=1))
                # (a, b+d)
                neighbors_list.append(torch.stack([
                    tokens[:, 0],
                    a_tokens + 1,
                    tokens[:, 2],  # SEP
                    ((b_tokens + d) % p) + 1,
                    tokens[:, 4],  # SEP
                    tokens[:, 5],
                ], dim=1))
            else:
                raise ValueError(f"Unsupported sequence length for stability: {L}")
    
    if not neighbors_list:
        return float("nan")
    
    neighbors_tokens = torch.stack(neighbors_list, dim=1)  # [B, K, L]
    K_neighbors = neighbors_tokens.shape[1]
    neighbors_flat = neighbors_tokens.reshape(B * K_neighbors, L)  # [B*K, L]
    
    # FIXED: Use pairwise kernel between x and neighbors (O(BK)), not full kernel (O((BK)^2))
    # Expand tokens to match neighbors: [B*K, L]
    x_rep = tokens.unsqueeze(1).expand(B, K_neighbors, L).reshape(B * K_neighbors, L)
    
    # Compute pairwise similarities: [B*K]
    sim = compute_transformer_pairwise_path_kernel(model, x_rep, neighbors_flat, kernel_cfg)
    
    # Reshape and average: [B, K] -> [B] -> scalar
    sim_per_sample = sim.view(B, K_neighbors).mean(dim=1)  # [B]
    return float(sim_per_sample.mean().item())


@torch.no_grad()
def compute_transformer_stability_gaussian(
    model: TinyTransformer,
    tokens: torch.Tensor,
    kernel_cfg: TransformerPathKernelConfig,
    noise_sigma: float = 0.05,
    noise_samples: int = 4,
) -> float:
    """
    Gaussian noise stability: add noise to embeddings and measure kernel similarity.
    """
    B, L = tokens.shape
    device = tokens.device
    
    # Get embeddings
    pos = torch.arange(L, device=device).view(1, L)
    x_emb = model.tok_emb(tokens) + model.pos_emb(pos)  # [B, L, d]
    
    # Generate noisy versions
    noise = torch.randn(B, noise_samples, L, x_emb.shape[2], device=device, dtype=x_emb.dtype) * noise_sigma
    x_noisy = x_emb.unsqueeze(1) + noise  # [B, K, L, d]
    x_noisy_flat = x_noisy.reshape(B * noise_samples, L, -1)  # [B*K, L, d]
    
    # We can't directly add noise to tokens, so we'll use embedding similarity
    # For now, return a placeholder (this is less meaningful for discrete tokens)
    return float("nan")


@torch.no_grad()
def compute_gate_separation_transformer(
    gates: List[torch.Tensor],
    y: torch.Tensor,
    device: torch.device,
    max_samples: int = 512,
    n_neighbors: int = 5,
) -> Dict[str, float]:
    """
    Compute gate separation metrics for transformer gates: do labels correspond to distinct gate regions?
    
    Similar to compute_gate_separation but works directly with gates (list of tensors).
    
    Args:
        gates: List of gate tensors, each shape [B, num_pairs]
        y: Labels tensor [B]
        device: Device for computation
        max_samples: Maximum samples for computation
        n_neighbors: Number of neighbors for NN accuracy
    
    Returns:
        Dict with separation metrics:
            - gate_hamming_gap: between_class - within_class hamming distance
            - gate_nn_acc: nearest neighbor accuracy
            - gate_within_class_hamming: mean hamming distance within same class
            - gate_between_class_hamming: mean hamming distance between different classes
    """
    if not gates:
        return {
            "gate_hamming_gap": float('nan'),
            "gate_nn_acc": float('nan'),
            "gate_within_class_hamming": float('nan'),
            "gate_between_class_hamming": float('nan'),
        }
    
    # Flatten all gates into single matrix: [B, M] where M = sum of all gate dimensions
    G = torch.cat([g.to(torch.float32).flatten(start_dim=1) for g in gates], dim=1)  # [B, M]
    
    N = G.shape[0]
    if N > max_samples:
        idx = torch.randperm(N, device=device)[:max_samples]
        G = G[idx]
        y = y[idx]
        N = max_samples
    
    # Handle dead gates
    row_norm = G.norm(dim=1)
    keep = row_norm > 1e-8
    if keep.sum() < 10:
        return {
            "gate_hamming_gap": float('nan'),
            "gate_nn_acc": float('nan'),
            "gate_within_class_hamming": float('nan'),
            "gate_between_class_hamming": float('nan'),
        }
    
    G = G[keep]
    y = y[keep]
    N = G.shape[0]
    
    # Binarize gates for Hamming distance
    G_binary = (G > 0.5).float()
    
    # Compute pairwise Hamming distances (normalized by vector length)
    M = G_binary.shape[1]
    # For efficiency, compute squared L2 which equals Hamming for binary vectors
    # ||g_i - g_j||^2 = sum((g_i - g_j)^2) = Hamming(g_i, g_j) for binary
    G_sq = (G_binary ** 2).sum(dim=1)  # (N,)
    hamming_matrix = G_sq.unsqueeze(0) + G_sq.unsqueeze(1) - 2 * G_binary @ G_binary.T
    hamming_matrix = hamming_matrix / M  # Normalize to [0,1]
    
    # Create same-class and different-class masks
    same_class = (y.unsqueeze(0) == y.unsqueeze(1))  # (N, N)
    diff_class = ~same_class
    
    # Exclude diagonal
    diag_mask = torch.eye(N, device=device, dtype=torch.bool)
    same_class = same_class & ~diag_mask
    diff_class = diff_class & ~diag_mask
    
    # Compute mean Hamming distances
    if same_class.sum() > 0:
        within_class_hamming = hamming_matrix[same_class].mean().item()
    else:
        within_class_hamming = float('nan')
    
    if diff_class.sum() > 0:
        between_class_hamming = hamming_matrix[diff_class].mean().item()
    else:
        between_class_hamming = float('nan')
    
    # Hamming gap
    if not (torch.isnan(torch.tensor(within_class_hamming)) or 
            torch.isnan(torch.tensor(between_class_hamming))):
        hamming_gap = between_class_hamming - within_class_hamming
    else:
        hamming_gap = float('nan')
    
    # Gate NN accuracy (leave-one-out style)
    # For each point, find k nearest neighbors and vote
    nn_correct = 0
    nn_total = 0
    
    for i in range(N):
        # Distances to all other points
        dists = hamming_matrix[i].clone()
        dists[i] = float('inf')  # Exclude self
        
        # Find k nearest neighbors
        k = min(n_neighbors, N - 1)
        _, nn_idx = torch.topk(dists, k, largest=False)
        nn_labels = y[nn_idx]
        
        # Majority vote
        pred_label = nn_labels.mode().values.item()
        if pred_label == y[i].item():
            nn_correct += 1
        nn_total += 1
    
    gate_nn_acc = nn_correct / max(nn_total, 1)
    
    return {
        "gate_hamming_gap": hamming_gap,
        "gate_nn_acc": gate_nn_acc,
        "gate_within_class_hamming": within_class_hamming,
        "gate_between_class_hamming": between_class_hamming,
    }


@torch.no_grad()
def compute_geometric_gate_stability_transformer(
    model: TinyTransformer,
    tokens1: torch.Tensor,
    tokens2: torch.Tensor,
    kernel_cfg: TransformerPathKernelConfig,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    """
    Compute geometric gate stability for transformer gates.
    
    FIXED: Uses Hamming agreement (fraction of matching comparisons) instead of cosine similarity
    to avoid NaN from log(negative cosine).
    
    Handles cases where tokens1 and tokens2 may have different sequence lengths by comparing
    only the overlapping gate dimensions.
    """
    out1 = compute_transformer_path_kernel_matrix(model, tokens1, kernel_cfg)
    out2 = compute_transformer_path_kernel_matrix(model, tokens2, kernel_cfg)
    
    gates1 = out1["gates"]
    gates2 = out2["gates"]
    
    B = tokens1.shape[0]
    assert tokens2.shape[0] == B, "Batch sizes must match"
    
    per_layer_agree = []
    
    # Group gates by logical layer (they're flattened across layer/head/query_pos)
    # We need to match gates that correspond to the same (layer, head, query_pos) combination
    # If sequence lengths differ, some gates may have different dimensions
    
    # Match gates by index - they should correspond to same (layer, head, query_pos)
    # If dimensions differ, compare only the overlapping part
    min_len = min(len(gates1), len(gates2))
    for i in range(min_len):
        g1 = gates1[i]  # [B1, num_pairs1]
        g2 = gates2[i]  # [B2, num_pairs2]
        
        # Ensure batch sizes match
        if g1.shape[0] != g2.shape[0]:
            # This shouldn't happen if tokens have same batch size, but handle it
            min_batch = min(g1.shape[0], g2.shape[0])
            g1 = g1[:min_batch]
            g2 = g2[:min_batch]
        
        # Compare only overlapping dimensions
        min_pairs = min(g1.shape[1], g2.shape[1])
        if min_pairs == 0:
            # No pairs to compare, skip
            continue
            
        g1_subset = g1[:, :min_pairs]  # [B, min_pairs]
        g2_subset = g2[:, :min_pairs]  # [B, min_pairs]
        
        # Compute fraction of matching comparisons (Hamming agreement)
        agree = (g1_subset == g2_subset).float().mean(dim=1)  # [B] in [0,1]
        per_layer_agree.append(agree)
    
    # Geometric mean of agreement fractions
    if len(per_layer_agree) == 0:
        stability = torch.ones(B, device=tokens1.device, dtype=torch.float32)
    else:
        agree_stack = torch.stack(per_layer_agree, dim=0)  # [L, B]
        # Clamp to avoid log(0)
        agree_clamped = agree_stack.clamp(min=eps, max=1.0)
        log_agree = torch.log(agree_clamped)
        mean_log_agree = log_agree.mean(dim=0)
        stability = torch.exp(mean_log_agree)
    
    return stability, per_layer_agree if per_layer_agree else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to JSON config.")
    p.add_argument("--set", action="append", default=[], help="Override like key=value (dot paths). Can repeat.")
    args = p.parse_args()

    overrides: List[Tuple[str, str]] = []
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        k, v = item.split("=", 1)
        overrides.append((k.strip(), v.strip()))

    cfg = load_json(args.config)
    cfg = apply_overrides(cfg, overrides)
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

    # Defaults
    exp = cfg.get("experiment", {})
    exp_name = exp.get("name", "modadd_transformer")
    runs_dir = Path(exp.get("runs_dir", "runs"))
    run_tag = exp.get("tag", "")

    seed = int(cfg.get("seed", 0))
    seed_all(seed, deterministic=bool(cfg.get("deterministic", False)))

    device = get_device(cfg.get("training", {}).get("device", "cuda"))
    
    dtype_str = str(cfg.get("training", {}).get("dtype", "float32")).lower()
    if dtype_str == "float64":
        torch.set_default_dtype(torch.float64)
        dtype = torch.float64
    elif dtype_str == "bfloat16":
        dtype = torch.bfloat16
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_float32_matmul_precision("high")
        dtype = torch.float32
    
    tr_cfg = cfg.get("training", {})
    
    # Model config (needed for seq_len before creating datasets)
    model_cfg = cfg.get("model", {})

    # Data
    data_cfg = cfg.get("data", {})
    spec = ModularAdditionSpec(
        p=int(data_cfg.get("p", 97)),
        train_fraction=float(data_cfg.get("train_fraction", 0.2)),
        split_seed=int(data_cfg.get("split_seed", seed)),
    )
    
    # Get sequence length from config (default: 4 for backward compatibility)
    seq_len = int(model_cfg.get("seq_len", 4))
    
    train_idx, test_idx = make_splits(spec)
    train_ds = TransformerModularAdditionDataset(spec.p, train_idx, seq_len=seq_len)
    test_ds = TransformerModularAdditionDataset(spec.p, test_idx, seq_len=seq_len)
    num_classes = spec.p

    # GPU-optimized DataLoader settings
    num_workers = int(tr_cfg.get("num_workers", 4 if torch.cuda.is_available() else 0))
    pin_memory = torch.cuda.is_available()
    persistent_workers = num_workers > 0
    prefetch_factor_val = tr_cfg.get("prefetch_factor", None)
    if prefetch_factor_val is not None:
        prefetch_factor = int(prefetch_factor_val) if num_workers > 0 else None
    else:
        prefetch_factor = 2 if num_workers > 0 else None
    
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg.get("batch_size", 256)),
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(tr_cfg.get("eval_batch_size", 512)),
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg.get("eval_batch_size", 512)),
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )

    # Model
    model_cfg = cfg.get("model", {})
    transformer_cfg = TransformerConfig(
        vocab_size=train_ds.vocab_size,
        num_classes=num_classes,  # Output classes: p (modulus) for modular addition
        seq_len=seq_len,
        d_model=int(model_cfg.get("d_model", 128)),
        n_layers=int(model_cfg.get("n_layers", 1)),
        n_heads=int(model_cfg.get("n_heads", 4)),
        d_mlp=int(model_cfg.get("d_mlp", 512)),
        bias=bool(model_cfg.get("bias", True)),
        init_scale=float(model_cfg.get("init_scale", 1.0)),
        init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
    )
    model = TinyTransformer(transformer_cfg).to(device).to(dtype=dtype)

    # torch.compile optimization for H100 and modern GPUs
    compile_mode = str(tr_cfg.get("compile_mode", "reduce-overhead")).lower()
    if bool(tr_cfg.get("compile", False)) and hasattr(torch, "compile"):
        if compile_mode == "max-autotune":
            model = torch.compile(model, mode="max-autotune")
        elif compile_mode == "reduce-overhead":
            model = torch.compile(model, mode="reduce-overhead")
        elif compile_mode == "default":
            model = torch.compile(model)
        else:
            print(f"Warning: Unknown compile_mode '{compile_mode}', using default")
            model = torch.compile(model)

    # Optimizer
    lr = float(tr_cfg.get("lr", 1e-3))
    weight_decay = float(tr_cfg.get("weight_decay", 1e-4))
    opt_name = str(tr_cfg.get("optimizer", "adamw")).lower()
    if opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name == "sgd":
        momentum = float(tr_cfg.get("momentum", 0.9))
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    # AMP settings: use bfloat16 on H100/A100, float16 on older GPUs
    amp_enabled = bool(tr_cfg.get("amp", True)) and (device.type == "cuda")
    amp_dtype_str = str(tr_cfg.get("amp_dtype", "auto")).lower()
    
    if amp_enabled and dtype == torch.float32:
        if amp_dtype_str == "bfloat16" or (amp_dtype_str == "auto" and torch.cuda.is_bf16_supported()):
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
        use_amp = True
        scaler = torch.amp.GradScaler('cuda', enabled=True)
    else:
        use_amp = False
        scaler = None
        amp_dtype = dtype  # Use model dtype when AMP is disabled
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))

    loss_fn = str(tr_cfg.get("loss_fn", "cross_entropy")).lower()
    if loss_fn not in ["cross_entropy", "mse"]:
        raise ValueError(f"loss_fn must be 'cross_entropy' or 'mse', got: {loss_fn}")

    epochs = int(tr_cfg.get("epochs", 200))
    total_steps = tr_cfg.get("total_steps", None)
    if total_steps is not None:
        total_steps = int(total_steps)
        steps_per_epoch = len(train_loader)
        epochs = (total_steps + steps_per_epoch - 1) // steps_per_epoch
        print(f"[Training] Total steps: {total_steps}, Steps per epoch: {steps_per_epoch}, Epochs: {epochs}")

    # Run dir
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"{ts}_seed{seed}_p{spec.p}_tf{spec.train_fraction:.3f}_dm{transformer_cfg.d_model}_nl{transformer_cfg.n_layers}_nh{transformer_cfg.n_heads}_wd{weight_decay:g}"
    if run_tag:
        run_id = f"{run_tag}_{run_id}"
    run_dir = runs_dir / exp_name / run_id
    plots_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved config
    cfg_resolved = dict(cfg)
    cfg_resolved["resolved"] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "device": str(device),
        "train_size": len(train_ds),
        "test_size": len(test_ds),
        "vocab_size": train_ds.vocab_size,
        "num_classes": num_classes,
        "loss_fn": loss_fn,
        "dtype": dtype_str,
    }
    save_json(cfg_resolved, run_dir / "config.resolved.json")

    # Probes
    met_cfg = cfg.get("metrics", {})
    metrics_enabled = bool(met_cfg.get("enabled", True))
    every_epochs = int(met_cfg.get("every_epochs", 1))

    probe_cfg = met_cfg.get("probe", {})
    n_probe_train = int(probe_cfg.get("train", 1024))
    n_probe_test = int(probe_cfg.get("test", 1024))

    probe_seed_raw = probe_cfg.get("seed", seed + 12345)
    probe_seeds = _coerce_seeds(probe_seed_raw)
    probe_seed = int(probe_seeds[0])
    if len(probe_seeds) > 1:
        print("[WARNING] metrics.probe.seed is a list; using the first value only")

    tokens_probe_train, y_probe_train = sample_probe_tokens(train_ds, n_probe_train, seed=probe_seed)
    tokens_probe_train = tokens_probe_train.to(device)
    y_probe_train = y_probe_train.to(device)
    tokens_probe_test, y_probe_test = sample_probe_tokens(test_ds, n_probe_test, seed=probe_seed + 1)
    tokens_probe_test = tokens_probe_test.to(device)
    y_probe_test = y_probe_test.to(device)

    grad_cos_cfg = met_cfg.get("grad_cosine", {})
    grad_cos_enabled = bool(grad_cos_cfg.get("enabled", True))
    grad_cos_max_samples = int(grad_cos_cfg.get("max_samples", 1024))
    grad_cos_seed = int(grad_cos_cfg.get("seed", seed + 4567))

    # Kernel probe set
    kernel_probe = probe_cfg.get("kernel_probe", {"mode": "union"})
    mode = str(kernel_probe.get("mode", "union")).lower()
    if mode == "train":
        tokens_kernel = tokens_probe_train
    elif mode == "test":
        tokens_kernel = tokens_probe_test
    elif mode == "union":
        tokens_kernel = torch.cat([tokens_probe_train, tokens_probe_test], dim=0)
    else:
        raise ValueError(f"Unknown kernel_probe.mode: {mode}")

    # Metric configs
    # Default: include_input=False for performance (expensive O(B^2) matmul)
    # Query positions: use multiple positions to increase gate rank
    # Default: use all positions except BOS (positions 1 to L-1)
    query_positions_cfg = met_cfg.get("kernel", {}).get("query_positions", None)
    if query_positions_cfg is None:
        # Default: use all positions except BOS (1 to L-1)
        # For seq_len=4: [1,2,3], for seq_len=5: [1,2,3,4], etc.
        query_positions = list(range(1, seq_len))  # [1, 2, ..., L-1]
    elif isinstance(query_positions_cfg, list):
        query_positions = query_positions_cfg
    elif query_positions_cfg == "all":
        query_positions = list(range(seq_len))  # [0, 1, ..., L-1]
    elif query_positions_cfg == "all_except_bos":
        query_positions = list(range(1, seq_len))  # [1, 2, ..., L-1]
    elif query_positions_cfg == "eq_only":
        query_positions = [seq_len - 1]  # Just EQ position
    else:
        raise ValueError(f"Unknown query_positions config: {query_positions_cfg}")
    
    kernel_cfg = TransformerPathKernelConfig(
        include_input=bool(met_cfg.get("kernel", {}).get("include_input", False)),
        normalize=bool(met_cfg.get("kernel", {}).get("normalize", True)),
        eps=float(met_cfg.get("kernel", {}).get("eps", 1e-12)),
        gate_eps=float(met_cfg.get("kernel", {}).get("gate_eps", 1e-6)),
        query_positions=query_positions,
    )
    gate_kernel_cfg = TransformerPathKernelConfig(
        include_input=False,
        normalize=bool(met_cfg.get("kernel", {}).get("normalize", True)),
        eps=float(met_cfg.get("kernel", {}).get("eps", 1e-12)),
        gate_eps=float(met_cfg.get("kernel", {}).get("gate_eps", 1e-6)),
        query_positions=query_positions,
    )
    vel_cfg = VelocityConfig(
        eps=float(met_cfg.get("velocity", {}).get("eps", 1e-12)),
        use_centering=bool(met_cfg.get("velocity", {}).get("use_centering", True)),
    )
    rank_cfg = RankConfig(
        tol=float(met_cfg.get("rank", {}).get("tol", 1e-6)),
        eps=float(met_cfg.get("rank", {}).get("eps", 1e-12)),
    )

    # Logger
    fields = [
        "epoch",
        "train_loss", "train_acc",
        "test_loss", "test_acc",
        # Full path kernel metrics
        "V_cka", "V_fro",
        "S_train", "S_test",
        "path_rank", "path_effective_rank",
        # Gate-only kernel metrics
        "G_V_cka", "G_V_fro",
        "G_S_train", "G_S_test", "G_S_gap",
        "gate_rank", "gate_effective_rank",
        # Hidden Gram metrics
        "H_V_cka", "H_V_fro",
        "hidden_rank", "hidden_effective_rank",
        # Kernel Target Alignment
        "G_KTA_train", "G_KTA_test",
        "H_KTA_train", "H_KTA_test",
        # Within-class gradient cosine
        "grad_within_class_cos",
        # Kernel class similarity stats (gate/hidden)
        "G_d_train", "G_w_train", "G_b_train", "G_signal_train", "G_rho_train",
        "G_d_test", "G_w_test", "G_b_test", "G_signal_test", "G_rho_test",
        "H_d_train", "H_w_train", "H_b_train", "H_signal_train", "H_rho_train",
        "H_d_test", "H_w_test", "H_b_test", "H_signal_test", "H_rho_test",
        # Two-block fit quality (raw and centered kernels)
        "G_two_block_r2_raw_train", "G_two_block_resid_raw_train",
        "G_two_block_r2_raw_test", "G_two_block_resid_raw_test",
        "G_two_block_r2_cent_train", "G_two_block_resid_cent_train",
        "G_two_block_r2_cent_test", "G_two_block_resid_cent_test",
        "H_two_block_r2_raw_train", "H_two_block_resid_raw_train",
        "H_two_block_r2_raw_test", "H_two_block_resid_raw_test",
        "H_two_block_r2_cent_train", "H_two_block_resid_cent_train",
        "H_two_block_r2_cent_test", "H_two_block_resid_cent_test",
        # Path Alignment Velocity & Rank Budget Allocation
        "pav_path_train", "pav_gate_train",
        "pav_path_test", "pav_gate_test",
        "rba_path_train", "rba_path_train_overlap", "rba_path_train_eff_rank",
        "rba_gate_train", "rba_gate_train_overlap", "rba_gate_train_eff_rank",
        "rba_path_test", "rba_path_test_overlap", "rba_path_test_eff_rank",
        "rba_gate_test", "rba_gate_test_overlap", "rba_gate_test_eff_rank",
        # Geometric mean stability
        "G_S_geo_train", "G_S_geo_test", "G_S_geo_gap",
        # Gate separation (Hamming distances)
        "gate_hamming_gap", "gate_nn_acc",
        "gate_within_class_hamming", "gate_between_class_hamming",
    ]
    # ODE metrics
    fields.extend([
        "ode_mobility_mean", "ode_mobility_max", "ode_bottleneck",
        "ode_bottleneck_cent", "ode_bottleneck_off", "ode_bottleneck_norm",
        "ode_r_PR_min", "ode_r_PR_min_norm",
        "ode_E_min",
        "ode_remainder", "ode_coherence", "ode_coherence_corr",
        "ode_delta_norm", "ode_second_order_frac",
    ])
    # Per-layer ODE metrics
    for i in range(transformer_cfg.n_layers):
        fields.append(f"ode_mobility_{i}")
        fields.append(f"ode_context_norm_{i}")
        fields.append(f"ode_context_norm_cent_{i}")
        fields.append(f"ode_context_norm_off_{i}")
        fields.append(f"ode_context_energy_{i}")
        fields.append(f"ode_context_concentration_{i}")
        fields.append(f"ode_bottleneck_norm_{i}")
        fields.append(f"ode_contribution_{i}")
    
    # Higher-order metrics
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
    
    logger = CSVLogger(run_dir / "metrics.csv", fieldnames=fields)

    metrics_rows: List[Dict[str, float]] = []
    prev_K_for_velocity = None
    prev_Kg_for_velocity = None
    prev_G_for_velocity = None
    prev_gates_for_ode = None
    prev_layer_kernels = None
    
    prev_kta_path_train = None
    prev_kta_gate_train = None
    prev_kta_path_test = None
    prev_kta_gate_test = None
    
    ho_top_interactions_over_time: List[List[Tuple[int, int, float]]] = []
    ho_epochs: List[int] = []
    
    # Heatmap epochs
    heatmap_epochs = sorted(set([
        1,
        max(1, epochs // 4),
        max(1, epochs // 2),
        max(1, 3 * epochs // 4),
        epochs,
    ]))
    heatmaps_dir = plots_dir / "heatmaps"

    # Training loop
    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        n = 0

        for tokens, y in tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False):
            tokens = tokens.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits, _ = model(tokens)
                    if loss_fn == "mse":
                        y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=dtype)
                        loss = F.mse_loss(logits, y_onehot)
                    else:
                        loss = F.cross_entropy(logits, y)
                    
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(opt)
                    scaler.update()
            else:
                logits, _ = model(tokens)
                if loss_fn == "mse":
                    y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=dtype)
                    loss = F.mse_loss(logits, y_onehot)
                else:
                    loss = F.cross_entropy(logits, y)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()

            bs = tokens.shape[0]
            total_loss += loss.item() * bs
            total_acc += _accuracy(logits, y) * bs
            n += bs
            global_step += 1
            
            if total_steps is not None and global_step >= total_steps:
                break

        train_loss = total_loss / max(1, n)
        train_acc = total_acc / max(1, n)

        # Evaluation
        is_metrics_epoch = metrics_enabled and (epoch % every_epochs == 0 or epoch == 1)
        if is_metrics_epoch:
            train_stats = evaluate(model, train_eval_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            train_loss = train_stats["loss"]
            train_acc = train_stats["acc"]
            test_stats = evaluate(model, test_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            test_loss = test_stats["loss"]
            test_acc = test_stats["acc"]
        else:
            test_stats = evaluate(model, test_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            test_loss = test_stats["loss"]
            test_acc = test_stats["acc"]
        
        if total_steps is not None and global_step >= total_steps:
            break

        row: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
        }

        if is_metrics_epoch:
            model.eval()

            # ===== WITHIN-CLASS GRADIENT COSINE =====
            if grad_cos_enabled:
                grad_cos = _within_class_grad_cosine(
                    model,
                    tokens_probe_train,
                    y_probe_train,
                    loss_fn,
                    num_classes,
                    grad_cos_max_samples,
                    grad_cos_seed + epoch,
                )
                row["grad_within_class_cos"] = float(grad_cos)
            else:
                row["grad_within_class_cos"] = float("nan")

            # ===== FULL PATH KERNEL =====
            out = compute_transformer_path_kernel_matrix(model, tokens_kernel, kernel_cfg)
            gates_kernel = out["gates"]
            hidden_kernel = out["hidden"]
            
            K_full = out["K_norm"] if kernel_cfg.normalize else out["K"]
            K_full_centered = center_kernel(K_full)
            rank_m = kernel_rank_metrics(K_full_centered, rank_cfg)
            row["path_rank"] = rank_m["rank"]
            row["path_effective_rank"] = rank_m["effective_rank"]

            # Full path kernel velocity
            if prev_K_for_velocity is None:
                row["V_cka"] = float("nan")
                row["V_fro"] = float("nan")
            else:
                vel_m = kernel_velocity_metrics(prev_K_for_velocity, K_full, vel_cfg)
                row["V_cka"] = vel_m["V_cka"]
                row["V_fro"] = vel_m["V_fro"]
            prev_K_for_velocity = K_full.detach().clone()

            # Full path kernel stability
            S_train = compute_transformer_stability_discrete(
                model, tokens_probe_train, spec.p, kernel_cfg, neighbor_deltas=[1, 2]
            )
            S_test = compute_transformer_stability_discrete(
                model, tokens_probe_test, spec.p, kernel_cfg, neighbor_deltas=[1, 2]
            )
            row["S_train"] = float(S_train)
            row["S_test"] = float(S_test)

            # ===== GATE-ONLY KERNEL =====
            out_gate = compute_transformer_path_kernel_matrix(model, tokens_kernel, gate_kernel_cfg)
            K_gate = out_gate["K_norm"] if gate_kernel_cfg.normalize else out_gate["K"]
            K_gate_centered = center_kernel(K_gate)
            gate_rank_m = kernel_rank_metrics(K_gate_centered, rank_cfg)
            row["gate_rank"] = gate_rank_m["rank"]
            row["gate_effective_rank"] = gate_rank_m["effective_rank"]

            # Gate-only velocity
            if prev_Kg_for_velocity is None:
                row["G_V_cka"] = float("nan")
                row["G_V_fro"] = float("nan")
            else:
                g_vel_m = kernel_velocity_metrics(prev_Kg_for_velocity, K_gate, vel_cfg)
                row["G_V_cka"] = g_vel_m["V_cka"]
                row["G_V_fro"] = g_vel_m["V_fro"]
            prev_Kg_for_velocity = K_gate.detach().clone()

            # Gate-only stability
            G_S_train = compute_transformer_stability_discrete(
                model, tokens_probe_train, spec.p, gate_kernel_cfg, neighbor_deltas=[1, 2]
            )
            G_S_test = compute_transformer_stability_discrete(
                model, tokens_probe_test, spec.p, gate_kernel_cfg, neighbor_deltas=[1, 2]
            )
            row["G_S_train"] = float(G_S_train)
            row["G_S_test"] = float(G_S_test)
            row["G_S_gap"] = float(G_S_train - G_S_test)

            # Geometric mean stability
            # Generate neighbors for train set - use actual sequence length from tokens
            B_train, L_train = tokens_probe_train.shape
            a_train = tokens_probe_train[:, 1] - 1
            b_train = tokens_probe_train[:, 2] - 1
            
            # Generate neighbors with same sequence length as input tokens
            if L_train == 4:
                # [BOS, a, b, EQ]
                neighbors_train = torch.stack([
                    tokens_probe_train[:, 0],  # BOS
                    ((a_train + 1) % spec.p) + 1,  # (a+1) mod p
                    b_train + 1,  # b+1
                    tokens_probe_train[:, 3],  # EQ
                ], dim=1)
            elif L_train == 5:
                # [BOS, a, PAD, b, EQ] or [BOS, a, SEP, b, EQ]
                neighbors_train = torch.stack([
                    tokens_probe_train[:, 0],  # BOS
                    ((a_train + 1) % spec.p) + 1,  # (a+1) mod p
                    tokens_probe_train[:, 2],  # PAD/SEP (preserve)
                    b_train + 1,  # b+1
                    tokens_probe_train[:, 4],  # EQ
                ], dim=1)
            elif L_train >= 6:
                # [BOS, a, ..., b, EQ] - preserve all padding tokens
                neighbors_list = [tokens_probe_train[:, 0]]  # BOS
                neighbors_list.append(((a_train + 1) % spec.p) + 1)  # (a+1) mod p
                # Preserve all middle tokens (padding/separators)
                for i in range(2, L_train - 1):
                    neighbors_list.append(tokens_probe_train[:, i])
                neighbors_list.append(b_train + 1)  # b+1
                neighbors_list.append(tokens_probe_train[:, L_train - 1])  # EQ
                neighbors_train = torch.stack(neighbors_list, dim=1)
            else:
                # Fallback: skip geometric stability for unsupported lengths
                neighbors_train = tokens_probe_train.clone()
            
            G_S_geo_train, _ = compute_geometric_gate_stability_transformer(
                model, tokens_probe_train, neighbors_train, gate_kernel_cfg
            )
            row["G_S_geo_train"] = float(G_S_geo_train.mean().item())
            
            B_test, L_test = tokens_probe_test.shape
            a_test = tokens_probe_test[:, 1] - 1
            b_test = tokens_probe_test[:, 2] - 1
            
            # Generate neighbors with same sequence length as input tokens
            if L_test == 4:
                # [BOS, a, b, EQ]
                neighbors_test = torch.stack([
                    tokens_probe_test[:, 0],  # BOS
                    ((a_test + 1) % spec.p) + 1,  # (a+1) mod p
                    b_test + 1,  # b+1
                    tokens_probe_test[:, 3],  # EQ
                ], dim=1)
            elif L_test == 5:
                # [BOS, a, PAD, b, EQ] or [BOS, a, SEP, b, EQ]
                neighbors_test = torch.stack([
                    tokens_probe_test[:, 0],  # BOS
                    ((a_test + 1) % spec.p) + 1,  # (a+1) mod p
                    tokens_probe_test[:, 2],  # PAD/SEP (preserve)
                    b_test + 1,  # b+1
                    tokens_probe_test[:, 4],  # EQ
                ], dim=1)
            elif L_test >= 6:
                # [BOS, a, ..., b, EQ] - preserve all padding tokens
                neighbors_list = [tokens_probe_test[:, 0]]  # BOS
                neighbors_list.append(((a_test + 1) % spec.p) + 1)  # (a+1) mod p
                # Preserve all middle tokens (padding/separators)
                for i in range(2, L_test - 1):
                    neighbors_list.append(tokens_probe_test[:, i])
                neighbors_list.append(b_test + 1)  # b+1
                neighbors_list.append(tokens_probe_test[:, L_test - 1])  # EQ
                neighbors_test = torch.stack(neighbors_list, dim=1)
            else:
                # Fallback: skip geometric stability for unsupported lengths
                neighbors_test = tokens_probe_test.clone()
            
            G_S_geo_test, _ = compute_geometric_gate_stability_transformer(
                model, tokens_probe_test, neighbors_test, gate_kernel_cfg
            )
            row["G_S_geo_test"] = float(G_S_geo_test.mean().item())
            row["G_S_geo_gap"] = row["G_S_geo_train"] - row["G_S_geo_test"]

            # ===== HIDDEN GRAM =====
            H = hidden_kernel
            H_centered = H - H.mean(dim=0, keepdim=True)
            G = H_centered @ H_centered.T
            hidden_rank_m = kernel_rank_metrics(G, rank_cfg)
            row["hidden_rank"] = hidden_rank_m["rank"]
            row["hidden_effective_rank"] = hidden_rank_m["effective_rank"]

            # Hidden Gram velocity
            if prev_G_for_velocity is None:
                row["H_V_cka"] = float("nan")
                row["H_V_fro"] = float("nan")
            else:
                h_vel_m = kernel_velocity_metrics(prev_G_for_velocity, G, vel_cfg)
                row["H_V_cka"] = h_vel_m["V_cka"]
                row["H_V_fro"] = h_vel_m["V_fro"]
            prev_G_for_velocity = G.detach().clone()

            # ===== KERNEL TARGET ALIGNMENT =====
            # OPTIMIZED: Reuse gate kernel computations from above
            # out_gate already computed gate kernel for tokens_kernel, but we need train/test separately
            out_gate_train = compute_transformer_path_kernel_matrix(model, tokens_probe_train, gate_kernel_cfg)
            K_gate_train_raw = out_gate_train["K"]
            K_gate_train = out_gate_train["K_norm"] if gate_kernel_cfg.normalize else K_gate_train_raw
            row["G_KTA_train"] = kernel_target_alignment(K_gate_train, y_probe_train)

            out_gate_test = compute_transformer_path_kernel_matrix(model, tokens_probe_test, gate_kernel_cfg)
            K_gate_test_raw = out_gate_test["K"]
            K_gate_test = out_gate_test["K_norm"] if gate_kernel_cfg.normalize else K_gate_test_raw
            row["G_KTA_test"] = kernel_target_alignment(K_gate_test, y_probe_test)

            # Hidden KTA - reuse from path kernel computations
            out_path_train = compute_transformer_path_kernel_matrix(model, tokens_probe_train, kernel_cfg)
            H_train = out_path_train["hidden"]
            H_train_centered = H_train - H_train.mean(dim=0, keepdim=True)
            G_train = H_train_centered @ H_train_centered.T
            G_train_diag = torch.diag(G_train)
            G_train_denom = torch.sqrt(torch.clamp(G_train_diag, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(G_train_diag, min=1e-12)).unsqueeze(0)
            G_train_norm = G_train / torch.clamp(G_train_denom, min=1e-12)
            row["H_KTA_train"] = kernel_target_alignment(G_train_norm, y_probe_train)

            out_path_test = compute_transformer_path_kernel_matrix(model, tokens_probe_test, kernel_cfg)
            H_test = out_path_test["hidden"]
            H_test_centered = H_test - H_test.mean(dim=0, keepdim=True)
            G_test = H_test_centered @ H_test_centered.T
            G_test_diag = torch.diag(G_test)
            G_test_denom = torch.sqrt(torch.clamp(G_test_diag, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(G_test_diag, min=1e-12)).unsqueeze(0)
            G_test_norm = G_test / torch.clamp(G_test_denom, min=1e-12)
            row["H_KTA_test"] = kernel_target_alignment(G_test_norm, y_probe_test)

            # ===== CLASS SIMILARITY SIGNALS (GATE + HIDDEN) =====
            gate_stats_train = _kernel_class_similarity_stats(K_gate_train_raw, y_probe_train)
            row["G_d_train"] = gate_stats_train["d"]
            row["G_w_train"] = gate_stats_train["w"]
            row["G_b_train"] = gate_stats_train["b"]
            row["G_signal_train"] = gate_stats_train["s"]
            row["G_rho_train"] = gate_stats_train["rho"]

            gate_stats_test = _kernel_class_similarity_stats(K_gate_test_raw, y_probe_test)
            row["G_d_test"] = gate_stats_test["d"]
            row["G_w_test"] = gate_stats_test["w"]
            row["G_b_test"] = gate_stats_test["b"]
            row["G_signal_test"] = gate_stats_test["s"]
            row["G_rho_test"] = gate_stats_test["rho"]

            hidden_stats_train = _kernel_class_similarity_stats(G_train, y_probe_train)
            row["H_d_train"] = hidden_stats_train["d"]
            row["H_w_train"] = hidden_stats_train["w"]
            row["H_b_train"] = hidden_stats_train["b"]
            row["H_signal_train"] = hidden_stats_train["s"]
            row["H_rho_train"] = hidden_stats_train["rho"]

            hidden_stats_test = _kernel_class_similarity_stats(G_test, y_probe_test)
            row["H_d_test"] = hidden_stats_test["d"]
            row["H_w_test"] = hidden_stats_test["w"]
            row["H_b_test"] = hidden_stats_test["b"]
            row["H_signal_test"] = hidden_stats_test["s"]
            row["H_rho_test"] = hidden_stats_test["rho"]

            # ===== TWO-BLOCK FIT QUALITY (RAW + CENTERED) =====
            gate_fit_raw_train = _two_block_fit(K_gate_train_raw, y_probe_train)
            row["G_two_block_r2_raw_train"] = gate_fit_raw_train["r2"]
            row["G_two_block_resid_raw_train"] = gate_fit_raw_train["resid"]
            gate_fit_raw_test = _two_block_fit(K_gate_test_raw, y_probe_test)
            row["G_two_block_r2_raw_test"] = gate_fit_raw_test["r2"]
            row["G_two_block_resid_raw_test"] = gate_fit_raw_test["resid"]

            gate_fit_cent_train = _two_block_fit(center_kernel(K_gate_train_raw), y_probe_train)
            row["G_two_block_r2_cent_train"] = gate_fit_cent_train["r2"]
            row["G_two_block_resid_cent_train"] = gate_fit_cent_train["resid"]
            gate_fit_cent_test = _two_block_fit(center_kernel(K_gate_test_raw), y_probe_test)
            row["G_two_block_r2_cent_test"] = gate_fit_cent_test["r2"]
            row["G_two_block_resid_cent_test"] = gate_fit_cent_test["resid"]

            hidden_fit_raw_train = _two_block_fit(G_train, y_probe_train)
            row["H_two_block_r2_raw_train"] = hidden_fit_raw_train["r2"]
            row["H_two_block_resid_raw_train"] = hidden_fit_raw_train["resid"]
            hidden_fit_raw_test = _two_block_fit(G_test, y_probe_test)
            row["H_two_block_r2_raw_test"] = hidden_fit_raw_test["r2"]
            row["H_two_block_resid_raw_test"] = hidden_fit_raw_test["resid"]

            hidden_fit_cent_train = _two_block_fit(center_kernel(G_train), y_probe_train)
            row["H_two_block_r2_cent_train"] = hidden_fit_cent_train["r2"]
            row["H_two_block_resid_cent_train"] = hidden_fit_cent_train["resid"]
            hidden_fit_cent_test = _two_block_fit(center_kernel(G_test), y_probe_test)
            row["H_two_block_r2_cent_test"] = hidden_fit_cent_test["r2"]
            row["H_two_block_resid_cent_test"] = hidden_fit_cent_test["resid"]

            # ===== PATH ALIGNMENT VELOCITY & RANK BUDGET ALLOCATION =====
            # OPTIMIZED: Reuse path kernel computations from above
            K_path_train = out_path_train["K_norm"]
            curr_kta_path_train = kernel_target_alignment(K_path_train, y_probe_train)
            curr_kta_gate_train = row["G_KTA_train"]
            
            K_path_test = out_path_test["K_norm"]
            curr_kta_path_test = kernel_target_alignment(K_path_test, y_probe_test)
            curr_kta_gate_test = row["G_KTA_test"]
            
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
            
            # Rank Budget Allocation
            rba_path_train = compute_rank_budget_allocation(K_path_train, y_probe_train)
            row["rba_path_train"] = rba_path_train["rank_budget_allocation"]
            row["rba_path_train_overlap"] = rba_path_train["top_eig_label_overlap"]
            row["rba_path_train_eff_rank"] = rba_path_train["effective_rank_in_label_subspace"]
            
            rba_gate_train = compute_rank_budget_allocation(K_gate_train, y_probe_train)
            row["rba_gate_train"] = rba_gate_train["rank_budget_allocation"]
            row["rba_gate_train_overlap"] = rba_gate_train["top_eig_label_overlap"]
            row["rba_gate_train_eff_rank"] = rba_gate_train["effective_rank_in_label_subspace"]
            
            rba_path_test = compute_rank_budget_allocation(K_path_test, y_probe_test)
            row["rba_path_test"] = rba_path_test["rank_budget_allocation"]
            row["rba_path_test_overlap"] = rba_path_test["top_eig_label_overlap"]
            row["rba_path_test_eff_rank"] = rba_path_test["effective_rank_in_label_subspace"]
            
            rba_gate_test = compute_rank_budget_allocation(K_gate_test, y_probe_test)
            row["rba_gate_test"] = rba_gate_test["rank_budget_allocation"]
            row["rba_gate_test_overlap"] = rba_gate_test["top_eig_label_overlap"]
            row["rba_gate_test_eff_rank"] = rba_gate_test["effective_rank_in_label_subspace"]

            # ===== ODE METRICS =====
            # Group gates by logical layer for ODE metrics
            # gates_kernel is flattened: one tensor per (layer, head, query_pos)
            # ODE metrics expect: one tensor per layer (concatenated across heads/query_pos)
            num_query_positions = len(kernel_cfg.query_positions if kernel_cfg.query_positions else [tokens_kernel.shape[1] - 1])
            gates_per_logical_layer = transformer_cfg.n_heads * num_query_positions
            
            curr_gates_by_layer = []
            for layer_idx in range(transformer_cfg.n_layers):
                layer_start = layer_idx * gates_per_logical_layer
                layer_end = (layer_idx + 1) * gates_per_logical_layer
                layer_gates = gates_kernel[layer_start:layer_end]  # List of [B, num_pairs] tensors
                if layer_gates:
                    # Concatenate all heads/query_pos for this layer: [B, total_pairs_for_layer]
                    layer_gate_combined = torch.cat(layer_gates, dim=1)  # [B, total_pairs]
                    curr_gates_by_layer.append(layer_gate_combined)
                else:
                    # Empty layer (shouldn't happen, but handle gracefully)
                    curr_gates_by_layer.append(torch.empty(tokens_kernel.shape[0], 0, device=tokens_kernel.device, dtype=torch.float32))
            
            curr_gates = curr_gates_by_layer
            if prev_gates_for_ode is None:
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
                for i in range(transformer_cfg.n_layers):
                    row[f"ode_mobility_{i}"] = float("nan")
                    row[f"ode_context_norm_{i}"] = float("nan")
                    row[f"ode_context_norm_cent_{i}"] = float("nan")
                    row[f"ode_context_norm_off_{i}"] = float("nan")
                    row[f"ode_context_energy_{i}"] = float("nan")
                    row[f"ode_context_concentration_{i}"] = float("nan")
                    row[f"ode_bottleneck_norm_{i}"] = float("nan")
                    row[f"ode_contribution_{i}"] = float("nan")
            else:
                ode_metrics = compute_ode_metrics(prev_gates_for_ode, curr_gates)
                row.update(ode_metrics)
            prev_gates_for_ode = [g.detach().clone() for g in curr_gates]
            
            # ===== HIGHER-ORDER METRICS =====
            curr_layer_kernels = compute_gram(curr_gates, eps=1e-12, normalize=True)
            
            if prev_layer_kernels is None:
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
                ho_metrics = compute_higher_order_metrics(prev_layer_kernels, curr_layer_kernels, eps=1e-12)
                ho_flat = flatten_higher_order_metrics(ho_metrics)
                row.update(ho_flat)
                
                ho_top_interactions_over_time.append(ho_metrics.top_interactions)
                ho_epochs.append(epoch)
                
                y_kernel_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
                label_kta = compute_label_relevance_decomposition(ho_metrics, y_kernel_combined, eps=1e-12)
                row["ho_kta_linear"] = label_kta["kta_linear"]
                row["ho_kta_pairwise"] = label_kta["kta_pairwise"]
                row["ho_kta_higher_order"] = label_kta["kta_higher_order"]
                
                top_pair_kta = compute_top_pair_kta(ho_metrics, y_kernel_combined, eps=1e-12)
                for k, v in top_pair_kta.items():
                    if k.startswith("kta_top_pair_"):
                        row[f"ho_{k}"] = v
                
                if epoch in heatmap_epochs:
                    heatmaps_dir.mkdir(parents=True, exist_ok=True)
                    M_np = ho_metrics.M_lm.cpu().numpy()
                    A_np = ho_metrics.A_lm.cpu().numpy()
                    
                    plot_interaction_heatmap(
                        M_np, epoch,
                        heatmaps_dir / f"interaction_matrix_epoch{epoch:04d}.png"
                    )
                    plot_alignment_heatmap(
                        A_np, epoch,
                        heatmaps_dir / f"alignment_matrix_epoch{epoch:04d}.png"
                    )
            
            prev_layer_kernels = [K.detach().clone() for K in curr_layer_kernels]

            # ===== GATE SEPARATION (HAMMING DISTANCES) =====
            try:
                # Combine train and test gates for separation computation
                out_gate_train_sep = compute_transformer_path_kernel_matrix(model, tokens_probe_train, gate_kernel_cfg)
                out_gate_test_sep = compute_transformer_path_kernel_matrix(model, tokens_probe_test, gate_kernel_cfg)
                
                gates_train_sep = out_gate_train_sep["gates"]
                gates_test_sep = out_gate_test_sep["gates"]
                
                # Combine gates: concatenate along batch dimension
                # Each gate tensor is [B, num_pairs], we need to stack them
                gates_combined = []
                num_train = tokens_probe_train.shape[0]
                num_test = tokens_probe_test.shape[0]
                
                # Ensure both have same number of gate tensors
                min_gates = min(len(gates_train_sep), len(gates_test_sep))
                for i in range(min_gates):
                    g_train = gates_train_sep[i]  # [num_train, num_pairs]
                    g_test = gates_test_sep[i]    # [num_test, num_pairs]
                    # Concatenate along batch dimension
                    g_combined = torch.cat([g_train, g_test], dim=0)  # [num_train + num_test, num_pairs]
                    gates_combined.append(g_combined)
                
                # Combine labels
                y_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
                
                # Compute separation metrics
                sep_metrics = compute_gate_separation_transformer(
                    gates_combined, y_combined, device,
                    max_samples=min(512, num_train + num_test),
                    n_neighbors=5,
                )
                row.update(sep_metrics)
            except Exception as e:
                # If computation fails, set to NaN
                row["gate_hamming_gap"] = float("nan")
                row["gate_nn_acc"] = float("nan")
                row["gate_within_class_hamming"] = float("nan")
                row["gate_between_class_hamming"] = float("nan")
                if epoch == 1:
                    print(f"[Warning] Gate separation computation failed: {e}")

        # Fill missing fields
        for k in fields:
            row.setdefault(k, float("nan"))

        logger.log(row)
        metrics_rows.append(row)

        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(
                f"[{run_id}] epoch={epoch:4d} "
                f"train_acc={train_acc:.3f} test_acc={test_acc:.3f} "
                f"S_train={row.get('S_train', float('nan')):.3f} "
                f"V_cka={row.get('V_cka', float('nan')):.4f} "
                f"rank={row.get('path_rank', float('nan')):.0f}"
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
