#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# === BOILERPLATE PATH SETUP ===
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP


# -------------------------
# Utilities
# -------------------------

def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_model(cfg: Dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    model_cfg = cfg.get("model", {})
    mlp_cfg = MLPConfig(
        d_in=d_in,
        d_out=d_out,
        width=int(model_cfg.get("width", 256)),
        depth=int(model_cfg.get("depth", 3)),
        bias=bool(model_cfg.get("bias", True)),
        init_scale=float(model_cfg.get("init_scale", 1.0)),
        init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
        alpha=float(model_cfg.get("alpha", 1.0)),
        use_bn=bool(model_cfg.get("use_bn", False)),
    )
    if mlp_cfg.depth != 3:
        raise ValueError(f"Expected depth=3, got {mlp_cfg.depth}.")
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)
    model.eval()
    return model


def load_checkpoint(model: ReLUMLP, ckpt_path: Path, device: torch.device) -> None:
    payload = torch.load(ckpt_path, map_location=device)
    state = payload.get("model_state", payload)
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def discover_checkpoints(base_dir: Path) -> List[Tuple[str, Path, int]]:
    ckpts: List[Tuple[str, Path, int]] = []
    init_path = base_dir / "checkpoints/model_init.pt"
    if init_path.exists():
        ckpts.append(("init", init_path, 0))

    ckpt_dir = base_dir / "analysis/checkpoints"
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("model_epoch_*.pt")):
            try:
                ep = int(p.stem.split("_")[-1])
                ckpts.append((p.stem, p, ep))
            except Exception:
                pass

    ckpts.sort(key=lambda x: x[2])
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found under {base_dir}")
    return ckpts


def build_split_loaders(cfg: Dict, batch_size: int, num_workers: int) -> Tuple[int, DataLoader, DataLoader]:
    """Returns p, train_loader, test_loader."""
    p = int(cfg["data"]["p"])
    spec = ModularAdditionSpec(
        p=p,
        train_fraction=float(cfg["data"]["train_fraction"]),
        split_seed=int(cfg["data"].get("split_seed", 0)),
    )
    train_idx, test_idx = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    test_ds = ModularAdditionDataset(p=p, indices=test_idx)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return p, train_loader, test_loader


# -------------------------
# Support computation (class-aware)
# -------------------------

def compute_supports_depth3(
    model: ReLUMLP,
    loader: DataLoader,
    num_classes: int,
    width: int,
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
    """
    Computes s_{gamma,c} where gamma is a depth-3 hidden path (i,j,k), for class c.
    Returns supports with shape (C, W, W, W) of counts in [0, N_split_class].
    """
    supports = torch.zeros((num_classes, width, width, width), device=device, dtype=torch.float32)
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device, dtype=torch.float32, non_blocking=True)
            y = y.to(device=device, non_blocking=True)

            _, gates, _, _ = model.forward_with_aux(x)
            g1, g2, g3 = gates[:3]
            g1 = g1.to(dtype=torch.float32)
            g2 = g2.to(dtype=torch.float32)
            g3 = g3.to(dtype=torch.float32)

            # We only use autocast for the matmul; supports stays float32.
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
                # (B, W, W) -> (B, W*W)
                g12 = (g1[:, :, None] * g2[:, None, :]).reshape(x.shape[0], width * width)

                # Accumulate per present class in this batch
                for cls in y.unique().tolist():
                    c = int(cls)
                    mask = (y == c)
                    if not mask.any():
                        continue
                    g12_c = g12[mask]           # (B_c, W*W)
                    g3_c = g3[mask]             # (B_c, W)
                    # (W*W, B_c) @ (B_c, W) -> (W*W, W)
                    contrib = g12_c.transpose(0, 1) @ g3_c
                    supports[c] += contrib.to(torch.float32).reshape(width, width, width)

    # should already be integer counts, but floating due to matmul; round for stability
    return supports


def compute_entropy_from_supports(
    supports: torch.Tensor,
    eps: float = 1e-12,
    chunk_size: int = 1_000_000,
) -> torch.Tensor:
    """
    Entropy of class distribution per path:
      H_gamma = -sum_c p_{gamma,c} log p_{gamma,c},  p_{gamma,c} = s_{gamma,c}/s_gamma
    returns shape (W,W,W).
    """
    C = supports.shape[0]
    total = supports.sum(dim=0)  # (W,W,W)
    flat_s = supports.view(C, -1)
    flat_total = total.view(-1)
    H = torch.empty_like(flat_total, dtype=torch.float32)

    for start in range(0, flat_total.numel(), chunk_size):
        end = min(start + chunk_size, flat_total.numel())
        s_chunk = flat_s[:, start:end]
        tot_chunk = flat_total[start:end]
        denom = tot_chunk + eps
        p = s_chunk / denom
        H[start:end] = -(p * torch.log(p + eps)).sum(dim=0)

    return H.view_as(total)


def compute_purity(supports: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    purity_gamma = s_max / s_total, shape (W,W,W)
    """
    s_max = supports.max(dim=0).values
    s_total = supports.sum(dim=0)
    return s_max / (s_total + eps)


# -------------------------
# Core class-aware tests across checkpoints
# -------------------------

@dataclass
class SupportStats:
    supports: torch.Tensor  # (C,W,W,W)
    s_max: torch.Tensor     # (W,W,W)
    c_argmax: torch.Tensor  # (W,W,W) long
    s_total: torch.Tensor   # (W,W,W)
    purity: torch.Tensor    # (W,W,W)
    entropy: torch.Tensor   # (W,W,W)


def summarize_supports(supports: torch.Tensor) -> SupportStats:
    s_max = supports.max(dim=0).values
    c_argmax = supports.argmax(dim=0).to(torch.long)
    s_total = supports.sum(dim=0)
    purity = compute_purity(supports)
    entropy = compute_entropy_from_supports(supports)
    return SupportStats(
        supports=supports,
        s_max=s_max,
        c_argmax=c_argmax,
        s_total=s_total,
        purity=purity,
        entropy=entropy,
    )


def plot_retention_vs_k(
    out: Path,
    name: str,
    s0_max: np.ndarray,
    c0: np.ndarray,
    c1: np.ndarray,
    ks: List[int],
) -> None:
    """
    Plot: k -> P[c1=c0 | s0_max >= k]
    """
    s0 = s0_max.ravel()
    c0f = c0.ravel()
    c1f = c1.ravel()

    probs = []
    counts = []
    for k in ks:
        m = s0 >= k
        denom = int(m.sum())
        if denom == 0:
            probs.append(np.nan)
            counts.append(0)
        else:
            probs.append(float((c1f[m] == c0f[m]).mean()))
            counts.append(denom)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(ks, probs, marker="o")
    ax1.set_xlabel("k (seed size threshold on s_max at t0)")
    ax1.set_ylabel("Retention P[argmax_t1 = argmax_t0 | s0_max >= k]")
    ax1.set_title(f"Dominant-class retention vs seed size ({name})")
    ax1.set_ylim(0, 1.0)

    ax2 = ax1.twinx()
    ax2.plot(ks, counts, linestyle="--")
    ax2.set_ylabel("#paths satisfying s0_max >= k")

    fig.tight_layout()
    fig.savefig(out / f"plot_retention_vs_k_{name}.png", dpi=200)
    plt.close(fig)


def plot_same_class_transfer(
    out: Path,
    name: str,
    supports0: np.ndarray,   # (C,W,W,W)
    supports1: np.ndarray,   # (C,W,W,W)
    c0: np.ndarray,          # (W,W,W)
    max_s0: Optional[int] = None,
) -> None:
    """
    Plot: for each integer s, E[ s_{gamma,c0(gamma)}(t1) | s_{gamma,c0(gamma)}(t0)=s ]
    where c0(gamma) is the dominant class at t0.
    """
    C, W, _, _ = supports0.shape
    # Flatten paths
    P = W * W * W
    c0f = c0.reshape(P)

    # gather s0_same and s1_same along dominant initial class
    # We'll do it in numpy for simplicity
    s0_flat = supports0.reshape(C, P)
    s1_flat = supports1.reshape(C, P)

    idx = np.arange(P)
    s0_same = s0_flat[c0f, idx]
    s1_same = s1_flat[c0f, idx]

    if max_s0 is None:
        max_s0 = int(s0_same.max())

    # compute conditional means for each s
    xs = np.arange(0, max_s0 + 1)
    means = np.full(xs.shape, np.nan, dtype=np.float64)
    p10 = np.full(xs.shape, np.nan, dtype=np.float64)
    p90 = np.full(xs.shape, np.nan, dtype=np.float64)
    counts = np.zeros(xs.shape, dtype=np.int64)

    for s in xs:
        m = (s0_same == s)
        n = int(m.sum())
        counts[s] = n
        if n == 0:
            continue
        vals = s1_same[m]
        means[s] = vals.mean()
        p10[s] = np.percentile(vals, 10)
        p90[s] = np.percentile(vals, 90)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(xs, means, label="E[s1_same | s0_same=s]")
    ax1.fill_between(xs, p10, p90, alpha=0.2, label="10/90 pct")
    ax1.set_xlabel("s0_same = s_{gamma,c0(gamma)}(t0)")
    ax1.set_ylabel("s1_same = s_{gamma,c0(gamma)}(t1)")
    ax1.set_title(f"Same-class support transfer (conditioned on initial dominant class) ({name})")
    ax1.legend()

    ax2 = ax1.twinx()
    ax2.plot(xs, counts, linestyle="--")
    ax2.set_ylabel("#paths with s0_same = s")

    fig.tight_layout()
    fig.savefig(out / f"plot_same_class_transfer_{name}.png", dpi=200)
    plt.close(fig)


def plot_purity_entropy_hists(out: Path, name: str, purity: np.ndarray, entropy: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(purity.ravel(), bins=80)
    axes[0].set_title(f"Purity distribution ({name})")
    axes[0].set_xlabel("purity = s_max / s_total")

    axes[1].hist(entropy.ravel(), bins=80)
    axes[1].set_title(f"Entropy distribution ({name})")
    axes[1].set_xlabel("H_gamma")

    fig.tight_layout()
    fig.savefig(out / f"plot_purity_entropy_{name}.png", dpi=200)
    plt.close(fig)


# -------------------------
# Accuracy + basic eval (optional)
# -------------------------

def evaluate_accuracy(model: ReLUMLP, loader: DataLoader, device: torch.device) -> float:
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device, dtype=torch.float32, non_blocking=True)
            y = y.to(device=device, non_blocking=True)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return float(correct) / max(1, total)


# -------------------------
# Main
# -------------------------

def main() -> None:
    # ===== USER CONFIG =====
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/class_aware_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    # batching
    eval_batch = 4096 * 8
    num_workers = 0
    use_amp = True

    # retention thresholds (k)
    ks = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50]

    # Which checkpoint to use as "t0" and "t1" for the two-time plots?
    # Defaults: init vs final (last discovered)
    # You can override by setting indices.
    t0_index = 0
    t1_index = -1

    # also compute train/test accuracy per checkpoint
    compute_acc_curve = True
    # ===== END USER CONFIG =====

    cfg = load_json(config_path)
    p, train_loader, test_loader = build_split_loaders(cfg, batch_size=eval_batch, num_workers=num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Need d_in: easiest is to instantiate a tiny dataset
    tmp_ds = ModularAdditionDataset(p=p, indices=torch.arange(1))
    model = build_model(cfg, d_in=tmp_ds.d_in, d_out=p, device=device)
    width = model.cfg.width

    checkpoints = discover_checkpoints(base_dir)
    print(f"Discovered {len(checkpoints)} checkpoints.")

    # pick t0/t1
    t0_name, t0_path, t0_ep = checkpoints[t0_index]
    t1_name, t1_path, t1_ep = checkpoints[t1_index]
    print(f"Two-time analysis: t0={t0_name} (ep={t0_ep}), t1={t1_name} (ep={t1_ep})")

    # -----------------------------
    # Compute supports at t0 and t1 on TRAIN and TEST
    # -----------------------------
    def compute_stats_for_ckpt(ckpt_path: Path, split: str) -> SupportStats:
        load_checkpoint(model, ckpt_path, device)
        loader = train_loader if split == "train" else test_loader
        supports = compute_supports_depth3(
            model=model,
            loader=loader,
            num_classes=p,
            width=width,
            device=device,
            use_amp=use_amp,
        )
        return summarize_supports(supports)

    print("Computing supports at t0...")
    stats0_train = compute_stats_for_ckpt(t0_path, "train")
    stats0_test = compute_stats_for_ckpt(t0_path, "test")

    print("Computing supports at t1...")
    stats1_train = compute_stats_for_ckpt(t1_path, "train")
    stats1_test = compute_stats_for_ckpt(t1_path, "test")

    # move to cpu numpy for plots
    def to_np(x: torch.Tensor) -> np.ndarray:
        return x.detach().cpu().numpy()

    # -----------------------------
    # 1) Dominant-class retention vs seed size (TRAIN / TEST)
    # -----------------------------
    plot_retention_vs_k(
        output_dir,
        name=f"train_{t0_ep}_to_{t1_ep}",
        s0_max=to_np(stats0_train.s_max),
        c0=to_np(stats0_train.c_argmax),
        c1=to_np(stats1_train.c_argmax),
        ks=ks,
    )
    plot_retention_vs_k(
        output_dir,
        name=f"test_{t0_ep}_to_{t1_ep}",
        s0_max=to_np(stats0_test.s_max),
        c0=to_np(stats0_test.c_argmax),
        c1=to_np(stats1_test.c_argmax),
        ks=ks,
    )

    # -----------------------------
    # 2) Same-class support transfer (dominant initial class) (TRAIN / TEST)
    # -----------------------------
    plot_same_class_transfer(
        output_dir,
        name=f"train_{t0_ep}_to_{t1_ep}",
        supports0=to_np(stats0_train.supports.round()),
        supports1=to_np(stats1_train.supports.round()),
        c0=to_np(stats0_train.c_argmax),
    )
    plot_same_class_transfer(
        output_dir,
        name=f"test_{t0_ep}_to_{t1_ep}",
        supports0=to_np(stats0_test.supports.round()),
        supports1=to_np(stats1_test.supports.round()),
        c0=to_np(stats0_test.c_argmax),
    )

    # -----------------------------
    # 3) Purity/entropy histograms at t0/t1 (TRAIN / TEST)
    # -----------------------------
    plot_purity_entropy_hists(output_dir, name=f"train_t0_ep{t0_ep}", purity=to_np(stats0_train.purity), entropy=to_np(stats0_train.entropy))
    plot_purity_entropy_hists(output_dir, name=f"train_t1_ep{t1_ep}", purity=to_np(stats1_train.purity), entropy=to_np(stats1_train.entropy))
    plot_purity_entropy_hists(output_dir, name=f"test_t0_ep{t0_ep}", purity=to_np(stats0_test.purity), entropy=to_np(stats0_test.entropy))
    plot_purity_entropy_hists(output_dir, name=f"test_t1_ep{t1_ep}", purity=to_np(stats1_test.purity), entropy=to_np(stats1_test.entropy))

    # -----------------------------
    # 4) OPTIONAL: per-checkpoint curves (accuracy + avg purity)
    # -----------------------------
    if compute_acc_curve:
        rows = []
        for name, ckpt_path, ep in checkpoints:
            load_checkpoint(model, ckpt_path, device)
            tr_acc = evaluate_accuracy(model, train_loader, device)
            te_acc = evaluate_accuracy(model, test_loader, device)

            # quick purity summary on train only (cheap-ish)
            stats_tr = summarize_supports(
                compute_supports_depth3(model, train_loader, p, width, device, use_amp=use_amp)
            )
            avg_purity = float(stats_tr.purity.mean().item())
            avg_smax = float(stats_tr.s_max.mean().item())
            rows.append((ep, tr_acc, te_acc, avg_purity, avg_smax))
            print(f"ep={ep:>7d}  train_acc={tr_acc:.4f}  test_acc={te_acc:.4f}  avg_purity={avg_purity:.4f}  avg_smax={avg_smax:.2f}")

        rows = np.array(rows, dtype=np.float64)
        csv_path = output_dir / "curve_accuracy_purity.csv"
        np.savetxt(
            csv_path,
            rows,
            delimiter=",",
            header="epoch,train_acc,test_acc,avg_purity_train,avg_smax_train",
            comments="",
        )

        fig, ax1 = plt.subplots(figsize=(9, 5))
        ax1.plot(rows[:, 0], rows[:, 1], label="train acc")
        ax1.plot(rows[:, 0], rows[:, 2], label="test acc")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("accuracy")
        ax1.legend(loc="upper left")

        ax2 = ax1.twinx()
        ax2.plot(rows[:, 0], rows[:, 3], linestyle="--", label="avg purity (train)")
        ax2.set_ylabel("avg purity")
        ax2.legend(loc="lower right")

        ax1.set_title("Accuracy and average purity over training")
        fig.tight_layout()
        fig.savefig(output_dir / "plot_curve_accuracy_purity.png", dpi=200)
        plt.close(fig)

    print(f"Done. Outputs in: {output_dir}")


if __name__ == "__main__":
    main()
