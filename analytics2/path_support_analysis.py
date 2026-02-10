#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP


def _load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_full_modadd_dataset(p: int) -> ModularAdditionDataset:
    indices = torch.arange(p * p, dtype=torch.long)
    return ModularAdditionDataset(p=p, indices=indices)


def _build_model(cfg: Dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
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
        raise ValueError(f"Expected depth=3 for path support analysis, got {mlp_cfg.depth}.")
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)
    model.eval()
    return model


def _load_checkpoint(model: ReLUMLP, ckpt_path: Path, device: torch.device) -> None:
    payload = torch.load(ckpt_path, map_location=device)
    state = payload.get("model_state", payload)
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def _compute_supports(
    model: ReLUMLP,
    loader: DataLoader,
    num_classes: int,
    width: int,
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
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
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
                g12 = (g1[:, :, None] * g2[:, None, :]).reshape(x.shape[0], width * width)
                for cls in y.unique().tolist():
                    cls_idx = int(cls)
                    mask = (y == cls_idx)
                    if not mask.any():
                        continue
                    g12_c = g12[mask]
                    g3_c = g3[mask]
                    contrib = g12_c.transpose(0, 1) @ g3_c
                    supports[cls_idx] += contrib.to(torch.float32).reshape(width, width, width)
    return supports


def _compute_entropy(
    supports: torch.Tensor,
    total: torch.Tensor,
    eps: float,
    chunk_size: int,
) -> torch.Tensor:
    num_classes = supports.shape[0]
    flat_supports = supports.view(num_classes, -1)
    flat_total = total.view(-1)
    entropy = torch.empty_like(flat_total, dtype=torch.float32)
    for start in range(0, flat_total.numel(), chunk_size):
        end = min(start + chunk_size, flat_total.numel())
        s_chunk = flat_supports[:, start:end]
        total_chunk = flat_total[start:end]
        denom = total_chunk + eps
        p = s_chunk / denom
        entropy_chunk = -(p * torch.log(p + eps)).sum(dim=0)
        entropy[start:end] = entropy_chunk
    return entropy.view_as(total)


def _compute_energy(model: ReLUMLP) -> torch.Tensor:
    w1 = model.hidden[0].weight
    w2 = model.hidden[1].weight
    w3 = model.hidden[2].weight
    w4 = model.out.weight
    norm1 = (w1 ** 2).sum(dim=1)
    norm4 = (w4 ** 2).sum(dim=0)
    w2_sq = w2 ** 2
    w3_sq = w3 ** 2
    term1 = norm1[:, None, None]
    term2 = w2_sq.transpose(0, 1)[:, :, None]
    term3 = w3_sq.transpose(0, 1)[None, :, :]
    term4 = norm4[None, None, :]
    energy = term1 * term2 * term3 * term4
    return energy


def _compute_path_weight_mag(model: ReLUMLP) -> torch.Tensor:
    w1 = model.hidden[0].weight
    w2 = model.hidden[1].weight
    w3 = model.hidden[2].weight
    w4 = model.out.weight
    norm1 = torch.linalg.vector_norm(w1, dim=1)
    norm4 = torch.linalg.vector_norm(w4, dim=0)
    w2_abs = w2.abs()
    w3_abs = w3.abs()
    term1 = norm1[:, None, None]
    term2 = w2_abs.transpose(0, 1)[:, :, None]
    term3 = w3_abs.transpose(0, 1)[None, :, :]
    term4 = norm4[None, None, :]
    return term1 * term2 * term3 * term4


def _make_bins(max_k: int) -> np.ndarray:
    if max_k <= 200:
        return np.arange(0, max_k + 2)
    edges = np.array([0, 1, 2, 5, 10, 20, 40, 50, 100, 200, 500, 1000, 2000, 3000, 5000, 10000, max_k + 1])
    edges = np.unique(np.clip(edges, 0, max_k + 1))
    return edges


def _bin_stats(x: np.ndarray, y: np.ndarray, bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bin_ids = np.digitize(x, bins) - 1
    centers = 0.5 * (bins[:-1] + bins[1:])
    mean = np.full(centers.shape, np.nan, dtype=np.float64)
    median = np.full(centers.shape, np.nan, dtype=np.float64)
    p10 = np.full(centers.shape, np.nan, dtype=np.float64)
    p90 = np.full(centers.shape, np.nan, dtype=np.float64)
    counts = np.zeros(centers.shape, dtype=np.int64)
    for idx in range(len(centers)):
        mask = bin_ids == idx
        if not np.any(mask):
            continue
        vals = y[mask]
        counts[idx] = vals.size
        mean[idx] = vals.mean()
        median[idx] = np.median(vals)
        p10[idx] = np.percentile(vals, 10)
        p90[idx] = np.percentile(vals, 90)
    return centers, mean, median, p10, p90


def _rankdata(x: np.ndarray) -> np.ndarray:
    sorter = np.argsort(x, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(sorter.size)
    x_sorted = x[sorter]
    obs = np.concatenate(([True], x_sorted[1:] != x_sorted[:-1], [True]))
    idx = np.flatnonzero(obs)
    ranks = np.empty_like(x_sorted, dtype=np.float64)
    for start, end in zip(idx[:-1], idx[1:]):
        ranks[start:end] = 0.5 * (start + end - 1) + 1
    return ranks[inv]


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = _rankdata(x)
    ry = _rankdata(y)
    corr = np.corrcoef(rx, ry)[0, 1]
    return float(corr)


def _save_npz(output_dir: Path, **arrays: np.ndarray) -> Path:
    output_path = output_dir / "path_support_analysis.npz"
    np.savez(output_path, **arrays)
    return output_path


def _plot_support_transfer(
    output_dir: Path,
    s0_max: np.ndarray,
    s1_max: np.ndarray,
) -> None:
    s0_flat = s0_max.ravel()
    s1_flat = s1_max.ravel()
    bins = _make_bins(int(s0_flat.max()))
    centers, mean, median, p10, p90 = _bin_stats(s0_flat, s1_flat, bins)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(centers, mean, label="E[s1_max | s0_max bin]", color="#1f77b4")
    ax.plot(centers, median, label="median", color="#ff7f0e")
    ax.fill_between(centers, p10, p90, color="#1f77b4", alpha=0.2, label="10/90 pct")
    ax.set_xlabel("s0_max (binned)")
    ax.set_ylabel("s1_max")
    ax.set_title("Support transfer")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "plot_A_support_transfer.png", dpi=200)
    plt.close(fig)


def _plot_leakage_transfer(
    output_dir: Path,
    leak0: np.ndarray,
    leak1: np.ndarray,
) -> None:
    leak0_flat = leak0.ravel()
    leak1_flat = leak1.ravel()
    bins = _make_bins(int(leak0_flat.max()))
    centers, mean, median, p10, p90 = _bin_stats(leak0_flat, leak1_flat, bins)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.plot(centers, mean, label="E[leak1 | leak0 bin]", color="#2ca02c")
    ax.plot(centers, median, label="median", color="#d62728")
    ax.fill_between(centers, p10, p90, color="#2ca02c", alpha=0.2, label="10/90 pct")
    ax.set_xlabel("leak0 (binned)")
    ax.set_ylabel("leak1")
    ax.set_title("Leakage transfer")
    ax.legend()

    ax = axes[1]
    hb = ax.hexbin(leak0_flat, leak1_flat, gridsize=60, bins="log", cmap="magma")
    ax.set_xlabel("leak0")
    ax.set_ylabel("leak1")
    ax.set_title("Leakage density")
    fig.colorbar(hb, ax=ax, label="log10(count)")
    fig.tight_layout()
    fig.savefig(output_dir / "plot_B_leakage_transfer.png", dpi=200)
    plt.close(fig)


def _plot_confusion(
    output_dir: Path,
    arg0: np.ndarray,
    arg1: np.ndarray,
    num_classes: int,
    mask: np.ndarray,
) -> None:
    idx = arg0[mask] * num_classes + arg1[mask]
    conf = np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(conf, cmap="viridis")
    ax.set_xlabel("final argmax class")
    ax.set_ylabel("init argmax class")
    ax.set_title("Dominant class transition")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "plot_C_dominant_class_confusion.png", dpi=200)
    plt.close(fig)


def _plot_histograms(
    output_dir: Path,
    s0_max: np.ndarray,
    s1_max: np.ndarray,
    nonzero_classes0: np.ndarray,
    nonzero_classes1: np.ndarray,
    entropy0: np.ndarray,
    entropy1: np.ndarray,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].hist(s0_max.ravel(), bins=80, alpha=0.7, label="init")
    axes[0, 0].hist(s1_max.ravel(), bins=80, alpha=0.7, label="final")
    axes[0, 0].set_title("s_max distribution")
    axes[0, 0].set_xlabel("s_max")
    axes[0, 0].legend()

    axes[0, 1].hist(nonzero_classes0.ravel(), bins=50, alpha=0.7, label="init")
    axes[0, 1].hist(nonzero_classes1.ravel(), bins=50, alpha=0.7, label="final")
    axes[0, 1].set_title("nonzero class count")
    axes[0, 1].set_xlabel("#classes with support")
    axes[0, 1].legend()

    axes[1, 0].hist(entropy0.ravel(), bins=80, alpha=0.7, label="init")
    axes[1, 0].hist(entropy1.ravel(), bins=80, alpha=0.7, label="final")
    axes[1, 0].set_title("entropy distribution")
    axes[1, 0].set_xlabel("entropy")
    axes[1, 0].legend()

    axes[1, 1].axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "plot_D_histograms.png", dpi=200)
    plt.close(fig)


def _plot_energy_vs_support(
    output_dir: Path,
    energy0: np.ndarray,
    energy1: np.ndarray,
    s0_max: np.ndarray,
    s1_max: np.ndarray,
    corr0: float,
    corr1: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, energy, smax, label, corr in [
        (axes[0], energy0, s0_max, "init", corr0),
        (axes[1], energy1, s1_max, "final", corr1),
    ]:
        hb = ax.hexbin(energy.ravel(), smax.ravel(), gridsize=60, bins="log", cmap="plasma")
        ax.set_xlabel("energy")
        ax.set_ylabel("s_max")
        ax.set_title(f"Energy vs s_max ({label})\nSpearman={corr:.4f}")
        fig.colorbar(hb, ax=ax, label="log10(count)")
    fig.tight_layout()
    fig.savefig(output_dir / "plot_E_energy_vs_support.png", dpi=200)
    plt.close(fig)


def _plot_lottery_histogram(output_dir: Path, s0_max: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(s0_max.ravel(), bins=np.arange(0, int(s0_max.max()) + 2), color="#4c72b0", alpha=0.85)
    ax.set_xlabel("Initial max class support (s0_max)")
    ax.set_ylabel("Count of paths")
    ax.set_title("Lottery distribution (init)")
    fig.tight_layout()
    fig.savefig(output_dir / "plot_lottery_hist_init.png", dpi=200)
    plt.close(fig)


def _plot_seed_scatter(output_dir: Path, s0_max: np.ndarray, weight_mag_final: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(s0_max.ravel(), weight_mag_final.ravel(), s=4, alpha=0.3, color="#dd8452")
    ax.set_xlabel("Initial class support (s0_max)")
    ax.set_ylabel("Final path weight magnitude")
    ax.set_title("Seed validation: support vs final weight magnitude")
    fig.tight_layout()
    fig.savefig(output_dir / "plot_seed_scatter_support_vs_weight.png", dpi=200)
    plt.close(fig)


def _plot_support_preservation(output_dir: Path, s0_max: np.ndarray, s1_max: np.ndarray) -> None:
    max_bin = int(max(s0_max.max(), s1_max.max()))
    bins = _make_bins(max_bin)
    s0_flat = s0_max.ravel()
    s1_flat = s1_max.ravel()
    s0_idx = np.digitize(s0_flat, bins) - 1
    s1_idx = np.digitize(s1_flat, bins) - 1
    num_bins = len(bins) - 1
    conf = np.zeros((num_bins, num_bins), dtype=np.int64)
    for i in range(num_bins):
        mask = s0_idx == i
        if not np.any(mask):
            continue
        conf[i] = np.bincount(s1_idx[mask], minlength=num_bins)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(conf, cmap="viridis")
    ax.set_xlabel("Support bin (final)")
    ax.set_ylabel("Support bin (init)")
    ax.set_title("Support preservation (init vs final)")
    fig.colorbar(im, ax=ax, label="Count of paths")
    fig.tight_layout()
    fig.savefig(output_dir / "plot_support_preservation.png", dpi=200)
    plt.close(fig)


def _evaluate_accuracy(model: ReLUMLP, loader: DataLoader, device: torch.device) -> float:
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device, dtype=torch.float32, non_blocking=True)
            y = y.to(device=device, non_blocking=True)
            logits = model(x)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.numel()
    return float(correct) / max(1, total)


def _compute_race_metrics(
    supports: torch.Tensor,
    weight_mag: torch.Tensor,
) -> Tuple[float, float]:
    singleton_mask = supports == 1
    shared_mask = supports >= 2
    singleton_mass = (weight_mag[None, ...] * singleton_mask).sum().item()
    shared_mass = (weight_mag[None, ...] * shared_mask).sum().item()
    return float(singleton_mass), float(shared_mass)


def _plot_race_timeseries(output_dir: Path, epochs: np.ndarray, singleton: np.ndarray, shared: np.ndarray, acc: np.ndarray) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, singleton, label="Mass_Singleton", color="#4c72b0")
    ax1.plot(epochs, shared, label="Mass_Shared", color="#dd8452")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mass")
    ax2 = ax1.twinx()
    ax2.plot(epochs, acc, label="Test Acc", color="#55a868", linestyle="--")
    ax2.set_ylabel("Test Accuracy")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper left")
    ax1.set_title("Race tracking: singleton/shared mass vs accuracy")
    fig.tight_layout()
    fig.savefig(output_dir / "plot_race_mass_timeseries.png", dpi=200)
    plt.close(fig)


def main() -> None:
    # === User-configurable paths and settings ===
    config_path = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05/config.resolved.json")
    checkpoint_init = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05/checkpoints/model_init.pt")
    checkpoint_final = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05/analysis/checkpoints/model_epoch_19500.pt")
    output_dir = Path("/home/goring/path_kernel//path_support_analysis2")
    batch_size = 4096 * 8
    num_workers = 0
    entropy_chunk = 1_000_000
    dominant_threshold = 5
    use_amp = True
    track_race = True
    checkpoint_series = [
        ("init", checkpoint_init, 0),
        ("final", checkpoint_final, -1),
    ]
    # === End user-configurable block ===

    cfg = _load_json(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "data" not in cfg or "p" not in cfg["data"]:
        raise ValueError("Only modular addition configs with data.p are supported.")
    p = int(cfg["data"]["p"])
    dataset = _build_full_modadd_dataset(p)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(cfg, d_in=dataset.d_in, d_out=p, device=device)

    ckpt_init = checkpoint_init
    ckpt_final = checkpoint_final

    if not ckpt_init.exists():
        raise FileNotFoundError(f"Init checkpoint not found: {ckpt_init}")
    if not ckpt_final.exists():
        raise FileNotFoundError(f"Final checkpoint not found: {ckpt_final}")

    print(f"Loading init checkpoint from {ckpt_init}")
    _load_checkpoint(model, ckpt_init, device)
    supports0 = _compute_supports(model, loader, num_classes=p, width=model.cfg.width, device=device, use_amp=use_amp)
    energy0 = _compute_energy(model)

    print(f"Loading final checkpoint from {ckpt_final}")
    _load_checkpoint(model, ckpt_final, device)
    supports1 = _compute_supports(model, loader, num_classes=p, width=model.cfg.width, device=device, use_amp=use_amp)
    energy1 = _compute_energy(model)
    weight_mag_final = _compute_path_weight_mag(model)

    s0_max = supports0.max(dim=0).values
    s1_max = supports1.max(dim=0).values
    s0_total = supports0.sum(dim=0)
    s1_total = supports1.sum(dim=0)
    leak0 = s0_total - s0_max
    leak1 = s1_total - s1_max
    nonzero_classes0 = (supports0 > 0).sum(dim=0)
    nonzero_classes1 = (supports1 > 0).sum(dim=0)
    entropy0 = _compute_entropy(supports0, s0_total, eps=1e-12, chunk_size=entropy_chunk)
    entropy1 = _compute_entropy(supports1, s1_total, eps=1e-12, chunk_size=entropy_chunk)

    supports0_cpu = supports0.round().to(torch.int32).cpu().numpy()
    supports1_cpu = supports1.round().to(torch.int32).cpu().numpy()
    s0_max_cpu = s0_max.round().to(torch.int32).cpu().numpy()
    s1_max_cpu = s1_max.round().to(torch.int32).cpu().numpy()
    leak0_cpu = leak0.round().to(torch.int32).cpu().numpy()
    leak1_cpu = leak1.round().to(torch.int32).cpu().numpy()
    entropy0_cpu = entropy0.cpu().numpy()
    entropy1_cpu = entropy1.cpu().numpy()
    energy0_cpu = energy0.detach().cpu().numpy()
    energy1_cpu = energy1.detach().cpu().numpy()
    weight_mag_final_cpu = weight_mag_final.detach().cpu().numpy()
    nonzero0_cpu = nonzero_classes0.cpu().numpy()
    nonzero1_cpu = nonzero_classes1.cpu().numpy()

    _save_npz(
        output_dir,
        s0=supports0_cpu,
        s1=supports1_cpu,
        s0_max=s0_max_cpu,
        s1_max=s1_max_cpu,
        leak0=leak0_cpu,
        leak1=leak1_cpu,
        entropy0=entropy0_cpu,
        entropy1=entropy1_cpu,
        energy0=energy0_cpu,
        energy1=energy1_cpu,
        weight_mag_final=weight_mag_final_cpu,
    )

    _plot_support_transfer(output_dir, s0_max_cpu, s1_max_cpu)
    _plot_leakage_transfer(output_dir, leak0_cpu, leak1_cpu)

    arg0 = supports0.argmax(dim=0).cpu().numpy().ravel()
    arg1 = supports1.argmax(dim=0).cpu().numpy().ravel()
    mask = s0_max_cpu.ravel() >= dominant_threshold
    _plot_confusion(output_dir, arg0, arg1, num_classes=p, mask=mask)

    _plot_histograms(
        output_dir,
        s0_max_cpu,
        s1_max_cpu,
        nonzero0_cpu,
        nonzero1_cpu,
        entropy0_cpu,
        entropy1_cpu,
    )
    _plot_lottery_histogram(output_dir, s0_max_cpu)
    _plot_seed_scatter(output_dir, s0_max_cpu, weight_mag_final_cpu)
    _plot_support_preservation(output_dir, s0_max_cpu, s1_max_cpu)

    print("Computing Spearman correlations...")
    corr_energy0 = _spearman_corr(energy0_cpu.ravel(), s0_max_cpu.ravel())
    corr_energy1 = _spearman_corr(energy1_cpu.ravel(), s1_max_cpu.ravel())
    corr_supports = _spearman_corr(s0_max_cpu.ravel(), s1_max_cpu.ravel())

    _plot_energy_vs_support(output_dir, energy0_cpu, energy1_cpu, s0_max_cpu, s1_max_cpu, corr_energy0, corr_energy1)

    s0_counts = np.bincount(s0_max_cpu.ravel())
    top_k = np.argsort(s0_counts)[-10:][::-1]
    top_k_str = ", ".join([f"{k}({s0_counts[k]})" for k in top_k if s0_counts[k] > 0])

    print("\nSummary")
    print(f"Top 10 s0_max counts: {top_k_str}")
    print(f"s0_max mean/median: {s0_max_cpu.mean():.3f} / {np.median(s0_max_cpu):.3f}")
    print(f"s1_max mean/median: {s1_max_cpu.mean():.3f} / {np.median(s1_max_cpu):.3f}")
    print(f"Spearman(energy0, s0_max): {corr_energy0:.4f}")
    print(f"Spearman(energy1, s1_max): {corr_energy1:.4f}")
    print(f"Spearman(s0_max, s1_max): {corr_supports:.4f}")
    frac_seed_5 = float(np.mean(s0_max_cpu.ravel() >= 5))
    frac_seed_10 = float(np.mean(s0_max_cpu.ravel() >= 10))
    print(f"Seeded fraction s0_max >= 5: {frac_seed_5:.4f}")
    print(f"Seeded fraction s0_max >= 10: {frac_seed_10:.4f}")

    print(f"Outputs saved to {output_dir}")

    if track_race:
        spec = ModularAdditionSpec(
            p=p,
            train_fraction=float(cfg["data"]["train_fraction"]),
            split_seed=int(cfg["data"].get("split_seed", 0)),
        )
        _, test_idx = make_splits(spec)
        test_ds = ModularAdditionDataset(p=p, indices=test_idx)
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        race_epochs = []
        race_singleton = []
        race_shared = []
        race_acc = []
        for name, ckpt_path, epoch in checkpoint_series:
            print(f"Race metrics: loading {name} from {ckpt_path}")
            _load_checkpoint(model, ckpt_path, device)
            supports = _compute_supports(
                model, loader, num_classes=p, width=model.cfg.width, device=device, use_amp=use_amp
            )
            weight_mag = _compute_path_weight_mag(model)
            singleton_mass, shared_mass = _compute_race_metrics(supports, weight_mag)
            acc = _evaluate_accuracy(model, test_loader, device)
            race_epochs.append(int(epoch))
            race_singleton.append(singleton_mass)
            race_shared.append(shared_mass)
            race_acc.append(acc)
        race_epochs_arr = np.array(race_epochs, dtype=np.int64)
        order = np.argsort(race_epochs_arr)
        race_epochs_arr = race_epochs_arr[order]
        race_singleton_arr = np.array(race_singleton, dtype=np.float64)[order]
        race_shared_arr = np.array(race_shared, dtype=np.float64)[order]
        race_acc_arr = np.array(race_acc, dtype=np.float64)[order]
        race_csv = output_dir / "race_metrics.csv"
        np.savetxt(
            race_csv,
            np.column_stack([race_epochs_arr, race_singleton_arr, race_shared_arr, race_acc_arr]),
            delimiter=",",
            header="epoch,mass_singleton,mass_shared,test_acc",
            comments="",
        )
        _plot_race_timeseries(output_dir, race_epochs_arr, race_singleton_arr, race_shared_arr, race_acc_arr)


if __name__ == "__main__":
    main()
