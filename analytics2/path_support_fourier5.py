#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# --- project imports ---
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP


# -----------------------------
# io / setup
# -----------------------------
def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def build_model(cfg: Dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    mc = cfg.get("model", {})
    mlp_cfg = MLPConfig(
        d_in=d_in,
        d_out=d_out,
        width=int(mc.get("width", 256)),
        depth=int(mc.get("depth", 3)),
        bias=bool(mc.get("bias", True)),
        init_scale=float(mc.get("init_scale", 1.0)),
        init_mode=str(mc.get("init_mode", "kaiming_normal")),
        alpha=float(mc.get("alpha", 1.0)),
        use_bn=bool(mc.get("use_bn", False)),
    )
    if mlp_cfg.depth != 3:
        raise ValueError(f"Expected depth=3, got {mlp_cfg.depth}")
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
    out: List[Tuple[str, Path, int]] = []
    init = base_dir / "checkpoints" / "model_init.pt"
    if init.exists():
        out.append(("init", init, 0))

    ckpt_dir = base_dir / "analysis" / "checkpoints"
    for p in sorted(ckpt_dir.glob("model_epoch_*.pt")):
        try:
            ep = int(p.stem.split("_")[-1])
            out.append((p.stem, p, ep))
        except Exception:
            pass

    out.sort(key=lambda x: x[2])
    return out

def choose_support_checkpoints(
    all_ckpts: List[Tuple[str, Path, int]],
    cfg: Dict,
    max_support_ckpts: int,
) -> List[Tuple[str, Path, int]]:
    """
    Support computation is expensive; default to a small, informative subset:
    - init
    - special_epochs from cfg.analysis
    - final
    Downsample if too many.
    """
    if not all_ckpts:
        return []

    special = set()
    analysis = cfg.get("analysis", {})
    for ep in analysis.get("special_epochs", []):
        try:
            special.add(int(ep))
        except Exception:
            pass

    epochs_available = {ep for (_, _, ep) in all_ckpts}
    keep_epochs = set()
    keep_epochs.add(all_ckpts[0][2])   # init
    keep_epochs.add(all_ckpts[-1][2])  # final
    for ep in special:
        if ep in epochs_available:
            keep_epochs.add(ep)

    subset = [t for t in all_ckpts if t[2] in keep_epochs]
    subset.sort(key=lambda x: x[2])

    # Downsample if needed (keep init/final, keep earliest specials)
    if len(subset) > max_support_ckpts:
        # always keep first and last
        core = [subset[0], subset[-1]]
        mid = subset[1:-1]
        # evenly sample from mid
        k = max_support_ckpts - 2
        idx = np.linspace(0, len(mid) - 1, num=k, dtype=int) if k > 0 else np.array([], dtype=int)
        mid_s = [mid[i] for i in idx.tolist()] if k > 0 else []
        subset = [subset[0]] + mid_s + [subset[-1]]
        # unique by epoch
        seen = set()
        uniq = []
        for item in subset:
            if item[2] not in seen:
                uniq.append(item); seen.add(item[2])
        subset = uniq
        subset.sort(key=lambda x: x[2])

    return subset


# -----------------------------
# core computations
# -----------------------------
@torch.no_grad()
def evaluate_accuracy(model: ReLUMLP, loader: DataLoader, device: torch.device) -> float:
    correct = 0
    total = 0
    model.eval()
    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        y = y.to(device=device, non_blocking=True)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.numel()
    return float(correct) / max(1, total)

def compute_path_weight_mag(model: ReLUMLP) -> torch.Tensor:
    """
    Returns (W,W,W) magnitude proxy for a depth-3 path i->j->k->out (collapsed over out).
    """
    w1 = model.hidden[0].weight               # (W, d_in)
    w2 = model.hidden[1].weight               # (W, W)  (j, i)
    w3 = model.hidden[2].weight               # (W, W)  (k, j)
    w4 = model.out.weight                     # (C, W)

    norm1 = torch.linalg.vector_norm(w1, dim=1)          # (i)
    norm4 = torch.linalg.vector_norm(w4, dim=0)          # (k)
    w2_abs = w2.abs().transpose(0, 1)                    # (i, j)
    w3_abs = w3.abs().transpose(0, 1)                    # (j, k)

    term1 = norm1[:, None, None]                         # (i,1,1)
    term2 = w2_abs[:, :, None]                           # (i,j,1)
    term3 = w3_abs[None, :, :]                           # (1,j,k)
    term4 = norm4[None, None, :]                         # (1,1,k)
    return term1 * term2 * term3 * term4                 # (i,j,k)

@torch.no_grad()
def compute_supports_depth3(
    model: ReLUMLP,
    loader: DataLoader,
    num_classes: int,
    width: int,
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
    """
    Returns supports (C,W,W,W) where entry is count of samples of class c
    that activate path (i,j,k) (via ReLU gates).
    """
    supports = torch.zeros((num_classes, width, width, width), device=device, dtype=torch.float32)
    amp_enabled = use_amp and device.type == "cuda"
    model.eval()

    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        y = y.to(device=device, non_blocking=True)

        _, gates, _, _ = model.forward_with_aux(x)
        g1, g2, g3 = gates[:3]
        g1 = g1.to(dtype=torch.float32)
        g2 = g2.to(dtype=torch.float32)
        g3 = g3.to(dtype=torch.float32)

        with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
            # g12: (B, i*j)
            g12 = (g1[:, :, None] * g2[:, None, :]).reshape(x.shape[0], width * width)

            for cls in y.unique().tolist():
                cls_idx = int(cls)
                mask = (y == cls_idx)
                if not mask.any():
                    continue
                g12_c = g12[mask]                  # (Bc, i*j)
                g3_c = g3[mask]                    # (Bc, k)
                contrib = g12_c.transpose(0, 1) @ g3_c   # (i*j, k)
                supports[cls_idx] += contrib.to(torch.float32).reshape(width, width, width)

    return supports

def entropy_from_supports(supports: torch.Tensor, eps: float = 1e-12, chunk: int = 500_000) -> torch.Tensor:
    """
    Exact entropy per path without extra passes: H = -sum_c p_c log p_c.
    supports: (C, ...)

    Returns: (...,) float32
    """
    C = supports.shape[0]
    flat = supports.reshape(C, -1)                   # (C, N)
    total = flat.sum(dim=0)                          # (N,)
    H = torch.empty_like(total, dtype=torch.float32)

    for start in range(0, total.numel(), chunk):
        end = min(start + chunk, total.numel())
        s = flat[:, start:end]                       # (C, n)
        t = total[start:end] + eps
        p = s / t
        H[start:end] = -(p * torch.log(p + eps)).sum(dim=0)

    return H.reshape(supports.shape[1:])

def support_stats(supports: torch.Tensor, eps: float = 1e-12) -> Dict[str, torch.Tensor]:
    """
    supports: (C,W,W,W)
    Returns dict with:
      total (W,W,W), smax (W,W,W), argmax (W,W,W), purity (W,W,W), entropy (W,W,W)
    """
    total = supports.sum(dim=0)
    smax, argmax = supports.max(dim=0)
    purity = smax / (total + eps)
    H = entropy_from_supports(supports, eps=eps)
    return dict(total=total, smax=smax, argmax=argmax, purity=purity, entropy=H)

@torch.no_grad()
def fourier_diag_stats(
    model: ReLUMLP,
    full_loader: DataLoader,
    p: int,
    device: torch.device,
) -> Dict[str, float]:
    """
    Compute 2D FFT over input grid (a,b) for each output logit channel, aggregate power.
    Track how much power lies on diagonal u=v (signature of add rule).
    """
    model.eval()
    logits_all = torch.empty((p * p, p), dtype=torch.float32, device="cpu")
    ofs = 0
    for x, _y in full_loader:
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        logits = model(x).to(dtype=torch.float32).cpu()
        bsz = logits.shape[0]
        logits_all[ofs:ofs + bsz] = logits
        ofs += bsz

    # reshape to (c, a, b)
    grid = logits_all.view(p, p, p).permute(2, 0, 1)          # (C, p, p)
    fft = torch.fft.fft2(grid, dim=(-2, -1))                  # (C, p, p)
    power_uv = (fft.abs() ** 2).sum(dim=0)                    # (p, p)
    total_power = power_uv.sum().item() + 1e-12
    diag_power = power_uv.diagonal().sum().item()

    # "low frequency" by wrapped distance
    def wrapped_dist(i: int) -> int:
        return min(i, p - i)

    # a small default cutoff; you can change if you want
    cutoff = 3
    mask_low = torch.zeros((p, p), dtype=torch.bool)
    for u in range(p):
        for v in range(p):
            if wrapped_dist(u) + wrapped_dist(v) <= cutoff:
                mask_low[u, v] = True
    low_power = power_uv[mask_low].sum().item()

    # low+diag: u=v and low u
    mask_low_diag = torch.zeros((p,), dtype=torch.bool)
    for u in range(p):
        if wrapped_dist(u) <= cutoff:
            mask_low_diag[u] = True
    low_diag_power = power_uv.diagonal()[mask_low_diag].sum().item()

    return dict(
        frac_diag=float(diag_power / total_power),
        frac_low=float(low_power / total_power),
        frac_low_diag=float(low_diag_power / total_power),
    )


# -----------------------------
# plotting helpers
# -----------------------------
def save_csv(path: Path, header: str, rows: np.ndarray) -> None:
    np.savetxt(path, rows, delimiter=",", header=header, comments="")

def plot_timeseries(output: Path, x: np.ndarray, series: Dict[str, np.ndarray], title: str, xlabel: str, ylabel: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, y in series.items():
        ax.plot(x, y, label=k)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / fname, dpi=200)
    plt.close(fig)

def plot_retention(output: Path, ks: np.ndarray, retention: np.ndarray, counts: np.ndarray, title: str, fname: str) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(ks, retention, marker="o", label="Retention P[arg_t = arg_0 | s0_max >= k]")
    ax1.set_xlabel("k (seed threshold on s0_max)")
    ax1.set_ylabel("Retention probability")
    ax1.set_ylim(0, 1.0)

    ax2 = ax1.twinx()
    ax2.plot(ks, counts, linestyle="--", label="#paths with s0_max >= k")
    ax2.set_ylabel("#paths")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(output / fname, dpi=200)
    plt.close(fig)


# -----------------------------
# main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--max_support_ckpts", type=int, default=15)
    ap.add_argument("--eval_batch", type=int, default=4096)
    ap.add_argument("--support_batch", type=int, default=4096 * 8)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--use_amp", action="store_true")
    ap.add_argument("--entropy_chunk", type=int, default=500_000)
    args = ap.parse_args()

    base_dir: Path = args.base_dir
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_json(base_dir / "config.resolved.json")
    p = int(cfg["data"]["p"])
    split_seed = int(cfg["data"].get("split_seed", 0))
    train_fraction = float(cfg["data"]["train_fraction"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # datasets
    spec = ModularAdditionSpec(p=p, train_fraction=train_fraction, split_seed=split_seed)
    train_idx, test_idx = make_splits(spec)

    full_ds = ModularAdditionDataset(p=p, indices=torch.arange(p * p, dtype=torch.long))
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    test_ds = ModularAdditionDataset(p=p, indices=test_idx)

    full_loader = DataLoader(full_ds, batch_size=args.eval_batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    train_eval_loader = DataLoader(train_ds, batch_size=args.eval_batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_eval_loader = DataLoader(test_ds, batch_size=args.eval_batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # heavier loaders for supports (bigger batch is good)
    train_support_loader = DataLoader(train_ds, batch_size=args.support_batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_support_loader = DataLoader(test_ds, batch_size=args.support_batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = build_model(cfg, d_in=full_ds.d_in, d_out=p, device=device)

    ckpts_all = discover_checkpoints(base_dir)
    if not ckpts_all:
        raise RuntimeError(f"No checkpoints found under {base_dir}")

    ckpts_support = choose_support_checkpoints(ckpts_all, cfg, max_support_ckpts=args.max_support_ckpts)
    ckpts_support_epochs = {ep for (_, _, ep) in ckpts_support}

    # --- cheap timeseries for ALL checkpoints you discovered (accuracy + Fourier) ---
    rows_acc = []
    rows_fft = []
    for name, path, ep in ckpts_all:
        load_checkpoint(model, path, device)
        tr = evaluate_accuracy(model, train_eval_loader, device)
        te = evaluate_accuracy(model, test_eval_loader, device)
        fft = fourier_diag_stats(model, full_loader, p=p, device=device)
        rows_acc.append([ep, tr, te])
        rows_fft.append([ep, fft["frac_diag"], fft["frac_low"], fft["frac_low_diag"]])
        print(f"[ep {ep:>6}] train_acc={tr:.4f} test_acc={te:.4f}  frac_diag={fft['frac_diag']:.4f}")

    rows_acc = np.array(rows_acc, dtype=np.float64)
    rows_fft = np.array(rows_fft, dtype=np.float64)
    rows_acc = rows_acc[np.argsort(rows_acc[:, 0])]
    rows_fft = rows_fft[np.argsort(rows_fft[:, 0])]

    save_csv(out / "timeseries_accuracy.csv", "epoch,train_acc,test_acc", rows_acc)
    save_csv(out / "timeseries_fourier.csv", "epoch,frac_diag,frac_low,frac_low_diag", rows_fft)

    plot_timeseries(
        out, rows_acc[:, 0],
        {"train_acc": rows_acc[:, 1], "test_acc": rows_acc[:, 2]},
        "Accuracy over training", "epoch", "accuracy", "plot_timeseries_accuracy.png"
    )
    plot_timeseries(
        out, rows_fft[:, 0],
        {"frac_diag": rows_fft[:, 1], "frac_low": rows_fft[:, 2], "frac_low_diag": rows_fft[:, 3]},
        "Fourier power fractions over training", "epoch", "fraction of total power", "plot_timeseries_fourier.png"
    )

    # --- expensive support-based measurements on a subset ---
    # First do init to define seed masks / quantiles
    init_ckpt = ckpts_support[0]
    assert init_ckpt[2] == 0, "Expected first support checkpoint to be init (epoch 0)"
    print("\nComputing INIT supports (train/test) ...")
    load_checkpoint(model, init_ckpt[1], device)
    W = model.cfg.width

    s_train_0 = compute_supports_depth3(model, train_support_loader, num_classes=p, width=W, device=device, use_amp=args.use_amp)
    st0 = support_stats(s_train_0)
    arg0_train = st0["argmax"].to(torch.int16).cpu().numpy().ravel()
    s0max_train = st0["smax"].to(torch.int32).cpu().numpy().ravel()
    total0_train = st0["total"].to(torch.int32).cpu().numpy().ravel()

    s_test_0 = compute_supports_depth3(model, test_support_loader, num_classes=p, width=W, device=device, use_amp=args.use_amp)
    ste0 = support_stats(s_test_0)
    arg0_test = ste0["argmax"].to(torch.int16).cpu().numpy().ravel()
    s0max_test = ste0["smax"].to(torch.int32).cpu().numpy().ravel()
    total0_test = ste0["total"].to(torch.int32).cpu().numpy().ravel()

    # quantiles on INIT train total-support
    qs = np.array([0.50, 0.90, 0.99, 0.999], dtype=np.float64)
    thr_init = np.quantile(total0_train.astype(np.float64), qs)
    # Make them integers (supports are counts)
    thr_init = np.unique(np.floor(thr_init).astype(np.int64))
    print(f"Init train total-support thresholds @ {qs}: {thr_init.tolist()}")

    # retention thresholds
    ks = np.array([1, 2, 3, 5, 10, 20, 30, 40], dtype=np.int64)

    # loop support checkpoints and compute:
    # - average purity/entropy (train/test)
    # - weight mass vs init support thresholds
    # - retention vs k (for final checkpoint; also store per-epoch coarse retention@k=5/10)
    support_rows = []
    retention_rows_train = []
    retention_rows_test = []

    for name, path, ep in ckpts_support:
        print(f"\n[SUPPORT] ep {ep} ({name})")
        load_checkpoint(model, path, device)

        # weights (cheap compared to supports)
        wmag = compute_path_weight_mag(model).detach().cpu().numpy().ravel()

        # supports
        s_train = compute_supports_depth3(model, train_support_loader, num_classes=p, width=W, device=device, use_amp=args.use_amp)
        st = support_stats(s_train)
        smax_train = st["smax"].to(torch.int32).cpu().numpy().ravel()
        arg_train = st["argmax"].to(torch.int16).cpu().numpy().ravel()
        purity_train = st["purity"].detach().cpu().numpy().ravel()
        ent_train = st["entropy"].detach().cpu().numpy().ravel()
        total_train = st["total"].to(torch.int32).cpu().numpy().ravel()

        s_test = compute_supports_depth3(model, test_support_loader, num_classes=p, width=W, device=device, use_amp=args.use_amp)
        ste = support_stats(s_test)
        smax_test = ste["smax"].to(torch.int32).cpu().numpy().ravel()
        arg_test = ste["argmax"].to(torch.int16).cpu().numpy().ravel()
        purity_test = ste["purity"].detach().cpu().numpy().ravel()
        ent_test = ste["entropy"].detach().cpu().numpy().ravel()
        total_test = ste["total"].to(torch.int32).cpu().numpy().ravel()

        # weight mass in init support bins
        masses = []
        for thr in thr_init:
            mask = total0_train >= thr
            masses.append(float(wmag[mask].sum()))
        masses = np.array(masses, dtype=np.float64)

        # coarse retentions at k=5,10 using INIT seed definition
        def retention_for(ks_arr: np.ndarray, s0max: np.ndarray, arg0: np.ndarray, arg1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            rets = np.zeros_like(ks_arr, dtype=np.float64)
            cnts = np.zeros_like(ks_arr, dtype=np.int64)
            for i, k in enumerate(ks_arr.tolist()):
                m = s0max >= k
                cnts[i] = int(m.sum())
                if cnts[i] == 0:
                    rets[i] = float("nan")
                else:
                    rets[i] = float((arg1[m] == arg0[m]).mean())
            return rets, cnts

        rets_tr, cnts_tr = retention_for(ks, s0max_train, arg0_train, arg_train)
        rets_te, cnts_te = retention_for(ks, s0max_test, arg0_test, arg_test)

        retention_rows_train.append([ep] + rets_tr.tolist())
        retention_rows_test.append([ep] + rets_te.tolist())

        support_rows.append(
            [ep,
             float(np.mean(purity_train)), float(np.mean(ent_train)),
             float(np.mean(purity_test)), float(np.mean(ent_test)),
             *masses.tolist()]
        )

        # If this is FINAL support checkpoint, write the full retention-vs-k plots
        if ep == ckpts_support[-1][2]:
            plot_retention(
                out, ks, rets_te, cnts_te,
                title=f"Dominant-class retention vs seed size (TEST) init→ep{ep}",
                fname="plot_retention_vs_k_test.png",
            )
            plot_retention(
                out, ks, rets_tr, cnts_tr,
                title=f"Dominant-class retention vs seed size (TRAIN) init→ep{ep}",
                fname="plot_retention_vs_k_train.png",
            )

    support_rows = np.array(support_rows, dtype=np.float64)
    support_rows = support_rows[np.argsort(support_rows[:, 0])]
    retention_rows_train = np.array(retention_rows_train, dtype=np.float64)
    retention_rows_test = np.array(retention_rows_test, dtype=np.float64)

    # save support summary csv
    mass_headers = [f"mass_initTrainTotal_ge_{thr}" for thr in thr_init.tolist()]
    header = "epoch,mean_purity_train,mean_entropy_train,mean_purity_test,mean_entropy_test," + ",".join(mass_headers)
    save_csv(out / "support_summary.csv", header, support_rows)

    # plot purity/entropy timeseries for support checkpoints
    plot_timeseries(
        out, support_rows[:, 0],
        {
            "mean_purity_train": support_rows[:, 1],
            "mean_purity_test": support_rows[:, 3],
        },
        "Mean purity on support checkpoints", "epoch", "purity", "plot_support_mean_purity.png"
    )
    plot_timeseries(
        out, support_rows[:, 0],
        {
            "mean_entropy_train": support_rows[:, 2],
            "mean_entropy_test": support_rows[:, 4],
        },
        "Mean entropy on support checkpoints", "epoch", "entropy", "plot_support_mean_entropy.png"
    )

    # plot mass-vs-threshold timeseries
    series = {}
    for i, thr in enumerate(thr_init.tolist()):
        series[f"mass(total0_train >= {thr})"] = support_rows[:, 5 + i]
    plot_timeseries(
        out, support_rows[:, 0],
        series,
        "Weight-mass on init high-train-support paths", "epoch", "mass (sum of path weight magnitude)",
        "plot_mass_on_init_support_sets.png"
    )

    # save coarse retention timeseries
    k_cols = ",".join([f"ret_k{int(k)}" for k in ks.tolist()])
    save_csv(out / "retention_timeseries_train.csv", "epoch," + k_cols, retention_rows_train)
    save_csv(out / "retention_timeseries_test.csv", "epoch," + k_cols, retention_rows_test)

    print(f"\nDone. Outputs in: {out}")

if __name__ == "__main__":
    main()
