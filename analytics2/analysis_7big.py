#!/usr/bin/env python3
"""
routing_metrics_A_to_H.py

Implements and plots routing/subnetwork metrics A–H for depth-3 ReLU MLP grokking runs
(modular addition), using train/test splits from config.

Metrics:
A) Gate flip rate between consecutive checkpoints (per layer, train/test)
B) Within-class vs between-class Hamming distances (per layer, train/test)
C) Routing codebook compression: #unique codes, entropy, Gini, top-k mass (train/test)
D) Label alignment: mutual information I(phi; y) (train/test)
E) Train–test routing overlap: unique-code overlap + sample overlap (per checkpoint)
F) Routing graph spectra: effective rank + top-k energy for A12, A23 (train/test)
G) Community/modularity on projected routing graphs (train/test) via spectral clustering
H) Drift of routing graphs: relative Frobenius change + cosine similarity (train/test)

Outputs:
- metrics.csv
- a bunch of PNG plots in output_dir
"""

from __future__ import annotations

import argparse
import json
import math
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

# --- repo path bootstrap ---
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP


# -----------------------------
# helpers: io / model
# -----------------------------
def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_model(cfg: Dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    mcfg = cfg.get("model", {})
    mlp_cfg = MLPConfig(
        d_in=d_in,
        d_out=d_out,
        width=int(mcfg.get("width", 256)),
        depth=int(mcfg.get("depth", 3)),
        bias=bool(mcfg.get("bias", True)),
        init_scale=float(mcfg.get("init_scale", 1.0)),
        init_mode=str(mcfg.get("init_mode", "kaiming_normal")),
        alpha=float(mcfg.get("alpha", 1.0)),
        use_bn=bool(mcfg.get("use_bn", False)),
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


# -----------------------------
# helpers: bitpacking + popcount
# -----------------------------
BITCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def packbits_bool(x_bool: np.ndarray) -> np.ndarray:
    """Pack bool array (N,W) to uint8 (N, ceil(W/8))."""
    x_u8 = x_bool.astype(np.uint8, copy=False)
    return np.packbits(x_u8, axis=1)


def popcount_xor(packed_a: np.ndarray, packed_b: np.ndarray, width_bits: int) -> np.ndarray:
    """
    Returns per-row popcount of XOR between packed_a and packed_b, normalized by width_bits.
    packed_*: (N, nb)
    """
    xor = np.bitwise_xor(packed_a, packed_b)
    counts = BITCOUNT_LUT[xor].sum(axis=1).astype(np.float32)
    return counts / float(width_bits)


def view_as_void_rows(x_u8_2d: np.ndarray) -> np.ndarray:
    """Convert (N,B) uint8 to (N,) void dtype for fast unique/set ops."""
    x = np.ascontiguousarray(x_u8_2d)
    return x.view(np.dtype((np.void, x.shape[1]))).reshape(-1)


# -----------------------------
# helpers: stats
# -----------------------------
def entropy_from_counts(counts: np.ndarray, eps: float = 1e-12) -> float:
    p = counts.astype(np.float64) / max(1.0, counts.sum())
    p = p[p > 0]
    return float(-(p * np.log(p + eps)).sum())


def gini_from_counts(counts: np.ndarray) -> float:
    """
    Gini coefficient for nonnegative values.
    Returns in [0,1] (0=uniform, 1=all mass in one bucket).
    """
    x = np.sort(counts.astype(np.float64))
    n = x.size
    if n == 0:
        return float("nan")
    s = x.sum()
    if s <= 0:
        return 0.0
    i = np.arange(1, n + 1, dtype=np.float64)
    g = (2.0 * (i * x).sum()) / (n * s) - (n + 1.0) / n
    return float(g)


def topk_mass_from_counts(counts: np.ndarray, k: int) -> float:
    if counts.size == 0:
        return float("nan")
    k = int(max(1, min(k, counts.size)))
    return float(np.sort(counts)[-k:].sum() / max(1.0, counts.sum()))


def mutual_information_code_label(code_ids: np.ndarray, labels: np.ndarray, num_classes: int, eps: float = 1e-12) -> float:
    """
    I(phi; y) where phi is discrete code_ids.
    code_ids: (N,) ints in [0, K)
    labels: (N,) ints in [0, C)
    """
    N = int(labels.size)
    if N == 0:
        return float("nan")
    K = int(code_ids.max()) + 1 if code_ids.size else 0
    if K <= 0:
        return 0.0

    # p(y)
    y_counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    p_y = y_counts / max(1.0, y_counts.sum())
    H_y = -(p_y[p_y > 0] * np.log(p_y[p_y > 0] + eps)).sum()

    # contingency: counts[code, y]
    cont = np.zeros((K, num_classes), dtype=np.int64)
    np.add.at(cont, (code_ids, labels), 1)

    code_counts = cont.sum(axis=1).astype(np.float64)
    p_code = code_counts / max(1.0, code_counts.sum())

    # H(y|code)
    H_y_given = 0.0
    for k in range(K):
        nk = code_counts[k]
        if nk <= 0:
            continue
        p_y_k = cont[k].astype(np.float64) / nk
        H_k = -(p_y_k[p_y_k > 0] * np.log(p_y_k[p_y_k > 0] + eps)).sum()
        H_y_given += p_code[k] * H_k

    return float(H_y - H_y_given)


def effective_rank_from_singular_values(s: np.ndarray, eps: float = 1e-12) -> float:
    s = np.asarray(s, dtype=np.float64)
    total = s.sum()
    if total <= 0:
        return 0.0
    p = s / (total + eps)
    p = p[p > 0]
    H = -(p * np.log(p + eps)).sum()
    return float(np.exp(H))


def topk_energy_fraction(s: np.ndarray, k: int = 10, eps: float = 1e-12) -> float:
    s = np.asarray(s, dtype=np.float64)
    e = s ** 2
    denom = e.sum()
    if denom <= 0:
        return 0.0
    k = int(max(1, min(k, e.size)))
    return float(np.sort(e)[-k:].sum() / (denom + eps))


def frob_rel_change(A: np.ndarray, B: np.ndarray, eps: float = 1e-12) -> float:
    num = np.linalg.norm(A - B, ord="fro")
    den = np.linalg.norm(A, ord="fro")
    return float(num / (den + eps))


def frob_cosine(A: np.ndarray, B: np.ndarray, eps: float = 1e-12) -> float:
    a = A.ravel().astype(np.float64)
    b = B.ravel().astype(np.float64)
    num = float(np.dot(a, b))
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(num / (den + eps))


# -----------------------------
# B) within/between Hamming sampling
# -----------------------------
def sample_pairs_within(labels: np.ndarray, rng: np.random.Generator, num_pairs: int) -> Tuple[np.ndarray, np.ndarray]:
    num_pairs = int(num_pairs)
    classes, counts = np.unique(labels, return_counts=True)
    valid = counts >= 2
    classes = classes[valid]
    counts = counts[valid]
    if classes.size == 0 or num_pairs <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    # weights proportional to n*(n-1)
    w = counts.astype(np.float64) * (counts.astype(np.float64) - 1.0)
    w = w / w.sum()

    # map class -> indices
    idx_by_class = {int(c): np.flatnonzero(labels == c) for c in classes}

    a = np.empty(num_pairs, dtype=np.int64)
    b = np.empty(num_pairs, dtype=np.int64)
    chosen_classes = rng.choice(classes, size=num_pairs, replace=True, p=w)
    for t, c in enumerate(chosen_classes):
        inds = idx_by_class[int(c)]
        i, j = rng.choice(inds, size=2, replace=False)
        a[t] = i
        b[t] = j
    return a, b


def sample_pairs_between(labels: np.ndarray, rng: np.random.Generator, num_pairs: int) -> Tuple[np.ndarray, np.ndarray]:
    num_pairs = int(num_pairs)
    classes, counts = np.unique(labels, return_counts=True)
    if classes.size < 2 or num_pairs <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    p = counts.astype(np.float64)
    p = p / p.sum()
    idx_by_class = {int(c): np.flatnonzero(labels == c) for c in classes}

    a = np.empty(num_pairs, dtype=np.int64)
    b = np.empty(num_pairs, dtype=np.int64)
    for t in range(num_pairs):
        c1 = int(rng.choice(classes, p=p))
        c2 = int(rng.choice(classes, p=p))
        while c2 == c1:
            c2 = int(rng.choice(classes, p=p))
        i = int(rng.choice(idx_by_class[c1], size=1)[0])
        j = int(rng.choice(idx_by_class[c2], size=1)[0])
        a[t] = i
        b[t] = j
    return a, b


# -----------------------------
# G) spectral clustering + modularity on projected graphs
# -----------------------------
def kmeans_numpy(X: np.ndarray, k: int, rng: np.random.Generator, n_init: int = 5, iters: int = 50) -> np.ndarray:
    """
    Simple k-means returning labels (N,).
    """
    N, D = X.shape
    best_inertia = float("inf")
    best_labels = None

    for _ in range(n_init):
        centers = X[rng.choice(N, size=k, replace=False)]
        labels = np.zeros(N, dtype=np.int64)
        for _it in range(iters):
            # assign
            d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = d2.argmin(axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            # update
            for j in range(k):
                mask = labels == j
                if mask.any():
                    centers[j] = X[mask].mean(axis=0)
        inertia = float(((X - centers[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()

    assert best_labels is not None
    return best_labels


def spectral_cluster_projected(P: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """
    Spectral clustering on a symmetric nonnegative matrix P (W,W):
    compute k smallest eigenvectors of normalized Laplacian, then k-means.
    """
    W = P.shape[0]
    P = P.astype(np.float64, copy=False)
    # degree
    d = P.sum(axis=1)
    d = np.maximum(d, 1e-12)
    D_inv_sqrt = 1.0 / np.sqrt(d)
    # normalized Laplacian: L = I - D^{-1/2} P D^{-1/2}
    S = (D_inv_sqrt[:, None] * P) * D_inv_sqrt[None, :]
    L = np.eye(W, dtype=np.float64) - S
    # eigen-decomp (W=256 so ok)
    evals, evecs = np.linalg.eigh(L)
    # take k smallest eigenvectors
    U = evecs[:, :k]
    # row-normalize
    norms = np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
    U = U / norms
    labels = kmeans_numpy(U, k=k, rng=rng, n_init=5, iters=60)
    return labels


def modularity_weighted(P: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    """
    Newman modularity for weighted undirected graph adjacency P (symmetric).
    """
    P = P.astype(np.float64, copy=False)
    if P.shape[0] == 0:
        return float("nan")
    # ensure symmetry
    P = 0.5 * (P + P.T)
    k = P.sum(axis=1)
    m2 = float(k.sum())  # = 2m
    if m2 <= eps:
        return 0.0
    # expected
    expected = np.outer(k, k) / (m2 + eps)
    same = labels[:, None] == labels[None, :]
    Q = ((P - expected) * same).sum() / (m2 + eps)
    return float(Q)


# -----------------------------
# core computation per split
# -----------------------------
@dataclass
class SplitOutputs:
    labels: np.ndarray  # (N,)
    g1_packed: np.ndarray  # (N, nb)
    g2_packed: np.ndarray
    g3_packed: np.ndarray
    code_packed: np.ndarray  # (N, 3*nb)
    A12: np.ndarray  # (W,W) float
    A23: np.ndarray  # (W,W) float
    acc: float


def compute_split_outputs(
    model: ReLUMLP,
    loader: DataLoader,
    width: int,
    device: torch.device,
    use_amp: bool,
) -> SplitOutputs:
    model.eval()
    amp_enabled = use_amp and (device.type == "cuda")

    labels_list: List[np.ndarray] = []
    g1_list: List[np.ndarray] = []
    g2_list: List[np.ndarray] = []
    g3_list: List[np.ndarray] = []

    # accumulate routing graphs in torch for speed
    A12_acc = torch.zeros((width, width), device=device, dtype=torch.float32)
    A23_acc = torch.zeros((width, width), device=device, dtype=torch.float32)
    n_total = 0

    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device, dtype=torch.float32, non_blocking=True)
            y = y.to(device=device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
                logits = model(x)
                _, gates, _, _ = model.forward_with_aux(x)

            preds = logits.argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.numel())

            g1, g2, g3 = gates[:3]
            g1b = (g1 > 0.5).to(torch.bool)
            g2b = (g2 > 0.5).to(torch.bool)
            g3b = (g3 > 0.5).to(torch.bool)

            # routing graphs
            g1f = g1b.to(torch.float32)
            g2f = g2b.to(torch.float32)
            g3f = g3b.to(torch.float32)
            A12_acc += g1f.transpose(0, 1) @ g2f
            A23_acc += g2f.transpose(0, 1) @ g3f
            n_total += x.shape[0]

            labels_list.append(y.detach().cpu().numpy().astype(np.int64))
            g1_list.append(g1b.detach().cpu().numpy())
            g2_list.append(g2b.detach().cpu().numpy())
            g3_list.append(g3b.detach().cpu().numpy())

    labels = np.concatenate(labels_list, axis=0)
    g1_bool = np.concatenate(g1_list, axis=0)
    g2_bool = np.concatenate(g2_list, axis=0)
    g3_bool = np.concatenate(g3_list, axis=0)

    g1_packed = packbits_bool(g1_bool)
    g2_packed = packbits_bool(g2_bool)
    g3_packed = packbits_bool(g3_bool)
    code_packed = np.concatenate([g1_packed, g2_packed, g3_packed], axis=1)

    A12 = (A12_acc / max(1, n_total)).detach().cpu().numpy()
    A23 = (A23_acc / max(1, n_total)).detach().cpu().numpy()
    acc = float(correct) / max(1, total)

    return SplitOutputs(
        labels=labels,
        g1_packed=g1_packed,
        g2_packed=g2_packed,
        g3_packed=g3_packed,
        code_packed=code_packed,
        A12=A12,
        A23=A23,
        acc=acc,
    )


# -----------------------------
# compute C/D/E from codes
# -----------------------------
@dataclass
class CodeStats:
    n_unique: int
    entropy: float
    gini: float
    topk_mass: float
    mi_code_label: float  # D)
    # for E)
    unique_codes_void: np.ndarray  # (K,) void
    sample_codes_void: np.ndarray  # (N,) void


def compute_code_stats(code_packed: np.ndarray, labels: np.ndarray, num_classes: int, topk: int) -> CodeStats:
    code_void = view_as_void_rows(code_packed)  # (N,)
    uniq, inv, counts = np.unique(code_void, return_inverse=True, return_counts=True)
    n_unique = int(uniq.size)
    H = entropy_from_counts(counts)
    G = gini_from_counts(counts)
    T = topk_mass_from_counts(counts, k=topk)
    MI = mutual_information_code_label(inv.astype(np.int64), labels.astype(np.int64), num_classes=num_classes)
    return CodeStats(
        n_unique=n_unique,
        entropy=H,
        gini=G,
        topk_mass=T,
        mi_code_label=MI,
        unique_codes_void=uniq,
        sample_codes_void=code_void,
    )


# -----------------------------
# main driver
# -----------------------------
def discover_checkpoints(base_dir: Path) -> List[Tuple[str, Path, int]]:
    """
    Returns list of (label, path, epoch) sorted by epoch.
    Includes init if present.
    """
    ckpts: List[Tuple[str, Path, int]] = []
    init = base_dir / "checkpoints/model_init.pt"
    if init.exists():
        ckpts.append(("init", init, 0))

    ckpt_dir = base_dir / "analysis/checkpoints"
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("model_epoch_*.pt")):
            try:
                ep = int(p.stem.split("_")[-1])
                ckpts.append((p.stem, p, ep))
            except Exception:
                continue

    ckpts.sort(key=lambda x: x[2])
    return ckpts


def make_subset_loader(ds: ModularAdditionDataset, n: int, seed: int, batch_size: int, num_workers: int, pin_memory: bool) -> DataLoader:
    n = int(n)
    if n <= 0 or n >= len(ds):
        sub_ds = ds
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(ds), size=n, replace=False)
        idx = np.asarray(idx, dtype=np.int64)
        # ds.indices holds mapping into full grid; easiest is build a new dataset using chosen underlying indices
        # ModularAdditionDataset expects "indices" into p*p
        chosen = ds.indices[idx]
        sub_ds = ModularAdditionDataset(p=ds.p, indices=chosen)
    return DataLoader(
        sub_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def plot_lines(output_dir: Path, name: str, x: np.ndarray, series: List[Tuple[str, np.ndarray]], xlabel: str, ylabel: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, y in series:
        ax.plot(x, y, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / name, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--config", type=str, default="", help="optional override config path")
    ap.add_argument("--n_train", type=int, default=4096)
    ap.add_argument("--n_test", type=int, default=4096)
    ap.add_argument("--pairs", type=int, default=20000, help="pairs for within/between Hamming per split per checkpoint")
    ap.add_argument("--topk", type=int, default=20, help="top-k for code mass")
    ap.add_argument("--k_comm", type=int, default=8, help="communities for spectral clustering")
    ap.add_argument("--every", type=int, default=1, help="use every Nth checkpoint (after sorting)")
    ap.add_argument("--max_ckpts", type=int, default=0, help="cap number of checkpoints (0=no cap)")
    ap.add_argument("--batch_eval", type=int, default=4096)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = Path(args.config) if args.config else (base_dir / "config.resolved.json")
    cfg = load_json(config_path)

    p = int(cfg["data"]["p"])
    split_seed = int(cfg["data"].get("split_seed", 0))
    train_fraction = float(cfg["data"]["train_fraction"])

    # build train/test datasets from split
    spec = ModularAdditionSpec(p=p, train_fraction=train_fraction, split_seed=split_seed)
    train_idx, test_idx = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    test_ds = ModularAdditionDataset(p=p, indices=test_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    model = build_model(cfg, d_in=train_ds.d_in, d_out=p, device=device)
    width = model.cfg.width

    checkpoints = discover_checkpoints(base_dir)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {base_dir}")

    # subsample checkpoints if requested
    checkpoints = checkpoints[:: max(1, int(args.every))]
    if args.max_ckpts and args.max_ckpts > 0:
        checkpoints = checkpoints[: int(args.max_ckpts)]

    # loaders for subsets (fixed subsets across checkpoints)
    train_loader = make_subset_loader(
        train_ds, n=args.n_train, seed=args.seed + 1, batch_size=args.batch_eval, num_workers=args.num_workers, pin_memory=pin_memory
    )
    test_loader = make_subset_loader(
        test_ds, n=args.n_test, seed=args.seed + 2, batch_size=args.batch_eval, num_workers=args.num_workers, pin_memory=pin_memory
    )

    rng = np.random.default_rng(args.seed)
    use_amp = not args.no_amp

    # storage
    epochs: List[int] = []

    # accuracy
    train_acc: List[float] = []
    test_acc: List[float] = []

    # A flip rate per layer
    flip_train_l1: List[float] = []
    flip_train_l2: List[float] = []
    flip_train_l3: List[float] = []
    flip_test_l1: List[float] = []
    flip_test_l2: List[float] = []
    flip_test_l3: List[float] = []

    # B within/between mean Hamming per layer
    within_train_l1: List[float] = []
    within_train_l2: List[float] = []
    within_train_l3: List[float] = []
    between_train_l1: List[float] = []
    between_train_l2: List[float] = []
    between_train_l3: List[float] = []

    within_test_l1: List[float] = []
    within_test_l2: List[float] = []
    within_test_l3: List[float] = []
    between_test_l1: List[float] = []
    between_test_l2: List[float] = []
    between_test_l3: List[float] = []

    # C codebook stats
    uniq_train: List[float] = []
    ent_train: List[float] = []
    gini_train: List[float] = []
    topk_train: List[float] = []

    uniq_test: List[float] = []
    ent_test: List[float] = []
    gini_test: List[float] = []
    topk_test: List[float] = []

    # D MI
    mi_train: List[float] = []
    mi_test: List[float] = []

    # E overlap
    overlap_unique: List[float] = []
    overlap_samples: List[float] = []

    # F spectra of A12/A23 (effective rank, top10 energy)
    erank_train_A12: List[float] = []
    erank_train_A23: List[float] = []
    top10_train_A12: List[float] = []
    top10_train_A23: List[float] = []

    erank_test_A12: List[float] = []
    erank_test_A23: List[float] = []
    top10_test_A12: List[float] = []
    top10_test_A23: List[float] = []

    # G modularity on projected graphs
    mod_train_A12proj: List[float] = []
    mod_train_A23proj: List[float] = []
    mod_train_avg: List[float] = []

    mod_test_A12proj: List[float] = []
    mod_test_A23proj: List[float] = []
    mod_test_avg: List[float] = []

    # H drift/cosine for A12/A23
    drift_train_A12: List[float] = []
    drift_train_A23: List[float] = []
    cos_train_A12: List[float] = []
    cos_train_A23: List[float] = []

    drift_test_A12: List[float] = []
    drift_test_A23: List[float] = []
    cos_test_A12: List[float] = []
    cos_test_A23: List[float] = []

    # prev for flip/drift
    prev_train_g1 = prev_train_g2 = prev_train_g3 = None
    prev_test_g1 = prev_test_g2 = prev_test_g3 = None
    prev_train_A12 = prev_train_A23 = None
    prev_test_A12 = prev_test_A23 = None

    width_bits = width  # gate vectors length

    print(f"Found {len(checkpoints)} checkpoints. width={width}, p={p}")
    for (label, ckpt_path, ep) in checkpoints:
        print(f"[{label}] epoch={ep} loading {ckpt_path}")
        load_checkpoint(model, ckpt_path, device)

        # compute split outputs
        train_out = compute_split_outputs(model, train_loader, width=width, device=device, use_amp=use_amp)
        test_out = compute_split_outputs(model, test_loader, width=width, device=device, use_amp=use_amp)

        epochs.append(int(ep))
        train_acc.append(train_out.acc)
        test_acc.append(test_out.acc)

        # A) flip rate vs previous (set 0 for first)
        if prev_train_g1 is None:
            flip_train_l1.append(0.0); flip_train_l2.append(0.0); flip_train_l3.append(0.0)
            flip_test_l1.append(0.0); flip_test_l2.append(0.0); flip_test_l3.append(0.0)
        else:
            flip_train_l1.append(float(popcount_xor(prev_train_g1, train_out.g1_packed, width_bits).mean()))
            flip_train_l2.append(float(popcount_xor(prev_train_g2, train_out.g2_packed, width_bits).mean()))
            flip_train_l3.append(float(popcount_xor(prev_train_g3, train_out.g3_packed, width_bits).mean()))
            flip_test_l1.append(float(popcount_xor(prev_test_g1, test_out.g1_packed, width_bits).mean()))
            flip_test_l2.append(float(popcount_xor(prev_test_g2, test_out.g2_packed, width_bits).mean()))
            flip_test_l3.append(float(popcount_xor(prev_test_g3, test_out.g3_packed, width_bits).mean()))

        prev_train_g1, prev_train_g2, prev_train_g3 = train_out.g1_packed, train_out.g2_packed, train_out.g3_packed
        prev_test_g1, prev_test_g2, prev_test_g3 = test_out.g1_packed, test_out.g2_packed, test_out.g3_packed

        # B) within/between Hamming (mean) per layer, per split
        # sample pairs on the *subset* labels
        within_a, within_b = sample_pairs_within(train_out.labels, rng, args.pairs)
        between_a, between_b = sample_pairs_between(train_out.labels, rng, args.pairs)

        def hmean(packed: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
            if a.size == 0:
                return float("nan")
            return float(popcount_xor(packed[a], packed[b], width_bits).mean())

        within_train_l1.append(hmean(train_out.g1_packed, within_a, within_b))
        within_train_l2.append(hmean(train_out.g2_packed, within_a, within_b))
        within_train_l3.append(hmean(train_out.g3_packed, within_a, within_b))
        between_train_l1.append(hmean(train_out.g1_packed, between_a, between_b))
        between_train_l2.append(hmean(train_out.g2_packed, between_a, between_b))
        between_train_l3.append(hmean(train_out.g3_packed, between_a, between_b))

        within_a, within_b = sample_pairs_within(test_out.labels, rng, args.pairs)
        between_a, between_b = sample_pairs_between(test_out.labels, rng, args.pairs)

        within_test_l1.append(hmean(test_out.g1_packed, within_a, within_b))
        within_test_l2.append(hmean(test_out.g2_packed, within_a, within_b))
        within_test_l3.append(hmean(test_out.g3_packed, within_a, within_b))
        between_test_l1.append(hmean(test_out.g1_packed, between_a, between_b))
        between_test_l2.append(hmean(test_out.g2_packed, between_a, between_b))
        between_test_l3.append(hmean(test_out.g3_packed, between_a, between_b))

        # C/D/E) codebook stats + MI + overlap
        cs_train = compute_code_stats(train_out.code_packed, train_out.labels, num_classes=p, topk=args.topk)
        cs_test = compute_code_stats(test_out.code_packed, test_out.labels, num_classes=p, topk=args.topk)

        uniq_train.append(float(cs_train.n_unique))
        ent_train.append(cs_train.entropy)
        gini_train.append(cs_train.gini)
        topk_train.append(cs_train.topk_mass)
        mi_train.append(cs_train.mi_code_label)

        uniq_test.append(float(cs_test.n_unique))
        ent_test.append(cs_test.entropy)
        gini_test.append(cs_test.gini)
        topk_test.append(cs_test.topk_mass)
        mi_test.append(cs_test.mi_code_label)

        # E overlap: how much test routing reuses train routing (per checkpoint)
        inter = np.intersect1d(cs_test.unique_codes_void, cs_train.unique_codes_void)
        overlap_unique.append(float(inter.size / max(1, cs_test.unique_codes_void.size)))
        in_train = np.isin(cs_test.sample_codes_void, cs_train.unique_codes_void)
        overlap_samples.append(float(in_train.mean()))

        # F) spectra of A12/A23 (effective rank, top10 energy)
        for A, er_list, t10_list in [
            (train_out.A12, erank_train_A12, top10_train_A12),
            (train_out.A23, erank_train_A23, top10_train_A23),
            (test_out.A12, erank_test_A12, top10_test_A12),
            (test_out.A23, erank_test_A23, top10_test_A23),
        ]:
            s = np.linalg.svd(A, compute_uv=False)
            er_list.append(effective_rank_from_singular_values(s))
            t10_list.append(topk_energy_fraction(s, k=10))

        # G) community/modularity on projected graphs
        # project bipartite to within-layer graphs
        def mod_for_split(A12: np.ndarray, A23: np.ndarray, k: int) -> Tuple[float, float, float]:
            # projections (symmetric)
            P12 = A12 @ A12.T
            P23 = A23.T @ A23
            # cluster + modularity
            lab12 = spectral_cluster_projected(P12, k=k, rng=rng)
            lab23 = spectral_cluster_projected(P23, k=k, rng=rng)
            q12 = modularity_weighted(P12, lab12)
            q23 = modularity_weighted(P23, lab23)
            return q12, q23, 0.5 * (q12 + q23)

        q12, q23, qavg = mod_for_split(train_out.A12, train_out.A23, k=args.k_comm)
        mod_train_A12proj.append(q12); mod_train_A23proj.append(q23); mod_train_avg.append(qavg)

        q12, q23, qavg = mod_for_split(test_out.A12, test_out.A23, k=args.k_comm)
        mod_test_A12proj.append(q12); mod_test_A23proj.append(q23); mod_test_avg.append(qavg)

        # H) drift/cosine vs previous
        if prev_train_A12 is None:
            drift_train_A12.append(0.0); drift_train_A23.append(0.0)
            cos_train_A12.append(1.0); cos_train_A23.append(1.0)
            drift_test_A12.append(0.0); drift_test_A23.append(0.0)
            cos_test_A12.append(1.0); cos_test_A23.append(1.0)
        else:
            drift_train_A12.append(frob_rel_change(prev_train_A12, train_out.A12))
            drift_train_A23.append(frob_rel_change(prev_train_A23, train_out.A23))
            cos_train_A12.append(frob_cosine(prev_train_A12, train_out.A12))
            cos_train_A23.append(frob_cosine(prev_train_A23, train_out.A23))

            drift_test_A12.append(frob_rel_change(prev_test_A12, test_out.A12))
            drift_test_A23.append(frob_rel_change(prev_test_A23, test_out.A23))
            cos_test_A12.append(frob_cosine(prev_test_A12, test_out.A12))
            cos_test_A23.append(frob_cosine(prev_test_A23, test_out.A23))

        prev_train_A12, prev_train_A23 = train_out.A12, train_out.A23
        prev_test_A12, prev_test_A23 = test_out.A12, test_out.A23

    # --- save CSV ---
    epochs_arr = np.asarray(epochs, dtype=np.int64)

    def arr(x): return np.asarray(x, dtype=np.float64)

    cols = {
        "epoch": epochs_arr,
        "train_acc": arr(train_acc),
        "test_acc": arr(test_acc),

        # A
        "flip_train_l1": arr(flip_train_l1), "flip_train_l2": arr(flip_train_l2), "flip_train_l3": arr(flip_train_l3),
        "flip_test_l1": arr(flip_test_l1), "flip_test_l2": arr(flip_test_l2), "flip_test_l3": arr(flip_test_l3),

        # B
        "within_train_l1": arr(within_train_l1), "within_train_l2": arr(within_train_l2), "within_train_l3": arr(within_train_l3),
        "between_train_l1": arr(between_train_l1), "between_train_l2": arr(between_train_l2), "between_train_l3": arr(between_train_l3),
        "within_test_l1": arr(within_test_l1), "within_test_l2": arr(within_test_l2), "within_test_l3": arr(within_test_l3),
        "between_test_l1": arr(between_test_l1), "between_test_l2": arr(between_test_l2), "between_test_l3": arr(between_test_l3),

        # C
        "uniq_train": arr(uniq_train), "ent_train": arr(ent_train), "gini_train": arr(gini_train), "topk_train": arr(topk_train),
        "uniq_test": arr(uniq_test), "ent_test": arr(ent_test), "gini_test": arr(gini_test), "topk_test": arr(topk_test),

        # D
        "mi_train": arr(mi_train), "mi_test": arr(mi_test),

        # E
        "overlap_unique": arr(overlap_unique), "overlap_samples": arr(overlap_samples),

        # F
        "erank_train_A12": arr(erank_train_A12), "erank_train_A23": arr(erank_train_A23),
        "top10_train_A12": arr(top10_train_A12), "top10_train_A23": arr(top10_train_A23),
        "erank_test_A12": arr(erank_test_A12), "erank_test_A23": arr(erank_test_A23),
        "top10_test_A12": arr(top10_test_A12), "top10_test_A23": arr(top10_test_A23),

        # G
        "mod_train_A12proj": arr(mod_train_A12proj), "mod_train_A23proj": arr(mod_train_A23proj), "mod_train_avg": arr(mod_train_avg),
        "mod_test_A12proj": arr(mod_test_A12proj), "mod_test_A23proj": arr(mod_test_A23proj), "mod_test_avg": arr(mod_test_avg),

        # H
        "drift_train_A12": arr(drift_train_A12), "drift_train_A23": arr(drift_train_A23),
        "cos_train_A12": arr(cos_train_A12), "cos_train_A23": arr(cos_train_A23),
        "drift_test_A12": arr(drift_test_A12), "drift_test_A23": arr(drift_test_A23),
        "cos_test_A12": arr(cos_test_A12), "cos_test_A23": arr(cos_test_A23),
    }

    csv_path = output_dir / "metrics.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        header = ",".join(cols.keys())
        f.write(header + "\n")
        for i in range(len(epochs_arr)):
            row = ",".join(str(cols[k][i]) for k in cols.keys())
            f.write(row + "\n")

    # --- plots ---
    plot_lines(output_dir, "plot_accuracy.png", epochs_arr,
               [("train acc", arr(train_acc)), ("test acc", arr(test_acc))],
               "epoch", "accuracy", "Accuracy over training")

    # A) flip per layer
    for layer, tr, te in [
        ("l1", flip_train_l1, flip_test_l1),
        ("l2", flip_train_l2, flip_test_l2),
        ("l3", flip_train_l3, flip_test_l3),
    ]:
        plot_lines(output_dir, f"plot_A_flip_{layer}.png", epochs_arr,
                   [(f"flip train {layer}", arr(tr)), (f"flip test {layer}", arr(te))],
                   "epoch", "flip rate (fraction bits flipped vs prev)", f"A) Gate flip rate ({layer})")

    # B) within vs between per layer
    for layer, wtr, btr, wte, bte in [
        ("l1", within_train_l1, between_train_l1, within_test_l1, between_test_l1),
        ("l2", within_train_l2, between_train_l2, within_test_l2, between_test_l2),
        ("l3", within_train_l3, between_train_l3, within_test_l3, between_test_l3),
    ]:
        plot_lines(output_dir, f"plot_B_hamming_{layer}.png", epochs_arr,
                   [
                       (f"within train {layer}", arr(wtr)),
                       (f"between train {layer}", arr(btr)),
                       (f"within test {layer}", arr(wte)),
                       (f"between test {layer}", arr(bte)),
                   ],
                   "epoch", "mean Hamming distance (fraction bits)", f"B) Within vs between Hamming ({layer})")

    # C) codebook metrics
    plot_lines(output_dir, "plot_C_code_unique.png", epochs_arr,
               [("unique train", arr(uniq_train)), ("unique test", arr(uniq_test))],
               "epoch", "# unique routing codes", "C) Codebook size")

    plot_lines(output_dir, "plot_C_code_entropy.png", epochs_arr,
               [("entropy train", arr(ent_train)), ("entropy test", arr(ent_test))],
               "epoch", "entropy(code)", "C) Codebook entropy")

    plot_lines(output_dir, "plot_C_code_gini.png", epochs_arr,
               [("gini train", arr(gini_train)), ("gini test", arr(gini_test))],
               "epoch", "gini(counts)", f"C) Code frequency concentration (Gini)")

    plot_lines(output_dir, "plot_C_code_topk_mass.png", epochs_arr,
               [(f"top{args.topk} mass train", arr(topk_train)), (f"top{args.topk} mass test", arr(topk_test))],
               "epoch", f"mass in top-{args.topk} codes", f"C) Top-{args.topk} code mass")

    # D) MI
    plot_lines(output_dir, "plot_D_MI.png", epochs_arr,
               [("I(code; y) train", arr(mi_train)), ("I(code; y) test", arr(mi_test))],
               "epoch", "mutual information (nats)", "D) Label alignment I(phi; y)")

    # E) overlap
    plot_lines(output_dir, "plot_E_overlap.png", epochs_arr,
               [("unique overlap (test∩train)/test", arr(overlap_unique)),
                ("sample overlap (test codes in train)", arr(overlap_samples))],
               "epoch", "overlap fraction", "E) Train–test routing overlap")

    # F) spectra
    plot_lines(output_dir, "plot_F_erank_A12.png", epochs_arr,
               [("erank train A12", arr(erank_train_A12)), ("erank test A12", arr(erank_test_A12))],
               "epoch", "effective rank", "F) Effective rank of A12")

    plot_lines(output_dir, "plot_F_erank_A23.png", epochs_arr,
               [("erank train A23", arr(erank_train_A23)), ("erank test A23", arr(erank_test_A23))],
               "epoch", "effective rank", "F) Effective rank of A23")

    plot_lines(output_dir, "plot_F_top10_A12.png", epochs_arr,
               [("top10 energy train A12", arr(top10_train_A12)), ("top10 energy test A12", arr(top10_test_A12))],
               "epoch", "top-10 energy fraction", "F) Spectral concentration of A12")

    plot_lines(output_dir, "plot_F_top10_A23.png", epochs_arr,
               [("top10 energy train A23", arr(top10_train_A23)), ("top10 energy test A23", arr(top10_test_A23))],
               "epoch", "top-10 energy fraction", "F) Spectral concentration of A23")

    # G) modularity
    plot_lines(output_dir, "plot_G_modularity.png", epochs_arr,
               [
                   ("mod train A12proj", arr(mod_train_A12proj)),
                   ("mod train A23proj", arr(mod_train_A23proj)),
                   ("mod train avg", arr(mod_train_avg)),
                   ("mod test A12proj", arr(mod_test_A12proj)),
                   ("mod test A23proj", arr(mod_test_A23proj)),
                   ("mod test avg", arr(mod_test_avg)),
               ],
               "epoch", "modularity Q", f"G) Community structure (k={args.k_comm})")

    # H) drift + cosine
    plot_lines(output_dir, "plot_H_drift.png", epochs_arr,
               [
                   ("drift train A12", arr(drift_train_A12)),
                   ("drift train A23", arr(drift_train_A23)),
                   ("drift test A12", arr(drift_test_A12)),
                   ("drift test A23", arr(drift_test_A23)),
               ],
               "epoch", "relative Frobenius change", "H) Routing graph drift")

    plot_lines(output_dir, "plot_H_cosine.png", epochs_arr,
               [
                   ("cos train A12", arr(cos_train_A12)),
                   ("cos train A23", arr(cos_train_A23)),
                   ("cos test A12", arr(cos_test_A12)),
                   ("cos test A23", arr(cos_test_A23)),
               ],
               "epoch", "cosine similarity", "H) Routing graph cosine similarity")

    print(f"Saved: {csv_path}")
    print(f"Plots in: {output_dir}")


if __name__ == "__main__":
    main()
