#!/usr/bin/env python3
"""
modadd_bundles_v2.py

FFNN (2 ReLU hidden layers) on modular addition mod p (default p=97) with AdamW,
plus a diagnostics suite to test "bundle / molecule condensation" theory.

Fixes:
- Sparse NMI (previous dense contingency could hang when #bundles ~ #edges).
- Optional training progress printing so it doesn't look idle.
- Stable float32 gate-kernel effective rank (no fp16 overflow -> NaN).

Metrics logged:
1) Train/test acc + loss
2) Gate saturation / alive units for each layer
3) Gate-kernel effective rank: K = (G1 G1^T) ⊙ (G2 G2^T)
4) Unit-pattern diversity: #unique gate columns (exact + sketch)
5) Edge-bundle partition of W2 edges induced by (pattern(j), pattern(k)) (exact + sketch)
   - bundle count, mass PR (effective # bundles), top1/top10 mass fraction
6) Co-valuation: within-bundle coherence of ΔW2 updates
7) Bundle stability on sampled edges: persistence + sparse NMI (exact + sketch)
8) Gate locking: within-class vs cross-class Hamming of gate vectors
9) Top-bundle geometry: label entropy, diagonal concentration, FFT energy effective rank
"""

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# ----------------------------
# Utils
# ----------------------------

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def entropy_from_probs(p: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    p = np.clip(p, eps, 1.0)
    return float(-(p * np.log(p)).sum())


def effective_rank_from_energy(e: np.ndarray, eps: float = 1e-12) -> float:
    e = np.asarray(e, dtype=np.float64)
    s1 = float(e.sum() + eps)
    s2 = float((e * e).sum() + eps)
    return float((s1 * s1) / s2)


# ----------------------------
# Data: modular addition
# ----------------------------

@dataclass
class ModAddData:
    x: torch.Tensor
    y: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    idx_train: torch.Tensor
    idx_test: torch.Tensor


def make_modadd_dataset(p: int, train_frac: float, seed: int, device: str) -> ModAddData:
    """
    Full grid Z_p x Z_p: N=p^2.
    x = onehot(a) || onehot(b) in R^{2p}
    y = (a+b) mod p
    """
    N = p * p
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    y = (a + b) % p

    x = torch.zeros((N, 2 * p), dtype=torch.float32)
    x[torch.arange(N), a] = 1.0
    x[torch.arange(N), p + b] = 1.0

    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(N, generator=g)
    n_train = int(round(train_frac * N))
    idx_train = perm[:n_train]
    idx_test = perm[n_train:]

    return ModAddData(
        x=x.to(device, non_blocking=True),
        y=y.long().to(device, non_blocking=True),
        a=a.long().to(device, non_blocking=True),
        b=b.long().to(device, non_blocking=True),
        idx_train=idx_train.long().to(device, non_blocking=True),
        idx_test=idx_test.long().to(device, non_blocking=True),
    )


# ----------------------------
# Model: 2-hidden-layer MLP with ReLU
# ----------------------------

class GatedMLP(nn.Module):
    def __init__(self, in_dim: int, width: int, out_dim: int):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, width, bias=True)
        self.lin2 = nn.Linear(width, width, bias=True)
        self.lin3 = nn.Linear(width, out_dim, bias=True)

        # reasonable init
        nn.init.kaiming_normal_(self.lin1.weight, nonlinearity="relu")
        nn.init.zeros_(self.lin1.bias)
        nn.init.kaiming_normal_(self.lin2.weight, nonlinearity="relu")
        nn.init.zeros_(self.lin2.bias)
        nn.init.normal_(self.lin3.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lin3.bias)

    def forward(self, x: torch.Tensor, record_gates: bool = False):
        z1 = self.lin1(x)
        g1 = z1 > 0
        h1 = F.relu(z1)

        z2 = self.lin2(h1)
        g2 = z2 > 0
        h2 = F.relu(z2)

        logits = self.lin3(h2)
        if record_gates:
            return logits, g1, g2
        return logits


@torch.no_grad()
def eval_loss_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, idx: torch.Tensor, bs: int = 4096) -> Tuple[float, float]:
    model.eval()
    n = idx.numel()
    total_loss = 0.0
    total_correct = 0
    for i0 in range(0, n, bs):
        ii = idx[i0:i0+bs]
        logits = model(x[ii])
        loss = F.cross_entropy(logits, y[ii], reduction="sum")
        total_loss += float(loss.item())
        pred = logits.argmax(dim=-1)
        total_correct += int((pred == y[ii]).sum().item())
    return total_loss / max(1, n), total_correct / max(1, n)


# ----------------------------
# Gate saturation / alive units
# ----------------------------

def gate_saturation_stats(G: np.ndarray) -> Dict[str, float]:
    p = G.mean(axis=0)  # per-unit activation rate
    alive = np.logical_and(p > 0.05, p < 0.95).sum()
    return {
        "alive_frac": float(alive / p.shape[0]),
        "p_mean": float(p.mean()),
        "p_std": float(p.std()),
        "p_min": float(p.min()),
        "p_max": float(p.max()),
    }


# ----------------------------
# Gate-kernel effective rank (stable float32)
# K = (G1G1^T) ⊙ (G2G2^T)
# r_eff = tr(K)^2 / ||K||_F^2
# ----------------------------

@torch.no_grad()
def gate_kernel_effective_rank(G1: np.ndarray, G2: np.ndarray, block: int, device: str) -> float:
    G1t = torch.from_numpy(G1.astype(np.float32)).to(device)
    G2t = torch.from_numpy(G2.astype(np.float32)).to(device)

    N = G1t.shape[0]
    d1 = (G1t * G1t).sum(dim=1)
    d2 = (G2t * G2t).sum(dim=1)
    tr = float((d1 * d2).sum().item())

    frob2 = 0.0
    for i0 in range(0, N, block):
        i1 = min(N, i0 + block)
        K1b = G1t[i0:i1] @ G1t.T  # [B,N]
        K2b = G2t[i0:i1] @ G2t.T
        frob2 += float((K1b.square() * K2b.square()).sum().item())

    if frob2 <= 1e-20 or (not np.isfinite(frob2)) or (not np.isfinite(tr)):
        return float("nan")
    return float((tr * tr) / frob2)


# ----------------------------
# Hashing gate columns (unit patterns)
# ----------------------------

def _hash_bytes_64(b: bytes) -> np.uint64:
    h = hashlib.blake2b(b, digest_size=8).digest()
    return np.frombuffer(h, dtype=np.uint64)[0]


def hash_gate_columns(G_bool: np.ndarray, row_subset: Optional[np.ndarray] = None) -> np.ndarray:
    """
    G_bool: [N, width] bool
    row_subset: optional row indices to sketch the signature
    Returns: [width] uint64 hash per unit
    """
    if row_subset is not None:
        G_bool = G_bool[row_subset]

    packed = np.packbits(G_bool.T.astype(np.uint8), axis=1)  # [width, ceil(N/8)]
    width = packed.shape[0]
    out = np.empty((width,), dtype=np.uint64)
    for j in range(width):
        out[j] = _hash_bytes_64(packed[j].tobytes())
    return out


# ----------------------------
# Bundles induced by (pattern(j), pattern(k)) for W2 edges
# bundle_id(j,k) = h2[k] XOR (h1[j]*CONST)
# ----------------------------

CONST_MIX = np.uint64(0x9E3779B97F4A7C15)

def bundle_ids_matrix(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    # ids[j,k]
    return (h2[None, :] ^ (h1[:, None] * CONST_MIX)).astype(np.uint64)


def compute_bundle_mass_stats(W2: np.ndarray, ids_jk: np.ndarray) -> Dict[str, object]:
    """
    W2: [w2,w1] where W2[k,j] is edge j->k
    ids_jk: [w1,w2] where ids_jk[j,k] corresponds to that edge
    """
    w2, w1 = W2.shape
    assert ids_jk.shape == (w1, w2)

    edge_mass = np.abs(W2.reshape(-1)).astype(np.float64)  # [w2*w1]
    ids_flat = ids_jk.T.reshape(-1)                        # aligns with W2.reshape(-1) (k-major)

    uniq, inv = np.unique(ids_flat, return_inverse=True)   # inv: [E]
    bundle_mass = np.bincount(inv, weights=edge_mass).astype(np.float64)
    bundle_size = np.bincount(inv).astype(np.int64)

    total_mass = float(bundle_mass.sum() + 1e-12)
    mass_sorted = np.sort(bundle_mass)[::-1]
    top1_frac = float(mass_sorted[0] / total_mass) if mass_sorted.size else 0.0
    top10_frac = float(mass_sorted[:10].sum() / total_mass) if mass_sorted.size else 0.0

    eff_num_mass = float((bundle_mass.sum() ** 2) / (np.square(bundle_mass).sum() + 1e-12))
    num_bundles = int(uniq.size)

    # representative edges for top bundles
    topk = min(10, num_bundles)
    top_bundle_idx = np.argsort(bundle_mass)[::-1][:topk]
    rep_edge_flat = []
    for b in top_bundle_idx:
        loc = int(np.flatnonzero(inv == b)[0])
        rep_edge_flat.append(loc)

    return {
        "num_bundles": num_bundles,
        "eff_num_bundles_mass": eff_num_mass,
        "top1_mass_frac": top1_frac,
        "top10_mass_frac": top10_frac,
        "bundle_mass": bundle_mass,
        "bundle_size": bundle_size,
        "inv": inv,
        "rep_edge_flat_top": rep_edge_flat,
        "ids_flat": ids_flat,  # for stability on edge subsets
    }


def compute_velocity_coherence(dW2: np.ndarray, inv: np.ndarray, bundle_mass: np.ndarray) -> Dict[str, float]:
    dv = dW2.reshape(-1).astype(np.float64)
    global_std = float(np.std(dv) + 1e-12)

    counts = np.bincount(inv).astype(np.float64)
    s1 = np.bincount(inv, weights=dv).astype(np.float64)
    s2 = np.bincount(inv, weights=dv * dv).astype(np.float64)
    mean = s1 / np.maximum(counts, 1.0)
    var = s2 / np.maximum(counts, 1.0) - mean * mean
    var = np.maximum(var, 0.0)
    std_b = np.sqrt(var)

    w = bundle_mass.astype(np.float64)
    wavg = float((w * std_b).sum() / (w.sum() + 1e-12))
    return {
        "global_std_dv": global_std,
        "wavg_within_bundle_std_dv": wavg,
        "within_over_global": float(wavg / global_std),
    }


# ----------------------------
# Sparse NMI (safe when many clusters)
# ----------------------------

def sparse_nmi(labels_a: np.ndarray, labels_b: np.ndarray, eps: float = 1e-12) -> float:
    """
    labels_a, labels_b: 1D arrays length n (can be uint64 ids)
    Computes NMI = I(A;B)/sqrt(H(A)H(B)) using sparse joint counts.
    No A×B table.
    """
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    n = a.size
    if n == 0:
        return float("nan")

    a_uniq, a_inv = np.unique(a, return_inverse=True)
    b_uniq, b_inv = np.unique(b, return_inverse=True)

    a_counts = np.bincount(a_inv).astype(np.float64)
    b_counts = np.bincount(b_inv).astype(np.float64)

    pa = a_counts / n
    pb = b_counts / n

    Ha = entropy_from_probs(pa, eps=eps)
    Hb = entropy_from_probs(pb, eps=eps)
    if Ha <= eps or Hb <= eps:
        return 0.0

    # sparse joint via unique pairs of (a_inv, b_inv)
    pair_dtype = np.dtype([("ai", np.int64), ("bi", np.int64)])
    pairs = np.empty(n, dtype=pair_dtype)
    pairs["ai"] = a_inv.astype(np.int64)
    pairs["bi"] = b_inv.astype(np.int64)
    uniq_pairs, joint_counts = np.unique(pairs, return_counts=True)

    pij = joint_counts.astype(np.float64) / n
    pi = pa[uniq_pairs["ai"]]
    pj = pb[uniq_pairs["bi"]]

    # I = sum pij log(pij/(pi pj))
    ratio = pij / np.clip(pi * pj, eps, None)
    I = float(np.sum(pij * np.log(np.clip(ratio, eps, None))))

    return float(I / math.sqrt(max(Ha * Hb, eps)))


# ----------------------------
# Gate locking (within vs cross class Hamming on a subset)
# ----------------------------

def sample_gate_hamming(Gcat: np.ndarray, y: np.ndarray, p: int, per_class: int = 32, pairs_per_class: int = 64,
                        rng: Optional[np.random.Generator] = None) -> Dict[str, float]:
    if rng is None:
        rng = np.random.default_rng(0)

    N, d = Gcat.shape
    within_vals = []
    for c in range(p):
        idx = np.flatnonzero(y == c)
        if idx.size < 2:
            continue
        take = idx if idx.size <= per_class else rng.choice(idx, size=per_class, replace=False)
        for _ in range(pairs_per_class):
            i1, i2 = rng.choice(take, size=2, replace=False)
            within_vals.append(np.mean(Gcat[i1] != Gcat[i2]))
    within = float(np.mean(within_vals)) if within_vals else float("nan")

    cross_vals = []
    tries = 0
    while len(cross_vals) < p * pairs_per_class and tries < 10 * p * pairs_per_class:
        i1 = rng.integers(0, N)
        i2 = rng.integers(0, N)
        tries += 1
        if y[i1] == y[i2]:
            continue
        cross_vals.append(np.mean(Gcat[i1] != Gcat[i2]))
    cross = float(np.mean(cross_vals)) if cross_vals else float("nan")

    return {"within_class_hamming": within, "cross_class_hamming": cross}


# ----------------------------
# Top-bundle geometry (full dataset): entropy, diagonal PR, FFT PR
# ----------------------------

def top_bundle_geometry(p: int,
                        g1_full: np.ndarray, g2_full: np.ndarray,
                        y_full: np.ndarray,
                        rep_edges_flat: List[int],
                        width: int) -> Dict[str, float]:
    N = y_full.shape[0]

    supp_fracs = []
    ent_norms = []
    eff_diag_norms = []
    fft_eff_norms = []

    for loc in rep_edges_flat:
        k = loc // width
        j = loc % width
        supp = np.logical_and(g1_full[:, j], g2_full[:, k])
        ssz = int(supp.sum())
        supp_fracs.append(ssz / N)

        cnt = np.bincount(y_full[supp], minlength=p).astype(np.float64)
        prob = cnt / (cnt.sum() + 1e-12)
        ent = entropy_from_probs(prob)
        ent_norms.append(ent / math.log(p + 1e-12))

        eff_diag = effective_rank_from_energy(cnt)
        eff_diag_norms.append(eff_diag / p)

        M = supp.reshape(p, p).astype(np.float64)
        F2 = np.fft.fft2(M)
        E = (np.abs(F2) ** 2).astype(np.float64)
        eff_fft = effective_rank_from_energy(E.reshape(-1))
        fft_eff_norms.append(eff_fft / (p * p))

    def safe_mean(x): return float(np.mean(x)) if len(x) else float("nan")

    return {
        "top_support_frac_mean": safe_mean(supp_fracs),
        "top_label_entropy_norm_mean": safe_mean(ent_norms),
        "top_eff_diagonals_norm_mean": safe_mean(eff_diag_norms),
        "top_fft_eff_rank_norm_mean": safe_mean(fft_eff_norms),
    }


# ----------------------------
# Plotting
# ----------------------------

def save_plots(log: Dict[str, list], out_dir: str) -> None:
    ensure_dir(out_dir)
    step = np.array(log["step"], dtype=np.int64)

    fig = plt.figure(figsize=(16, 11))

    ax = fig.add_subplot(3, 3, 1)
    ax.plot(step, log["train_acc"], label="train acc")
    ax.plot(step, log["test_acc"], label="test acc")
    ax.set_title("Accuracy")
    ax.set_xlabel("step")
    ax.set_ylim(0, 1.02)
    ax.legend()

    ax = fig.add_subplot(3, 3, 2)
    ax.plot(step, log["train_loss"], label="train loss")
    ax.plot(step, log["test_loss"], label="test loss")
    ax.set_title("Loss")
    ax.set_xlabel("step")
    ax.legend()

    ax = fig.add_subplot(3, 3, 3)
    ax.plot(step, log["rk_eff_gate_kernel"], label="rk_eff gate kernel")
    ax.set_title("Effective rank of gate kernel")
    ax.set_xlabel("step")
    ax.legend()

    ax = fig.add_subplot(3, 3, 4)
    ax.plot(step, log["num_bundles_exact"], label="# bundles (exact)")
    ax.plot(step, log["num_bundles_sketch"], label="# bundles (sketch)")
    ax.set_title("Bundle count / condensation")
    ax.set_xlabel("step")
    ax.legend()

    ax = fig.add_subplot(3, 3, 5)
    ax.plot(step, log["alive1"], label="alive frac layer1")
    ax.plot(step, log["alive2"], label="alive frac layer2")
    ax.set_title("Gate saturation / alive units")
    ax.set_xlabel("step")
    ax.set_ylim(0, 1.02)
    ax.legend()

    ax = fig.add_subplot(3, 3, 6)
    ax.plot(step, log["top1_mass_frac_exact"], label="top1 mass (exact)")
    ax.plot(step, log["top10_mass_frac_exact"], label="top10 mass (exact)")
    ax.plot(step, log["top1_mass_frac_sketch"], label="top1 mass (sketch)", linestyle="--")
    ax.plot(step, log["top10_mass_frac_sketch"], label="top10 mass (sketch)", linestyle="--")
    ax.set_title("Bundle mass concentration")
    ax.set_xlabel("step")
    ax.set_ylim(0, 1.02)
    ax.legend()

    ax = fig.add_subplot(3, 3, 7)
    ax.plot(step, log["within_over_global_exact"], label="within/global std(ΔW2) exact")
    ax.plot(step, log["within_over_global_sketch"], label="within/global std(ΔW2) sketch", linestyle="--")
    ax.set_title("Co-valuation via ΔW2 coherence")
    ax.set_xlabel("step")
    ax.legend()

    ax = fig.add_subplot(3, 3, 8)
    ax.plot(step, log["bundle_persist_exact"], label="persist exact")
    ax.plot(step, log["bundle_nmi_exact"], label="NMI exact")
    ax.plot(step, log["bundle_persist_sketch"], label="persist sketch", linestyle="--")
    ax.plot(step, log["bundle_nmi_sketch"], label="NMI sketch", linestyle="--")
    ax.set_title("Bundle stability")
    ax.set_xlabel("step")
    ax.set_ylim(0, 1.02)
    ax.legend()

    ax = fig.add_subplot(3, 3, 9)
    ax.plot(step, log["top_label_entropy_norm_mean"], label="top bundle label entropy (norm)")
    ax.plot(step, log["top_eff_diagonals_norm_mean"], label="eff diagonals / p")
    ax.plot(step, log["top_fft_eff_rank_norm_mean"], label="FFT eff rank / (p^2)")
    ax.set_title("Top-bundle geometry (mod-add structure)")
    ax.set_xlabel("step")
    ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "summary.png"), dpi=180)
    plt.close(fig)


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--train-frac", type=float, default=0.5)

    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.98)

    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--train-print-every", type=int, default=0, help="print minibatch progress every k steps (0 disables)")
    ap.add_argument("--rk-block", type=int, default=512)

    ap.add_argument("--gate-batch", type=int, default=16384, help="subset size for gate metrics (clipped to N)")
    ap.add_argument("--gate-seed", type=int, default=0)
    ap.add_argument("--sketch-rows", type=int, default=2048, help="rows used for sketch hashing (<= gate-batch)")

    ap.add_argument("--topk-geometry", type=int, default=5)
    ap.add_argument("--stability-edges", type=int, default=100000, help="edges sampled for stability metrics")

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="results_modadd_bundles_v2")

    args = ap.parse_args()
    ensure_dir(args.out_dir)
    set_seed(args.seed)

    device = args.device
    data = make_modadd_dataset(args.p, args.train_frac, args.seed, device)
    N = data.x.shape[0]
    in_dim = data.x.shape[1]
    width = args.width

    model = GatedMLP(in_dim=in_dim, width=width, out_dim=args.p).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
    )

    # Fixed gate subset
    g = torch.Generator(device="cpu")
    g.manual_seed(args.gate_seed)
    perm = torch.randperm(N, generator=g)
    gate_batch = min(args.gate_batch, N)
    gate_idx = perm[:gate_batch].to(device)

    sketch_rows = min(args.sketch_rows, gate_batch)
    rng_sk = np.random.default_rng(args.gate_seed + 123)
    sketch_row_subset = np.sort(rng_sk.choice(gate_batch, size=sketch_rows, replace=False))

    # Stability edges (flattened W2 index)
    num_edges = width * width
    stab_n = min(args.stability_edges, num_edges)
    rng_st = np.random.default_rng(args.seed + 999)
    stab_edges = np.sort(rng_st.choice(num_edges, size=stab_n, replace=False)).astype(np.int64)

    log: Dict[str, list] = {k: [] for k in [
        "step",
        "train_loss", "test_loss", "train_acc", "test_acc",
        "rk_eff_gate_kernel",
        "alive1", "alive2",
        "unique_units1_exact", "unique_units2_exact",
        "unique_units1_sketch", "unique_units2_sketch",
        "num_bundles_exact", "eff_num_bundles_mass_exact", "top1_mass_frac_exact", "top10_mass_frac_exact",
        "num_bundles_sketch", "eff_num_bundles_mass_sketch", "top1_mass_frac_sketch", "top10_mass_frac_sketch",
        "within_over_global_exact", "within_over_global_sketch",
        "bundle_persist_exact", "bundle_nmi_exact",
        "bundle_persist_sketch", "bundle_nmi_sketch",
        "within_class_hamming", "cross_class_hamming",
        "top_support_frac_mean", "top_label_entropy_norm_mean",
        "top_eff_diagonals_norm_mean", "top_fft_eff_rank_norm_mean",
    ]}

    prev_W2 = None
    prev_ids_exact_edges = None
    prev_ids_sk_edges = None

    t0 = time.time()
    last_print = time.time()

    for step in range(1, args.steps + 1):
        # minibatch from train indices
        ridx = torch.randint(low=0, high=data.idx_train.numel(), size=(args.batch_size,), device=device)
        batch_idx = data.idx_train[ridx]
        xb = data.x[batch_idx]
        yb = data.y[batch_idx]

        model.train()
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if args.train_print_every and (step % args.train_print_every == 0):
            now = time.time()
            dt = now - last_print
            last_print = now
            print(f"[train step {step:7d}] loss={loss.item():.4f} ({dt:.2f}s since last)")

        if step % args.eval_every != 0 and step != 1:
            continue

        # ----- Evaluation block -----
        tr_loss, tr_acc = eval_loss_acc(model, data.x, data.y, data.idx_train)
        te_loss, te_acc = eval_loss_acc(model, data.x, data.y, data.idx_test)

        # Gate batch
        model.eval()
        with torch.no_grad():
            _, g1_t, g2_t = model(data.x[gate_idx], record_gates=True)
        g1 = g1_t.detach().cpu().numpy().astype(np.bool_)
        g2 = g2_t.detach().cpu().numpy().astype(np.bool_)
        y_gate = data.y[gate_idx].detach().cpu().numpy().astype(np.int64)

        sat1 = gate_saturation_stats(g1)
        sat2 = gate_saturation_stats(g2)

        Gcat = np.concatenate([g1, g2], axis=1)
        ham = sample_gate_hamming(Gcat, y_gate, p=args.p, rng=np.random.default_rng(args.seed + step))

        rk_eff = gate_kernel_effective_rank(g1, g2, block=args.rk_block, device=device)

        # Unit hashes (exact + sketch)
        h1_exact = hash_gate_columns(g1, row_subset=None)
        h2_exact = hash_gate_columns(g2, row_subset=None)
        h1_sk = hash_gate_columns(g1, row_subset=sketch_row_subset)
        h2_sk = hash_gate_columns(g2, row_subset=sketch_row_subset)

        uniq_u1_exact = int(np.unique(h1_exact).size)
        uniq_u2_exact = int(np.unique(h2_exact).size)
        uniq_u1_sk = int(np.unique(h1_sk).size)
        uniq_u2_sk = int(np.unique(h2_sk).size)

        # Bundle ids and W2 stats
        ids_exact = bundle_ids_matrix(h1_exact, h2_exact)  # [w,w] (j,k)
        ids_sk = bundle_ids_matrix(h1_sk, h2_sk)

        W2_now = model.lin2.weight.detach().cpu().float().numpy()  # [w,w]
        stats_exact = compute_bundle_mass_stats(W2_now, ids_exact)
        stats_sk = compute_bundle_mass_stats(W2_now, ids_sk)

        if prev_W2 is None:
            dW2 = np.zeros_like(W2_now)
        else:
            dW2 = W2_now - prev_W2

        dv_exact = compute_velocity_coherence(dW2, stats_exact["inv"], stats_exact["bundle_mass"])
        dv_sk = compute_velocity_coherence(dW2, stats_sk["inv"], stats_sk["bundle_mass"])

        # Stability on sampled edges (using ids_flat and sparse NMI)
        ids_exact_edges = stats_exact["ids_flat"][stab_edges]
        ids_sk_edges = stats_sk["ids_flat"][stab_edges]

        if prev_ids_exact_edges is None:
            persist_exact = float("nan")
            nmi_exact = float("nan")
            persist_sk = float("nan")
            nmi_sk = float("nan")
        else:
            persist_exact = float(np.mean(ids_exact_edges == prev_ids_exact_edges))
            persist_sk = float(np.mean(ids_sk_edges == prev_ids_sk_edges))
            nmi_exact = sparse_nmi(prev_ids_exact_edges, ids_exact_edges)
            nmi_sk = sparse_nmi(prev_ids_sk_edges, ids_sk_edges)

        # Top bundle geometry uses FULL dataset gates (p^2 only; cheap)
        rep_edges = stats_exact["rep_edge_flat_top"][:max(1, args.topk_geometry)]
        with torch.no_grad():
            _, g1_full_t, g2_full_t = model(data.x, record_gates=True)
        g1_full = g1_full_t.detach().cpu().numpy().astype(np.bool_)
        g2_full = g2_full_t.detach().cpu().numpy().astype(np.bool_)
        y_full = data.y.detach().cpu().numpy().astype(np.int64)

        geom = top_bundle_geometry(args.p, g1_full, g2_full, y_full, rep_edges, width)

        # Log
        log["step"].append(step)
        log["train_loss"].append(tr_loss)
        log["test_loss"].append(te_loss)
        log["train_acc"].append(tr_acc)
        log["test_acc"].append(te_acc)

        log["rk_eff_gate_kernel"].append(rk_eff)

        log["alive1"].append(sat1["alive_frac"])
        log["alive2"].append(sat2["alive_frac"])

        log["unique_units1_exact"].append(uniq_u1_exact)
        log["unique_units2_exact"].append(uniq_u2_exact)
        log["unique_units1_sketch"].append(uniq_u1_sk)
        log["unique_units2_sketch"].append(uniq_u2_sk)

        log["num_bundles_exact"].append(stats_exact["num_bundles"])
        log["eff_num_bundles_mass_exact"].append(stats_exact["eff_num_bundles_mass"])
        log["top1_mass_frac_exact"].append(stats_exact["top1_mass_frac"])
        log["top10_mass_frac_exact"].append(stats_exact["top10_mass_frac"])

        log["num_bundles_sketch"].append(stats_sk["num_bundles"])
        log["eff_num_bundles_mass_sketch"].append(stats_sk["eff_num_bundles_mass"])
        log["top1_mass_frac_sketch"].append(stats_sk["top1_mass_frac"])
        log["top10_mass_frac_sketch"].append(stats_sk["top10_mass_frac"])

        log["within_over_global_exact"].append(dv_exact["within_over_global"])
        log["within_over_global_sketch"].append(dv_sk["within_over_global"])

        log["bundle_persist_exact"].append(persist_exact)
        log["bundle_nmi_exact"].append(nmi_exact)
        log["bundle_persist_sketch"].append(persist_sk)
        log["bundle_nmi_sketch"].append(nmi_sk)

        log["within_class_hamming"].append(ham["within_class_hamming"])
        log["cross_class_hamming"].append(ham["cross_class_hamming"])

        log["top_support_frac_mean"].append(geom["top_support_frac_mean"])
        log["top_label_entropy_norm_mean"].append(geom["top_label_entropy_norm_mean"])
        log["top_eff_diagonals_norm_mean"].append(geom["top_eff_diagonals_norm_mean"])
        log["top_fft_eff_rank_norm_mean"].append(geom["top_fft_eff_rank_norm_mean"])

        # Save
        payload = {"cfg": vars(args), "log": log, "elapsed_sec": time.time() - t0}
        with open(os.path.join(args.out_dir, "log.json"), "w") as f:
            json.dump(payload, f)
        save_plots(log, args.out_dir)

        # Update prev
        prev_W2 = W2_now.copy()
        prev_ids_exact_edges = ids_exact_edges.copy()
        prev_ids_sk_edges = ids_sk_edges.copy()

        print(
            f"[step {step:7d}] "
            f"tr_acc={tr_acc:.4f} te_acc={te_acc:.4f} "
            f"rk={rk_eff:.3g} "
            f"bundles={stats_exact['num_bundles']} "
            f"alive=({sat1['alive_frac']:.2f},{sat2['alive_frac']:.2f}) "
            f"top1mass={stats_exact['top1_mass_frac']:.3f} "
            f"ΔW2coh={dv_exact['within_over_global']:.3f} "
            f"persist={persist_exact if np.isfinite(persist_exact) else float('nan'):.3f} "
            f"nmi={nmi_exact if np.isfinite(nmi_exact) else float('nan'):.3f}"
        )

    print(f"Done. Wrote results to: {args.out_dir}")


if __name__ == "__main__":
    main()
