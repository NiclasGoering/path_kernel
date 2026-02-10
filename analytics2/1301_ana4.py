#!/usr/bin/env python3
"""
grokking_mechanism_metrics_gates_and_paths.py

Purpose
-------
This script replaces the fragile "fused edge / percolation" diagnostics with
metrics that directly test the "gates collapse / representation becomes class-structured"
mechanism, while avoiding the constant-bit confound.

It computes, per checkpoint:
(1) Contribution distribution divergence (JS + class entropy) over path bank
(2) Gate similarity separation: S_in, S_out, ΔS (weighted-Hamming, informative-bit masked)
    - full gate vector + per-layer
(3) Mutual information I(G;Y) using 64-bit simhash of gate states
    - full + per-layer
(4) Gate-only prototype classifier accuracy + prototype match (informative-bit masked)
    - full + per-layer
(5) Path support/energy diagnostics over fixed path bank:
    - Unweighted support hist heatmap
    - Energy-weighted support hist heatmap
    - Energy-weighted surprisal-u hist heatmap
    - E_low/E_mid/E_high energy fractions (bottom/middle/top support-quantiles)
    - W_sparse_frac, W_dense_frac (weight-energy in bottom/top support-quantiles)

Key corrections vs your previous gate plots
------------------------------------------
- Gate similarity uses *informative-bit weighting*:
    mask bits with p_j in (pmin,pmax) and weight by var/entropy
  This prevents constant bits from making everything look "collapsed".
- Gate-only prototype classifier is deterministic, tie-stable, and uses weighted-Hamming.
- Optional label-permutation sanity check to detect leakage/bugs in MI / gate-only acc.

Assumes your project provides:
  from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
  from src.models.mlp import MLPConfig, ReLUMLP

Outputs
-------
Under <base_dir>/analysis/grokking_mechanism_metrics/ :
  - timeseries_js_entropy.png
  - timeseries_gate_similarity.png
  - timeseries_mutual_info.png
  - timeseries_gate_only_and_proto.png
  - timeseries_support_energy_fractions.png
  - heatmap_support_unweighted.png
  - heatmap_support_energy.png
  - heatmap_u_energy.png
  - stats.npz

Notes
-----
- A01 (N,P) float16 0/1 can be large. For p=97 train_fraction=0.5 N~4704.
  With P_bank=524288, A01 is ~5GB on GPU (OK on H100 80GB).
- JS computation requires per-sample denom = sum_gamma |w_gamma| A[i,gamma].
  This is done in blocks to avoid huge temporary tensors.

"""

from __future__ import annotations

import bisect
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# === BOILERPLATE: ensure project root is in path ===
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP


# ----------------------------
# Perf knobs
# ----------------------------

def enable_fast_gpu():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


# ----------------------------
# Model / checkpoint utilities
# ----------------------------

def _build_model_from_cfg(cfg: dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    model_cfg = cfg.get("model", {})
    width = int(model_cfg.get("width", 256))
    depth = int(model_cfg.get("depth", 3))
    bias = bool(model_cfg.get("bias", True))
    mlp_cfg = MLPConfig(d_in=d_in, d_out=d_out, width=width, depth=depth, bias=bias)
    return ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)


def load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    if isinstance(state, dict):
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def get_linear_layers(model: torch.nn.Module) -> Tuple[List[torch.nn.Linear], List[str]]:
    linears: List[torch.nn.Linear] = []
    names: List[str] = []

    if hasattr(model, "hidden"):
        hid = getattr(model, "hidden")
        if isinstance(hid, (torch.nn.ModuleList, list, tuple)):
            for i, layer in enumerate(hid):
                if isinstance(layer, torch.nn.Linear):
                    linears.append(layer)
                    names.append(f"hidden[{i}]")

    for out_name in ["out", "output", "readout", "final", "fc_out", "classifier"]:
        if hasattr(model, out_name) and isinstance(getattr(model, out_name), torch.nn.Linear):
            linears.append(getattr(model, out_name))
            names.append(out_name)
            break

    if len(linears) == 0:
        for name, m in model.named_modules():
            if isinstance(m, torch.nn.Linear):
                linears.append(m)
                names.append(name)

    if len(linears) < 2:
        raise RuntimeError("Could not locate enough Linear layers (need >= 2 including output).")

    return linears, names


def nearest_metric_value(metrics: List[Tuple[int, float]], epoch: int) -> float:
    if not metrics:
        return float("nan")
    epochs = [e for e, _ in metrics]
    idx = bisect.bisect_left(epochs, epoch)
    if idx == 0:
        return metrics[0][1]
    if idx >= len(metrics):
        return metrics[-1][1]
    e0, v0 = metrics[idx - 1]
    e1, v1 = metrics[idx]
    return v0 if abs(epoch - e0) <= abs(epoch - e1) else v1


def _load_metrics(metrics_path: Path) -> List[Tuple[int, float]]:
    rows = []
    with metrics_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                epoch = int(round(float(row.get("epoch", "nan"))))
                test_acc = float(row.get("test_acc", "nan"))
            except ValueError:
                continue
            if math.isnan(test_acc):
                continue
            rows.append((epoch, test_acc))
    rows.sort(key=lambda x: x[0])
    return rows


# ----------------------------
# Gate capture
# ----------------------------

@torch.no_grad()
def capture_gates_full_dataset(model: ReLUMLP, loader: DataLoader, device: torch.device) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """
    Returns:
      G_list: list over hidden layers ℓ=1..L of gate matrices (N × d_ℓ) bool on GPU
      y_all:  (N,) long on GPU
    """
    model.eval()
    g_list_accum: Optional[List[List[torch.Tensor]]] = None
    ys = []
    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.long)
        _, gates, _, _ = model.forward_with_aux(x)

        gates_bool = []
        for g in gates:
            if g.dtype == torch.bool:
                gates_bool.append(g)
            else:
                gates_bool.append(g > 0.5)

        if g_list_accum is None:
            g_list_accum = [[] for _ in range(len(gates_bool))]

        for l in range(len(gates_bool)):
            g_list_accum[l].append(gates_bool[l].contiguous())

        ys.append(y)

    assert g_list_accum is not None
    G_list = [torch.cat(chunks, dim=0).contiguous() for chunks in g_list_accum]
    y_all = torch.cat(ys, dim=0).contiguous()
    return G_list, y_all


# ----------------------------
# Fixed path bank + A01
# ----------------------------

@dataclass
class GatePathBank:
    idx_h: List[torch.Tensor]  # L tensors each (P,)


def sample_gate_paths(P: int, hidden_dims: List[int], device: torch.device, gen: Optional[torch.Generator] = None) -> GatePathBank:
    if gen is None:
        idx_h = [torch.randint(0, d, (P,), device=device) for d in hidden_dims]
    else:
        idx_h = [torch.randint(0, d, (P,), device=device, generator=gen) for d in hidden_dims]
    return GatePathBank(idx_h=idx_h)


@torch.no_grad()
def estimate_support_on_probe(
    G_list: List[torch.Tensor],
    bank: GatePathBank,
    probe_idx: torch.Tensor,
    block_B: int = 8192,
) -> torch.Tensor:
    """
    Cheap support estimate using only probe rows.
    Returns counts on probe: (P,)
    """
    Gp = [g.index_select(0, probe_idx) for g in G_list]  # each (Nprobe, d_l)
    P = int(bank.idx_h[0].shape[0])
    out = torch.empty((P,), device=G_list[0].device, dtype=torch.float32)

    for s in range(0, P, block_B):
        e = min(P, s + block_B)
        A = Gp[0].index_select(1, bank.idx_h[0][s:e]).clone()
        for l in range(1, len(Gp)):
            A &= Gp[l].index_select(1, bank.idx_h[l][s:e])
        out[s:e] = A.sum(dim=0).to(torch.float32)
    return out


def build_fixed_bank_fast(
    hidden_dims: List[int],
    G_list: List[torch.Tensor],
    device: torch.device,
    P: int,
    probe_idx: torch.Tensor,
    min_support_frac: float,
    max_support_frac: float,
    oversample: int = 3,
    max_rounds: int = 30,
    block_probe: int = 8192,
    seed: int = 0,
) -> GatePathBank:
    """
    Build a fixed bank once:
      sample oversample*P candidates, keep those with probe-support within [min,max],
      repeat until you fill P. Fallback fills remainder uniformly.

    NOTE: This bank is fixed across epochs so path indices are comparable over time.
    """
    Np = int(probe_idx.numel())
    lo = min_support_frac * Np
    hi = max_support_frac * Np

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    kept: List[List[torch.Tensor]] = [[] for _ in hidden_dims]
    need = P

    for _ in range(max_rounds):
        m = oversample * need
        cand = sample_gate_paths(m, hidden_dims, device, gen=gen)
        supp = estimate_support_on_probe(G_list, cand, probe_idx, block_B=block_probe)
        mask = (supp >= lo) & (supp <= hi)
        k = int(mask.sum().item())
        if k > 0:
            take = min(k, need)
            idx = torch.nonzero(mask, as_tuple=False).squeeze(1)[:take]
            for l in range(len(hidden_dims)):
                kept[l].append(cand.idx_h[l].index_select(0, idx))
            need -= take
            if need == 0:
                break

    if need > 0:
        cand = sample_gate_paths(need, hidden_dims, device, gen=gen)
        for l in range(len(hidden_dims)):
            kept[l].append(cand.idx_h[l])

    idx_h = [torch.cat(kept[l], dim=0).contiguous() for l in range(len(hidden_dims))]
    return GatePathBank(idx_h=idx_h)


@torch.no_grad()
def build_A01_for_bank(
    G_list: List[torch.Tensor],
    bank: GatePathBank,
    block_B: int = 8192,
) -> torch.Tensor:
    """
    Returns A01: (N,P) float16 0/1 for the fixed bank.
    """
    N = int(G_list[0].shape[0])
    P = int(bank.idx_h[0].shape[0])
    A01 = torch.empty((N, P), device=G_list[0].device, dtype=torch.float16)

    for s in range(0, P, block_B):
        e = min(P, s + block_B)
        A = G_list[0].index_select(1, bank.idx_h[0][s:e]).clone()
        for l in range(1, len(G_list)):
            A &= G_list[l].index_select(1, bank.idx_h[l][s:e])
        A01[:, s:e] = A.to(torch.float16)
    return A01.contiguous()


# ----------------------------
# Gate-path weights
# ----------------------------

def gatepath_weights(
    linears: List[torch.nn.Linear],
    bank: GatePathBank,
    use_endpoint_norms: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Gate-path weight WITHOUT explicit input/output indices.

    linears = [W1, W2, ..., W_L, Wout]
    bank.idx_h = [i1, i2, ..., iL]

    Default:
      w = ||W1[i1,:]||_2 * Π_{l=2..L} W_l[i_l, i_{l-1}] * ||Wout[:, iL]||_2
    """
    L = len(bank.idx_h)
    P = int(bank.idx_h[0].shape[0])
    device = bank.idx_h[0].device

    w = torch.ones((P,), device=device, dtype=torch.float32)

    if use_endpoint_norms:
        W1 = linears[0].weight  # (h1, in)
        row_norms = torch.norm(W1, p=2, dim=1).to(torch.float32)
        w = w * (row_norms.index_select(0, bank.idx_h[0]) + eps)

    for l in range(1, L):
        W = linears[l].weight  # (h_{l+1}, h_l)
        w = w * W[bank.idx_h[l], bank.idx_h[l - 1]].to(torch.float32)

    if use_endpoint_norms:
        Wout = linears[L].weight  # (out, hL)
        col_norms = torch.norm(Wout, p=2, dim=0).to(torch.float32)
        w = w * (col_norms.index_select(0, bank.idx_h[-1]) + eps)

    return w


# ----------------------------
# Gate similarity: informative-bit weights + weighted Hamming
# ----------------------------

@torch.no_grad()
def gate_bit_weights(G_bool: torch.Tensor, pmin=0.1, pmax=0.9, mode="var", eps=1e-8):
    """
    G_bool: (N,D) bool
    Returns:
      mask: (D,) bool   informative bits
      w:    (D,) float  weights over informative bits (sum to 1 over mask)
      p:    (D,) float  marginal activation probs
      frac_informative: float
    """
    p = G_bool.float().mean(dim=0)  # (D,)
    mask = (p > pmin) & (p < pmax)

    if mode == "var":
        w = (p * (1 - p)).clamp(min=eps)
    elif mode == "entropy":
        w = -(p * (p + eps).log() + (1 - p) * (1 - p + eps).log())
        w = w.clamp(min=eps)
    else:
        raise ValueError("mode must be 'var' or 'entropy'")

    w = w * mask.float()
    Z = w.sum() + eps
    w = w / Z
    frac_inf = float(mask.float().mean().item())
    return mask, w, p, frac_inf


@torch.no_grad()
def weighted_hamming_similarity(G_bool: torch.Tensor, i: torch.Tensor, j: torch.Tensor, w: torch.Tensor):
    """
    G_bool: (N,D) bool
    i,j: (M,) long indices
    w: (D,) float weights summing to 1 (zeros allowed)
    Returns: (M,) float similarity in [0,1]
    """
    xor = (G_bool[i] ^ G_bool[j]).float()     # (M,D)
    dist = (xor * w).sum(dim=1)              # weighted fraction differing
    return 1.0 - dist


def make_fixed_pairs(y_cpu: np.ndarray, num_pairs: int, seed: int) -> Dict[str, np.ndarray]:
    """
    Create fixed within-class and between-class index pairs, reused across epochs.
    y_cpu: (N,)
    Returns dict with keys: in_i,in_j,out_i,out_j (int64 arrays)
    """
    rng = np.random.default_rng(seed)
    N = y_cpu.shape[0]
    classes = np.unique(y_cpu)
    by_class = {c: np.where(y_cpu == c)[0] for c in classes}
    # filter classes with at least 2
    classes2 = np.array([c for c in classes if by_class[c].shape[0] >= 2], dtype=y_cpu.dtype)
    if classes2.size == 0:
        raise RuntimeError("No class has >=2 samples; cannot form within-class pairs.")

    in_i = np.empty((num_pairs,), dtype=np.int64)
    in_j = np.empty((num_pairs,), dtype=np.int64)
    out_i = np.empty((num_pairs,), dtype=np.int64)
    out_j = np.empty((num_pairs,), dtype=np.int64)

    # within-class: sample class then 2 indices from that class
    c_in = rng.choice(classes2, size=num_pairs, replace=True)
    for k, c in enumerate(c_in.tolist()):
        idx = by_class[c]
        a, b = rng.choice(idx, size=2, replace=False)
        in_i[k] = a
        in_j[k] = b

    # between-class: sample two different classes then one index from each
    # (this avoids slow rejection sampling)
    c1 = rng.choice(classes, size=num_pairs, replace=True)
    c2 = rng.choice(classes, size=num_pairs, replace=True)
    eq = (c2 == c1)
    # fix equal by shifting in the unique list
    if np.any(eq):
        # map class values to indices
        class_to_pos = {c: i for i, c in enumerate(classes.tolist())}
        pos = np.vectorize(class_to_pos.get)(c1[eq])
        c2[eq] = classes[(pos + 1) % classes.size]

    for k in range(num_pairs):
        a = rng.choice(by_class[c1[k]])
        b = rng.choice(by_class[c2[k]])
        out_i[k] = a
        out_j[k] = b

    return {"in_i": in_i, "in_j": in_j, "out_i": out_i, "out_j": out_j}


@torch.no_grad()
def gate_similarity_metrics(
    G_bool: torch.Tensor,          # (N,D) bool
    pairs: Dict[str, np.ndarray],  # fixed pairs
    pmin: float,
    pmax: float,
    weight_mode: str = "var",
    batch_pairs: int = 200_000,
) -> Dict[str, float]:
    """
    Returns:
      S_in, S_out, ΔS, frac_informative
    """
    device = G_bool.device
    mask, w, _, frac_inf = gate_bit_weights(G_bool, pmin=pmin, pmax=pmax, mode=weight_mode)

    # If nothing is informative, fall back to uniform weights (still deterministic)
    if float(mask.float().sum().item()) < 1.0:
        D = G_bool.shape[1]
        w = torch.full((D,), 1.0 / float(D), device=device, dtype=torch.float32)

    in_i = torch.from_numpy(pairs["in_i"]).to(device=device, dtype=torch.long)
    in_j = torch.from_numpy(pairs["in_j"]).to(device=device, dtype=torch.long)
    out_i = torch.from_numpy(pairs["out_i"]).to(device=device, dtype=torch.long)
    out_j = torch.from_numpy(pairs["out_j"]).to(device=device, dtype=torch.long)

    def mean_sim(ii: torch.Tensor, jj: torch.Tensor) -> float:
        tot = 0.0
        cnt = 0
        for s in range(0, ii.numel(), batch_pairs):
            e = min(ii.numel(), s + batch_pairs)
            sim = weighted_hamming_similarity(G_bool, ii[s:e], jj[s:e], w)
            tot += float(sim.sum().item())
            cnt += int(sim.numel())
        return tot / max(1, cnt)

    S_in = mean_sim(in_i, in_j)
    S_out = mean_sim(out_i, out_j)
    return {
        "S_in": float(S_in),
        "S_out": float(S_out),
        "DeltaS": float(S_in - S_out),
        "frac_informative": float(frac_inf),
    }


# ----------------------------
# Gate prototypes + gate-only classifier (fast weighted-Hamming)
# ----------------------------

@torch.no_grad()
def prototypes_majority(G_bool: torch.Tensor, y: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    G_bool: (N,D) bool
    returns prototypes: (C,D) bool (majority vote)
    """
    device = G_bool.device
    C = num_classes
    N, D = G_bool.shape
    protos = torch.zeros((C, D), device=device, dtype=torch.bool)
    for c in range(C):
        idx = (y == c).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        protos[c] = (G_bool[idx].float().mean(dim=0) >= 0.5)
    return protos


@torch.no_grad()
def gate_only_metrics(
    G_bool: torch.Tensor,  # (N,D) bool
    y: torch.Tensor,       # (N,)
    num_classes: int,
    pmin: float,
    pmax: float,
    weight_mode: str = "var",
    tie_eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Informative-bit masked + weighted-Hamming nearest-prototype classifier.
    Uses an O(N*C*D) formulation WITHOUT (N,C,D) broadcast:
      XOR(G,P) = G + P - 2GP   for bits in {0,1}
      dist = (G@w) + (P@w) - 2*( (G*w) @ P^T )
    """
    device = G_bool.device
    N, D = G_bool.shape

    mask, wbits, _, frac_inf = gate_bit_weights(G_bool, pmin=pmin, pmax=pmax, mode=weight_mode)

    if float(mask.float().sum().item()) < 1.0:
        # fallback
        wbits = torch.full((D,), 1.0 / float(D), device=device, dtype=torch.float32)
        mask = torch.ones((D,), device=device, dtype=torch.bool)
        frac_inf = 1.0

    Gm = G_bool[:, mask]                       # (N,Dm)
    w = wbits[mask].to(torch.float32)          # (Dm,)
    # renormalize weights over mask
    w = w / (w.sum() + 1e-8)

    protos = prototypes_majority(Gm, y, num_classes)  # (C,Dm) bool
    Gf = Gm.float()
    Pf = protos.float()

    # dist_{i,c} = sum_j w_j XOR(G_ij, P_cj)
    a = (Gf @ w)                               # (N,)
    b = (Pf @ w)                               # (C,)
    Gw = Gf * w[None, :]                       # (N,Dm)
    cross = Gw @ Pf.t()                        # (N,C) = sum_j w_j G_ij P_cj
    dist = a[:, None] + b[None, :] - 2.0 * cross

    # deterministic tie-breaker
    C = dist.shape[1]
    dist = dist + (torch.arange(C, device=device).float() * tie_eps)[None, :]

    yhat = dist.argmin(dim=1)
    acc = float((yhat == y).float().mean().item())

    # prototype match (weighted similarity to true-class prototype)
    dist_true = dist[torch.arange(N, device=device), y]  # (N,)
    proto_match = float((1.0 - dist_true).mean().item())

    return {
        "gate_only_acc": acc,
        "prototype_match": proto_match,
        "frac_informative": float(frac_inf),
    }


# ----------------------------
# Mutual information I(G;Y) via 64-bit simhash
# ----------------------------

@torch.no_grad()
def simhash_uint64_from_gates(G_bool: torch.Tensor, n_bits: int = 64, seed: int = 0) -> np.ndarray:
    """
    G_bool: (N,D) bool.
    Computes simhash over gate vectors:
      bits = sign( (2G-1) @ R ) for random R in {±1}^{D×n_bits}.
    Packs bits into uint64.

    Returns: (N,) uint64
    """
    assert n_bits <= 64
    device = G_bool.device
    N, D = G_bool.shape

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # R: (D, n_bits) ±1
    R = torch.randint(0, 2, (D, n_bits), device=device, generator=gen, dtype=torch.int8)
    R = (R * 2 - 1).to(torch.float16)

    X = (G_bool.to(torch.float16) * 2.0 - 1.0)            # (N,D) in {-1,+1}
    S = (X @ R).to(torch.float32)                         # (N,n_bits)
    bits = (S > 0).detach().cpu().numpy().astype(np.uint64)  # (N,n_bits)

    # pack to uint64 (vectorized)
    sig = np.zeros((N,), dtype=np.uint64)
    for b in range(n_bits):
        sig |= (bits[:, b] << np.uint64(b))
    return sig


def entropy_bits_from_counts(counts: np.ndarray) -> float:
    """
    counts: 1D nonnegative
    returns H in bits
    """
    tot = float(np.sum(counts))
    if tot <= 0:
        return 0.0
    p = counts.astype(np.float64) / tot
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def mutual_info_hash_bits(sig: np.ndarray, y: np.ndarray, num_classes: int) -> float:
    """
    sig: (N,) uint64
    y:   (N,) int
    I(G;Y) = H(G) - H(G|Y)
    """
    N = sig.shape[0]
    # H(G)
    _, cnt = np.unique(sig, return_counts=True)
    HG = entropy_bits_from_counts(cnt)

    # H(G|Y)
    HGy = 0.0
    for c in range(num_classes):
        idx = np.where(y == c)[0]
        if idx.size == 0:
            continue
        _, ccnt = np.unique(sig[idx], return_counts=True)
        Hc = entropy_bits_from_counts(ccnt)
        HGy += (idx.size / N) * Hc

    return float(HG - HGy)


# ----------------------------
# Path support + energy + surprisal
# ----------------------------

@torch.no_grad()
def support_and_energy(A01: torch.Tensor, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
      support s: (P,) float32 in [0,1]
      w2: (P,) float32
      e: (P,) float32 normalized energy w2 / sum(w2)
    """
    N = int(A01.shape[0])
    sums = A01.sum(dim=0).to(torch.float32)
    s = sums / float(N)
    w2 = (w.to(torch.float32) ** 2)
    e = w2 / (w2.sum() + 1e-12)
    return s, w2, e


@torch.no_grad()
def hist_support(
    s: torch.Tensor,
    e: Optional[torch.Tensor],
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    support histogram on [0,1]:
      counts: number of paths per bin
      energy:  sum e_gamma per bin  (if e is not None) else zeros
    """
    device = s.device
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=device)
    # bucketize: bin in [0, n_bins-1]
    # right=False -> edges[k] <= x < edges[k+1]
    b = torch.bucketize(s.clamp(0, 1 - 1e-12), edges, right=False) - 1
    b = b.clamp(0, n_bins - 1)

    counts = torch.bincount(b, minlength=n_bins).to(torch.float32)
    if e is not None:
        energy = torch.zeros((n_bins,), device=device, dtype=torch.float32)
        energy.scatter_add_(0, b, e.to(torch.float32))
    else:
        energy = torch.zeros((n_bins,), device=device, dtype=torch.float32)

    return counts.detach().cpu().numpy(), energy.detach().cpu().numpy()


@torch.no_grad()
def hist_u_energy(
    u: torch.Tensor,
    e: torch.Tensor,
    u_min: float,
    u_max: float,
    n_bins: int,
) -> np.ndarray:
    """
    Energy-weighted histogram of surprisal u over [u_min,u_max], clipped.
    """
    device = u.device
    edges = torch.linspace(float(u_min), float(u_max), n_bins + 1, device=device)
    uu = u.clamp(u_min, u_max - 1e-8)
    b = torch.bucketize(uu, edges, right=False) - 1
    b = b.clamp(0, n_bins - 1)
    out = torch.zeros((n_bins,), device=device, dtype=torch.float32)
    out.scatter_add_(0, b, e.to(torch.float32))
    return out.detach().cpu().numpy()


# ----------------------------
# Contribution distribution JS divergence (top-k + OTHER)
# ----------------------------

@torch.no_grad()
def per_sample_contrib_denom(
    A01: torch.Tensor,          # (N,P) float16
    absw: torch.Tensor,         # (P,) float32
    block_P: int = 32768,
) -> torch.Tensor:
    """
    denom[i] = sum_gamma absw[gamma] * A01[i,gamma]
    computed in blocks to avoid giant temporary tensors.
    Returns (N,) float32 on GPU.
    """
    device = A01.device
    N, P = A01.shape
    denom = torch.zeros((N,), device=device, dtype=torch.float32)
    absw16 = absw.to(torch.float16)

    for s in range(0, P, block_P):
        e = min(P, s + block_P)
        # (N,block) @ (block,) -> (N,)
        denom += (A01[:, s:e] @ absw16[s:e]).to(torch.float32)

    return denom


@torch.no_grad()
def contribution_js_metrics(
    A01: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    topk: int,
    block_P_denom: int = 32768,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Approximate class-average contribution distributions over paths:
      pick topk paths by |w|
      define p_i(gamma) = |w_gamma| A_i,gamma / denom_i
      average within each class -> p_c over (topk + OTHER)
      report mean JS divergence between class distributions (bits)
      and mean class entropy H(p_c) (bits).
    """
    device = A01.device
    N, P = A01.shape
    C = num_classes

    absw = w.abs().to(torch.float32)
    k = int(min(topk, P))
    idx_top = torch.topk(absw, k=k, largest=True).indices  # (k,)
    absw_top = absw.index_select(0, idx_top).to(torch.float16)  # (k,)

    denom = per_sample_contrib_denom(A01, absw, block_P=block_P_denom) + eps  # (N,)

    # p_top: (N,k)
    A_top = A01.index_select(1, idx_top)  # float16
    contrib_top = (A_top * absw_top[None, :]).to(torch.float32)
    p_top = contrib_top / denom[:, None]
    p_other = (1.0 - p_top.sum(dim=1)).clamp(min=0.0)

    y_cpu = y.detach().cpu().numpy().astype(np.int64)
    p_top_cpu = p_top.detach().cpu().numpy().astype(np.float64)          # (N,k)
    p_other_cpu = p_other.detach().cpu().numpy().astype(np.float64)      # (N,)

    # build class distributions p_c: shape (C, k+1)
    Pc = np.zeros((C, k + 1), dtype=np.float64)
    for c in range(C):
        idx = np.where(y_cpu == c)[0]
        if idx.size == 0:
            continue
        Pc[c, :k] = p_top_cpu[idx].mean(axis=0)
        Pc[c, k] = p_other_cpu[idx].mean()

        # numerical cleanup + renorm
        Pc[c] = np.maximum(Pc[c], 0.0)
        s = Pc[c].sum()
        if s > 0:
            Pc[c] /= s

    # class entropy
    ent = []
    for c in range(C):
        p = Pc[c]
        p = p[p > 0]
        if p.size == 0:
            ent.append(0.0)
        else:
            ent.append(float(-np.sum(p * np.log2(p))))
    mean_ent = float(np.mean(ent))

    # mean JS divergence over class pairs
    # JS(p,q) = 0.5 KL(p||m) + 0.5 KL(q||m) with m=(p+q)/2
    def js(p: np.ndarray, q: np.ndarray) -> float:
        m = 0.5 * (p + q)
        # KL with safe mask
        kl_pm = np.sum(np.where(p > 0, p * (np.log2(p + eps) - np.log2(m + eps)), 0.0))
        kl_qm = np.sum(np.where(q > 0, q * (np.log2(q + eps) - np.log2(m + eps)), 0.0))
        return float(0.5 * (kl_pm + kl_qm))

    vals = []
    for c1 in range(C):
        if Pc[c1].sum() <= 0:
            continue
        for c2 in range(c1 + 1, C):
            if Pc[c2].sum() <= 0:
                continue
            vals.append(js(Pc[c1], Pc[c2]))
    mean_js = float(np.mean(vals)) if len(vals) > 0 else 0.0

    return {"mean_js_bits": mean_js, "mean_class_entropy_bits": mean_ent}


# ----------------------------
# Plotting
# ----------------------------

def _plot_with_test_acc(ax, epochs, y, test_acc, label, ylabel):
    ax.plot(epochs, y, marker="o", label=label)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    ax2 = ax.twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4, label="test_acc")
    ax2.set_ylabel("test_acc")
    return ax2


def plot_js_entropy(epochs, test_acc, mean_js, mean_ent, outpath: Path):
    plt.figure(figsize=(12, 4))
    ax = plt.gca()
    ax.plot(epochs, mean_js, marker="o", label="mean JS divergence (bits)")
    ax.plot(epochs, mean_ent, marker="o", label="mean class entropy H(p_c) (bits)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("divergence / entropy (bits)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")
    ax2 = ax.twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4, label="test_acc")
    ax2.set_ylabel("test_acc")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_gate_similarity(
    epochs, test_acc,
    DeltaS_full, DeltaS_l0, DeltaS_l1, DeltaS_l2,
    S_in_full, S_out_full,
    outpath: Path
):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax = axes[0]
    ax.plot(epochs, DeltaS_full, marker="o", label="ΔS full")
    ax.plot(epochs, DeltaS_l0, marker="o", label="ΔS layer0")
    ax.plot(epochs, DeltaS_l1, marker="o", label="ΔS layer1")
    ax.plot(epochs, DeltaS_l2, marker="o", label="ΔS layer2")
    ax.set_ylabel("ΔS = S_in - S_out")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", ncol=2)
    ax2 = ax.twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4)
    ax2.set_ylabel("test_acc")

    ax = axes[1]
    ax.plot(epochs, S_in_full, marker="o", label="S_in full")
    ax.plot(epochs, S_out_full, marker="o", label="S_out full")
    ax.set_ylabel("similarity (weighted-Hamming)")
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_mutual_info(
    epochs, test_acc,
    I_full, I_l0, I_l1, I_l2,
    outpath: Path
):
    plt.figure(figsize=(12, 4))
    ax = plt.gca()
    ax.plot(epochs, I_full, marker="o", label="I(G;Y) full (bits)")
    ax.plot(epochs, I_l0, marker="o", label="I layer0")
    ax.plot(epochs, I_l1, marker="o", label="I layer1")
    ax.plot(epochs, I_l2, marker="o", label="I layer2")
    ax.set_xlabel("epoch")
    ax.set_ylabel("mutual information (bits)")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", ncol=2)
    ax2 = ax.twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4, label="test_acc")
    ax2.set_ylabel("test_acc")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_gate_only_and_proto(
    epochs, test_acc,
    acc_full, acc_l0, acc_l1, acc_l2,
    pm_full, pm_l0, pm_l1, pm_l2,
    outpath: Path
):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax = axes[0]
    ax.plot(epochs, acc_full, marker="o", label="gate-only acc (full)")
    ax.plot(epochs, acc_l0, marker="o", label="gate-only acc (layer0)")
    ax.plot(epochs, acc_l1, marker="o", label="gate-only acc (layer1)")
    ax.plot(epochs, acc_l2, marker="o", label="gate-only acc (layer2)")
    ax.set_ylabel("accuracy")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", ncol=2)
    ax2 = ax.twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4)
    ax2.set_ylabel("test_acc")

    ax = axes[1]
    ax.plot(epochs, pm_full, marker="o", label="prototype match (full)")
    ax.plot(epochs, pm_l0, marker="o", label="prototype match (layer0)")
    ax.plot(epochs, pm_l1, marker="o", label="prototype match (layer1)")
    ax.plot(epochs, pm_l2, marker="o", label="prototype match (layer2)")
    ax.set_ylabel("mean similarity to true-class prototype")
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", ncol=2)

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_support_energy_fractions(
    epochs, test_acc,
    E_low, E_mid, E_high,
    W_sparse, W_dense,
    tau_low, tau_high,
    outpath: Path
):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax = axes[0]
    ax.plot(epochs, E_low, marker="o", label="E_low (bottom-q support)")
    ax.plot(epochs, E_mid, marker="o", label="E_mid")
    ax.plot(epochs, E_high, marker="o", label="E_high (top-q support)")
    ax.set_ylabel("energy fraction (Σ e_gamma)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")
    ax2 = ax.twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4)
    ax2.set_ylabel("test_acc")

    ax = axes[1]
    ax.plot(epochs, W_sparse, marker="o", label="W_sparse_frac (<= tau_low)")
    ax.plot(epochs, W_dense, marker="o", label="W_dense_frac (>= tau_high)")
    ax.plot(epochs, tau_low, linestyle="--", alpha=0.6, label="tau_low (support)")
    ax.plot(epochs, tau_high, linestyle="--", alpha=0.6, label="tau_high (support)")
    ax.set_ylabel("fraction / threshold")
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", ncol=2)

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_heatmap(M: np.ndarray, outpath: Path, title: str, xlabel: str, ylabel: str, xticks: Optional[List[str]] = None):
    plt.figure(figsize=(14, 6))
    plt.imshow(M, aspect="auto")
    plt.colorbar()
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if xticks is not None:
        plt.xticks(np.arange(len(xticks)), xticks, rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


# ----------------------------
# Main
# ----------------------------

def main():
    enable_fast_gpu()

    # =========================
    # CONFIG (your provided run)
    # =========================
    base_dir_str = "/home/goring/path_kernel/runs/modadd_mlp_depth7_width128_analysis_1401/20260114_124055_seed1_p97_tf0.500_a1_wd0.05"

    # Fixed path bank size (P paths)
    P_bank = 262144 * 2

    # Build A01 in blocks (controls temp memory)
    block_B_bank = 32768

    # Dead-path filtering on probe
    probe_N = 8192
    min_support_frac = 0.01
    max_support_frac = 0.99
    bank_oversample = 3
    bank_seed = 123

    # Support histogram bins
    support_bins = 40

    # Surprisal u bins
    u_min, u_max, u_bins = -4.0, 8.0, 48

    # Support quantile split for “sparse vs dense”
    q_split = 0.05

    # Contribution divergence (JS) approximation
    js_topk = 8192 * 4
    denom_block_P = 32768

    # Gate similarity pairs (fixed across epochs)
    gate_pairs = 1_000_000
    gate_pair_seed = 2026

    # Informative-bit thresholds for gate metrics
    gate_pmin = 0.1
    gate_pmax = 0.9
    gate_weight_mode = "var"  # "var" or "entropy"

    # Mutual information hash seeds
    mi_seed_full = 12345
    mi_seed_layers = 23456

    # Optional: permutation sanity checks
    do_label_perm_check = True
    perm_seed = 999

    # Analyze all checkpoints
    compute_all = True
    # =========================

    base_dir = Path(base_dir_str)
    config_path = base_dir / "config.resolved.json"
    metrics_path = base_dir / "metrics.csv"

    out_root = base_dir / "analysis" / "grokking_mechanism_metrics"
    out_root.mkdir(parents=True, exist_ok=True)

    with open(config_path) as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    p = int(cfg["data"]["p"])
    train_fraction = float(cfg["data"]["train_fraction"])
    C = p

    # Dataset / loader (train split only, consistent with your earlier scripts)
    spec = ModularAdditionSpec(p=p, train_fraction=train_fraction)
    train_idx, _ = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    full_loader = DataLoader(train_ds, batch_size=10000, shuffle=False, num_workers=0)

    # Model
    model = _build_model_from_cfg(cfg, train_ds.d_in, p, device)
    linears, _ = get_linear_layers(model)
    hidden_dims = [L.weight.shape[0] for L in linears[:-1]]
    print(f"[model] hidden_dims={hidden_dims}, #linears={len(linears)} (includes output)")

    # Checkpoints
    ckpt_init = base_dir / "checkpoints/model_init.pt"
    ckpt_final = base_dir / "checkpoints/model_final.pt"
    ckpt_dir = base_dir / "analysis/checkpoints"
    ckpts = sorted(ckpt_dir.glob("model_epoch_*.pt"), key=lambda x: int(x.stem.split("_")[-1]))
    ckpt_by_epoch = {int(pth.stem.split("_")[-1]): pth for pth in ckpts}
    epochs_sorted = sorted(ckpt_by_epoch.keys())

    all_ckpts: List[Tuple[str, int, Path]] = []
    if ckpt_init.exists():
        all_ckpts.append(("Initialization", 0, ckpt_init))
    if compute_all:
        for ep in epochs_sorted:
            all_ckpts.append((f"epoch{ep:04d}", ep, ckpt_by_epoch[ep]))
    if ckpt_final.exists():
        all_ckpts.append(("Final", max(epochs_sorted) if epochs_sorted else -1, ckpt_final))
    elif ckpts:
        final_epoch = int(ckpts[-1].stem.split("_")[-1])
        all_ckpts.append(("Final", final_epoch, ckpts[-1]))

    # de-dup by epoch
    tmp = {}
    for name, ep, pth in all_ckpts:
        tmp[ep] = (name, pth)
    all_ckpts_sorted = [(tmp[ep][0], ep, tmp[ep][1]) for ep in sorted(tmp.keys())]
    print(f"[ckpts] {len(all_ckpts_sorted)} checkpoints")

    metrics = _load_metrics(metrics_path)

    # fixed objects
    fixed_bank: Optional[GatePathBank] = None
    fixed_pairs: Optional[Dict[str, np.ndarray]] = None

    # time series storage
    epochs: List[int] = []
    test_acc: List[float] = []

    # JS / entropy
    mean_js_bits: List[float] = []
    mean_class_entropy_bits: List[float] = []

    # gate similarity (ΔS + S_in/out)
    DeltaS_full: List[float] = []
    DeltaS_l0: List[float] = []
    DeltaS_l1: List[float] = []
    DeltaS_l2: List[float] = []
    S_in_full: List[float] = []
    S_out_full: List[float] = []

    # mutual info
    I_full: List[float] = []
    I_l0: List[float] = []
    I_l1: List[float] = []
    I_l2: List[float] = []
    # optional perm MI (for debugging)
    I_full_perm: List[float] = []

    # gate-only acc + prototype match
    acc_full: List[float] = []
    acc_l0: List[float] = []
    acc_l1: List[float] = []
    acc_l2: List[float] = []
    pm_full: List[float] = []
    pm_l0: List[float] = []
    pm_l1: List[float] = []
    pm_l2: List[float] = []

    # support-energy fractions
    E_low: List[float] = []
    E_mid: List[float] = []
    E_high: List[float] = []
    W_sparse: List[float] = []
    W_dense: List[float] = []
    tau_low_hist: List[float] = []
    tau_high_hist: List[float] = []

    # heatmaps
    support_counts_hist: List[np.ndarray] = []
    support_energy_hist: List[np.ndarray] = []
    u_energy_hist: List[np.ndarray] = []

    for i, (tag, ep, ckpt_path) in enumerate(all_ckpts_sorted):
        print(f"\n[{i+1}/{len(all_ckpts_sorted)}] epoch={ep} tag={tag} ckpt={ckpt_path.name}")
        load_checkpoint(model, ckpt_path, device)

        # gates + labels
        G_list, y_all = capture_gates_full_dataset(model, full_loader, device)
        N = int(y_all.shape[0])
        print(f"[data] N={N}, P_bank={P_bank}")

        # build fixed pairs once
        if fixed_pairs is None:
            y_cpu = y_all.detach().cpu().numpy().astype(np.int64)
            fixed_pairs = make_fixed_pairs(y_cpu, num_pairs=gate_pairs, seed=gate_pair_seed)
            print(f"[pairs] built fixed pairs: {gate_pairs} in-class and {gate_pairs} out-class")

        assert fixed_pairs is not None

        # probe indices for bank builder
        probe_take = min(probe_N, N)
        probe_idx = torch.randperm(N, device=device)[:probe_take]

        # build fixed bank once
        if fixed_bank is None:
            fixed_bank = build_fixed_bank_fast(
                hidden_dims=hidden_dims,
                G_list=G_list,
                device=device,
                P=P_bank,
                probe_idx=probe_idx,
                min_support_frac=min_support_frac,
                max_support_frac=max_support_frac,
                oversample=bank_oversample,
                max_rounds=40,
                block_probe=8192,
                seed=bank_seed,
            )
            print("[bank] built fixed bank")

        assert fixed_bank is not None

        # A01 (N,P)
        A01 = build_A01_for_bank(G_list, fixed_bank, block_B=block_B_bank)

        # path weights
        w = gatepath_weights(linears, fixed_bank, use_endpoint_norms=True).to(torch.float32)

        # ----------------------------
        # (A) Contribution JS metrics
        # ----------------------------
        js = contribution_js_metrics(
            A01=A01, w=w, y=y_all, num_classes=C,
            topk=js_topk, block_P_denom=denom_block_P
        )
        mean_js_bits.append(js["mean_js_bits"])
        mean_class_entropy_bits.append(js["mean_class_entropy_bits"])
        print(f"[JS] mean_js={js['mean_js_bits']:.4f} bits | mean_entropy={js['mean_class_entropy_bits']:.4f} bits")

        # ----------------------------
        # (B) Gate similarity metrics (fixed pairs, informative-bit weighted)
        # ----------------------------
        # per-layer
        gm0 = gate_similarity_metrics(G_list[0], fixed_pairs, gate_pmin, gate_pmax, gate_weight_mode)
        gm1 = gate_similarity_metrics(G_list[1], fixed_pairs, gate_pmin, gate_pmax, gate_weight_mode)
        gm2 = gate_similarity_metrics(G_list[2], fixed_pairs, gate_pmin, gate_pmax, gate_weight_mode)

        DeltaS_l0.append(gm0["DeltaS"])
        DeltaS_l1.append(gm1["DeltaS"])
        DeltaS_l2.append(gm2["DeltaS"])

        # full concatenated gates
        G_full = torch.cat(G_list, dim=1).contiguous()
        gmf = gate_similarity_metrics(G_full, fixed_pairs, gate_pmin, gate_pmax, gate_weight_mode)
        DeltaS_full.append(gmf["DeltaS"])
        S_in_full.append(gmf["S_in"])
        S_out_full.append(gmf["S_out"])

        print(f"[ΔS] full={gmf['DeltaS']:.4f} | l0={gm0['DeltaS']:.4f} l1={gm1['DeltaS']:.4f} l2={gm2['DeltaS']:.4f}")
        print(f"[S]  S_in={gmf['S_in']:.4f} S_out={gmf['S_out']:.4f} (full)")

        # ----------------------------
        # (C) Mutual information I(G;Y) via hash
        # ----------------------------
        y_cpu = y_all.detach().cpu().numpy().astype(np.int64)

        sig_full = simhash_uint64_from_gates(G_full, n_bits=64, seed=mi_seed_full)
        I_full_val = mutual_info_hash_bits(sig_full, y_cpu, num_classes=C)
        I_full.append(I_full_val)

        # per-layer hashes (use different seeds to decorrelate)
        sig0 = simhash_uint64_from_gates(G_list[0], n_bits=64, seed=mi_seed_layers + 0)
        sig1 = simhash_uint64_from_gates(G_list[1], n_bits=64, seed=mi_seed_layers + 1)
        sig2 = simhash_uint64_from_gates(G_list[2], n_bits=64, seed=mi_seed_layers + 2)
        I_l0.append(mutual_info_hash_bits(sig0, y_cpu, num_classes=C))
        I_l1.append(mutual_info_hash_bits(sig1, y_cpu, num_classes=C))
        I_l2.append(mutual_info_hash_bits(sig2, y_cpu, num_classes=C))

        if do_label_perm_check:
            rng = np.random.default_rng(perm_seed)
            y_perm = y_cpu.copy()
            rng.shuffle(y_perm)
            I_full_perm.append(mutual_info_hash_bits(sig_full, y_perm, num_classes=C))

        # ----------------------------
        # (D) Gate-only prototype classifier + prototype match
        # ----------------------------
        go_full = gate_only_metrics(G_full, y_all, num_classes=C, pmin=gate_pmin, pmax=gate_pmax, weight_mode=gate_weight_mode)
        go0 = gate_only_metrics(G_list[0], y_all, num_classes=C, pmin=gate_pmin, pmax=gate_pmax, weight_mode=gate_weight_mode)
        go1 = gate_only_metrics(G_list[1], y_all, num_classes=C, pmin=gate_pmin, pmax=gate_pmax, weight_mode=gate_weight_mode)
        go2 = gate_only_metrics(G_list[2], y_all, num_classes=C, pmin=gate_pmin, pmax=gate_pmax, weight_mode=gate_weight_mode)

        acc_full.append(go_full["gate_only_acc"])
        acc_l0.append(go0["gate_only_acc"])
        acc_l1.append(go1["gate_only_acc"])
        acc_l2.append(go2["gate_only_acc"])
        pm_full.append(go_full["prototype_match"])
        pm_l0.append(go0["prototype_match"])
        pm_l1.append(go1["prototype_match"])
        pm_l2.append(go2["prototype_match"])

        # ----------------------------
        # (E) Path support / energy + surprisal histograms
        # ----------------------------
        s, w2, e = support_and_energy(A01, w)

        # support histograms
        cnts, e_hist = hist_support(s, e, n_bins=support_bins)
        support_counts_hist.append(cnts)
        support_energy_hist.append(e_hist)

        # surprisal baseline s0 = Π_l mean(g_l)
        p_l = []
        for gl in G_list:
            p_l.append(float(gl.float().mean().item()))
        s0 = float(np.prod(p_l))
        u = torch.log((torch.tensor(s0, device=device) + 1e-12) / (s + 1e-12))
        u_hist = hist_u_energy(u, e, u_min=u_min, u_max=u_max, n_bins=u_bins)
        u_energy_hist.append(u_hist)

        # support quantiles and energy/weight fractions
        tau_lo = float(torch.quantile(s, q_split).item())
        tau_hi = float(torch.quantile(s, 1.0 - q_split).item())
        tau_low_hist.append(tau_lo)
        tau_high_hist.append(tau_hi)

        mask_low = (s <= tau_lo)
        mask_high = (s >= tau_hi)
        E_low.append(float(e[mask_low].sum().item()))
        E_high.append(float(e[mask_high].sum().item()))
        E_mid.append(float(1.0 - E_low[-1] - E_high[-1]))

        Wtot = float(w2.sum().item()) + 1e-12
        W_sparse.append(float(w2[mask_low].sum().item() / Wtot))
        W_dense.append(float(w2[mask_high].sum().item() / Wtot))

        # bookkeeping
        epochs.append(ep)
        test_acc.append(nearest_metric_value(metrics, ep))

        # cleanup
        del A01
        del G_full
        del G_list
        torch.cuda.empty_cache()

    # ----------------------------
    # Save plots
    # ----------------------------
    plot_js_entropy(
        epochs=epochs, test_acc=test_acc,
        mean_js=mean_js_bits, mean_ent=mean_class_entropy_bits,
        outpath=out_root / "timeseries_js_entropy.png"
    )
    print("[saved] timeseries_js_entropy.png")

    plot_gate_similarity(
        epochs=epochs, test_acc=test_acc,
        DeltaS_full=DeltaS_full, DeltaS_l0=DeltaS_l0, DeltaS_l1=DeltaS_l1, DeltaS_l2=DeltaS_l2,
        S_in_full=S_in_full, S_out_full=S_out_full,
        outpath=out_root / "timeseries_gate_similarity.png"
    )
    print("[saved] timeseries_gate_similarity.png")

    plot_mutual_info(
        epochs=epochs, test_acc=test_acc,
        I_full=I_full, I_l0=I_l0, I_l1=I_l1, I_l2=I_l2,
        outpath=out_root / "timeseries_mutual_info.png"
    )
    print("[saved] timeseries_mutual_info.png")

    plot_gate_only_and_proto(
        epochs=epochs, test_acc=test_acc,
        acc_full=acc_full, acc_l0=acc_l0, acc_l1=acc_l1, acc_l2=acc_l2,
        pm_full=pm_full, pm_l0=pm_l0, pm_l1=pm_l1, pm_l2=pm_l2,
        outpath=out_root / "timeseries_gate_only_and_proto.png"
    )
    print("[saved] timeseries_gate_only_and_proto.png")

    plot_support_energy_fractions(
        epochs=epochs, test_acc=test_acc,
        E_low=E_low, E_mid=E_mid, E_high=E_high,
        W_sparse=W_sparse, W_dense=W_dense,
        tau_low=tau_low_hist, tau_high=tau_high_hist,
        outpath=out_root / "timeseries_support_energy_fractions.png"
    )
    print("[saved] timeseries_support_energy_fractions.png")

    # heatmaps
    support_counts_mat = np.stack(support_counts_hist, axis=0)   # (T,bins)
    support_energy_mat = np.stack(support_energy_hist, axis=0)   # (T,bins)
    u_energy_mat = np.stack(u_energy_hist, axis=0)               # (T,u_bins)

    # x tick labels for support bins
    sb_edges = np.linspace(0.0, 1.0, support_bins + 1)
    sb_centers = 0.5 * (sb_edges[:-1] + sb_edges[1:])
    sb_labels = [f"{x:.2f}" for x in sb_centers]

    ub_edges = np.linspace(u_min, u_max, u_bins + 1)
    ub_centers = 0.5 * (ub_edges[:-1] + ub_edges[1:])
    ub_labels = [f"{x:.1f}" for x in ub_centers]

    plot_heatmap(
        M=support_counts_mat,
        outpath=out_root / "heatmap_support_unweighted.png",
        title="Unweighted support histogram over epochs",
        xlabel="support bin",
        ylabel="epoch index",
        xticks=sb_labels
    )
    print("[saved] heatmap_support_unweighted.png")

    plot_heatmap(
        M=support_energy_mat,
        outpath=out_root / "heatmap_support_energy.png",
        title="Energy-weighted support histogram over epochs (sum e_gamma in bin)",
        xlabel="support bin",
        ylabel="epoch index",
        xticks=sb_labels
    )
    print("[saved] heatmap_support_energy.png")

    plot_heatmap(
        M=u_energy_mat,
        outpath=out_root / "heatmap_u_energy.png",
        title="Energy-weighted surprisal u histogram over epochs",
        xlabel="u bin",
        ylabel="epoch index",
        xticks=ub_labels
    )
    print("[saved] heatmap_u_energy.png")

    # ----------------------------
    # Save stats
    # ----------------------------
    np.savez(
        out_root / "stats.npz",
        epochs=np.array(epochs, dtype=np.int64),
        test_acc=np.array(test_acc, dtype=np.float32),

        mean_js_bits=np.array(mean_js_bits, dtype=np.float32),
        mean_class_entropy_bits=np.array(mean_class_entropy_bits, dtype=np.float32),

        DeltaS_full=np.array(DeltaS_full, dtype=np.float32),
        DeltaS_l0=np.array(DeltaS_l0, dtype=np.float32),
        DeltaS_l1=np.array(DeltaS_l1, dtype=np.float32),
        DeltaS_l2=np.array(DeltaS_l2, dtype=np.float32),
        S_in_full=np.array(S_in_full, dtype=np.float32),
        S_out_full=np.array(S_out_full, dtype=np.float32),

        I_full=np.array(I_full, dtype=np.float32),
        I_l0=np.array(I_l0, dtype=np.float32),
        I_l1=np.array(I_l1, dtype=np.float32),
        I_l2=np.array(I_l2, dtype=np.float32),
        I_full_perm=np.array(I_full_perm, dtype=np.float32) if do_label_perm_check else np.array([], dtype=np.float32),

        gate_only_acc_full=np.array(acc_full, dtype=np.float32),
        gate_only_acc_l0=np.array(acc_l0, dtype=np.float32),
        gate_only_acc_l1=np.array(acc_l1, dtype=np.float32),
        gate_only_acc_l2=np.array(acc_l2, dtype=np.float32),

        prototype_match_full=np.array(pm_full, dtype=np.float32),
        prototype_match_l0=np.array(pm_l0, dtype=np.float32),
        prototype_match_l1=np.array(pm_l1, dtype=np.float32),
        prototype_match_l2=np.array(pm_l2, dtype=np.float32),

        E_low=np.array(E_low, dtype=np.float32),
        E_mid=np.array(E_mid, dtype=np.float32),
        E_high=np.array(E_high, dtype=np.float32),
        W_sparse=np.array(W_sparse, dtype=np.float32),
        W_dense=np.array(W_dense, dtype=np.float32),
        tau_low=np.array(tau_low_hist, dtype=np.float32),
        tau_high=np.array(tau_high_hist, dtype=np.float32),

        support_counts_mat=support_counts_mat.astype(np.float32),
        support_energy_mat=support_energy_mat.astype(np.float32),
        u_energy_mat=u_energy_mat.astype(np.float32),

        P_bank=np.array([P_bank], dtype=np.int64),
        support_bins=np.array([support_bins], dtype=np.int64),
        u_min=np.array([u_min], dtype=np.float32),
        u_max=np.array([u_max], dtype=np.float32),
        u_bins=np.array([u_bins], dtype=np.int64),
        q_split=np.array([q_split], dtype=np.float32),

        js_topk=np.array([js_topk], dtype=np.int64),
        gate_pairs=np.array([gate_pairs], dtype=np.int64),
        gate_pmin=np.array([gate_pmin], dtype=np.float32),
        gate_pmax=np.array([gate_pmax], dtype=np.float32),
    )
    print("[saved] stats.npz")
    print(f"[done] outputs in {out_root}")


if __name__ == "__main__":
    main()
