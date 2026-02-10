#!/usr/bin/env python3
"""
path_fusion_bigbank_fast_with_module_strength.py

Fast big-bank fusion/percolation + per-class Module Strength across epochs.

Adds:
  A) Functional class activation pattern (implicitly via class-conditional sums)
  B) Module Strength per class:
        M_c(t) = sum_gamma w_gamma(t) * Corr(a_gamma, 1[y=c])
     computed streaming over path blocks (no NxP storage).

Fusion/percolation:
  - Build a fixed bank of P paths once.
  - For each checkpoint:
      * Capture gates on full train set (G_list).
      * Stream over path blocks:
          - compute A_block (N x B) gates-AND
          - update module strength using class sums (index_add on y)
          - fill A_fusion (Nf x P) for fusion graph + SimHash signatures
      * Build LSH buckets from SimHash, union fused edges based on corr+dist thresholds
      * Compute order parameters F(t), N_eff(t)
      * Estimate fused edge density by random pairs (on fusion subset)

Outputs under:
  <base_dir>/analysis/path_fusion_bigbank_fast_with_module_strength/

"""

from __future__ import annotations

import bisect
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# --- ensure project root in path ---
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP


# ----------------------------
# H100 speed knobs
# ----------------------------

def enable_h100_fast_math():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


# ----------------------------
# Model discovery / loading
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
        raise RuntimeError("Could not locate enough Linear layers. Check your model class attributes.")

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
# Gate capture (full dataset)
# ----------------------------

@torch.inference_mode()
def capture_gates_full_dataset(
    model: ReLUMLP, loader: DataLoader, device: torch.device
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """
    Returns:
      G_list: list over hidden layers ℓ=1..L of gate matrices (N × d_ℓ) bool on GPU
      y_all:  (N,) long on GPU
    """
    model.eval()
    g_list_accum: Optional[List[List[torch.Tensor]]] = None
    ys = []

    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        y = y.to(device=device, dtype=torch.long, non_blocking=True)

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
# Gate-path sampling (hidden-only)
# ----------------------------

@dataclass
class GatePathBatch:
    idx_h: List[torch.Tensor]   # L tensors each (B,)


def sample_gate_paths(batch_size: int, hidden_dims: List[int], device: torch.device) -> GatePathBatch:
    idx_h = [torch.randint(0, d, (batch_size,), device=device) for d in hidden_dims]
    return GatePathBatch(idx_h=idx_h)


@torch.inference_mode()
def estimate_support_on_probe(
    G_list: List[torch.Tensor],
    pb: GatePathBatch,
    probe_idx: torch.Tensor,
    block_B: int = 8192,
) -> torch.Tensor:
    Gp = [g.index_select(0, probe_idx) for g in G_list]
    B = pb.idx_h[0].shape[0]
    out = torch.empty((B,), device=G_list[0].device, dtype=torch.float32)

    for s in range(0, B, block_B):
        e = min(B, s + block_B)
        A = Gp[0].index_select(1, pb.idx_h[0][s:e]).clone()
        for l in range(1, len(Gp)):
            A &= Gp[l].index_select(1, pb.idx_h[l][s:e])
        out[s:e] = A.sum(dim=0).to(torch.float32)
    return out


def sample_alive_gate_paths(
    hidden_dims: List[int],
    G_list: List[torch.Tensor],
    device: torch.device,
    batch_size: int,
    probe_idx: torch.Tensor,
    min_support_frac: float,
    max_support_frac: float,
    oversample: int = 4,
    max_rounds: int = 120,
) -> GatePathBatch:
    Np = int(probe_idx.numel())
    lo = min_support_frac * Np
    hi = max_support_frac * Np

    kept: List[List[torch.Tensor]] = [[] for _ in hidden_dims]
    need = batch_size

    for _ in range(max_rounds):
        m = oversample * need
        cand = sample_gate_paths(m, hidden_dims, device)
        supp = estimate_support_on_probe(G_list, cand, probe_idx, block_B=8192)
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
        cand = sample_gate_paths(need, hidden_dims, device)
        for l in range(len(hidden_dims)):
            kept[l].append(cand.idx_h[l])

    idx_h = [torch.cat(kept[l], dim=0) for l in range(len(hidden_dims))]
    return GatePathBatch(idx_h=idx_h)


@dataclass
class GatePathBank:
    idx_h: List[torch.Tensor]  # L tensors each (P,)


def build_fixed_path_bank(
    hidden_dims: List[int],
    G_list: List[torch.Tensor],
    device: torch.device,
    P: int,
    probe_idx: torch.Tensor,
    min_support_frac: float,
    max_support_frac: float,
) -> GatePathBank:
    pb = sample_alive_gate_paths(
        hidden_dims=hidden_dims,
        G_list=G_list,
        device=device,
        batch_size=P,
        probe_idx=probe_idx,
        min_support_frac=min_support_frac,
        max_support_frac=max_support_frac,
    )
    return GatePathBank(idx_h=[t.contiguous() for t in pb.idx_h])


# ----------------------------
# Gate-path weights (hidden-only; no idx0/out)
# ----------------------------

def gatepath_weights(
    linears: List[torch.nn.Linear],
    pb: GatePathBatch,
    use_endpoint_norms: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    L = len(pb.idx_h)
    B = pb.idx_h[0].shape[0]
    device = pb.idx_h[0].device

    w = torch.ones((B,), device=device, dtype=torch.float32)

    if use_endpoint_norms:
        W1 = linears[0].weight
        row_norms = torch.norm(W1, p=2, dim=1).to(torch.float32)
        w = w * (row_norms.index_select(0, pb.idx_h[0]) + eps)

    for l in range(1, L):
        W = linears[l].weight
        w = w * W[pb.idx_h[l], pb.idx_h[l - 1]].to(torch.float32)

    if use_endpoint_norms:
        Wout = linears[L].weight
        col_norms = torch.norm(Wout, p=2, dim=0).to(torch.float32)
        w = w * (col_norms.index_select(0, pb.idx_h[-1]) + eps)

    return w


# ----------------------------
# Scale-invariant distances
# ----------------------------

def compute_delta_from_w(w: torch.Tensor, delta_scale: float, delta_abs: float) -> float:
    med = torch.median(torch.abs(w)).item()
    if not math.isfinite(med):
        med = 0.0
    return float(delta_abs + delta_scale * med)


def pair_distance_torch(wi: torch.Tensor, wj: torch.Tensor, mode: str, delta: float) -> torch.Tensor:
    if mode == "rel":
        return torch.abs(wi - wj) / (torch.abs(wi) + torch.abs(wj) + float(delta))
    if mode == "log":
        return torch.abs(torch.log(torch.abs(wi) + float(delta)) - torch.log(torch.abs(wj) + float(delta)))
    raise ValueError(f"Unknown mode={mode}")


# ----------------------------
# Union-Find
# ----------------------------

class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n, dtype=np.int32)
        self.size = np.ones(n, dtype=np.int32)

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True

    def component_sizes(self) -> np.ndarray:
        for i in range(self.parent.shape[0]):
            self.parent[i] = self.find(i)
        _, counts = np.unique(self.parent, return_counts=True)
        return counts.astype(np.int64)


def order_params_from_sizes(sizes: np.ndarray, P: int) -> Tuple[float, float]:
    if sizes.size == 0:
        return 0.0, float("nan")
    giant = int(np.max(sizes))
    F = float(giant / P)
    Neff = float((P * P) / (np.sum(sizes.astype(np.float64) ** 2) + 1e-12))
    return F, Neff


# ----------------------------
# LSH (SimHash) - vectorized packing
# ----------------------------

def make_lsh_tables(proj_bits: int, num_tables: int, band_bits: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(int(seed))
    return [rng.choice(proj_bits, size=band_bits, replace=False) for _ in range(num_tables)]


def keys_from_sigmask(sigmask: np.ndarray, bitpos: np.ndarray) -> np.ndarray:
    P = sigmask.shape[0]
    key = np.zeros((P,), dtype=np.uint32)
    for j, b in enumerate(bitpos):
        key |= (((sigmask >> np.uint64(b)) & np.uint64(1)).astype(np.uint32) << np.uint32(j))
    return key


# ----------------------------
# Streaming block compute:
#   - A_block for full N: module strength update
#   - A_fusion for Nf: fusion graph, signatures, random pairs
# ----------------------------

@torch.inference_mode()
def build_A_fusion_and_module_strength(
    G_list: List[torch.Tensor],           # list of (N, d_l) bool on GPU
    y_all: torch.Tensor,                  # (N,) long on GPU
    bank: GatePathBank,                   # P paths
    wP: torch.Tensor,                     # (P,) float32 on GPU
    num_classes: int,
    fusion_idx: torch.Tensor,             # (Nf,) long on GPU
    proj_bits: int,
    proj_seed: int,
    block_B: int,
    dist_delta: float,
    corr_eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor]:
    """
    Returns:
      A_fusion: (Nf, P) uint8 on GPU
      support_fusion: (P,) float32 on GPU (counts on fusion subset)
      sigmask_cpu: (P,) uint64 packed SimHash
      M_classes: (C,) float32 on GPU  module strength per class (signed)

    Corr used for M:
      Corr(a_gamma, 1[y=c]) computed exactly over full N using streaming counts:
         Eab = (sum_{i:y=c} a_i)/N
         p = (sum_i a_i)/N
         q = Nc/N
         corr = (Eab - p*q)/sqrt(p(1-p)*q(1-q))
    """
    device = G_list[0].device
    N = int(G_list[0].shape[0])
    P = int(bank.idx_h[0].shape[0])
    Nf = int(fusion_idx.numel())

    # Allocate fusion activation store
    A_fusion = torch.empty((Nf, P), device=device, dtype=torch.uint8)

    # class counts
    Nc = torch.bincount(y_all, minlength=num_classes).to(torch.float32)  # (C,)
    q = Nc / float(N)
    var_b = q * (1.0 - q)  # (C,)
    var_b = torch.clamp(var_b, min=0.0)

    # module strength accumulator
    M = torch.zeros((num_classes,), device=device, dtype=torch.float32)

    # support on fusion subset
    support_fusion = torch.empty((P,), device=device, dtype=torch.float32)

    # random projection for SimHash (Rademacher)
    g = torch.Generator(device=device)
    g.manual_seed(int(proj_seed))
    R = torch.empty((Nf, proj_bits), device=device, dtype=torch.float16)
    R.bernoulli_(0.5, generator=g)
    R = (R * 2.0 - 1.0).to(torch.float16)

    # Compute powers of 2: use int64 for all GPU operations
    # CUDA doesn't support many operations on uint64, so use int64 and convert to uint64 only on CPU
    powers = torch.pow(2, torch.arange(proj_bits, device=device, dtype=torch.int64))

    sigmask_out = torch.empty((P,), device=device, dtype=torch.int64)

    for s in range(0, P, block_B):
        e = min(P, s + block_B)

        # ---- build A_block (N x Bb) bool
        A = G_list[0].index_select(1, bank.idx_h[0][s:e]).clone()
        for l in range(1, len(G_list)):
            A &= G_list[l].index_select(1, bank.idx_h[l][s:e])

        # ---- fusion subset columns (Nf x Bb) uint8
        Af = A.index_select(0, fusion_idx).to(torch.uint8)
        A_fusion[:, s:e] = Af
        support_fusion[s:e] = Af.sum(dim=0).to(torch.float32)

        # ---- SimHash signatures from fusion subset (standardized)
        Af16 = Af.to(torch.float16)
        mean = Af16.mean(dim=0, keepdim=True)
        var = (Af16 - mean).pow(2).mean(dim=0, keepdim=True)
        std = torch.sqrt(var + 1e-6)
        E = (Af16 - mean) / std  # (Nf,Bb)

        Y = (E.transpose(0, 1) @ R)  # (Bb,proj_bits) float16
        bits = (Y > 0).to(torch.int64)  # (Bb,proj_bits)
        sig = (bits * powers.view(1, -1)).sum(dim=1)  # (Bb,) int64
        sigmask_out[s:e] = sig

        # ---- Module strength: compute corr(a_gamma, 1[y=c]) for this block
        # sums per path over full N:
        sum_a = A.sum(dim=0).to(torch.float32)   # (Bb,)
        p_path = sum_a / float(N)
        var_a = p_path * (1.0 - p_path)
        var_a = torch.clamp(var_a, min=0.0)

        # class sums S[c, gamma] = sum_{i:y=c} a_i,gamma  (C,Bb)
        # do index_add along dim0 using y as row selector
        S = torch.zeros((num_classes, e - s), device=device, dtype=torch.float32)
        S.index_add_(0, y_all, A.to(torch.float32))  # sums rows grouped by class

        Eab = S / float(N)  # (C,Bb)
        num = Eab - (q.view(-1, 1) * p_path.view(1, -1))
        denom = torch.sqrt(var_b.view(-1, 1) * var_a.view(1, -1)) + corr_eps
        corr = num / denom
        corr = torch.where(torch.isfinite(corr), corr, torch.zeros_like(corr))

        # M_c += sum_gamma w_gamma * corr_{c,gamma}
        wb = wP[s:e].view(1, -1)  # (1,Bb)
        M += (corr * wb).sum(dim=1)

    sigmask_cpu = sigmask_out.detach().cpu().numpy().astype(np.uint64, copy=False)
    return A_fusion, support_fusion, sigmask_cpu, M


# ----------------------------
# Fusion graph building from A_fusion
# ----------------------------

@torch.inference_mode()
def process_bucket_full(
    idx: np.ndarray,              # (s,) global indices
    A_fusion: torch.Tensor,       # (Nf,P) uint8 on GPU
    support_fusion: torch.Tensor, # (P,) float32 on GPU
    wP: torch.Tensor,             # (P,) float32 on GPU
    Nf: int,
    rho0: float,
    eps: float,
    dist_mode: str,
    delta: float,
    uf: UnionFind,
    use_fp32_counts: bool,
    max_edges_per_bucket: Optional[int] = None,
) -> int:
    s = int(idx.size)
    if s < 2:
        return 0
    device = A_fusion.device
    idx_t = torch.from_numpy(idx.astype(np.int64, copy=False)).to(device=device)

    A_sub_u8 = A_fusion.index_select(1, idx_t)  # (Nf,s) uint8
    if use_fp32_counts:
        A_sub = A_sub_u8.to(torch.float32)
        S = (A_sub.transpose(0, 1) @ A_sub)  # float32
    else:
        A_sub = A_sub_u8.to(torch.float16)
        S = (A_sub.transpose(0, 1) @ A_sub).to(torch.float32)  # approx counts

    sums = support_fusion.index_select(0, idx_t).to(torch.float32)  # (s,)
    num = S - (sums[:, None] * sums[None, :]) / float(Nf)
    var = sums - (sums * sums) / float(Nf)
    denom = torch.sqrt(torch.clamp(var, min=0.0)) + 1e-8
    corr = num / (denom[:, None] * denom[None, :])
    corr = torch.where(torch.isfinite(corr), corr, torch.zeros_like(corr))
    corr.fill_diagonal_(0.0)

    w = wP.index_select(0, idx_t).to(torch.float32)
    wi = w.view(-1, 1)
    wj = w.view(1, -1)
    if dist_mode == "rel":
        dist = torch.abs(wi - wj) / (torch.abs(wi) + torch.abs(wj) + float(delta))
    else:
        dist = torch.abs(torch.log(torch.abs(wi) + float(delta)) - torch.log(torch.abs(wj) + float(delta)))
    dist.fill_diagonal_(1e9)

    fused = (corr >= float(rho0)) & (dist <= float(eps))

    iu, ju = torch.triu_indices(s, s, offset=1, device=device)
    m = fused[iu, ju]
    if not m.any():
        return 0

    ei = iu[m].detach().cpu().numpy()
    ej = ju[m].detach().cpu().numpy()

    if max_edges_per_bucket is not None and ei.size > max_edges_per_bucket:
        sel = np.random.default_rng(0).choice(ei.size, size=max_edges_per_bucket, replace=False)
        ei = ei[sel]
        ej = ej[sel]

    for a, b in zip(ei, ej):
        uf.union(int(idx[a]), int(idx[b]))
    return int(ei.size)


@torch.inference_mode()
def estimate_fused_density_random_pairs(
    A_fusion: torch.Tensor,         # (Nf,P) uint8 on GPU
    support_fusion: torch.Tensor,   # (P,) float32 on GPU
    wP: torch.Tensor,               # (P,) float32 on GPU
    rho0: float,
    eps: float,
    dist_mode: str,
    delta: float,
    num_pairs: int,
    batch_pairs: int,
    seed: int,
) -> Tuple[float, np.ndarray, np.ndarray]:
    device = A_fusion.device
    Nf, P = A_fusion.shape
    rng = np.random.default_rng(int(seed))
    ia = rng.integers(0, P, size=num_pairs, endpoint=False)
    ib = rng.integers(0, P, size=num_pairs, endpoint=False)
    m = ia != ib
    ia, ib = ia[m], ib[m]
    num_pairs = int(ia.size)

    fused_hits = 0
    corr_out = np.empty((num_pairs,), dtype=np.float32)
    dist_out = np.empty((num_pairs,), dtype=np.float32)

    for s in range(0, num_pairs, batch_pairs):
        e = min(num_pairs, s + batch_pairs)
        a_idx = torch.from_numpy(ia[s:e].astype(np.int64, copy=False)).to(device=device)
        b_idx = torch.from_numpy(ib[s:e].astype(np.int64, copy=False)).to(device=device)

        A_a = A_fusion.index_select(1, a_idx).to(torch.float16)  # (Nf,B)
        A_b = A_fusion.index_select(1, b_idx).to(torch.float16)
        sum_a = support_fusion.index_select(0, a_idx).to(torch.float32)
        sum_b = support_fusion.index_select(0, b_idx).to(torch.float32)
        sum_ab = (A_a * A_b).sum(dim=0).to(torch.float32)

        num = sum_ab - (sum_a * sum_b) / float(Nf)
        var_a = sum_a - (sum_a * sum_a) / float(Nf)
        var_b = sum_b - (sum_b * sum_b) / float(Nf)
        denom = torch.sqrt(torch.clamp(var_a, min=0.0)) * torch.sqrt(torch.clamp(var_b, min=0.0)) + 1e-8
        corr = num / denom
        corr = torch.where(torch.isfinite(corr), corr, torch.zeros_like(corr))

        wa = wP.index_select(0, a_idx)
        wb = wP.index_select(0, b_idx)
        dist = pair_distance_torch(wa, wb, dist_mode, delta)

        fused = (corr >= float(rho0)) & (dist <= float(eps))
        fused_hits += int(fused.sum().item())

        corr_out[s:e] = corr.detach().cpu().numpy().astype(np.float32, copy=False)
        dist_out[s:e] = dist.detach().cpu().numpy().astype(np.float32, copy=False)

    density = float(fused_hits / max(1, num_pairs))
    return density, corr_out, dist_out


# ----------------------------
# Plotting
# ----------------------------

def save_triangle_hexbin(corr: np.ndarray, dist: np.ndarray, outpath: Path, title: str):
    plt.figure(figsize=(6, 4))
    y_max = np.percentile(dist, 99.5) if dist.size else 1.0
    plt.hexbin(
        corr, dist, gridsize=90, cmap="inferno", bins="log", mincnt=1,
        extent=[-0.3, 1.05, 0, y_max]
    )
    plt.title(title, fontsize=10)
    plt.xlabel("corr(aγ, aγ') (fusion subset)")
    plt.ylabel("scale-invariant dist(wγ,wγ')")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_fusion_timeseries(
    epochs: List[int],
    test_acc: List[float],
    F: List[float],
    Neff: List[float],
    edge_density: List[float],
    Fcrit: float,
    outpath: Path,
):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(epochs, F, marker="o", label="F(t): giant component fraction")
    axes[0].axhline(Fcrit, linestyle="--", alpha=0.6, label=f"F_crit={Fcrit}")
    ax2 = axes[0].twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.5, label="test_acc")
    axes[0].set_ylabel("F(t)")
    axes[0].grid(alpha=0.2)
    l1, lab1 = axes[0].get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    axes[0].legend(l1 + l2, lab1 + lab2, loc="best")

    axes[1].plot(epochs, Neff, marker="o", label="N_eff(t): PR(component sizes)")
    axes[1].set_ylabel("N_eff")
    axes[1].grid(alpha=0.2)
    axes[1].legend(loc="best")

    axes[2].plot(epochs, edge_density, marker="o", label="edge density (random pairs)")
    axes[2].set_ylabel("edge density")
    axes[2].set_xlabel("epoch")
    axes[2].grid(alpha=0.2)
    axes[2].legend(loc="best")

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_module_strength_heatmap(
    epochs: List[int],
    M_by_epoch: np.ndarray,   # (T,C)
    outpath: Path,
    title: str = "Module Strength per class over epochs",
):
    # heatmap C x T
    T, C = M_by_epoch.shape
    plt.figure(figsize=(12, 6))
    plt.imshow(M_by_epoch.T, aspect="auto")
    plt.colorbar(label="M_c(t) = Σγ wγ Corr(aγ, 1[y=c])")
    plt.title(title)
    plt.xlabel("epoch index")
    plt.ylabel("class id")
    # show actual epoch ticks sparingly
    if T <= 30:
        plt.xticks(np.arange(T), [str(e) for e in epochs], rotation=45)
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_module_strength_topk(
    epochs: List[int],
    M_by_epoch: np.ndarray,   # (T,C)
    test_acc: List[float],
    outpath: Path,
    topk: int = 10,
):
    T, C = M_by_epoch.shape
    score = np.max(np.abs(M_by_epoch), axis=0)  # per-class
    top = np.argsort(-score)[:topk]

    plt.figure(figsize=(10, 5))
    for c in top:
        plt.plot(epochs, M_by_epoch[:, c], marker="o", label=f"class {c}")
    ax = plt.gca()
    ax2 = ax.twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4, label="test_acc")
    ax.set_xlabel("epoch")
    ax.set_ylabel("M_c(t)")
    ax.grid(alpha=0.2)
    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lab1 + lab2, loc="best", ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


# ----------------------------
# Main
# ----------------------------

def main():
    enable_h100_fast_math()

    # --- EDIT THESE ---
    base_dir_str = "/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05"

    # Big bank
    P_bank = 65536*2             # 64k, 128k, 256k ...
    bank_block_B = 4096*16        # increase if you have headroom (8192/16384 on H100)

    # Path alive filtering
    probe_N = 8192
    min_support_frac = 0.01
    max_support_frac = 0.99

    # Fusion thresholds
    rho0 = 0.45
    eps = 0.10
    Fcrit = 0.70

    # Weight distance mode: "rel" or "log"
    dist_mode = "rel"
    delta_scale = 1e-3
    delta_abs = 1e-12

    # Fusion subset size (major speed knob)
    N_fusion = 16384*4           # corr/LSH computed on these rows only

    # LSH knobs
    proj_bits = 64
    num_tables = 10
    band_bits = 14
    max_bucket = 2048
    max_edges_per_bucket = None
    lsh_seed = 0

    # Corr computation inside buckets:
    # True => more stable counts, still fast on H100 via TF32 (recommended if N_fusion >= 8192)
    use_fp32_counts = True

    # Random pairs for edge density + triangle sample
    density_pairs = 200_000
    triangle_pairs = 500_000
    pair_batch = 8192*4

    # Plot top-k classes for module strength
    module_topk = 10

    # Path weight definition
    use_endpoint_norms = True

    # Analyze all checkpoints
    compute_all = True
    # ------------------

    base_dir = Path(base_dir_str)
    config_path = base_dir / "config.resolved.json"
    metrics_path = base_dir / "metrics.csv"

    out_root = base_dir / "analysis" / "path_fusion_bigbank_fast_with_module_strength"
    out_root.mkdir(parents=True, exist_ok=True)
    out_per = out_root / "per_checkpoint"
    out_per.mkdir(parents=True, exist_ok=True)

    with open(config_path) as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    if device.type == "cuda":
        print(f"[gpu] {torch.cuda.get_device_name(0)}")

    p = int(cfg["data"]["p"])
    train_fraction = float(cfg["data"]["train_fraction"])
    num_classes = p

    # Dataset / loaders
    spec = ModularAdditionSpec(p=p, train_fraction=train_fraction)
    train_idx, _ = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    # Big batch is usually good on H100
    full_loader = DataLoader(train_ds, batch_size=20000, shuffle=False, num_workers=0, pin_memory=True)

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

    tmp = {}
    for name, ep, pth in all_ckpts:
        tmp[ep] = (name, pth)
    all_ckpts_sorted = [(tmp[ep][0], ep, tmp[ep][1]) for ep in sorted(tmp.keys())]
    print(f"[ckpts] {len(all_ckpts_sorted)} checkpoints")

    metrics = _load_metrics(metrics_path)

    # Time-series storage
    epochs: List[int] = []
    test_acc: List[float] = []
    F_series: List[float] = []
    Neff_series: List[float] = []
    dens_series: List[float] = []
    M_series: List[np.ndarray] = []  # each (C,)

    fixed_bank: Optional[GatePathBank] = None
    lsh_tables = make_lsh_tables(proj_bits=proj_bits, num_tables=num_tables, band_bits=band_bits, seed=lsh_seed)

    tgrok: Optional[int] = None

    for i, (tag, ep, ckpt_path) in enumerate(all_ckpts_sorted):
        print(f"\n[{i+1}/{len(all_ckpts_sorted)}] epoch={ep} tag={tag} ckpt={ckpt_path.name}")
        load_checkpoint(model, ckpt_path, device)

        # Gates + labels
        G_list, y_all = capture_gates_full_dataset(model, full_loader, device)
        N = int(G_list[0].shape[0])
        print(f"[data] N={N}")

        # Probe for path-bank alive sampling
        probe_take = min(probe_N, N)
        probe_idx = torch.randperm(N, device=device)[:probe_take]

        if fixed_bank is None:
            fixed_bank = build_fixed_path_bank(
                hidden_dims=hidden_dims,
                G_list=G_list,
                device=device,
                P=P_bank,
                probe_idx=probe_idx,
                min_support_frac=min_support_frac,
                max_support_frac=max_support_frac,
            )
            print("[bank] built fixed bank")

        assert fixed_bank is not None
        P = int(fixed_bank.idx_h[0].shape[0])

        # weights
        bank_pb = GatePathBatch(idx_h=fixed_bank.idx_h)
        wP = gatepath_weights(linears, bank_pb, use_endpoint_norms=use_endpoint_norms).to(torch.float32)
        delta = compute_delta_from_w(wP, delta_scale=delta_scale, delta_abs=delta_abs)
        print(f"[dist] mode={dist_mode}, eps={eps}, delta={delta:.3e}")

        # Fusion subset rows
        Nf = min(N_fusion, N)
        fusion_idx = torch.randperm(N, device=device)[:Nf]

        # Build A_fusion + signatures + module strength in ONE streaming pass
        A_fusion, support_fusion, sigmask_cpu, M_classes = build_A_fusion_and_module_strength(
            G_list=G_list,
            y_all=y_all,
            bank=fixed_bank,
            wP=wP,
            num_classes=num_classes,
            fusion_idx=fusion_idx,
            proj_bits=proj_bits,
            proj_seed=ep + 12345,
            block_B=bank_block_B,
            dist_delta=delta,
        )

        # Save module strength vector
        M_np = M_classes.detach().cpu().numpy().astype(np.float32, copy=False)
        M_series.append(M_np)

        # Build fusion graph with LSH + union-find
        uf = UnionFind(P)
        total_edges_found = 0
        rng = np.random.default_rng(ep + 999)

        for t, bits in enumerate(lsh_tables):
            keys = keys_from_sigmask(sigmask_cpu, bits)
            order = np.argsort(keys, kind="mergesort")
            keys_sorted = keys[order]

            start = 0
            while start < P:
                k = keys_sorted[start]
                end = start + 1
                while end < P and keys_sorted[end] == k:
                    end += 1

                bucket = order[start:end]
                if bucket.size >= 2:
                    if bucket.size > max_bucket:
                        bucket = rng.choice(bucket, size=max_bucket, replace=False)

                    total_edges_found += process_bucket_full(
                        idx=bucket.astype(np.int32, copy=False),
                        A_fusion=A_fusion,
                        support_fusion=support_fusion,
                        wP=wP,
                        Nf=Nf,
                        rho0=rho0,
                        eps=eps,
                        dist_mode=dist_mode,
                        delta=delta,
                        uf=uf,
                        use_fp32_counts=use_fp32_counts,
                        max_edges_per_bucket=max_edges_per_bucket,
                    )

                start = end

            print(f"[LSH] table {t+1}/{len(lsh_tables)} edges_found={total_edges_found}")

        sizes = uf.component_sizes()
        F, Neff = order_params_from_sizes(sizes, P)

        # Edge density + triangle sample (random pairs, unbiased)
        dens_est, corr_s, dist_s = estimate_fused_density_random_pairs(
            A_fusion=A_fusion,
            support_fusion=support_fusion,
            wP=wP,
            rho0=rho0,
            eps=eps,
            dist_mode=dist_mode,
            delta=delta,
            num_pairs=max(density_pairs, triangle_pairs),
            batch_pairs=pair_batch,
            seed=ep + 2024,
        )

        # triangle plot
        save_triangle_hexbin(
            corr_s[:triangle_pairs],
            dist_s[:triangle_pairs],
            out_per / f"epoch{ep:04d}_triangle_hexbin.png",
            title=f"Epoch {ep} | {tag} | F={F:.3f} Neff={Neff:.1f} dens~{dens_est:.2e}",
        )

        # Bookkeeping
        epochs.append(ep)
        test_acc.append(nearest_metric_value(metrics, ep))
        F_series.append(F)
        Neff_series.append(Neff)
        dens_series.append(dens_est)

        if tgrok is None and F >= Fcrit:
            tgrok = ep

        print(f"[stats] F={F:.4f} Neff={Neff:.2f} dens_est={dens_est:.3e} edges_found={total_edges_found}")

        # cleanup pressure
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Plots
    plot_fusion_timeseries(
        epochs=epochs,
        test_acc=test_acc,
        F=F_series,
        Neff=Neff_series,
        edge_density=dens_series,
        Fcrit=Fcrit,
        outpath=out_root / "timeseries_fusion_order_params.png",
    )
    print(f"[saved] timeseries_fusion_order_params.png")

    M_by_epoch = np.stack(M_series, axis=0)  # (T,C)
    plot_module_strength_heatmap(
        epochs=epochs,
        M_by_epoch=M_by_epoch,
        outpath=out_root / "timeseries_module_strength_heatmap.png",
    )
    print(f"[saved] timeseries_module_strength_heatmap.png")

    plot_module_strength_topk(
        epochs=epochs,
        M_by_epoch=M_by_epoch,
        test_acc=test_acc,
        outpath=out_root / "timeseries_module_strength_topk.png",
        topk=module_topk,
    )
    print(f"[saved] timeseries_module_strength_topk.png")

    # Save stats
    stats_path = out_root / "stats.npz"
    np.savez(
        stats_path,
        epochs=np.array(epochs, dtype=np.int32),
        test_acc=np.array(test_acc, dtype=np.float32),
        F=np.array(F_series, dtype=np.float32),
        Neff=np.array(Neff_series, dtype=np.float32),
        edge_density=np.array(dens_series, dtype=np.float32),
        M_classes=M_by_epoch.astype(np.float32, copy=False),  # (T,C)
        rho0=np.array([rho0], dtype=np.float32),
        eps=np.array([eps], dtype=np.float32),
        Fcrit=np.array([Fcrit], dtype=np.float32),
        dist_mode=np.array([0 if dist_mode == "rel" else 1], dtype=np.int32),
        delta_scale=np.array([delta_scale], dtype=np.float32),
        delta_abs=np.array([delta_abs], dtype=np.float32),
        P_bank=np.array([P_bank], dtype=np.int32),
        N_fusion=np.array([N_fusion], dtype=np.int32),
        proj_bits=np.array([proj_bits], dtype=np.int32),
        num_tables=np.array([num_tables], dtype=np.int32),
        band_bits=np.array([band_bits], dtype=np.int32),
        max_bucket=np.array([max_bucket], dtype=np.int32),
        min_support_frac=np.array([min_support_frac], dtype=np.float32),
        max_support_frac=np.array([max_support_frac], dtype=np.float32),
        use_fp32_counts=np.array([1 if use_fp32_counts else 0], dtype=np.int32),
    )
    print(f"[saved] {stats_path}")

    if tgrok is None:
        print(f"[grok] never crossed Fcrit={Fcrit}. Max F={max(F_series) if F_series else float('nan'):.4f}")
    else:
        print(f"[grok] tgrok (first epoch F>=Fcrit) = {tgrok}")

    print(f"[done] outputs in {out_root}")


if __name__ == "__main__":
    main()
