#!/usr/bin/env python3
"""
path_fusion_grokking_metrics_lsh_nn.py

Implements the "make it decisive" fixes:

(A) Percolation: don't expect giant component if avg fused degree < 1
    - Reports k_hat = k_graph * fused_edge_frac each epoch
    - Computes percolation on:
        (1) uniform neighbor proposals
        (2) LSH(simhash) neighbor proposals (similarity-conditioned)

(B) Stabilize curves:
    - Uses deterministic seeds so random pairs and uniform neighbor proposals
      are identical across epochs (removes Monte Carlo jaggedness).

(C) Candidate quality:
    - Builds simhash signatures from centered activation vectors and LSH buckets.
    - Uses buckets to propose correlated candidates efficiently.

(D) Nearest-neighbor fused distance:
    d_nn(gamma) = min_{gamma': corr>=rho0} d_rel(gamma, gamma')
    - Computes conditional and unconditional summaries
    - Tracks Pr(no partner), E[d_nn | partner], quantiles.

(E) Uniform vs importance:
    - Uniform sampling over paths
    - Importance sampling with probs ∝ w^2 (configurable)

Outputs (under <base_dir>/analysis/path_fusion_grokking_metrics_lsh_nn/):
  - timeseries_fusion_metrics.png            (q,D,f + quantiles; uniform & importance)
  - timeseries_percolation.png              (giant_frac, N_eff, fused_edge_frac, k_hat; uniform & LSH, uniform & importance)
  - timeseries_nn.png                       (E[d_nn], tail quantiles, Pr(no partner); uniform & importance; uniform & LSH)
  - module_strength_heatmap_M2.png
  - module_strength_lines_top10_M2.png
  - stats.npz

Notes:
- A01 is (N,P) float16 0/1 on GPU.
- All corr computations use count-based Pearson corr for binary vectors.
- simhash signatures use centered vectors without explicitly materializing centered A:
    centered_dot = (A^T R) - (E[A] * sum(R))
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
# Perf knobs (H100)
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
# Gate capture + A01 building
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
    max_rounds: int = 20,
    block_probe: int = 8192,
    seed: int = 0,
) -> GatePathBank:
    """
    Faster bank builder:
      sample oversample*P candidates, keep those with support within [min,max] on probe.
      repeat until you fill P (or fallback).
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
    Gate-path weight WITHOUT idx0 or idx_out.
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
# Corr + distances
# ----------------------------

def corr_from_counts(sum_a: torch.Tensor, sum_b: torch.Tensor, sum_ab: torch.Tensor, N: int, eps: float = 1e-8) -> torch.Tensor:
    sum_a = sum_a.to(torch.float32)
    sum_b = sum_b.to(torch.float32)
    sum_ab = sum_ab.to(torch.float32)

    num = sum_ab - (sum_a * sum_b) / float(N)
    var_a = sum_a - (sum_a * sum_a) / float(N)
    var_b = sum_b - (sum_b * sum_b) / float(N)

    denom = torch.sqrt(torch.clamp(var_a, min=0.0)) * torch.sqrt(torch.clamp(var_b, min=0.0)) + eps
    corr = num / denom
    corr = torch.where(denom > 10 * eps, corr, torch.zeros_like(corr))
    return corr


def distance_rel(wa: torch.Tensor, wb: torch.Tensor, delta: float) -> torch.Tensor:
    return (wa - wb).abs() / (wa.abs() + wb.abs() + float(delta))


def distance_log(wa: torch.Tensor, wb: torch.Tensor, delta: float) -> torch.Tensor:
    return (torch.log(wa.abs() + float(delta)) - torch.log(wb.abs() + float(delta))).abs()


@torch.no_grad()
def batched_pair_corr_and_dist(
    A01: torch.Tensor,           # (N,P) float16
    sums: torch.Tensor,          # (P,) float32
    w: torch.Tensor,             # (P,) float32
    idx_a: torch.Tensor,         # (M,) long
    idx_b: torch.Tensor,         # (M,) long
    dist_mode: str,
    delta: float,
    N: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns corr(M,), dist(M,) on GPU.
    """
    Ai = A01.index_select(1, idx_a)  # (N,M) float16
    Bi = A01.index_select(1, idx_b)  # (N,M) float16
    sum_ab = (Ai * Bi).sum(dim=0).to(torch.float32)  # (M,)
    sum_a = sums.index_select(0, idx_a)
    sum_b = sums.index_select(0, idx_b)
    corr = corr_from_counts(sum_a, sum_b, sum_ab, N)

    wa = w.index_select(0, idx_a)
    wb = w.index_select(0, idx_b)
    if dist_mode == "rel":
        dist = distance_rel(wa, wb, delta)
    elif dist_mode == "log":
        dist = distance_log(wa, wb, delta)
    else:
        raise ValueError(f"dist_mode must be 'rel' or 'log', got {dist_mode}")
    return corr, dist


def make_importance_probs(w: torch.Tensor, mode: str = "w2") -> torch.Tensor:
    """
    Importance distribution over paths.
      mode="w2": probs ∝ w^2
      mode="abs": probs ∝ |w|
    """
    if mode == "w2":
        ww = (w * w).clamp(min=0.0)
    elif mode == "abs":
        ww = w.abs()
    else:
        raise ValueError("importance_mode must be 'w2' or 'abs'")
    ww = ww + 1e-12
    return ww / ww.sum()


# ----------------------------
# Stable random-pair metrics (uniform + importance)
# ----------------------------

@torch.no_grad()
def random_pair_metrics_stable(
    A01: torch.Tensor,
    w: torch.Tensor,
    rho0: float,
    eps: float,
    num_pairs: int,
    pair_batch: int,
    dist_mode: str,
    delta: float,
    seed: int,
    importance: bool,
    importance_mode: str = "w2",
    reservoir_size: int = 200_000,
) -> Dict[str, float]:
    """
    Streaming estimates over (stable) pairs:
      q = Pr(corr >= rho0)
      D = E[dist | corr >= rho0]
      f = Pr(corr >= rho0 AND dist <= eps)

    Also returns tail quantiles of dist among corr>=rho0 via a small reservoir.
    """
    device = A01.device
    N = int(A01.shape[0])
    P = int(A01.shape[1])
    sums = A01.sum(dim=0).to(torch.float32)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    probs = None
    if importance:
        probs = make_importance_probs(w, mode=importance_mode)

    total = 0
    cnt_corr = 0
    sum_dist_cond = 0.0
    cnt_fused = 0

    # reservoir for quantiles of dist | corr>=rho0
    res = []

    nb = (num_pairs + pair_batch - 1) // pair_batch
    for _ in range(nb):
        m = min(pair_batch, num_pairs - total)
        if m <= 0:
            break

        if not importance:
            ia = torch.randint(0, P, (m,), device=device, generator=gen)
            off = torch.randint(1, P, (m,), device=device, generator=gen)
            ib = (ia + off) % P
        else:
            ia = torch.multinomial(probs, m, replacement=True, generator=gen)
            ib = torch.multinomial(probs, m, replacement=True, generator=gen)
            # ensure ib != ia
            eq = (ib == ia)
            if eq.any():
                off = torch.randint(1, P, (int(eq.sum().item()),), device=device, generator=gen)
                ib[eq] = (ia[eq] + off) % P

        corr, dist = batched_pair_corr_and_dist(
            A01=A01, sums=sums, w=w, idx_a=ia, idx_b=ib,
            dist_mode=dist_mode, delta=delta, N=N
        )

        mask_corr = corr >= rho0
        cnt_corr_b = int(mask_corr.sum().item())
        if cnt_corr_b > 0:
            dsel = dist[mask_corr]
            sum_dist_cond += float(dsel.sum().item())
            # reservoir fill (biased but stable enough)
            if len(res) < reservoir_size:
                take = min(reservoir_size - len(res), dsel.numel())
                if take > 0:
                    # deterministic subsample
                    idx = torch.arange(dsel.numel(), device=device)[:take]
                    res.append(dsel.index_select(0, idx).detach().cpu().numpy())
        cnt_corr += cnt_corr_b

        mask_fused = mask_corr & (dist <= eps)
        cnt_fused += int(mask_fused.sum().item())

        total += m

    q = cnt_corr / max(1, total)
    D = (sum_dist_cond / max(1, cnt_corr)) if cnt_corr > 0 else float("nan")
    f = cnt_fused / max(1, total)

    if len(res) > 0:
        vals = np.concatenate(res, axis=0)
        q01 = float(np.quantile(vals, 0.01))
        q05 = float(np.quantile(vals, 0.05))
    else:
        q01 = float("nan")
        q05 = float("nan")

    return {
        "q": float(q),
        "D_mean": float(D),
        "D_q01": q01,
        "D_q05": q05,
        "f": float(f),
        "total_pairs": int(total),
        "cnt_corr": int(cnt_corr),
    }


# ----------------------------
# Simhash + LSH for candidate proposals
# ----------------------------

@torch.no_grad()
def simhash_uint32_from_A01(
    A01: torch.Tensor,          # (N,P) float16 0/1
    sums: torch.Tensor,         # (P,) float32
    n_bits: int = 32,
    seed: int = 123,
) -> np.ndarray:
    """
    Compute simhash for each path activation vector over samples.

    We want correlation-like similarity, so use centered vectors x = A[:,p] - mean(A[:,p]).
    For random hyperplanes r (±1), sign( r^T x ) is:
        sign( (A^T r) - mean(A) * sum(r) )

    Returns:
      sig: (P,) uint32 where bit b is the sign for hyperplane b.
    """
    device = A01.device
    N = int(A01.shape[0])
    P = int(A01.shape[1])
    assert n_bits <= 32

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # R: (N, n_bits) ±1 in float16
    R = torch.randint(0, 2, (N, n_bits), device=device, generator=gen, dtype=torch.int8)
    R = (R * 2 - 1).to(torch.float16)

    # S = A^T R : (P, n_bits)
    # keep float32 for stability
    S = (A01.transpose(0, 1) @ R).to(torch.float32)  # (P, B)
    sum_r = R.sum(dim=0).to(torch.float32)           # (B,)

    mean_a = (sums.to(torch.float32) / float(N)).unsqueeze(1)  # (P,1)
    centered = S - mean_a * sum_r.unsqueeze(0)                  # (P,B)
    bits = (centered > 0)                                       # bool

    # pack bits into uint32 (on GPU then move)
    sig = torch.zeros((P,), device=device, dtype=torch.int64)
    for b in range(n_bits):
        sig |= (bits[:, b].to(torch.int64) << b)

    return sig.detach().cpu().numpy().astype(np.uint32)


@dataclass
class LSHIndex:
    """
    Multi-table LSH on simhash bits.
    """
    n_bits_total: int
    tables_bits: List[np.ndarray]         # list of arrays of bit positions (len=bits_per_table)
    codes: List[np.ndarray]               # per table: (P,) uint32 code
    codes_sorted: List[np.ndarray]        # per table: sorted codes
    order_sorted: List[np.ndarray]        # per table: argsort indices

    @staticmethod
    def _code_from_sig(sig: np.ndarray, bit_positions: np.ndarray) -> np.ndarray:
        # code bit j is sig bit bit_positions[j]
        out = np.zeros(sig.shape[0], dtype=np.uint32)
        for j, bp in enumerate(bit_positions.tolist()):
            out |= ((sig >> np.uint32(bp)) & np.uint32(1)) << np.uint32(j)
        return out

    @classmethod
    def build(cls, sig: np.ndarray, n_bits_total: int, n_tables: int, bits_per_table: int, seed: int = 0) -> "LSHIndex":
        rng = np.random.default_rng(seed)
        tables_bits = []
        codes = []
        codes_sorted = []
        order_sorted = []

        for _ in range(n_tables):
            bits = rng.choice(n_bits_total, size=bits_per_table, replace=False).astype(np.int64)
            tables_bits.append(bits)
            code = cls._code_from_sig(sig, bits)
            order = np.argsort(code, kind="mergesort")
            codes.append(code)
            codes_sorted.append(code[order])
            order_sorted.append(order)

        return cls(
            n_bits_total=n_bits_total,
            tables_bits=tables_bits,
            codes=codes,
            codes_sorted=codes_sorted,
            order_sorted=order_sorted,
        )

    def _bucket_range(self, t: int, code_val: np.uint32) -> Tuple[int, int]:
        cs = self.codes_sorted[t]
        lo = int(np.searchsorted(cs, code_val, side="left"))
        hi = int(np.searchsorted(cs, code_val, side="right"))
        return lo, hi

    def sample_candidates_for_nodes(
        self,
        nodes: np.ndarray,
        k: int,
        seed: int,
        fallback_P: int,
        per_table: Optional[int] = None,
        max_tries: int = 10,
    ) -> np.ndarray:
        """
        For each node, sample k candidates from union of its buckets across tables.
        Deterministic given seed and current LSH buckets.

        Returns: (len(nodes), k) int64
        """
        rng = np.random.default_rng(seed)
        T = len(self.tables_bits)
        if per_table is None:
            per_table = max(1, k // T)

        out = np.empty((nodes.shape[0], k), dtype=np.int64)

        for ii, node in enumerate(nodes.tolist()):
            cand = []
            # gather candidates from buckets
            for t in range(T):
                code_val = self.codes[t][node]
                lo, hi = self._bucket_range(t, code_val)
                size = hi - lo
                if size <= 1:
                    continue
                take = min(per_table, size - 1)
                # sample indices within bucket
                # use sorted-order array to map back to node ids
                picks = rng.integers(lo, hi, size=take)
                ids = self.order_sorted[t][picks]
                # drop self
                ids = ids[ids != node]
                cand.extend(ids.tolist())

            # if not enough, try a few extra bucket samples
            tries = 0
            while len(cand) < k and tries < max_tries:
                t = rng.integers(0, T)
                code_val = self.codes[t][node]
                lo, hi = self._bucket_range(t, code_val)
                size = hi - lo
                if size > 1:
                    pick = int(rng.integers(lo, hi))
                    nid = int(self.order_sorted[t][pick])
                    if nid != node:
                        cand.append(nid)
                tries += 1

            # fill remainder with uniform fallback
            if len(cand) < k:
                need = k - len(cand)
                extra = rng.integers(0, fallback_P, size=need).tolist()
                # avoid self (cheap)
                extra = [x if x != node else (x + 1) % fallback_P for x in extra]
                cand.extend(extra)

            # truncate
            out[ii, :] = np.array(cand[:k], dtype=np.int64)

        return out


# ----------------------------
# Percolation metrics
# ----------------------------

class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n, dtype=np.int64)
        self.size = np.ones(n, dtype=np.int64)

    def find(self, a: int) -> int:
        p = self.parent[a]
        while p != self.parent[p]:
            self.parent[p] = self.parent[self.parent[p]]
            p = self.parent[p]
        self.parent[a] = p
        return p

    def union(self, a: int, b: int):
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def component_sizes(self) -> np.ndarray:
        for i in range(len(self.parent)):
            self.parent[i] = self.find(i)
        _, counts = np.unique(self.parent, return_counts=True)
        return counts


@torch.no_grad()
def percolation_metrics(
    A01: torch.Tensor,
    w: torch.Tensor,
    rho0: float,
    eps: float,
    k_graph: int,
    edge_batch: int,
    dist_mode: str,
    delta: float,
    seed: int,
    mode: str,
    lsh: Optional[LSHIndex],
    importance: bool,
    importance_mode: str = "w2",
    node_fraction: float = 1.0,
) -> Dict[str, float]:
    """
    Build a graph by having each node sample k_graph neighbors.

    mode:
      - "uniform": neighbors uniform random
      - "lsh": neighbors from LSH buckets (+ fallback uniform)

    importance:
      if True, dst neighbors are sampled from importance distribution (uniform mode)
      or fallback distribution (lsh mode). (This changes the graph definition; report separately.)
    """
    device = A01.device
    N = int(A01.shape[0])
    P = int(A01.shape[1])
    sums = A01.sum(dim=0).to(torch.float32)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    probs = None
    if importance:
        probs = make_importance_probs(w, mode=importance_mode)

    # nodes to process
    if node_fraction >= 1.0:
        nodes_np = np.arange(P, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        M = int(max(1, round(P * node_fraction)))
        nodes_np = rng.choice(P, size=M, replace=False).astype(np.int64)

    uf = UnionFind(P)

    fused_edges = 0
    processed = 0

    # propose edges in node batches to avoid huge arrays
    node_batch = 4096
    for s0 in range(0, nodes_np.shape[0], node_batch):
        batch_nodes = nodes_np[s0:s0 + node_batch]
        Bn = batch_nodes.shape[0]

        src = np.repeat(batch_nodes, k_graph).astype(np.int64)

        if mode == "uniform":
            if not importance:
                # deterministic uniform neighbors
                dst = torch.randint(0, P, (Bn * k_graph,), device=device, generator=gen).detach().cpu().numpy().astype(np.int64)
                # avoid self cheaply
                src_mod = src
                eq = (dst == src_mod)
                if eq.any():
                    dst[eq] = (dst[eq] + 1) % P
            else:
                # importance neighbors
                dst_t = torch.multinomial(probs, Bn * k_graph, replacement=True, generator=gen)
                dst = dst_t.detach().cpu().numpy().astype(np.int64)
                eq = (dst == src)
                if eq.any():
                    dst[eq] = (dst[eq] + 1) % P

        elif mode == "lsh":
            assert lsh is not None
            # deterministic bucket sampling; seed can be epoch-stable
            cand = lsh.sample_candidates_for_nodes(
                nodes=batch_nodes,
                k=k_graph,
                seed=seed,
                fallback_P=P,
                per_table=max(1, k_graph // max(1, len(lsh.tables_bits))),
            )
            dst = cand.reshape(-1).astype(np.int64)
            # if importance, bias fallback would require more plumbing; keep LSH as "similarity graph"
        else:
            raise ValueError("mode must be 'uniform' or 'lsh'")

        # process edges in chunks (GPU)
        src_t = torch.from_numpy(src).to(device=device, dtype=torch.long)
        dst_t = torch.from_numpy(dst).to(device=device, dtype=torch.long)

        for e0 in range(0, src_t.numel(), edge_batch):
            e1 = min(src_t.numel(), e0 + edge_batch)
            ia = src_t[e0:e1]
            ib = dst_t[e0:e1]

            corr, dist = batched_pair_corr_and_dist(
                A01=A01, sums=sums, w=w, idx_a=ia, idx_b=ib,
                dist_mode=dist_mode, delta=delta, N=N
            )
            mask = (corr >= rho0) & (dist <= eps)
            k = int(mask.sum().item())
            if k > 0:
                a_cpu = ia[mask].detach().cpu().numpy()
                b_cpu = ib[mask].detach().cpu().numpy()
                for uu, vv in zip(a_cpu, b_cpu):
                    uf.union(int(uu), int(vv))
                fused_edges += k

            processed += (e1 - e0)

    sizes = uf.component_sizes()
    # sanity: sizes must sum to P
    # N_eff must be <= P
    giant = int(sizes.max()) if sizes.size else 0
    giant_frac = giant / P

    denom = float((sizes.astype(np.float64) ** 2).sum()) if sizes.size else 1.0
    N_eff = (float(P) * float(P)) / max(1e-12, denom)

    fused_edge_frac = fused_edges / max(1, processed)
    k_hat = k_graph * fused_edge_frac

    return {
        "giant_frac": float(giant_frac),
        "N_eff": float(N_eff),
        "fused_edge_frac_sampled": float(fused_edge_frac),
        "k_hat": float(k_hat),
        "num_edges_fused": int(fused_edges),
        "num_edges_tested": int(processed),
        "nodes_fraction": float(node_fraction),
    }


# ----------------------------
# Nearest-neighbor fused distance
# ----------------------------

@torch.no_grad()
def nn_fused_distance_metrics(
    A01: torch.Tensor,
    w: torch.Tensor,
    rho0: float,
    dist_mode: str,
    delta: float,
    query_nodes: np.ndarray,         # (Q,)
    K_uniform: int,
    K_lsh: int,
    lsh: Optional[LSHIndex],
    seed: int,
    importance_candidates: bool,
    importance_mode: str = "w2",
    no_partner_value: float = 1.0,
    batch_pairs: int = 32768,
) -> Dict[str, float]:
    """
    For each query path γ, sample K candidates and compute:
      d_nn(γ) = min_{γ': corr>=rho0} dist(γ,γ')

    Returns:
      - mean_dnn_uncond (uses no_partner_value when no partner)
      - mean_dnn_cond   (only among those with partner)
      - q01/q05 of d_nn among partner
      - pr_no_partner
    """
    device = A01.device
    N = int(A01.shape[0])
    P = int(A01.shape[1])
    sums = A01.sum(dim=0).to(torch.float32)

    Q = int(query_nodes.shape[0])
    rng = np.random.default_rng(seed)

    probs = None
    if importance_candidates:
        probs = make_importance_probs(w, mode=importance_mode)

    # build candidate matrix (Q, K)
    cand_list = []

    if K_uniform > 0:
        # stable uniform candidates
        cand_u = rng.integers(0, P, size=(Q, K_uniform), dtype=np.int64)
        # avoid self
        for i in range(Q):
            cand_u[i, :] = np.where(cand_u[i, :] == query_nodes[i], (cand_u[i, :] + 1) % P, cand_u[i, :])
        cand_list.append(cand_u)

    if K_lsh > 0 and lsh is not None:
        cand_l = lsh.sample_candidates_for_nodes(
            nodes=query_nodes.astype(np.int64),
            k=K_lsh,
            seed=seed,
            fallback_P=P,
            per_table=max(1, K_lsh // max(1, len(lsh.tables_bits))),
        )
        cand_list.append(cand_l.astype(np.int64))

    if len(cand_list) == 0:
        raise ValueError("Need K_uniform>0 or K_lsh>0")

    cand = np.concatenate(cand_list, axis=1)  # (Q, Ktot)
    Ktot = cand.shape[1]

    # If importance_candidates, re-sample some columns with importance probs
    # (kept simple: replace the uniform portion)
    if importance_candidates and probs is not None and K_uniform > 0:
        gen = torch.Generator(device=device); gen.manual_seed(seed)
        imp = torch.multinomial(probs, Q * K_uniform, replacement=True, generator=gen).detach().cpu().numpy().astype(np.int64)
        imp = imp.reshape(Q, K_uniform)
        for i in range(Q):
            imp[i, :] = np.where(imp[i, :] == query_nodes[i], (imp[i, :] + 1) % P, imp[i, :])
        cand[:, :K_uniform] = imp

    # Flatten into pairs
    idx_a = np.repeat(query_nodes, Ktot).astype(np.int64)
    idx_b = cand.reshape(-1).astype(np.int64)

    idx_a_t = torch.from_numpy(idx_a).to(device=device, dtype=torch.long)
    idx_b_t = torch.from_numpy(idx_b).to(device=device, dtype=torch.long)

    best = torch.full((Q,), float("inf"), device=device, dtype=torch.float32)
    has_partner = torch.zeros((Q,), device=device, dtype=torch.bool)

    # process pairs in batches
    for s0 in range(0, idx_a_t.numel(), batch_pairs):
        s1 = min(idx_a_t.numel(), s0 + batch_pairs)
        ia = idx_a_t[s0:s1]
        ib = idx_b_t[s0:s1]
        corr, dist = batched_pair_corr_and_dist(
            A01=A01, sums=sums, w=w, idx_a=ia, idx_b=ib,
            dist_mode=dist_mode, delta=delta, N=N
        )
        mask = (corr >= rho0)
        if mask.any():
            # map these pair indices to query indices
            # pair j corresponds to query q = (global_pair_index // Ktot)
            g = torch.arange(s0, s1, device=device, dtype=torch.long)
            q_idx = (g // Ktot)
            q_sel = q_idx[mask]
            d_sel = dist[mask]
            # scatter-reduce: best[q] = min(best[q], d)
            best.index_put_((q_sel,), d_sel, accumulate=False)  # not a min-reduce!
            # workaround: do per unique q in this batch
            uq = torch.unique(q_sel)
            for q in uq.tolist():
                qq = int(q)
                dqq = d_sel[q_sel == qq]
                mqq = torch.min(dqq).item()
                if mqq < float(best[qq].item()):
                    best[qq] = float(mqq)
                has_partner[qq] = True

    best_cpu = best.detach().cpu().numpy()
    has_cpu = has_partner.detach().cpu().numpy()

    pr_no = float(np.mean(~has_cpu))
    # conditional stats among partners
    if has_cpu.any():
        vals = best_cpu[has_cpu]
        mean_cond = float(vals.mean())
        q01 = float(np.quantile(vals, 0.01))
        q05 = float(np.quantile(vals, 0.05))
    else:
        mean_cond = float("nan")
        q01 = float("nan")
        q05 = float("nan")

    # unconditional: replace inf with no_partner_value
    best_un = np.where(np.isfinite(best_cpu), best_cpu, float(no_partner_value))
    mean_un = float(best_un.mean())

    return {
        "mean_dnn_uncond": mean_un,
        "mean_dnn_cond": mean_cond,
        "q01_dnn_cond": q01,
        "q05_dnn_cond": q05,
        "pr_no_partner": pr_no,
        "Q": int(Q),
        "Ktot": int(Ktot),
    }


# ----------------------------
# Module strengths (corrected)
# ----------------------------

@torch.no_grad()
def module_strengths(
    A01: torch.Tensor,    # (N,P) float16
    y: torch.Tensor,      # (N,) long
    w: torch.Tensor,      # (P,) float32
    num_classes: int,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """
    s_{γ,c} = corr(A[:,γ], y^(c)) (point-biserial)
    M2_c = Σγ wγ^2 s_{γ,c}^2  (stable, no sign cancellation)
    """
    device = A01.device
    N = int(A01.shape[0])
    P = int(A01.shape[1])

    sum_a = A01.sum(dim=0).to(torch.float32)              # (P,)
    Ea = sum_a / float(N)                                 # (P,)
    var_a = Ea - Ea * Ea                                   # (P,)
    sd_a = torch.sqrt(torch.clamp(var_a, min=0.0)) + eps   # (P,)

    C = int(num_classes)
    Y = F.one_hot(y, num_classes=C).to(device=device, dtype=torch.float16)  # (N,C)
    Nc = Y.sum(dim=0).to(torch.float32)                   # (C,)
    Ey = Nc / float(N)                                     # (C,)
    var_y = Ey - Ey * Ey                                   # (C,)
    sd_y = torch.sqrt(torch.clamp(var_y, min=0.0)) + eps   # (C,)

    class_sum = (Y.transpose(0, 1) @ A01).to(torch.float32)  # (C,P)
    Eay = class_sum / float(N)                                # (C,P)

    numer = Eay - (Ey[:, None] * Ea[None, :])                 # (C,P)
    denom = (sd_y[:, None] * sd_a[None, :]) + eps             # (C,P)
    s = numer / denom
    s = torch.where(torch.isfinite(s), s, torch.zeros_like(s))

    w2 = w * w
    M2 = (w2[None, :] * (s * s)).sum(dim=1)     # (C,)
    M2n = M2 / (w2.sum() + 1e-12)

    return {"M2": M2, "M2n": M2n}


# ----------------------------
# Plotting
# ----------------------------

def plot_timeseries_fusion(
    epochs: List[int],
    test_acc: List[float],
    outpath: Path,
    rho0: float,
    eps: float,
    dist_mode: str,
    uni: Dict[str, List[float]],
    imp: Dict[str, List[float]],
):
    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)

    axes[0].plot(epochs, uni["q"], marker="o", label="q uniform")
    axes[0].plot(epochs, imp["q"], marker="o", label="q importance", alpha=0.8)
    axes[0].set_ylabel(f"q(t)=Pr(corr≥{rho0})")
    axes[0].grid(alpha=0.2)
    axes[0].legend()

    axes[1].plot(epochs, uni["D_mean"], marker="o", label="D mean uniform")
    axes[1].plot(epochs, imp["D_mean"], marker="o", label="D mean importance", alpha=0.8)
    axes[1].plot(epochs, uni["D_q05"], linestyle="--", alpha=0.6, label="D q05 uniform")
    axes[1].plot(epochs, imp["D_q05"], linestyle="--", alpha=0.6, label="D q05 importance")
    axes[1].set_ylabel(f"D(t)=E[d|corr≥{rho0}]  ({dist_mode})")
    axes[1].grid(alpha=0.2)
    axes[1].legend(ncol=2, fontsize=9)

    axes[2].plot(epochs, uni["f"], marker="o", label="f uniform")
    axes[2].plot(epochs, imp["f"], marker="o", label="f importance", alpha=0.8)
    axes[2].set_ylabel(f"f(t)=Pr(corr≥{rho0} & d≤{eps})")
    axes[2].grid(alpha=0.2)
    axes[2].legend()

    ax2 = axes[3].twinx()
    axes[3].plot(epochs, test_acc, linestyle="--", alpha=0.7, label="test_acc")
    axes[3].set_ylabel("test_acc")
    axes[3].grid(alpha=0.2)
    axes[3].set_xlabel("epoch")

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_timeseries_perc(
    epochs: List[int],
    test_acc: List[float],
    outpath: Path,
    perc_uniform: Dict[str, List[float]],
    perc_lsh: Dict[str, List[float]],
):
    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)

    ax2 = axes[0].twinx()
    axes[0].plot(epochs, perc_uniform["giant_frac"], marker="o", label="giant_frac (uniform)")
    axes[0].plot(epochs, perc_lsh["giant_frac"], marker="o", label="giant_frac (LSH)", alpha=0.9)
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4, label="test_acc")
    axes[0].set_ylabel("giant_frac")
    ax2.set_ylabel("test_acc")
    axes[0].grid(alpha=0.2)
    axes[0].legend(loc="upper left")
    ax2.legend(loc="upper right")

    axes[1].plot(epochs, perc_uniform["N_eff"], marker="o", label="N_eff (uniform)")
    axes[1].plot(epochs, perc_lsh["N_eff"], marker="o", label="N_eff (LSH)", alpha=0.9)
    axes[1].set_ylabel("N_eff (PR of component sizes)")
    axes[1].grid(alpha=0.2)
    axes[1].legend()

    axes[2].plot(epochs, perc_uniform["fused_edge_frac"], marker="o", label="fused_edge_frac (uniform)")
    axes[2].plot(epochs, perc_lsh["fused_edge_frac"], marker="o", label="fused_edge_frac (LSH)", alpha=0.9)
    axes[2].set_ylabel("fused_edge_frac (sampled)")
    axes[2].grid(alpha=0.2)
    axes[2].legend()

    axes[3].plot(epochs, perc_uniform["k_hat"], marker="o", label="k_hat (uniform)")
    axes[3].plot(epochs, perc_lsh["k_hat"], marker="o", label="k_hat (LSH)", alpha=0.9)
    axes[3].axhline(1.0, linestyle="--", alpha=0.5)
    axes[3].set_ylabel("avg fused degree estimate k_hat")
    axes[3].set_xlabel("epoch")
    axes[3].grid(alpha=0.2)
    axes[3].legend()

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_timeseries_nn(
    epochs: List[int],
    test_acc: List[float],
    outpath: Path,
    nn_uni: Dict[str, List[float]],
    nn_imp: Dict[str, List[float]],
):
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

    ax2 = axes[0].twinx()
    axes[0].plot(epochs, nn_uni["mean_cond"], marker="o", label="E[d_nn | partner] uniform")
    axes[0].plot(epochs, nn_imp["mean_cond"], marker="o", label="E[d_nn | partner] importance", alpha=0.9)
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4, label="test_acc")
    axes[0].set_ylabel("mean d_nn (cond)")
    ax2.set_ylabel("test_acc")
    axes[0].grid(alpha=0.2)
    axes[0].legend(loc="upper left")
    ax2.legend(loc="upper right")

    axes[1].plot(epochs, nn_uni["q05_cond"], marker="o", label="q05 d_nn (cond) uniform")
    axes[1].plot(epochs, nn_imp["q05_cond"], marker="o", label="q05 d_nn (cond) importance", alpha=0.9)
    axes[1].plot(epochs, nn_uni["q01_cond"], marker="o", alpha=0.7, label="q01 uniform")
    axes[1].plot(epochs, nn_imp["q01_cond"], marker="o", alpha=0.7, label="q01 importance")
    axes[1].set_ylabel("tail quantiles of d_nn")
    axes[1].grid(alpha=0.2)
    axes[1].legend(ncol=2, fontsize=9)

    axes[2].plot(epochs, nn_uni["pr_no_partner"], marker="o", label="Pr(no partner) uniform")
    axes[2].plot(epochs, nn_imp["pr_no_partner"], marker="o", label="Pr(no partner) importance", alpha=0.9)
    axes[2].set_ylabel("Pr(no partner)")
    axes[2].set_xlabel("epoch")
    axes[2].grid(alpha=0.2)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_module_heatmap(M: np.ndarray, outpath: Path, title: str):
    plt.figure(figsize=(12, 5))
    plt.imshow(M, aspect="auto")
    plt.colorbar(label="M2n")
    plt.title(title)
    plt.xlabel("class")
    plt.ylabel("epoch index")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_module_lines_topk(M: np.ndarray, epochs: List[int], test_acc: List[float], outpath: Path, k: int = 10):
    var = M.var(axis=0)
    top = np.argsort(var)[-k:][::-1]

    plt.figure(figsize=(12, 5))
    for c in top:
        plt.plot(epochs, M[:, c], marker="o", label=f"class {c}")
    ax2 = plt.gca().twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4, label="test_acc")
    plt.xlabel("epoch")
    plt.ylabel("M2n")
    ax2.set_ylabel("test_acc")
    plt.title(f"Top-{k} class module strengths (M2n) by variance")
    plt.grid(alpha=0.2)
    lines1, labels1 = plt.gca().get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    plt.legend(lines1 + lines2, labels1 + labels2, loc="best", ncol=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


# ----------------------------
# Main
# ----------------------------

def main():
    enable_fast_gpu()

    # =========================
    # CONFIG (recommended for depth=3 width=256 on H100)
    # =========================
    base_dir_str = "/home/goring/path_kernel/runs/antigrokking_mnist_1301/antigrokking_20260113_160403_seed0_mnist_ts1000_a1_wd0"

    # Bank size (P paths)
    P_bank = 524288*4#262144  # try 524288 if you want denser

    # Build A01 in blocks (controls temp memory)
    block_B_bank = 32768  # 8192/16384/32768

    # Dead-path filtering on probe (recommended)
    probe_N = 8192
    min_support_frac = 0.01
    max_support_frac = 0.99
    bank_oversample = 3
    bank_seed = 123

    # Fusion thresholds
    rho0 = 0.95
    dist_mode = "rel"     # "rel" or "log"
    delta = 1e-6
    eps_dist = 0.30       # 0.1 is often too strict given observed D ~ 0.7

    # Random-pair Monte Carlo (stable across epochs by seed)
    num_pairs_random = 50_000_000
    pair_batch = 65536
    seed_pairs_uniform = 111
    seed_pairs_importance = 222
    importance_mode = "w2"     # "w2" or "abs"

    # LSH(simhash)
    simhash_bits = 32
    lsh_tables = 6
    lsh_bits_per_table = 12
    lsh_seed = 999
    simhash_seed = 777

    # Percolation graphs
    edge_batch = 32768
    node_fraction = 1.0        # set <1 for speed if needed
    k_graph_uniform = 128
    k_graph_lsh = 512
    seed_graph_uniform = 333
    seed_graph_lsh = 444

    # NN metrics (evaluate on Q query nodes)
    P_nn_eval = 32768
    K_nn_uniform = 256
    K_nn_lsh = 768
    seed_nn_uniform = 555
    seed_nn_importance = 666
    nn_no_partner_value = 1.0
    nn_pair_batch = 32768

    # Analyze all checkpoints
    compute_all = True
    # =========================

    base_dir = Path(base_dir_str)
    config_path = base_dir / "config.resolved.json"
    metrics_path = base_dir / "metrics.csv"

    out_root = base_dir / "analysis" / "path_fusion_grokking_metrics_lsh_nn2"
    out_root.mkdir(parents=True, exist_ok=True)

    with open(config_path) as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    p = int(cfg["data"]["p"])
    train_fraction = float(cfg["data"]["train_fraction"])

    # Dataset / loaders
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

    # Metrics
    metrics = _load_metrics(metrics_path)

    # Fixed bank built once
    fixed_bank: Optional[GatePathBank] = None

    # Stable NN query set (uniform) chosen once after bank exists
    nn_query_uniform: Optional[np.ndarray] = None

    # Timeseries storage
    epochs: List[int] = []
    test_acc: List[float] = []

    # random-pair fusion metrics
    uni_f = {"q": [], "D_mean": [], "D_q01": [], "D_q05": [], "f": []}
    imp_f = {"q": [], "D_mean": [], "D_q01": [], "D_q05": [], "f": []}

    # percolation metrics (uniform vs LSH graphs; both uniform sampling)
    perc_uni = {"giant_frac": [], "N_eff": [], "fused_edge_frac": [], "k_hat": []}
    perc_lsh = {"giant_frac": [], "N_eff": [], "fused_edge_frac": [], "k_hat": []}

    # NN metrics (uniform queries; uniform vs importance candidates)
    nn_uni = {"mean_cond": [], "q01_cond": [], "q05_cond": [], "pr_no_partner": []}
    nn_imp = {"mean_cond": [], "q01_cond": [], "q05_cond": [], "pr_no_partner": []}

    # module strengths
    M2n_hist: List[np.ndarray] = []
    C = p

    for i, (tag, ep, ckpt_path) in enumerate(all_ckpts_sorted):
        print(f"\n[{i+1}/{len(all_ckpts_sorted)}] epoch={ep} tag={tag} ckpt={ckpt_path.name}")
        load_checkpoint(model, ckpt_path, device)

        # capture gates + labels
        G_list, y_all = capture_gates_full_dataset(model, full_loader, device)
        N = int(y_all.shape[0])
        print(f"[data] N={N}, P_bank={P_bank}")

        # probe indices for this checkpoint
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

        # A01 for bank
        A01 = build_A01_for_bank(G_list, fixed_bank, block_B=block_B_bank)
        sums = A01.sum(dim=0).to(torch.float32)

        # weights
        w = gatepath_weights(linears, fixed_bank, use_endpoint_norms=True).to(torch.float32)

        # build LSH index for this checkpoint (depends on current gates)
        sig = simhash_uint32_from_A01(A01=A01, sums=sums, n_bits=simhash_bits, seed=simhash_seed)
        lsh = LSHIndex.build(
            sig=sig,
            n_bits_total=simhash_bits,
            n_tables=lsh_tables,
            bits_per_table=lsh_bits_per_table,
            seed=lsh_seed,
        )
        print(f"[lsh] built simhash+LSH (bits={simhash_bits}, tables={lsh_tables}, bits/table={lsh_bits_per_table})")

        # stable random-pair metrics
        rp_u = random_pair_metrics_stable(
            A01=A01, w=w, rho0=rho0, eps=eps_dist,
            num_pairs=num_pairs_random, pair_batch=pair_batch,
            dist_mode=dist_mode, delta=delta,
            seed=seed_pairs_uniform,
            importance=False,
            importance_mode=importance_mode,
        )
        rp_i = random_pair_metrics_stable(
            A01=A01, w=w, rho0=rho0, eps=eps_dist,
            num_pairs=num_pairs_random, pair_batch=pair_batch,
            dist_mode=dist_mode, delta=delta,
            seed=seed_pairs_importance,
            importance=True,
            importance_mode=importance_mode,
        )
        for k in ["q", "D_mean", "D_q01", "D_q05", "f"]:
            uni_f[k].append(float(rp_u[k]))
            imp_f[k].append(float(rp_i[k]))
        print(f"[pairs uniform] q={rp_u['q']:.6f} D={rp_u['D_mean']:.4f} f={rp_u['f']:.6f} cnt_corr={rp_u['cnt_corr']}")
        print(f"[pairs imp]     q={rp_i['q']:.6f} D={rp_i['D_mean']:.4f} f={rp_i['f']:.6f} cnt_corr={rp_i['cnt_corr']}")

        # percolation: uniform neighbor graph
        pm_u = percolation_metrics(
            A01=A01, w=w, rho0=rho0, eps=eps_dist,
            k_graph=k_graph_uniform, edge_batch=edge_batch,
            dist_mode=dist_mode, delta=delta,
            seed=seed_graph_uniform,
            mode="uniform",
            lsh=None,
            importance=False,
            importance_mode=importance_mode,
            node_fraction=node_fraction,
        )
        perc_uni["giant_frac"].append(pm_u["giant_frac"])
        perc_uni["N_eff"].append(pm_u["N_eff"])
        perc_uni["fused_edge_frac"].append(pm_u["fused_edge_frac_sampled"])
        perc_uni["k_hat"].append(pm_u["k_hat"])

        # percolation: LSH neighbor graph
        pm_l = percolation_metrics(
            A01=A01, w=w, rho0=rho0, eps=eps_dist,
            k_graph=k_graph_lsh, edge_batch=edge_batch,
            dist_mode=dist_mode, delta=delta,
            seed=seed_graph_lsh,
            mode="lsh",
            lsh=lsh,
            importance=False,
            importance_mode=importance_mode,
            node_fraction=node_fraction,
        )
        perc_lsh["giant_frac"].append(pm_l["giant_frac"])
        perc_lsh["N_eff"].append(pm_l["N_eff"])
        perc_lsh["fused_edge_frac"].append(pm_l["fused_edge_frac_sampled"])
        perc_lsh["k_hat"].append(pm_l["k_hat"])

        print(f"[graph uniform] giant={pm_u['giant_frac']:.4f} N_eff={pm_u['N_eff']:.1f} edge_frac={pm_u['fused_edge_frac_sampled']:.6f} k_hat={pm_u['k_hat']:.3f}")
        print(f"[graph LSH]     giant={pm_l['giant_frac']:.4f} N_eff={pm_l['N_eff']:.1f} edge_frac={pm_l['fused_edge_frac_sampled']:.6f} k_hat={pm_l['k_hat']:.3f}")

        # NN query set (uniform) fixed once
        if nn_query_uniform is None:
            rng = np.random.default_rng(seed_nn_uniform)
            Q = min(P_nn_eval, P_bank)
            nn_query_uniform = rng.choice(P_bank, size=Q, replace=False).astype(np.int64)
            print(f"[nn] fixed uniform query set Q={Q}")

        assert nn_query_uniform is not None

        # NN: uniform candidates (mix uniform+LSH)
        nn_u = nn_fused_distance_metrics(
            A01=A01, w=w, rho0=rho0,
            dist_mode=dist_mode, delta=delta,
            query_nodes=nn_query_uniform,
            K_uniform=K_nn_uniform,
            K_lsh=K_nn_lsh,
            lsh=lsh,
            seed=seed_nn_uniform,
            importance_candidates=False,
            importance_mode=importance_mode,
            no_partner_value=nn_no_partner_value,
            batch_pairs=nn_pair_batch,
        )
        nn_uni["mean_cond"].append(nn_u["mean_dnn_cond"])
        nn_uni["q01_cond"].append(nn_u["q01_dnn_cond"])
        nn_uni["q05_cond"].append(nn_u["q05_dnn_cond"])
        nn_uni["pr_no_partner"].append(nn_u["pr_no_partner"])

        # NN: importance candidates (mix importance+LSH)
        nn_i = nn_fused_distance_metrics(
            A01=A01, w=w, rho0=rho0,
            dist_mode=dist_mode, delta=delta,
            query_nodes=nn_query_uniform,
            K_uniform=K_nn_uniform,
            K_lsh=K_nn_lsh,
            lsh=lsh,
            seed=seed_nn_importance,
            importance_candidates=True,
            importance_mode=importance_mode,
            no_partner_value=nn_no_partner_value,
            batch_pairs=nn_pair_batch,
        )
        nn_imp["mean_cond"].append(nn_i["mean_dnn_cond"])
        nn_imp["q01_cond"].append(nn_i["q01_dnn_cond"])
        nn_imp["q05_cond"].append(nn_i["q05_dnn_cond"])
        nn_imp["pr_no_partner"].append(nn_i["pr_no_partner"])

        print(f"[nn uniform]    mean_cond={nn_u['mean_dnn_cond']:.4f} pr_no={nn_u['pr_no_partner']:.3f} q05={nn_u['q05_dnn_cond']:.4f}")
        print(f"[nn importance] mean_cond={nn_i['mean_dnn_cond']:.4f} pr_no={nn_i['pr_no_partner']:.3f} q05={nn_i['q05_dnn_cond']:.4f}")

        # module strengths
        ms = module_strengths(A01=A01, y=y_all, w=w, num_classes=C)
        M2n_hist.append(ms["M2n"].detach().cpu().numpy())

        # bookkeeping
        epochs.append(ep)
        test_acc.append(nearest_metric_value(metrics, ep))

        # cleanup
        del G_list
        torch.cuda.empty_cache()

    # Stack module strengths: (T, C)
    M2n_mat = np.stack(M2n_hist, axis=0)

    # Plots
    plot_timeseries_fusion(
        epochs=epochs, test_acc=test_acc,
        outpath=out_root / "timeseries_fusion_metrics.png",
        rho0=rho0, eps=eps_dist, dist_mode=dist_mode,
        uni=uni_f, imp=imp_f
    )
    print("[saved] timeseries_fusion_metrics.png")

    plot_timeseries_perc(
        epochs=epochs, test_acc=test_acc,
        outpath=out_root / "timeseries_percolation.png",
        perc_uniform=perc_uni, perc_lsh=perc_lsh
    )
    print("[saved] timeseries_percolation.png")

    plot_timeseries_nn(
        epochs=epochs, test_acc=test_acc,
        outpath=out_root / "timeseries_nn.png",
        nn_uni=nn_uni, nn_imp=nn_imp
    )
    print("[saved] timeseries_nn.png")

    plot_module_heatmap(
        M=M2n_mat,
        outpath=out_root / "module_strength_heatmap_M2.png",
        title="Module strength heatmap (M2n = Σ w^2 s^2) over epochs",
    )
    print("[saved] module_strength_heatmap_M2.png")

    plot_module_lines_topk(
        M=M2n_mat,
        epochs=epochs,
        test_acc=test_acc,
        outpath=out_root / "module_strength_lines_top10_M2.png",
        k=10,
    )
    print("[saved] module_strength_lines_top10_M2.png")

    # Save stats
    np.savez(
        out_root / "stats.npz",
        epochs=np.array(epochs),
        test_acc=np.array(test_acc),
        rho0=np.array([rho0], dtype=np.float32),
        eps_dist=np.array([eps_dist], dtype=np.float32),
        dist_mode=np.array([0 if dist_mode == "rel" else 1], dtype=np.int32),

        q_uniform=np.array(uni_f["q"]),
        D_mean_uniform=np.array(uni_f["D_mean"]),
        D_q01_uniform=np.array(uni_f["D_q01"]),
        D_q05_uniform=np.array(uni_f["D_q05"]),
        f_uniform=np.array(uni_f["f"]),

        q_importance=np.array(imp_f["q"]),
        D_mean_importance=np.array(imp_f["D_mean"]),
        D_q01_importance=np.array(imp_f["D_q01"]),
        D_q05_importance=np.array(imp_f["D_q05"]),
        f_importance=np.array(imp_f["f"]),

        giant_frac_uniform_graph=np.array(perc_uni["giant_frac"]),
        N_eff_uniform_graph=np.array(perc_uni["N_eff"]),
        fused_edge_frac_uniform_graph=np.array(perc_uni["fused_edge_frac"]),
        k_hat_uniform_graph=np.array(perc_uni["k_hat"]),

        giant_frac_lsh_graph=np.array(perc_lsh["giant_frac"]),
        N_eff_lsh_graph=np.array(perc_lsh["N_eff"]),
        fused_edge_frac_lsh_graph=np.array(perc_lsh["fused_edge_frac"]),
        k_hat_lsh_graph=np.array(perc_lsh["k_hat"]),

        nn_mean_cond_uniform=np.array(nn_uni["mean_cond"]),
        nn_q01_cond_uniform=np.array(nn_uni["q01_cond"]),
        nn_q05_cond_uniform=np.array(nn_uni["q05_cond"]),
        nn_pr_no_partner_uniform=np.array(nn_uni["pr_no_partner"]),

        nn_mean_cond_importance=np.array(nn_imp["mean_cond"]),
        nn_q01_cond_importance=np.array(nn_imp["q01_cond"]),
        nn_q05_cond_importance=np.array(nn_imp["q05_cond"]),
        nn_pr_no_partner_importance=np.array(nn_imp["pr_no_partner"]),

        M2n=M2n_mat,
        P_bank=np.array([P_bank], dtype=np.int64),
        num_pairs_random=np.array([num_pairs_random], dtype=np.int64),
        k_graph_uniform=np.array([k_graph_uniform], dtype=np.int64),
        k_graph_lsh=np.array([k_graph_lsh], dtype=np.int64),
        simhash_bits=np.array([simhash_bits], dtype=np.int64),
        lsh_tables=np.array([lsh_tables], dtype=np.int64),
        lsh_bits_per_table=np.array([lsh_bits_per_table], dtype=np.int64),
        delta=np.array([delta], dtype=np.float32),
    )
    print("[saved] stats.npz")
    print(f"[done] outputs in {out_root}")


if __name__ == "__main__":
    main()
