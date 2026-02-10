#!/usr/bin/env python3
"""
path_fusion_gatepaths_corrected3.py

This is the "idx0/idx_out removed" + "importance + tau-sweep + PR fixes" version.

WHAT'S NEW vs your corrected2 version
-------------------------------------
(1) q_tau fixes / additions (bank-based, exact, importance-weighted)
    - q_pair_global_tau: same as before (from massive random path-pair sampling across space)
    - q_bank_tau_exact: EXACT fraction of pairs inside the FIXED bank with corr>=tau (no sampling noise)
    - q_topK_tau: restrict to top-K IMPORTANT nodes (importance = ||z_gamma||) and compute exact pair fraction
    - q_wt_tau: importance-weighted pair probability Pr(R_ij>=tau) when i,j sampled ~ importance

(2) "corr≈1" diagnostics
    - per-checkpoint: R heatmap in -log10(1-corr) scale to make corr→1 structure visible
    - time-series: exact tail fractions inside bank at thresholds {0.95, 0.99, 0.999} with log-y plot

(3) Percolation tau-sweep per checkpoint (in the FIXED bank)
    - compute giant component fraction as a function of tau on a grid
    - save a heatmap "percolation_tau_sweep.png" + test_acc below

(4) Residual concentration PR bug hardened
    - PR over eigenmodes now computed as (sum e)^2 / sum(e^2), clamped to <=P, float64, safe for tiny energy

(5) Strongest new plot: effective dimension of the learning drive
    - z_gamma = <phi_gamma, r>  (vector over outputs)
    - a_gamma = ||z_gamma||_2
    - PR_features(z) = (sum a^2)^2 / sum a^4  (bounded by P)
    - saved as "effective_dimension_prz.png"

Outputs under:
  <base_dir>/analysis/path_fusion_gatepaths_corrected3/

NOTE
----
This script still does the expensive "num_pairs=10_000_000" massive sampling per checkpoint.
If you want faster iteration, cut num_pairs or set compute_all=False.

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
# Utilities / model discovery
# ----------------------------

def _build_model_from_cfg(cfg: dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    model_cfg = cfg.get("model", {})
    width = int(model_cfg.get("width", 256))
    depth = int(model_cfg.get("depth", 3))
    bias = bool(model_cfg.get("bias", True))

    mlp_cfg = MLPConfig(d_in=d_in, d_out=d_out, width=width, depth=depth, bias=bias)
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)
    return model


def load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    if isinstance(state, dict):
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def get_linear_layers(model: torch.nn.Module) -> Tuple[List[torch.nn.Linear], List[str]]:
    """
    Returns all Linear layers in forward order for the MLP: [W1, W2, ..., W_{L+1}]
    where W_{L+1} is output.
    """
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


# ----------------------------
# Data capture per checkpoint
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
    G_list = [torch.cat(chunks, dim=0).contiguous() for chunks in g_list_accum]  # each (N, d_l) bool
    y_all = torch.cat(ys, dim=0).contiguous()
    return G_list, y_all


@torch.no_grad()
def compute_residual_logits_grad(model: ReLUMLP, loader: DataLoader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Full CE residual per sample: r = p - one_hot(y)  (N x d_out)
    Also returns p_correct (N,)
    """
    model.eval()
    rs, pcs = [], []
    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.long)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)  # (B, d_out)
        p_corr = probs.gather(1, y.view(-1, 1)).squeeze(1)
        r = probs.clone()
        r[torch.arange(r.shape[0], device=device), y] -= 1.0
        rs.append(r)
        pcs.append(p_corr)
    R = torch.cat(rs, dim=0).contiguous()
    P = torch.cat(pcs, dim=0).contiguous()
    return R, P


# ----------------------------
# Gate-path sampling (NO idx0, NO idx_out)
# ----------------------------

@dataclass
class GatePathBatch:
    idx_h: List[torch.Tensor]   # L tensors each (B,)


def sample_gate_paths(batch_size: int, hidden_dims: List[int], device: torch.device) -> GatePathBatch:
    idx_h = [torch.randint(0, d, (batch_size,), device=device) for d in hidden_dims]
    return GatePathBatch(idx_h=idx_h)


def gatepath_weights(
    linears: List[torch.nn.Linear],
    pb: GatePathBatch,
    use_endpoint_norms: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Gate-path weight WITHOUT idx0 or idx_out.

    linears = [W1 (h1 x in), W2 (h2 x h1), ..., W_L (hL x h_{l-1}), Wout (out x hL)]
    pb.idx_h = [i1, i2, ..., iL]

    Default:
      w = ||W1[i1,:]||_2 * Π_{l=2..L} W_l[i_l, i_{l-1}] * ||Wout[:, iL]||_2
    """
    L = len(pb.idx_h)
    B = pb.idx_h[0].shape[0]
    device = pb.idx_h[0].device

    w = torch.ones((B,), device=device, dtype=torch.float32)

    if use_endpoint_norms:
        W1 = linears[0].weight  # (h1, in)
        row_norms = torch.norm(W1, p=2, dim=1).to(torch.float32)  # (h1,)
        w = w * (row_norms.index_select(0, pb.idx_h[0]) + eps)

    for l in range(1, L):
        W = linears[l].weight  # (h_{l+1}, h_l)
        w = w * W[pb.idx_h[l], pb.idx_h[l - 1]].to(torch.float32)

    if use_endpoint_norms:
        Wout = linears[L].weight  # (out, hL)
        col_norms = torch.norm(Wout, p=2, dim=0).to(torch.float32)  # (hL,)
        w = w * (col_norms.index_select(0, pb.idx_h[-1]) + eps)

    return w


# ----------------------------
# Activation & correlation (block over paths to control memory)
# ----------------------------

def corr_from_counts(sum_a: torch.Tensor, sum_b: torch.Tensor, sum_ab: torch.Tensor, N: int, eps: float = 1e-8) -> torch.Tensor:
    """
    Pearson corr for binary vectors given counts:
      sum_a = Σ a
      sum_b = Σ b
      sum_ab = Σ (a&b)
    """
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


@torch.no_grad()
def activation_and_counts_block(
    G_list: List[torch.Tensor],
    pa: GatePathBatch,
    pb: GatePathBatch,
    block_start: int,
    block_end: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes (sum_a, sum_b, sum_ab) for paths in [block_start:block_end].
    Allocates only (N x block_B) bool matrices.
    """
    idx_a = [t[block_start:block_end] for t in pa.idx_h]
    idx_b = [t[block_start:block_end] for t in pb.idx_h]

    A = G_list[0].index_select(1, idx_a[0]).clone()  # (N, Bb) bool
    B = G_list[0].index_select(1, idx_b[0]).clone()

    for l in range(1, len(G_list)):
        A &= G_list[l].index_select(1, idx_a[l])
        B &= G_list[l].index_select(1, idx_b[l])

    sum_a = A.sum(dim=0).to(torch.float32)
    sum_b = B.sum(dim=0).to(torch.float32)
    sum_ab = (A & B).sum(dim=0).to(torch.float32)
    return sum_a, sum_b, sum_ab


@torch.no_grad()
def estimate_support_on_probe(
    G_list: List[torch.Tensor],
    pb: GatePathBatch,
    probe_idx: torch.Tensor,
    block_B: int = 8192,
) -> torch.Tensor:
    """
    Cheap support estimate using only probe rows.
    Returns counts on probe: (B,)
    """
    Gp = [g.index_select(0, probe_idx) for g in G_list]  # each (Nprobe, d_l)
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
    oversample: int = 3,
    max_rounds: int = 20,
) -> GatePathBatch:
    """
    Rejection-sample gate paths that are not dead/almost-always-on,
    using probe rows to estimate support.
    """
    Np = int(probe_idx.numel())
    lo = min_support_frac * Np
    hi = max_support_frac * Np

    kept: List[List[torch.Tensor]] = [[] for _ in hidden_dims]
    need = batch_size

    for _ in range(max_rounds):
        m = oversample * need
        cand = sample_gate_paths(m, hidden_dims, device)
        supp = estimate_support_on_probe(G_list, cand, probe_idx, block_B=8192)  # (m,)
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


# ----------------------------
# Massive pair sampling (triangle)
# ----------------------------

@torch.no_grad()
def compute_massive_pair_stats(
    G_list: List[torch.Tensor],
    linears: List[torch.nn.Linear],
    hidden_dims: List[int],
    device: torch.device,
    num_pairs: int,
    batch_size: int,
    block_B: int,
    probe_idx: torch.Tensor,
    min_support_frac: float,
    max_support_frac: float,
    use_endpoint_norms: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      corr (num_pairs,)
      wdiff_abs (num_pairs,)
      energy_pos (num_pairs,) = 0.5 * relu(corr) * (wa-wb)^2
    """
    N = int(G_list[0].shape[0])

    corr_out = torch.empty((num_pairs,), device=device, dtype=torch.float32)
    wdiff_out = torch.empty((num_pairs,), device=device, dtype=torch.float32)
    energy_out = torch.empty((num_pairs,), device=device, dtype=torch.float32)

    num_batches = (num_pairs + batch_size - 1) // batch_size

    for b in range(num_batches):
        m = min(batch_size, num_pairs - b * batch_size)

        pa = sample_alive_gate_paths(
            hidden_dims=hidden_dims, G_list=G_list, device=device,
            batch_size=m, probe_idx=probe_idx,
            min_support_frac=min_support_frac, max_support_frac=max_support_frac,
        )
        pb = sample_alive_gate_paths(
            hidden_dims=hidden_dims, G_list=G_list, device=device,
            batch_size=m, probe_idx=probe_idx,
            min_support_frac=min_support_frac, max_support_frac=max_support_frac,
        )

        wa = gatepath_weights(linears, pa, use_endpoint_norms=use_endpoint_norms)
        wb = gatepath_weights(linears, pb, use_endpoint_norms=use_endpoint_norms)
        dw = wa - wb
        wdiff = torch.abs(dw)

        corr = torch.empty((m,), device=device, dtype=torch.float32)

        for s in range(0, m, block_B):
            e = min(m, s + block_B)
            sum_a, sum_b, sum_ab = activation_and_counts_block(G_list, pa, pb, s, e)
            corr[s:e] = corr_from_counts(sum_a, sum_b, sum_ab, N)

        sl = slice(b * batch_size, b * batch_size + m)
        corr_out[sl] = corr
        wdiff_out[sl] = wdiff
        energy_out[sl] = 0.5 * torch.relu(corr) * (dw * dw)

    return corr_out.cpu().numpy(), wdiff_out.cpu().numpy(), energy_out.cpu().numpy()


# ----------------------------
# SNR computation
# ----------------------------

def select_gate_driving_params(linears: List[torch.nn.Linear], names: List[str], max_hidden_layers: Optional[int] = None):
    hidden_linears = linears[:-1]
    hidden_names = names[:-1]
    if max_hidden_layers is not None:
        hidden_linears = hidden_linears[:max_hidden_layers]
        hidden_names = hidden_names[:max_hidden_layers]

    params_by_layer: Dict[str, List[torch.nn.Parameter]] = {}
    layer_names: List[str] = []
    for L, nm in zip(hidden_linears, hidden_names):
        layer_names.append(nm)
        plist = [L.weight]
        if L.bias is not None:
            plist.append(L.bias)
        params_by_layer[nm] = plist
    return layer_names, params_by_layer


def compute_snr_gate_driving(
    model: ReLUMLP,
    loader: DataLoader,
    device: torch.device,
    layer_names: List[str],
    params_by_layer: Dict[str, List[torch.nn.Parameter]],
    num_batches: int = 32,
) -> Dict[str, float]:
    """
    SNR = ||μ|| / σ where across minibatches:
      μ = E[g]
      σ^2 = E||g||^2 - ||μ||^2
    """
    model.train()
    it = iter(loader)

    sums: Dict[str, List[torch.Tensor]] = {lname: [torch.zeros_like(p, device=device) for p in params_by_layer[lname]]
                                          for lname in layer_names}
    sum_sq_norm: Dict[str, float] = {lname: 0.0 for lname in layer_names}

    global_params = [p for lname in layer_names for p in params_by_layer[lname]]
    sums["__global__"] = [torch.zeros_like(p, device=device) for p in global_params]
    sum_sq_norm["__global__"] = 0.0

    used = 0
    for _ in range(num_batches):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)

        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.long)

        model.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        for lname in layer_names:
            plist = params_by_layer[lname]
            gnorm2 = 0.0
            for p in plist:
                if p.grad is None:
                    continue
                gnorm2 += float((p.grad.detach() ** 2).sum().item())
            sum_sq_norm[lname] += gnorm2
            for i, p in enumerate(plist):
                if p.grad is None:
                    continue
                sums[lname][i].add_(p.grad.detach())

        gnorm2g = 0.0
        gi = 0
        for lname in layer_names:
            for p in params_by_layer[lname]:
                if p.grad is None:
                    continue
                gnorm2g += float((p.grad.detach() ** 2).sum().item())
                sums["__global__"][gi].add_(p.grad.detach())
                gi += 1
        sum_sq_norm["__global__"] += gnorm2g

        used += 1

    out: Dict[str, float] = {}
    for lname in layer_names + ["__global__"]:
        sum_norm2 = 0.0
        for t in sums[lname]:
            sum_norm2 += float((t ** 2).sum().item())
        mu_norm = math.sqrt(sum_norm2) / max(1, used)

        Eg2 = sum_sq_norm[lname] / max(1, used)
        sigma2 = max(0.0, Eg2 - mu_norm * mu_norm)
        sigma = math.sqrt(sigma2) + 1e-12
        out[lname] = float(mu_norm / sigma)

    model.eval()
    return out


# ----------------------------
# Fixed path bank (stable nodes across time)
# ----------------------------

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
        oversample=4,
        max_rounds=50,
    )
    return GatePathBank(idx_h=[t.contiguous() for t in pb.idx_h])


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


def corr_matrix_from_binary_A(A01: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    A01: (N,P) float16 0/1.
    Compute Pearson corr matrix (P,P) via counts:
      S = A^T A, sums = A^T 1.
    """
    N = int(A01.shape[0])
    A = A01
    sums = A.sum(dim=0).to(torch.float32)  # (P,)
    S = (A.transpose(0, 1) @ A).to(torch.float32)  # (P,P)

    num = S - (sums[:, None] * sums[None, :]) / float(N)
    var = sums - (sums * sums) / float(N)
    denom = torch.sqrt(torch.clamp(var, min=0.0)) + eps
    corr = num / (denom[:, None] * denom[None, :])
    corr = torch.where(torch.isfinite(corr), corr, torch.zeros_like(corr))
    corr.fill_diagonal_(1.0)
    return corr


# ----------------------------
# Exact tail fractions & importance-weighted q_tau in the fixed bank
# ----------------------------

@torch.no_grad()
def upper_triangle_values(R: torch.Tensor) -> torch.Tensor:
    P = R.shape[0]
    iu = torch.triu_indices(P, P, offset=1, device=R.device)
    return R[iu[0], iu[1]]


@torch.no_grad()
def tail_fractions_exact(R: torch.Tensor, taus: List[float]) -> Dict[float, float]:
    u = upper_triangle_values(R)
    out = {}
    for t in taus:
        out[t] = float((u >= t).to(torch.float32).mean().item())
    return out


@torch.no_grad()
def drive_over_features(
    A01: torch.Tensor,   # (N,P) float16 0/1
    resid: torch.Tensor, # (N,d_out) float32
    center_A: bool = True,
    center_r: bool = True,
) -> torch.Tensor:
    A = A01.to(torch.float32)
    R = resid.to(torch.float32)
    if center_A:
        A = A - A.mean(dim=0, keepdim=True)
    if center_r:
        R = R - R.mean(dim=0, keepdim=True)
    N = A.shape[0]
    z = (A.t() @ R) / float(N)  # (P,d_out)
    return z


@torch.no_grad()
def participation_ratio_features(z: torch.Tensor, eps: float = 1e-30) -> float:
    """
    PR over features gamma:
      a_gamma = ||z_gamma||_2
      PR = (sum a^2)^2 / sum a^4
    Guaranteed in [1,P] for nonzero z; returns 0 for nearzero drive.
    """
    z64 = z.to(torch.float64)
    a = torch.linalg.norm(z64, dim=1)  # (P,)
    s2 = torch.sum(a * a)
    if float(s2.item()) <= eps:
        return 0.0
    s4 = torch.sum((a * a) ** 2) + eps
    pr = float(((s2 * s2) / s4).item())
    P = a.numel()
    return float(max(0.0, min(pr, float(P))))


@torch.no_grad()
def q_tau_topK(R: torch.Tensor, importance: torch.Tensor, tau: float, K: int) -> float:
    """
    Restrict to top-K nodes by importance and compute exact fraction of pairs (within topK) with R>=tau.
    """
    P = R.shape[0]
    K = int(max(2, min(K, P)))
    imp = importance.to(torch.float64).clamp(min=0.0)
    idx = torch.topk(imp, k=K, largest=True).indices.to(R.device)
    Rk = R.index_select(0, idx).index_select(1, idx)
    u = upper_triangle_values(Rk)
    return float((u >= tau).to(torch.float32).mean().item())


@torch.no_grad()
def q_tau_importance(R: torch.Tensor, importance: torch.Tensor, tau: float, eps: float = 1e-30) -> float:
    """
    Importance-weighted pair probability:
      sample i,j independently with prob proportional to importance[i]
      report Pr(R_ij >= tau | i!=j) exactly via upper triangle weights.
    """
    imp = importance.to(torch.float64).clamp(min=0.0)
    s = float(imp.sum().item())
    if s <= eps:
        return float("nan")
    p = imp / s

    Pn = R.shape[0]
    iu = torch.triu_indices(Pn, Pn, offset=1, device=R.device)
    Rij = R[iu[0], iu[1]]
    pij = (p[iu[0]] * p[iu[1]]).to(torch.float64)

    denom = float(pij.sum().item()) + eps
    num = float(pij[(Rij >= tau)].sum().item())
    return num / denom


# ----------------------------
# Connected components / percolation
# ----------------------------

def connected_components_from_adj(adj: np.ndarray) -> List[List[int]]:
    P = adj.shape[0]
    visited = np.zeros(P, dtype=bool)
    comps: List[List[int]] = []
    for i in range(P):
        if visited[i]:
            continue
        q = [i]
        visited[i] = True
        comp = [i]
        while q:
            v = q.pop()
            nbrs = np.where(adj[v])[0]
            for u in nbrs:
                if not visited[u]:
                    visited[u] = True
                    q.append(u)
                    comp.append(u)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def percolation_tau_sweep(
    R: np.ndarray,
    tau_grid: np.ndarray,
) -> np.ndarray:
    """
    For each tau in tau_grid, build adjacency (R > tau) and compute giant component fraction.
    Returns giant_frac[tau_idx].
    """
    P = R.shape[0]
    out = np.zeros((tau_grid.size,), dtype=np.float32)

    # Ensure diagonal true for connectivity convention
    for k, tau in enumerate(tau_grid):
        adj = (R > float(tau))
        np.fill_diagonal(adj, True)
        comps = connected_components_from_adj(adj)
        giant = len(comps[0]) if comps else 0
        out[k] = float(giant / P) if P > 0 else 0.0
    return out


# ----------------------------
# Cluster stats on a single tau_cluster
# ----------------------------

@torch.no_grad()
def cluster_stats(
    A01: torch.Tensor,     # (N,P) float16 0/1
    w: torch.Tensor,       # (P,) float32
    corr: torch.Tensor,    # (P,P) float32
    resid: torch.Tensor,   # (N,d_out) float32
    tau_cluster: float = 0.8,
    topk: int = 5,
) -> Dict[str, object]:
    """
    Cluster drift: ||PhiC^T resid_centered||_2 / ||PhiC||_2
    """
    P = int(corr.shape[0])
    corr_cpu = corr.detach().cpu().numpy()
    adj = corr_cpu > tau_cluster
    np.fill_diagonal(adj, True)

    comps = connected_components_from_adj(adj)
    sizes = [len(c) for c in comps]
    giant = sizes[0] if sizes else 0

    A = A01.to(torch.float32)  # (N,P)
    R = resid.to(torch.float32)  # (N,d_out)
    R = R - R.mean(dim=0, keepdim=True)

    ratios = []
    wvars = []

    for comp in comps:
        idx = torch.tensor(comp, device=A.device, dtype=torch.long)
        PhiC = A.index_select(1, idx).sum(dim=1)  # (N,)
        norm = torch.norm(PhiC, p=2) + 1e-12
        drift_vec = PhiC @ R  # (d_out,)
        drift = torch.norm(drift_vec, p=2)
        ratios.append(float((drift / norm).item()))

        wc = w.index_select(0, idx)
        wvars.append(float(wc.var(unbiased=False).item()))

    Rpos = torch.relu(corr)
    ww = w.view(-1, 1)
    diff2 = (ww - ww.t()) ** 2
    E_total = 0.5 * torch.sum(torch.triu(Rpos * diff2, diagonal=1)).item()

    # sample per-pair energies for histogram
    K = min(200_000, P * (P - 1) // 2)
    rng = np.random.default_rng(0)
    ia = rng.integers(0, P, size=K)
    ib = rng.integers(0, P, size=K)
    mask = ia != ib
    ia = ia[mask]
    ib = ib[mask]
    ia_t = torch.from_numpy(ia).to(w.device)
    ib_t = torch.from_numpy(ib).to(w.device)
    R_s = torch.relu(corr[ia_t, ib_t])
    dw = w[ia_t] - w[ib_t]
    E_pair = 0.5 * (R_s * (dw * dw)).detach().cpu().numpy()

    ratios_sorted = sorted(ratios, reverse=True)[:topk]
    wvars_sorted = sorted(wvars, reverse=True)[:topk]

    return {
        "giant_frac": float(giant / P) if P > 0 else 0.0,
        "num_components": int(len(comps)),
        "sizes": sizes,
        "top_ratios": ratios_sorted,
        "top_wvars": wvars_sorted,
        "E_total": float(E_total),
        "E_pair": E_pair,
        "R_heatmap": corr_cpu,
    }


# ----------------------------
# Residual concentration theory test (hardened PR)
# ----------------------------

@torch.no_grad()
def residual_concentration_metrics(
    A01: torch.Tensor,     # (N,P) float16 0/1
    resid: torch.Tensor,   # (N,d_out)
    topk: int = 8,
    eps: float = 1e-30,
) -> Dict[str, float]:
    """
    Work in sampled path space:
      A -> B = centered columns
      z = B^T resid_centered / N  (P x d_out)
      C = (B^T B)/N (P x P)
    Measure:
      frac_topk = fraction of ||z||_F^2 captured by top-k eigenvectors of C (largest eigenvalues)
      pr_modes  = participation ratio of energy over eigenmodes (<=P)
    """
    A = A01.to(torch.float32)
    N = int(A.shape[0])
    P = int(A.shape[1])

    B = A - A.mean(dim=0, keepdim=True)

    R = resid.to(torch.float32)
    R = R - R.mean(dim=0, keepdim=True)

    z = (B.t() @ R) / float(N)  # (P,d_out)
    C = (B.t() @ B) / float(N)  # (P,P)

    # float64 for stability
    C64 = C.to(torch.float64)
    z64 = z.to(torch.float64)

    evals, evecs = torch.linalg.eigh(C64)  # ascending
    evals = torch.clamp(evals, min=0.0)

    coeff = evecs.t() @ z64  # (P,d_out)
    energy = (coeff ** 2).sum(dim=1)  # (P,) nonnegative
    total = float(energy.sum().item())

    if not np.isfinite(total) or total <= eps:
        return {"frac_topk": 0.0, "pr_modes": 0.0, "z_energy": 0.0}

    k = int(min(topk, P))
    idx_top = torch.arange(P - k, P, device=A.device)
    frac_topk = float(energy.index_select(0, idx_top).sum().item() / (total + eps))

    # PR over eigenmodes: (sum e)^2 / sum e^2  in [1,P]
    s1 = energy.sum()
    s2 = (energy * energy).sum() + eps
    pr = float(((s1 * s1) / s2).item())
    pr = float(max(0.0, min(pr, float(P))))

    return {"frac_topk": frac_topk, "pr_modes": pr, "z_energy": float(total)}


def plot_residual_concentration(
    epochs: List[int],
    test_acc: List[float],
    frac_topk: List[float],
    pr_modes: List[float],
    outpath: Path,
    topk: int,
):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(epochs, frac_topk, marker="o", label=f"Frac(||z||_F^2) in top-{topk} eigenspace")
    axes[0].set_ylabel("residual concentration")
    axes[0].grid(alpha=0.2)

    ax2 = axes[0].twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.5, label="test_acc")
    ax2.set_ylabel("test_acc")

    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, loc="best")

    axes[1].plot(epochs, pr_modes, marker="o", label="PR(z) over eigenmodes (<=P)")
    axes[1].set_ylabel("effective rank (modes)")
    axes[1].set_xlabel("epoch")
    axes[1].grid(alpha=0.2)
    axes[1].legend(loc="best")

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


# ----------------------------
# Plotting helpers
# ----------------------------

def save_triangle_hexbin(corr: np.ndarray, wdiff: np.ndarray, outpath: Path, title: str):
    plt.figure(figsize=(6, 4))
    y_max = np.percentile(wdiff, 99.5) if wdiff.size else 1.0
    plt.hexbin(
        corr, wdiff, gridsize=90, cmap="inferno", bins="log", mincnt=1,
        extent=[-0.3, 1.05, 0, y_max]
    )
    plt.title(title, fontsize=11, fontweight="bold")
    plt.xlabel("corr(φ_a, φ_b)  (gate-path 'fire together')")
    plt.ylabel("|w_a - w_b|  (gate-path 'wire together')")
    plt.axvline(0.8, color="white", linestyle="--", alpha=0.25)
    plt.axvline(0.9, color="white", linestyle="--", alpha=0.25)
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def save_R_heatmap(R: np.ndarray, outpath: Path, title: str, max_show: int = 256):
    P = R.shape[0]
    if P > max_show:
        idx = np.linspace(0, P - 1, max_show).astype(int)
        Rshow = R[np.ix_(idx, idx)]
    else:
        Rshow = R
    plt.figure(figsize=(5, 4))
    plt.imshow(Rshow, aspect="auto", vmin=-0.2, vmax=1.0)
    plt.title(title, fontsize=10)
    plt.colorbar(label="corr")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def save_R_heatmap_log1m(R: np.ndarray, outpath: Path, title: str, max_show: int = 256):
    """
    Plots -log10(1 - corr) for corr in [0,1). Makes corr~1 structure pop.
    Negative corr clipped to 0.
    """
    P = R.shape[0]
    if P > max_show:
        idx = np.linspace(0, P - 1, max_show).astype(int)
        X = R[np.ix_(idx, idx)]
    else:
        X = R

    X = np.clip(X, 0.0, 1.0 - 1e-12)
    Y = -np.log10(1.0 - X)

    plt.figure(figsize=(5, 4))
    plt.imshow(Y, aspect="auto")
    plt.title(title, fontsize=10)
    plt.colorbar(label=r"$-\log_{10}(1-\mathrm{corr})$")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def save_energy_hist(E_pair: np.ndarray, outpath: Path, title: str):
    plt.figure(figsize=(5, 4))
    vals = E_pair[np.isfinite(E_pair)]
    vals = vals[vals >= 0]
    if vals.size == 0:
        vals = np.array([0.0])
    plt.hist(vals, bins=120, log=True)
    plt.title(title, fontsize=10)
    plt.xlabel("E_pair = 0.5*relu(corr)*(Δw)^2")
    plt.ylabel("count (log)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def save_component_size_hist(sizes: List[int], outpath: Path, title: str):
    plt.figure(figsize=(5, 4))
    if len(sizes) == 0:
        sizes = [0]
    plt.hist(sizes, bins=min(60, max(10, len(set(sizes)))), log=True)
    plt.title(title, fontsize=10)
    plt.xlabel("component size")
    plt.ylabel("count (log)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_timeseries(
    epochs: List[int],
    test_acc: List[float],
    snr_global: List[float],
    q_curves: Dict[str, List[float]],
    D_by_tau: Dict[float, List[float]],
    V_by_tau: Dict[float, List[float]],
    outpath: Path
):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(epochs, snr_global, marker="o")
    axes[0].set_ylabel("SNR (gate-driving grads)")
    axes[0].grid(alpha=0.2)

    # formation curves (q variants)
    for name, q in q_curves.items():
        axes[1].plot(epochs, q, marker="o", label=name)
    axes[1].plot(epochs, test_acc, linestyle="--", alpha=0.7, label="test_acc")
    axes[1].set_ylabel("formation: q variants & test_acc")
    axes[1].legend(ncol=2, fontsize=8)
    axes[1].grid(alpha=0.2)

    for tau in sorted(D_by_tau.keys()):
        if tau in [0.1, 0.3, 0.5, 0.7, 0.8, 0.9]:
            axes[2].plot(epochs, D_by_tau[tau], marker="o", label=f"D_tau {tau}")
    axes[2].set_ylabel("fusion: E[|Δw| | corr>=tau]")
    axes[2].set_xlabel("epoch")
    axes[2].legend(ncol=3, fontsize=8)
    axes[2].grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()

    # Var plot
    plt.figure(figsize=(10, 4))
    for tau in sorted(V_by_tau.keys()):
        if tau in [0.1, 0.3, 0.5, 0.7, 0.8, 0.9]:
            plt.plot(epochs, V_by_tau[tau], marker="o", label=f"Var(Δw|corr>= {tau})")
    plt.plot(epochs, test_acc, linestyle="--", alpha=0.7, label="test_acc")
    plt.xlabel("epoch")
    plt.ylabel("Var(Δw | corr>=tau)")
    plt.legend(ncol=3, fontsize=8)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(outpath.with_name(outpath.stem + "_var.png"), dpi=160)
    plt.close()


def save_phi_plot(epochs: List[int], phis: List[float], test_acc: List[float], outpath: Path):
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, phis, marker='o', color='purple', label=r"$\Phi(t)$")
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    ax2.plot(epochs, test_acc, linestyle="--", color="gray", alpha=0.5, label="Test Acc")
    ax2.set_ylabel("Test Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel(r"$\Phi(t)=\mathrm{mean}_{\gamma\ne\gamma'}(R_{\gamma\gamma'}^2)$")
    ax1.set_title("Mean Squared Path Correlation (off-diagonal) over Time")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
    ax1.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_money_rate_law(
    epochs: List[int],
    snr: List[float],
    q: List[float],
    outpath: Path,
    p: float = 1.0
):
    epochs = np.array(epochs, dtype=float)
    snr = np.array(snr, dtype=float)
    q = np.clip(np.array(q, dtype=float), 1e-12, 1 - 1e-12)

    logit = np.log(q / (1 - q))
    dlogit = np.diff(logit) / np.diff(epochs)
    snr_mid = (snr[:-1] + snr[1:]) / 2.0

    plt.figure(figsize=(6, 5))
    plt.scatter(snr_mid ** p, dlogit, s=30)
    plt.xlabel(f"SNR^p (p={p})")
    plt.ylabel("d/dt logit(q)")
    plt.title("Rate law check: formation speed vs SNR")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_cluster_timeseries(
    epochs: List[int],
    giant_frac: List[float],
    num_comps: List[int],
    E_total: List[float],
    top_ratio_max: List[float],
    top_wvar_max: List[float],
    test_acc: List[float],
    outpath: Path
):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(epochs, giant_frac, marker="o", label="giant component fraction (tau_cluster)")
    axes[0].plot(epochs, test_acc, linestyle="--", alpha=0.7, label="test_acc")
    axes[0].set_ylabel("percolation (single tau)")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    axes[1].plot(epochs, num_comps, marker="o")
    axes[1].set_ylabel("# components")
    axes[1].grid(alpha=0.2)

    axes[2].plot(epochs, top_ratio_max, marker="o", label="max drift/norm among clusters")
    axes[2].plot(epochs, top_wvar_max, marker="o", label="max Var(w) among clusters")
    axes[2].set_ylabel("cluster 'discovery' signals")
    axes[2].set_xlabel("epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(epochs, E_total, marker="o", label="E_total (sampled set)")
    plt.plot(epochs, test_acc, linestyle="--", alpha=0.7, label="test_acc")
    plt.xlabel("epoch")
    plt.ylabel("disagreement energy")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(outpath.with_name(outpath.stem + "_energy.png"), dpi=160)
    plt.close()


def plot_support_timeseries(
    epochs: List[int],
    test_acc: List[float],
    q05: List[float],
    q50: List[float],
    q95: List[float],
    dead_frac: List[float],
    outpath: Path,
):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(epochs, q50, marker="o", label="median support (frac)")
    axes[0].plot(epochs, q05, marker="o", alpha=0.7, label="5% support")
    axes[0].plot(epochs, q95, marker="o", alpha=0.7, label="95% support")
    axes[0].set_ylabel("path activation support")
    axes[0].grid(alpha=0.2)
    axes[0].legend(loc="best")

    ax2 = axes[0].twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.4, label="test_acc")
    ax2.set_ylabel("test_acc")

    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, loc="lower right")

    axes[1].plot(epochs, dead_frac, marker="o", label="dead/almost-always-on fraction")
    axes[1].set_ylabel("dead_frac")
    axes[1].set_xlabel("epoch")
    axes[1].grid(alpha=0.2)
    axes[1].legend(loc="best")

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_effective_dimension(
    epochs: List[int],
    pr_feat: List[float],
    test_acc: List[float],
    outpath: Path,
    P: int,
):
    plt.figure(figsize=(10, 4))
    plt.plot(epochs, pr_feat, marker="o", label=f"PR(z) over features (<= {P})")
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.5, label="test_acc")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("effective feature dimension")
    ax2.set_ylabel("test_acc")
    ax1.grid(alpha=0.2)

    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2, loc="best")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_tail_fractions_logy(
    epochs: List[int],
    tail_hist: Dict[float, List[float]],
    test_acc: List[float],
    outpath: Path,
):
    plt.figure(figsize=(10, 4))
    for t, series in tail_hist.items():
        y = np.maximum(np.array(series, dtype=float), 1e-12)
        plt.plot(epochs, y, marker="o", label=f"tail frac(corr>={t})")
    plt.yscale("log")
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    ax2.plot(epochs, test_acc, linestyle="--", alpha=0.5, label="test_acc")
    ax2.set_ylabel("test_acc")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("tail fraction (log y)")
    ax1.grid(alpha=0.2)
    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2, loc="best")
    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


def plot_percolation_tau_sweep_heatmap(
    epochs: List[int],
    tau_grid: np.ndarray,
    giant_grid: np.ndarray,  # shape (T, K)
    test_acc: List[float],
    outpath: Path,
):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    im = ax.imshow(
        giant_grid.T,
        aspect="auto",
        origin="lower",
        extent=[min(epochs), max(epochs), float(tau_grid[0]), float(tau_grid[-1])],
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_ylabel("tau threshold")
    ax.set_title("Percolation tau-sweep: giant component fraction (fixed bank)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("giant_frac")

    ax2 = axes[1]
    ax2.plot(epochs, test_acc, linestyle="--")
    ax2.set_ylabel("test_acc")
    ax2.set_xlabel("epoch")
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(outpath, dpi=160)
    plt.close()


# ----------------------------
# Metrics loading
# ----------------------------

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
# Main
# ----------------------------

def main():
    # --- Configuration (edit these) ---
    base_dir_str = "/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05"

    # Massive pairs (triangle)
    num_pairs = 10_000_000
    pair_batch = 131072
    block_B_pairs = 16384

    # Fixed bank
    P_val = 2048
    block_B_bank = 8192

    # Cluster tau
    tau_cluster = 0.5
    topk_clusters = 5

    # SNR
    snr_batches = 32
    snr_batch_size = 1024

    # Taus for fusion stats
    taus_str = "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9"

    # q_tau variants
    q_taus = [0.8, 0.9]
    q_topk_K = 256  # top-K IMPORTANT paths in the bank

    # Tail fractions inside bank for corr≈1
    tail_taus = [0.95, 0.99, 0.999]

    # Percolation tau-sweep grid
    do_tau_sweep = True
    tau_sweep_grid = np.linspace(0.1, 0.99, 45, dtype=np.float32)

    # Money plot uses one q curve name (set below after we define q_curves)
    money_curve_name = "q_wt_tau=0.8"  # safe default
    money_p_val = 1.0

    # Weight definition
    use_endpoint_norms = True

    # Dead-path filtering thresholds (on support fraction)
    min_support_frac = 0.01
    max_support_frac = 0.99

    # Probe size for cheap support estimation
    probe_N = 8192

    # Residual concentration test
    residual_topk = 8

    # Analyze all checkpoints
    compute_all = True
    # -------------------------------

    base_dir = Path(base_dir_str)
    config_path = base_dir / "config.resolved.json"
    metrics_path = base_dir / "metrics.csv"

    out_root = base_dir / "analysis" / "path_fusion_gatepaths_corrected5"
    out_root.mkdir(parents=True, exist_ok=True)
    out_per = out_root / "per_checkpoint"
    out_per.mkdir(parents=True, exist_ok=True)

    with open(config_path) as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    p = int(cfg["data"]["p"])
    train_fraction = float(cfg["data"]["train_fraction"])

    spec = ModularAdditionSpec(p=p, train_fraction=train_fraction)
    train_idx, _ = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)

    full_loader = DataLoader(train_ds, batch_size=10000, shuffle=False, num_workers=0)
    snr_loader = DataLoader(train_ds, batch_size=snr_batch_size, shuffle=True, num_workers=0, drop_last=True)

    model = _build_model_from_cfg(cfg, train_ds.d_in, p, device)
    linears, linear_names = get_linear_layers(model)
    hidden_dims = [L.weight.shape[0] for L in linears[:-1]]
    print(f"[model] hidden_dims={hidden_dims}, #linears={len(linears)} (includes output)")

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

    taus = sorted(list({float(x.strip()) for x in taus_str.split(",") if x.strip()}))
    assert all(0.0 < t < 1.0 for t in taus)

    metrics = _load_metrics(metrics_path)

    epochs: List[int] = []
    test_acc: List[float] = []

    snr_global: List[float] = []

    # q curves store
    q_curves: Dict[str, List[float]] = {}
    for tau in q_taus:
        q_curves[f"q_pair_global_tau={tau}"] = []
        q_curves[f"q_bank_exact_tau={tau}"] = []
        q_curves[f"q_topK_tau={tau}"] = []
        q_curves[f"q_wt_tau={tau}"] = []

    # Fusion D and Var
    D_by_tau = {t: [] for t in taus}
    V_by_tau = {t: [] for t in taus}

    # Cluster/percolation at single tau_cluster
    giant_frac: List[float] = []
    num_comps: List[int] = []
    E_total: List[float] = []
    top_ratio_max: List[float] = []
    top_wvar_max: List[float] = []

    # Phi
    phi_history: List[float] = []

    # Residual concentration
    resid_frac_topk: List[float] = []
    resid_pr_modes: List[float] = []

    # Support diagnostics
    support_q05: List[float] = []
    support_q50: List[float] = []
    support_q95: List[float] = []
    dead_frac_hist: List[float] = []

    # Effective dimension of learning drive (PR over features)
    pr_feat_hist: List[float] = []

    # Tail fractions (corr≈1)
    tail_hist: Dict[float, List[float]] = {t: [] for t in tail_taus}

    # Percolation tau-sweep grid values
    giant_tau_grid: List[np.ndarray] = []

    # Timeline figure
    fig_tl, axes_tl = plt.subplots(len(all_ckpts_sorted), 1, figsize=(7, 3.7 * len(all_ckpts_sorted)))
    if len(all_ckpts_sorted) == 1:
        axes_tl = [axes_tl]

    layer_names, params_by_layer = select_gate_driving_params(linears, linear_names)

    fixed_bank: Optional[GatePathBank] = None

    for i, (tag, ep, ckpt_path) in enumerate(all_ckpts_sorted):
        print(f"\n[{i+1}/{len(all_ckpts_sorted)}] epoch={ep} tag={tag}  ckpt={ckpt_path.name}")
        load_checkpoint(model, ckpt_path, device)

        # gates + residual
        G_list, _y_all = capture_gates_full_dataset(model, full_loader, device)
        resid, _p_corr = compute_residual_logits_grad(model, full_loader, device)
        N = int(G_list[0].shape[0])

        # probe idx
        probe_take = min(probe_N, N)
        probe_idx = torch.randperm(N, device=device)[:probe_take]

        # build fixed bank once
        if fixed_bank is None:
            fixed_bank = build_fixed_path_bank(
                hidden_dims=hidden_dims,
                G_list=G_list,
                device=device,
                P=P_val,
                probe_idx=probe_idx,
                min_support_frac=min_support_frac,
                max_support_frac=max_support_frac,
            )
            print("[bank] built fixed bank")

        assert fixed_bank is not None

        # --- Massive pair stats for triangle (global sampling) ---
        corr_pairs, wdiff_pairs, _energy_pos = compute_massive_pair_stats(
            G_list=G_list,
            linears=linears,
            hidden_dims=hidden_dims,
            device=device,
            num_pairs=num_pairs,
            batch_size=pair_batch,
            block_B=block_B_pairs,
            probe_idx=probe_idx,
            min_support_frac=min_support_frac,
            max_support_frac=max_support_frac,
            use_endpoint_norms=use_endpoint_norms,
        )

        # Timeline axis
        ax = axes_tl[i]
        y_max = np.percentile(wdiff_pairs, 99.5) if wdiff_pairs.size else 1.0
        ax.hexbin(corr_pairs, wdiff_pairs, gridsize=80, cmap="inferno", bins="log", mincnt=1,
                  extent=[-0.3, 1.05, 0, y_max])
        ax.set_title(f"Epoch {ep} | {tag}", fontsize=11, fontweight="bold")
        ax.set_ylabel("|w_a - w_b|")
        if i == len(all_ckpts_sorted) - 1:
            ax.set_xlabel("corr(φ_a, φ_b)")
        else:
            ax.set_xticklabels([])
        ax.axvline(0.8, color="white", linestyle="--", alpha=0.25)
        ax.axvline(0.9, color="white", linestyle="--", alpha=0.25)
        ax.set_xlim(-0.3, 1.05)

        save_triangle_hexbin(
            corr_pairs, wdiff_pairs,
            out_per / f"epoch{ep:04d}_triangle_hexbin.png",
            title=f"Epoch {ep} | {tag}"
        )

        # Fusion stats across taus from GLOBAL pair sample
        for tau in taus:
            mask = corr_pairs >= tau
            if mask.any():
                dw = (wdiff_pairs[mask]).astype(np.float64)
                D_by_tau[tau].append(float(dw.mean()))
                V_by_tau[tau].append(float(dw.var()))
            else:
                D_by_tau[tau].append(float("nan"))
                V_by_tau[tau].append(float("nan"))

        # q_pair_global_tau from GLOBAL pair sample (still useful, often ~0)
        for tau in q_taus:
            q_curves[f"q_pair_global_tau={tau}"].append(float(np.mean(corr_pairs >= tau)))

        # --- SNR(t) ---
        snr_dict = compute_snr_gate_driving(
            model=model,
            loader=snr_loader,
            device=device,
            layer_names=layer_names,
            params_by_layer=params_by_layer,
            num_batches=snr_batches,
        )
        snr_global.append(snr_dict["__global__"])

        # --- Build A01 for FIXED bank ---
        A01 = build_A01_for_bank(G_list, fixed_bank, block_B=block_B_bank)  # (N,P) float16

        # support diagnostics
        supp = (A01.sum(dim=0).to(torch.float32) / float(N)).detach().cpu().numpy()  # (P,)
        support_q05.append(float(np.quantile(supp, 0.05)))
        support_q50.append(float(np.quantile(supp, 0.50)))
        support_q95.append(float(np.quantile(supp, 0.95)))
        dead_frac = float(np.mean((supp < min_support_frac) | (supp > max_support_frac)))
        dead_frac_hist.append(dead_frac)

        # weights for bank nodes
        bank_pb = GatePathBatch(idx_h=fixed_bank.idx_h)
        wP = gatepath_weights(linears, bank_pb, use_endpoint_norms=use_endpoint_norms).to(torch.float32)

        # corr matrix on bank
        R = corr_matrix_from_binary_A(A01)

        # Phi(t)
        Pm = int(R.shape[0])
        R2 = (R ** 2)
        phi_val = float(((R2.sum() - torch.diagonal(R2).sum()) / (Pm * Pm - Pm + 1e-12)).item())
        phi_history.append(phi_val)

        # residual concentration (hardened)
        rcm = residual_concentration_metrics(A01=A01, resid=resid, topk=residual_topk)
        resid_frac_topk.append(rcm["frac_topk"])
        resid_pr_modes.append(rcm["pr_modes"])

        # NEW: drive vector z + PR over FEATURES (effective dimension)
        z = drive_over_features(A01=A01, resid=resid, center_A=True, center_r=True)  # (P,d_out)
        pr_feat = participation_ratio_features(z)
        pr_feat_hist.append(pr_feat)

        # Importance = ||z_gamma||
        importance = torch.linalg.norm(z.to(torch.float64), dim=1)  # (P,)

        # NEW: q variants inside bank (exact + topK + weighted)
        for tau in q_taus:
            # bank exact over all pairs in fixed bank
            q_bank = tail_fractions_exact(R, [tau])[tau]
            q_curves[f"q_bank_exact_tau={tau}"].append(float(q_bank))

            # topK by importance
            qk = q_tau_topK(R, importance, tau=tau, K=q_topk_K)
            q_curves[f"q_topK_tau={tau}"].append(float(qk))

            # importance-weighted probability
            qw = q_tau_importance(R, importance, tau=tau)
            q_curves[f"q_wt_tau={tau}"].append(float(qw))

        # NEW: tail fractions corr≈1 inside bank (exact)
        tails = tail_fractions_exact(R, tail_taus)
        for t in tail_taus:
            tail_hist[t].append(float(tails[t]))

        # cluster/percolation at single tau_cluster
        cstats = cluster_stats(
            A01=A01, w=wP, corr=R, resid=resid,
            tau_cluster=tau_cluster,
            topk=topk_clusters
        )
        giant_frac.append(cstats["giant_frac"])
        num_comps.append(cstats["num_components"])
        E_total.append(cstats["E_total"])
        top_ratio_max.append(max(cstats["top_ratios"]) if len(cstats["top_ratios"]) else 0.0)
        top_wvar_max.append(max(cstats["top_wvars"]) if len(cstats["top_wvars"]) else 0.0)

        # per-checkpoint saves
        save_R_heatmap(
            cstats["R_heatmap"],
            out_per / f"epoch{ep:04d}_R_heatmap.png",
            title=f"R heatmap (corr) | epoch {ep}",
            max_show=256
        )
        save_R_heatmap_log1m(
            cstats["R_heatmap"],
            out_per / f"epoch{ep:04d}_R_heatmap_log1m.png",
            title=f"R heatmap -log10(1-corr) | epoch {ep}",
            max_show=256
        )
        save_energy_hist(
            cstats["E_pair"],
            out_per / f"epoch{ep:04d}_Ehist.png",
            title=f"E_pair hist | epoch {ep}"
        )
        save_component_size_hist(
            cstats["sizes"],
            out_per / f"epoch{ep:04d}_cluster_sizes.png",
            title=f"Component size dist | epoch {ep} (tau={tau_cluster})"
        )

        # percolation tau sweep (optional, bank graph)
        if do_tau_sweep:
            Rcpu = cstats["R_heatmap"]  # (P,P) float numpy
            giant_line = percolation_tau_sweep(Rcpu, tau_sweep_grid)
            giant_tau_grid.append(giant_line)

        # bookkeeping
        epochs.append(ep)
        test_acc.append(nearest_metric_value(metrics, ep))

    # Save the vertical timeline figure
    plt.tight_layout()
    tl_path = out_root / "fusion_timeline_vertical.png"
    plt.savefig(tl_path, dpi=140, bbox_inches="tight")
    plt.close(fig_tl)
    print(f"[saved] {tl_path}")

    # Timeseries plots (SNR + q variants + D_tau)
    ts_path = out_root / "timeseries_snr_q_D.png"
    plot_timeseries(
        epochs=epochs,
        test_acc=test_acc,
        snr_global=snr_global,
        q_curves=q_curves,
        D_by_tau=D_by_tau,
        V_by_tau=V_by_tau,
        outpath=ts_path
    )
    print(f"[saved] {ts_path}")

    # Phi plot
    phi_path = out_root / "timeseries_phi.png"
    save_phi_plot(epochs, phi_history, test_acc, phi_path)
    print(f"[saved] {phi_path}")

    # Money plot (pick a curve that exists)
    if money_curve_name not in q_curves:
        # fallback
        money_curve_name = f"q_wt_tau={q_taus[0]}"
    money_path = out_root / "moneyplot_rate_law.png"
    plot_money_rate_law(
        epochs=epochs,
        snr=snr_global,
        q=q_curves[money_curve_name],
        outpath=money_path,
        p=money_p_val
    )
    print(f"[saved] {money_path}")

    # Cluster/percolation timeseries (single tau_cluster)
    cl_path = out_root / "cluster_timeseries.png"
    plot_cluster_timeseries(
        epochs=epochs,
        giant_frac=giant_frac,
        num_comps=num_comps,
        E_total=E_total,
        top_ratio_max=top_ratio_max,
        top_wvar_max=top_wvar_max,
        test_acc=test_acc,
        outpath=cl_path
    )
    print(f"[saved] {cl_path}")

    # Residual concentration plot (hardened PR)
    rc_path = out_root / "residual_concentration.png"
    plot_residual_concentration(
        epochs=epochs,
        test_acc=test_acc,
        frac_topk=resid_frac_topk,
        pr_modes=resid_pr_modes,
        outpath=rc_path,
        topk=residual_topk,
    )
    print(f"[saved] {rc_path}")

    # Support diagnostics
    supp_path = out_root / "path_support_timeseries.png"
    plot_support_timeseries(
        epochs=epochs,
        test_acc=test_acc,
        q05=support_q05,
        q50=support_q50,
        q95=support_q95,
        dead_frac=dead_frac_hist,
        outpath=supp_path,
    )
    print(f"[saved] {supp_path}")

    # Effective dimension of learning drive (PR over features)
    effdim_path = out_root / "effective_dimension_prz.png"
    plot_effective_dimension(epochs, pr_feat_hist, test_acc, effdim_path, P=P_val)
    print(f"[saved] {effdim_path}")

    # Tail fractions (corr≈1) log-y plot
    tail_path = out_root / "tail_fractions_logy.png"
    plot_tail_fractions_logy(epochs, tail_hist, test_acc, tail_path)
    print(f"[saved] {tail_path}")

    # Percolation tau-sweep heatmap
    if do_tau_sweep and len(giant_tau_grid) == len(epochs):
        giant_grid = np.stack(giant_tau_grid, axis=0)  # (T, K)
        sweep_path = out_root / "percolation_tau_sweep.png"
        plot_percolation_tau_sweep_heatmap(
            epochs=epochs,
            tau_grid=tau_sweep_grid,
            giant_grid=giant_grid,
            test_acc=test_acc,
            outpath=sweep_path
        )
        print(f"[saved] {sweep_path}")
    else:
        giant_grid = None

    # Save stats
    stats_path = out_root / "stats.npz"

    # pack q curves into arrays
    q_names = sorted(q_curves.keys())
    q_mat = np.stack([np.array(q_curves[k], dtype=np.float32) for k in q_names], axis=0)

    tail_names = np.array([str(t) for t in tail_taus])
    tail_mat = np.stack([np.array(tail_hist[t], dtype=np.float32) for t in tail_taus], axis=0)

    np.savez(
        stats_path,
        epochs=np.array(epochs),
        test_acc=np.array(test_acc),
        snr_global=np.array(snr_global),
        taus=np.array(taus),
        D_by_tau=np.stack([np.array(D_by_tau[t]) for t in taus], axis=0),
        V_by_tau=np.stack([np.array(V_by_tau[t]) for t in taus], axis=0),
        phi_history=np.array(phi_history),
        giant_frac=np.array(giant_frac),
        num_components=np.array(num_comps),
        E_total=np.array(E_total),
        top_ratio_max=np.array(top_ratio_max),
        top_wvar_max=np.array(top_wvar_max),
        resid_frac_topk=np.array(resid_frac_topk),
        resid_pr_modes=np.array(resid_pr_modes),
        pr_feat=np.array(pr_feat_hist),
        support_q05=np.array(support_q05),
        support_q50=np.array(support_q50),
        support_q95=np.array(support_q95),
        support_dead_frac=np.array(dead_frac_hist),
        q_curve_names=np.array(q_names),
        q_curves=q_mat,
        tail_tau_names=tail_names,
        tail_fractions=tail_mat,
        tau_sweep_grid=tau_sweep_grid if do_tau_sweep else np.array([]),
        giant_tau_grid=(np.stack(giant_tau_grid, axis=0) if (do_tau_sweep and giant_tau_grid) else np.array([])),
        min_support_frac=np.array([min_support_frac], dtype=np.float32),
        max_support_frac=np.array([max_support_frac], dtype=np.float32),
        use_endpoint_norms=np.array([1 if use_endpoint_norms else 0], dtype=np.int32),
        q_topk_K=np.array([q_topk_K], dtype=np.int32),
    )
    print(f"[saved] {stats_path}")
    print(f"[done] outputs in {out_root}")


if __name__ == "__main__":
    main()
