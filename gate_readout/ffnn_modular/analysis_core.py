import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import os
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from gate_readout.ffnn_modular.common import _as_long, _autocast_ctx, _parse_amp_dtype
from gate_readout.ffnn_modular.circuit_finder import (
    find_min_circuit_backward_refit,
    save_circuit_artifacts,
)
from gate_readout.ffnn_modular.region_factor_analysis import run_region_and_factor_analysis
from gate_readout.ffnn_modular.model_data import FFNNTrueGates, get_module_by_name

try:
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover
    plt = None


def _stable_topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    if scores.dim() != 2:
        raise ValueError(f"Expected scores [B,C], got {tuple(scores.shape)}")
    B, C = scores.shape
    k = int(min(max(0, int(k)), C))
    out = torch.zeros((B, C), dtype=torch.bool, device=scores.device)
    if k == 0:
        return out
    eps = 1e-12
    ch = torch.arange(C, device=scores.device, dtype=torch.float32)[None, :]
    adj = scores.to(torch.float32) + eps * ch
    _, idx = torch.topk(adj, k=k, dim=1, largest=True, sorted=True)
    out.scatter_(1, idx, True)
    return out


def gate_from_preact(z: torch.Tensor, mode: str = "relu", tau: float = 0.0, topk: int = 16):
    mode = str(mode).lower()
    if z.dim() == 2:
        scores = torch.relu(z).to(torch.float32)
        if mode == "relu":
            G = z > 0
        elif mode == "tau":
            G = z > float(tau)
        elif mode == "topk":
            G = _stable_topk_mask(scores, k=int(topk))
        else:
            raise ValueError(f"Unknown gate mode: {mode}")
        return G.detach().cpu().to(torch.bool), scores.detach().cpu().to(torch.float16)

    if z.dim() == 4:
        pos_frac = (z > 0).to(torch.float32).mean(dim=(2, 3))
        if mode == "relu":
            G = pos_frac > 0.0
        elif mode == "tau":
            G = pos_frac > float(tau)
        elif mode == "topk":
            G = _stable_topk_mask(pos_frac, k=int(topk))
        else:
            raise ValueError(f"Unknown gate mode: {mode}")
        return G.detach().cpu().to(torch.bool), pos_frac.detach().cpu().to(torch.float16)

    raise ValueError(f"Expected z dim 2 or 4, got {tuple(z.shape)}")


def _build_csr_from_bool_np(G_np: np.ndarray):
    G_np = np.ascontiguousarray(G_np)
    rows, cols = np.nonzero(G_np)
    if rows.size > 1:
        order = np.lexsort((cols, rows))
        rows = rows[order]
        cols = cols[order]
    rows = rows.astype(np.int32, copy=False)
    cols = cols.astype(np.int32, copy=False)
    N = int(G_np.shape[0])
    deg = np.bincount(rows, minlength=N).astype(np.int32, copy=False)
    indptr = np.zeros(N + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(deg, dtype=np.int64)
    return indptr, cols.astype(np.int32, copy=False), rows


def _build_bitset_from_edges(rows: np.ndarray, cols: np.ndarray, N: int, C: int, chunk: int = 5_000_000):
    words = (C + 63) // 64
    B = np.zeros((N, words), dtype=np.uint64)
    one = np.uint64(1)
    for s in range(0, len(cols), chunk):
        r = rows[s : s + chunk]
        c = cols[s : s + chunk].astype(np.int32, copy=False)
        w = (c >> 6).astype(np.int32, copy=False)
        b = (c & 63).astype(np.uint64, copy=False)
        m = one << b
        np.bitwise_or.at(B, (r, w), m)
    return B


def _bit_has(B: np.ndarray, r: int, c: int) -> bool:
    w = c >> 6
    b = c & 63
    return ((B[r, w] >> np.uint64(b)) & np.uint64(1)) != 0


def _bit_set(B: np.ndarray, r: int, c: int):
    w = c >> 6
    b = c & 63
    B[r, w] |= np.uint64(1) << np.uint64(b)


def _bit_clear(B: np.ndarray, r: int, c: int):
    w = c >> 6
    b = c & 63
    B[r, w] &= ~(np.uint64(1) << np.uint64(b))


def expected_overlap_floor_config_model(G_bool_cpu: torch.Tensor) -> float:
    G_np = G_bool_cpu.numpy()
    row_deg = G_np.sum(axis=1, dtype=np.int64)
    col_deg = G_np.sum(axis=0, dtype=np.int64)
    E = int(row_deg.sum())
    if E == 0:
        return 0.0
    indptr, indices, _ = _build_csr_from_bool_np(G_np)
    acc = 0.0
    for r in range(G_np.shape[0]):
        s, e = int(indptr[r]), int(indptr[r + 1])
        if s != e:
            acc += float(row_deg[r]) * float(col_deg[indices[s:e]].sum(dtype=np.int64))
    return float(acc / (float(E) * float(E)))


def degree_preserving_rewire(
    G_torch: torch.Tensor,
    swaps_target: int,
    seed: int,
    max_tries_per_accept: int = 50,
    curve_points: int = 10,
    move: str = "double",
    cycle_L: int = 8,
    objective: str = "uniform",
    temp0: float = 0.2,
    temp_decay: float = 0.999999,
    scores_S: Optional[torch.Tensor] = None,
    bias_medium_rows: bool = True,
):
    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    G_np = G_torch.numpy().astype(np.bool_, copy=False)
    N, C = G_np.shape
    indptr, indices_init, rows_edges = _build_csr_from_bool_np(G_np)
    indices = indices_init.copy()
    E = int(indices.size)
    row_deg = (indptr[1:] - indptr[:-1]).astype(np.int32, copy=False)

    eligible = np.where((row_deg > 0) & (row_deg < C))[0].astype(np.int32, copy=False) if bias_medium_rows else np.where(row_deg > 0)[0].astype(np.int32, copy=False)
    min_rows = 2 if move == "double" else int(cycle_L)
    if eligible.size < min_rows or E == 0 or swaps_target == 0:
        return G_torch.clone(), {
            "swaps_attempted": 0,
            "swaps_accepted": 0,
            "acceptance_rate": 0.0,
            "edge_overlap_with_original": 1.0 if E > 0 else 0.0,
            "time_sec": float(time.time() - t0),
        }

    cols_edges = indices_init.astype(np.int32, copy=False)
    B0 = _build_bitset_from_edges(rows_edges, cols_edges, N=N, C=C)
    B = B0.copy()
    S_np = scores_S.to(dtype=torch.float32).numpy() if objective == "max_score" and scores_S is not None else None

    sample_m = min(E, 200_000)
    samp_idx = rng.choice(E, size=sample_m, replace=False) if sample_m < E else np.arange(E, dtype=np.int64)
    samp_rows = rows_edges[samp_idx].astype(np.int32, copy=False)
    samp_cols = cols_edges[samp_idx].astype(np.int32, copy=False)

    def est_overlap() -> float:
        hit = 0
        for rr, cc in zip(samp_rows, samp_cols):
            if _bit_has(B, int(rr), int(cc)):
                hit += 1
        return float(hit / max(1, sample_m))

    curve_n = max(1, int(curve_points))
    curve_targets = np.unique(np.linspace(0, int(swaps_target), num=curve_n, dtype=np.int64))
    curve_ptr = 0
    T = float(temp0)
    curve: List[List[float]] = [[0, est_overlap(), T]]
    while curve_ptr < len(curve_targets) and curve_targets[curve_ptr] <= 0:
        curve_ptr += 1

    accepted = 0
    attempted = 0
    hard_attempt_cap = int(max(1_000_000, max(1, swaps_target) * max(100, max_tries_per_accept * 2)))

    while accepted < swaps_target and attempted < hard_attempt_cap:
        got_accept = False
        for _ in range(max(1, int(max_tries_per_accept))):
            attempted += 1
            if move == "double":
                r1 = int(eligible[int(rng.integers(0, eligible.size))])
                r2 = int(eligible[int(rng.integers(0, eligible.size))])
                if r1 == r2:
                    continue
                s1, e1 = int(indptr[r1]), int(indptr[r1 + 1])
                s2, e2 = int(indptr[r2]), int(indptr[r2 + 1])
                if s1 >= e1 or s2 >= e2:
                    continue
                p1 = int(rng.integers(s1, e1))
                p2 = int(rng.integers(s2, e2))
                a = int(indices[p1])
                b = int(indices[p2])
                if a == b or _bit_has(B, r1, b) or _bit_has(B, r2, a):
                    continue
                if objective == "uniform":
                    deltaE = 0.0
                elif objective == "min_overlap":
                    deltaE = float(int(_bit_has(B0, r1, b)) + int(_bit_has(B0, r2, a)) - int(_bit_has(B0, r1, a)) - int(_bit_has(B0, r2, b)))
                else:
                    assert S_np is not None
                    delta_score = float(S_np[r1, b] + S_np[r2, a] - S_np[r1, a] - S_np[r2, b])
                    deltaE = -delta_score

                accept = deltaE <= 0.0
                if (not accept) and objective != "uniform" and T > 0.0:
                    accept = float(rng.random()) < math.exp(-deltaE / max(T, 1e-12))
                if not accept:
                    continue

                indices[p1] = b
                indices[p2] = a
                _bit_clear(B, r1, a)
                _bit_set(B, r1, b)
                _bit_clear(B, r2, b)
                _bit_set(B, r2, a)
                got_accept = True
            else:
                rows = rng.choice(eligible, size=int(cycle_L), replace=False).astype(np.int32, copy=False)
                pos = np.empty((cycle_L,), dtype=np.int64)
                old = np.empty((cycle_L,), dtype=np.int32)
                for j in range(cycle_L):
                    rj = int(rows[j])
                    sj, ej = int(indptr[rj]), int(indptr[rj + 1])
                    if sj >= ej:
                        old = old[:0]
                        break
                    pj = int(rng.integers(sj, ej))
                    pos[j] = pj
                    old[j] = int(indices[pj])
                if old.size != cycle_L:
                    continue
                new = np.empty_like(old)
                new[:-1] = old[1:]
                new[-1] = old[0]
                valid = True
                for j in range(cycle_L):
                    if int(new[j]) == int(old[j]) or _bit_has(B, int(rows[j]), int(new[j])):
                        valid = False
                        break
                if not valid:
                    continue

                if objective == "uniform":
                    deltaE = 0.0
                elif objective == "min_overlap":
                    d = 0
                    for j in range(cycle_L):
                        rj, oj, nj = int(rows[j]), int(old[j]), int(new[j])
                        d += int(_bit_has(B0, rj, nj)) - int(_bit_has(B0, rj, oj))
                    deltaE = float(d)
                else:
                    assert S_np is not None
                    ds = 0.0
                    for j in range(cycle_L):
                        rj, oj, nj = int(rows[j]), int(old[j]), int(new[j])
                        ds += float(S_np[rj, nj] - S_np[rj, oj])
                    deltaE = -ds

                accept = deltaE <= 0.0
                if (not accept) and objective != "uniform" and T > 0.0:
                    accept = float(rng.random()) < math.exp(-deltaE / max(T, 1e-12))
                if not accept:
                    continue

                for j in range(cycle_L):
                    rj, oj, nj, pj = int(rows[j]), int(old[j]), int(new[j]), int(pos[j])
                    indices[pj] = nj
                    _bit_clear(B, rj, oj)
                    _bit_set(B, rj, nj)
                got_accept = True

            if got_accept:
                accepted += 1
                if objective != "uniform":
                    T *= float(temp_decay)
                while curve_ptr < len(curve_targets) and accepted >= int(curve_targets[curve_ptr]):
                    curve.append([int(accepted), est_overlap(), T])
                    curve_ptr += 1
                break

    if accepted < swaps_target:
        raise RuntimeError(f"Rewiring stopped early: accepted={accepted} < swaps_target={swaps_target}")

    G_rw = torch.zeros_like(G_torch, dtype=torch.bool, device="cpu")
    for r in range(N):
        s, e = int(indptr[r]), int(indptr[r + 1])
        if s < e:
            cols_r = torch.from_numpy(indices[s:e].astype(np.int64, copy=False))
            G_rw[r, cols_r] = True

    row_maxdiff = int((G_rw.sum(dim=1) - G_torch.sum(dim=1)).abs().max().item())
    col_maxdiff = int((G_rw.sum(dim=0) - G_torch.sum(dim=0)).abs().max().item())
    if row_maxdiff != 0 or col_maxdiff != 0:
        raise AssertionError("Degree preservation failed")

    overlap_frac = float((G_rw & G_torch).sum().item() / max(1, int(G_torch.sum().item())))
    return G_rw, {
        "swaps_attempted": int(attempted),
        "swaps_accepted": int(accepted),
        "acceptance_rate": float(accepted / max(1, attempted)),
        "edge_overlap_with_original": overlap_frac,
        "row_sum_maxdiff": row_maxdiff,
        "col_sum_maxdiff": col_maxdiff,
        "time_sec": float(time.time() - t0),
        "rewire_curve_est_overlap": curve,
    }


def compute_pi_from_G(G_src: torch.Tensor, G_tgt: torch.Tensor) -> torch.Tensor:
    A = G_src.numpy()
    B = G_tgt.numpy()
    N, C = A.shape
    pi_dtype = np.int16 if C < 32768 else np.int32
    pi = np.empty((N, C), dtype=pi_dtype)
    for i in range(N):
        src_on = np.flatnonzero(A[i]).astype(pi_dtype, copy=False)
        tgt_on = np.flatnonzero(B[i]).astype(pi_dtype, copy=False)
        src_off = np.flatnonzero(~A[i]).astype(pi_dtype, copy=False)
        tgt_off = np.flatnonzero(~B[i]).astype(pi_dtype, copy=False)
        pi_i = np.empty((C,), dtype=pi_dtype)
        pi_i[tgt_on] = src_on
        pi_i[tgt_off] = src_off
        pi[i] = pi_i
    return torch.from_numpy(pi)


class GatePermutationHooks:
    def __init__(self, model: nn.Module, site_to_pi: Dict[str, torch.Tensor]):
        self.model = model
        self.site_to_pi = site_to_pi
        self.enabled = False
        self.batch_indices_cpu: Optional[torch.Tensor] = None
        self._handles = []
        for site, pi in self.site_to_pi.items():
            if pi.device.type != "cpu" or pi.dim() != 2:
                raise ValueError(f"pi for site={site} must be CPU [N,C]")
            relu = get_module_by_name(self.model, site)
            try:
                self._handles.append(relu.register_forward_pre_hook(self._make_hook(site), prepend=True))
            except TypeError:
                self._handles.append(relu.register_forward_pre_hook(self._make_hook(site)))

    def _make_hook(self, site_name: str):
        def pre_hook(module, inputs):
            if not self.enabled:
                return None
            if self.batch_indices_cpu is None:
                raise RuntimeError("GatePermutationHooks enabled but batch indices were not set")
            z = inputs[0]
            idx = self.batch_indices_cpu
            pi_cpu = self.site_to_pi[site_name][idx]
            pi = pi_cpu.to(device=z.device, dtype=torch.long, non_blocking=True)
            z_perm = torch.gather(z, dim=1, index=pi)
            return (z_perm,) + tuple(inputs[1:])

        return pre_hook

    def set_runtime(self, enabled: bool, batch_indices_cpu: Optional[torch.Tensor]):
        self.enabled = bool(enabled)
        self.batch_indices_cpu = None if batch_indices_cpu is None else batch_indices_cpu.detach().cpu().long()

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []


class _SiteGateCapture:
    def __init__(self, num_samples: int, sites: List[str], gate_mode: str, tau: float, topk: int):
        self.num_samples = int(num_samples)
        self.sites = list(sites)
        self.gate_mode = str(gate_mode)
        self.tau = float(tau)
        self.topk = int(topk)
        self.current_idx: Optional[torch.Tensor] = None
        self.G: Dict[str, torch.Tensor] = {s: None for s in self.sites}
        self.S: Dict[str, torch.Tensor] = {s: None for s in self.sites}

    def set_batch_indices(self, idx_cpu: torch.Tensor):
        self.current_idx = idx_cpu.long().cpu()

    def make_hook(self, site_name: str):
        def pre_hook(module, inputs):
            if self.current_idx is None:
                raise RuntimeError("Batch indices not set for gate capture")
            z = inputs[0]
            G_b, S_b = gate_from_preact(z, mode=self.gate_mode, tau=self.tau, topk=self.topk)
            if self.G[site_name] is None:
                C = int(G_b.size(1))
                self.G[site_name] = torch.empty((self.num_samples, C), dtype=torch.bool, device="cpu")
                self.S[site_name] = torch.empty((self.num_samples, C), dtype=torch.float16, device="cpu")
            self.G[site_name][self.current_idx] = G_b
            self.S[site_name][self.current_idx] = S_b
            return None

        return pre_hook


@torch.no_grad()
def capture_gates_and_scores_multi_site(
    model: FFNNTrueGates,
    sites: List[str],
    loaders: List[DataLoader],
    num_samples_total: int,
    device: torch.device,
    gate_mode: str,
    tau: float,
    topk: int,
    amp_dtype: str = "bf16",
    prior_site_to_pi: Optional[Dict[str, torch.Tensor]] = None,
):
    model_cap = FFNNTrueGates(**model.get_config()).to(device)
    model_cap.load_state_dict(model.state_dict(), strict=True)
    model_cap.eval()

    amp = _parse_amp_dtype(amp_dtype)
    rec = _SiteGateCapture(num_samples=num_samples_total, sites=sites, gate_mode=gate_mode, tau=tau, topk=topk)
    gate_perm_hooks = GatePermutationHooks(model=model_cap, site_to_pi=prior_site_to_pi) if prior_site_to_pi else None
    hs = []
    for s in sites:
        relu = get_module_by_name(model_cap, s)
        hs.append(relu.register_forward_pre_hook(rec.make_hook(s)))

    try:
        for loader in loaders:
            for x, _, idx in loader:
                if gate_perm_hooks is not None:
                    gate_perm_hooks.set_runtime(enabled=True, batch_indices_cpu=idx)
                rec.set_batch_indices(idx)
                x = x.to(device, non_blocking=True)
                with _autocast_ctx(device, amp):
                    _ = model_cap(x)
    finally:
        if gate_perm_hooks is not None:
            gate_perm_hooks.set_runtime(enabled=False, batch_indices_cpu=None)
            gate_perm_hooks.close()
        for h in hs:
            try:
                h.remove()
            except Exception:
                pass

    return rec.G, rec.S


@torch.no_grad()
def build_sequential_site_to_pi(
    model: FFNNTrueGates,
    ordered_sites: List[str],
    loaders: List[DataLoader],
    num_samples_total: int,
    device: torch.device,
    gate_mode: str,
    tau: float,
    topk: int,
    amp_dtype: str,
    swaps_target: int,
    gate_perm_seed: int,
    gate_perm_max_tries_per_accept: int,
    gate_perm_curve_points: int,
    gate_perm_move: str,
    gate_perm_cycle_L: int,
    gate_perm_objective: str,
    gate_perm_temp0: float,
    gate_perm_temp_decay: float,
    gate_perm_bias_medium_rows: bool,
):
    site_to_pi: Dict[str, torch.Tensor] = {}
    gate_perm_site_stats: Dict[str, Dict[str, Any]] = {}
    for site_i, s in enumerate(ordered_sites):
        G_by_site, S_by_site = capture_gates_and_scores_multi_site(
            model=model,
            sites=[s],
            loaders=loaders,
            num_samples_total=num_samples_total,
            device=device,
            gate_mode=gate_mode,
            tau=tau,
            topk=topk,
            amp_dtype=amp_dtype,
            prior_site_to_pi=site_to_pi,
        )
        G_src = G_by_site[s]
        S_src = S_by_site[s]
        G_tgt, rw_stats = degree_preserving_rewire(
            G_torch=G_src,
            swaps_target=swaps_target,
            seed=int(gate_perm_seed + 1009 * site_i),
            max_tries_per_accept=gate_perm_max_tries_per_accept,
            curve_points=gate_perm_curve_points,
            move=gate_perm_move,
            cycle_L=gate_perm_cycle_L,
            objective=gate_perm_objective,
            temp0=gate_perm_temp0,
            temp_decay=gate_perm_temp_decay,
            scores_S=S_src if gate_perm_objective == "max_score" else None,
            bias_medium_rows=gate_perm_bias_medium_rows,
        )
        floor = expected_overlap_floor_config_model(G_src)
        site_to_pi[s] = compute_pi_from_G(G_src, G_tgt)
        gate_perm_site_stats[s] = {
            "expected_overlap_floor": float(floor),
            "achieved_overlap": float(rw_stats["edge_overlap_with_original"]),
            "rewire_stats": rw_stats,
        }
    return site_to_pi, gate_perm_site_stats


class ReLUPatcher:
    def __init__(self, model: nn.Module):
        self.model = model
        self._patched = []

    def __enter__(self):
        for m in self.model.modules():
            if isinstance(m, nn.ReLU):
                orig = m.forward

                def _id(x, _orig=orig):
                    return x

                m.forward = _id  # type: ignore
                self._patched.append((m, orig))
        return self

    def __exit__(self, exc_type, exc, tb):
        for m, orig in self._patched:
            m.forward = orig  # type: ignore
        self._patched = []
        return False


class TrueGateHookExtractor:
    def __init__(
        self,
        model: nn.Module,
        sites: List[str],
        mag_scramble_mode: str = "off",
        mag_scramble_draw_mode: str = "permute_batch_pool",
        mag_scramble_seed: int = 0,
        mag_stat: str = "mean",
        debug_check: bool = False,
        scramble_sites: Optional[List[str]] = None,
    ):
        self.model = model
        self.sites = list(sites)
        self._handles = []
        self._posfrac: Dict[str, torch.Tensor] = {}
        self._magfeat: Dict[str, torch.Tensor] = {}
        self._site_to_idx = {s: i for i, s in enumerate(self.sites)}

        self.mag_scramble_mode = str(mag_scramble_mode)
        self.mag_scramble_draw_mode = str(mag_scramble_draw_mode)
        self.mag_scramble_seed = int(mag_scramble_seed)
        self.mag_stat = str(mag_stat)
        self.debug_check = bool(debug_check)
        self.scramble_sites = set(self.sites if scramble_sites is None else scramble_sites)

        self.scramble_enabled = False
        self.scramble_epoch = 0
        self.scramble_step = 0
        self.scramble_batch = 0
        self.scramble_tag = "default"

        for site in self.sites:
            relu = get_module_by_name(self.model, site)

            def make_hook(site_name: str):
                def pre_hook(module, inputs):
                    z = inputs[0]
                    do_scramble = self.scramble_enabled and self.mag_scramble_mode != "off" and site_name in self.scramble_sites
                    if do_scramble:
                        z_before = z
                        z = self._apply_magnitude_scramble(z, site_name)
                        if self.debug_check:
                            self._check_scramble_correctness(z_before, z, site_name)

                    z_feat = z.detach()
                    self._posfrac[site_name] = (z_feat > 0).to(torch.float32)
                    z_pos = torch.relu(z_feat).to(torch.float32)
                    self._magfeat[site_name] = z_pos if self.mag_stat == "mean" else torch.sqrt(z_pos.square() + 1e-12)
                    if z is not inputs[0]:
                        return (z,) + tuple(inputs[1:])
                    return None

                return pre_hook

            self._handles.append(relu.register_forward_pre_hook(make_hook(site)))

    def reset(self):
        self._posfrac = {}
        self._magfeat = {}

    def set_scramble_runtime(self, enabled: bool, epoch: int, global_step: int, batch_idx: int, tag: str = "default"):
        self.scramble_enabled = bool(enabled)
        self.scramble_epoch = int(epoch)
        self.scramble_step = int(global_step)
        self.scramble_batch = int(batch_idx)
        self.scramble_tag = str(tag)

    def concat_posfrac(self) -> torch.Tensor:
        return torch.cat([self._posfrac[s] for s in self.sites], dim=1)

    def concat_magfeat(self) -> torch.Tensor:
        return torch.cat([self._magfeat[s] for s in self.sites], dim=1)

    def _make_generator(self, z: torch.Tensor, site_name: str) -> torch.Generator:
        site_idx = int(self._site_to_idx[site_name])
        seed = int(self.mag_scramble_seed) + 1000003 * int(self.scramble_epoch) + 10007 * int(self.scramble_step) + 257 * int(self.scramble_batch) + 17 * site_idx
        g = torch.Generator(device=z.device)
        g.manual_seed(int(seed))
        return g

    def _shuffle_positive_per_sample(self, z: torch.Tensor, site_name: str) -> torch.Tensor:
        B, _ = z.shape
        out = z.clone()
        g = self._make_generator(z, site_name)
        for i in range(B):
            m = z[i] > 0
            idx = torch.where(m)[0]
            if idx.numel() > 1:
                perm = idx[torch.randperm(idx.numel(), device=z.device, generator=g)]
                out[i, idx] = z[i, perm]
        return out

    def _draw_positive(self, z: torch.Tensor, site_name: str) -> torch.Tensor:
        mask = z > 0
        out = z.clone()
        g = self._make_generator(z, site_name)

        if self.mag_scramble_draw_mode == "permute_batch_pool":
            pool = z[mask]
            if pool.numel() == 0:
                return z
            draws = torch.randint(0, pool.numel(), size=(int(mask.sum().item()),), device=z.device, generator=g)
            out[mask] = pool[draws]
            return out

        if self.mag_scramble_draw_mode == "normal_match_meanvar":
            mask_f = mask.to(torch.float32)
            cnt = mask_f.sum(dim=1).clamp(min=1.0)
            sum1 = (z.to(torch.float32) * mask_f).sum(dim=1)
            sum2 = ((z.to(torch.float32).square()) * mask_f).sum(dim=1)
            mu = sum1 / cnt
            var = (sum2 / cnt) - mu.square()
            std = torch.sqrt(torch.clamp(var, min=1e-12))
            eps = torch.randn(z.shape, device=z.device, generator=g, dtype=torch.float32)
            draws = torch.relu(mu[:, None] + std[:, None] * eps) + 1e-6
            out[mask] = draws.to(dtype=out.dtype)[mask]
            return out

        raise ValueError(f"Unknown mag_scramble_draw_mode={self.mag_scramble_draw_mode}")

    def _apply_magnitude_scramble(self, z: torch.Tensor, site_name: str) -> torch.Tensor:
        if self.mag_scramble_mode == "shuffle_pos":
            return self._shuffle_positive_per_sample(z, site_name)
        if self.mag_scramble_mode == "draw_pos":
            return self._draw_positive(z, site_name)
        return z

    def _check_scramble_correctness(self, z_before: torch.Tensor, z_after: torch.Tensor, site_name: str):
        if not torch.equal(z_before > 0, z_after > 0):
            raise AssertionError(f"[{site_name}] Positive mask changed under scramble")

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []


class CausalScrambleHooks:
    def __init__(self, model: nn.Module, sites: List[str], mag_scramble_mode: str, mag_scramble_draw_mode: str, mag_scramble_seed: int):
        self.model = model
        self.sites = list(sites)
        self.mag_scramble_mode = str(mag_scramble_mode)
        self.mag_scramble_draw_mode = str(mag_scramble_draw_mode)
        self.mag_scramble_seed = int(mag_scramble_seed)
        self.site_to_idx = {s: i for i, s in enumerate(self.sites)}
        self.mask_cache: Dict[str, torch.Tensor] = {}
        self.enabled = False
        self.mode = "off"
        self.epoch = 0
        self.global_step = 0
        self.batch_idx = 0
        self._handles = []

        named = dict(model.named_modules())
        for s in self.sites:
            if s not in named:
                raise ValueError(f"Causal site not found: {s}")

            def make_hook(site_name: str):
                def pre_hook(module, inputs):
                    z = inputs[0]
                    if not self.enabled or self.mode == "off" or self.mag_scramble_mode == "off":
                        return None
                    if self.mode == "record":
                        self.mask_cache[site_name] = (z > 0).detach()
                        return None
                    if self.mode != "apply":
                        return None
                    M = self.mask_cache[site_name].to(device=z.device)
                    z_new = z.clone()
                    pos_idx = M
                    neg_idx = ~M
                    pos_vals = z[pos_idx]
                    if pos_vals.numel() > 1:
                        g = self._make_generator(z.device, site_name)
                        perm = torch.randperm(pos_vals.numel(), device=pos_vals.device, generator=g)
                        z_new[pos_idx] = pos_vals[perm]
                    z_new[pos_idx] = torch.abs(z_new[pos_idx]) + 1e-6
                    z_new[neg_idx] = -torch.abs(z_new[neg_idx]) - 1e-6
                    return (z_new,) + tuple(inputs[1:])

                return pre_hook

            self._handles.append(named[s].register_forward_pre_hook(make_hook(s)))

    def _make_generator(self, device: torch.device, site_name: str) -> torch.Generator:
        site_idx = int(self.site_to_idx[site_name])
        seed = int(self.mag_scramble_seed) + 1000003 * int(self.epoch) + 10007 * int(self.global_step) + 257 * int(self.batch_idx) + 17 * site_idx + 8081
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
        return g

    def set_runtime(self, enabled: bool, epoch: int, global_step: int, batch_idx: int):
        self.enabled = bool(enabled)
        self.epoch = int(epoch)
        self.global_step = int(global_step)
        self.batch_idx = int(batch_idx)

    def set_mode(self, mode: str):
        self.mode = str(mode)

    def clear_cache(self):
        self.mask_cache = {}

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []


class RandomProjector:
    def __init__(self, D: int, d_proj: int, device: torch.device, seed: int = 0, dtype=torch.float32):
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
        R = torch.randint(low=0, high=2, size=(D, d_proj), generator=g, dtype=torch.int8)
        R = (R * 2 - 1).to(torch.float32) / math.sqrt(d_proj)
        self.R = R.to(device=device, dtype=dtype)

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        return X @ self.R


@torch.no_grad()
def eval_model_acc(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_items: int = 0,
    amp_dtype: str = "bf16",
    gate_extractor: Optional[TrueGateHookExtractor] = None,
    scramble_enabled: bool = False,
    scramble_epoch: int = 0,
    scramble_global_step: int = 0,
    scramble_tag: str = "eval",
    causal_scramble: bool = False,
    causal_hooks: Optional[CausalScrambleHooks] = None,
    gate_perm_hooks: Optional[GatePermutationHooks] = None,
    gate_perm_enabled: bool = False,
) -> float:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    correct, total = 0, 0
    try:
        for batch_idx, (x, y, idx) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = _as_long(y, device)
            if gate_perm_hooks is not None:
                gate_perm_hooks.set_runtime(enabled=gate_perm_enabled, batch_indices_cpu=idx)
            if gate_extractor is not None:
                gate_extractor.set_scramble_runtime(scramble_enabled, scramble_epoch, scramble_global_step, batch_idx, scramble_tag)
            if causal_hooks is not None:
                causal_hooks.set_runtime(scramble_enabled and causal_scramble, scramble_epoch, scramble_global_step, batch_idx)

            with _autocast_ctx(device, amp):
                if scramble_enabled and causal_scramble and causal_hooks is not None:
                    if gate_extractor is not None:
                        gate_extractor.set_scramble_runtime(False, scramble_epoch, scramble_global_step, batch_idx, scramble_tag)
                    causal_hooks.clear_cache()
                    causal_hooks.set_mode("record")
                    _ = model(x)
                    causal_hooks.set_mode("apply")
                    logits = model(x)
                    causal_hooks.set_mode("off")
                else:
                    logits = model(x)

            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
            if max_items and max_items > 0 and total >= max_items:
                break
    finally:
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(False, 0, 0, 0, "off")
        if gate_perm_hooks is not None:
            gate_perm_hooks.set_runtime(False, None)
        if causal_hooks is not None:
            causal_hooks.set_mode("off")
            causal_hooks.set_runtime(False, 0, 0, 0)
    return correct / max(1, total)


@dataclass
class RidgeProbeResult:
    name: str
    ridge_lambda: float
    W_shape: Tuple[int, int]
    train_acc: float
    test_acc: float
    cm_test: Optional[torch.Tensor] = None


@torch.no_grad()
def extract_features(
    model: FFNNTrueGates,
    x: torch.Tensor,
    feature_mode: str,
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    use_no_relu: bool,
    feature_idx: Optional[torch.LongTensor] = None,
    causal_scramble: bool = False,
    causal_hooks: Optional[CausalScrambleHooks] = None,
) -> torch.Tensor:
    mode = feature_mode.lower()
    proj = projectors or {}

    do_causal = bool(causal_scramble) and (causal_hooks is not None) and (gate_extractor is not None) and bool(gate_extractor.scramble_enabled)

    def run_forward_features_maybe_causal() -> torch.Tensor:
        if not do_causal:
            return model.forward_features(x)
        ep, st, bi, tag = int(gate_extractor.scramble_epoch), int(gate_extractor.scramble_step), int(gate_extractor.scramble_batch), str(gate_extractor.scramble_tag)
        was_enabled = bool(gate_extractor.scramble_enabled)
        gate_extractor.set_scramble_runtime(False, ep, st, bi, tag)
        causal_hooks.set_runtime(True, ep, st, bi)
        causal_hooks.clear_cache()
        causal_hooks.set_mode("record")
        _ = model.forward_features(x)
        gate_extractor.reset()
        causal_hooks.set_mode("apply")
        feats = model.forward_features(x)
        causal_hooks.set_mode("off")
        gate_extractor.set_scramble_runtime(was_enabled, ep, st, bi, tag)
        return feats

    if mode.startswith("gates_") or mode.startswith("mag_"):
        if gate_extractor is None:
            raise RuntimeError("gate_extractor required for gates_* / mag_* modes")
        gate_extractor.reset()
        _ = run_forward_features_maybe_causal()
        gates = gate_extractor.concat_posfrac()
        mag = gate_extractor.concat_magfeat()

        if mode in ["gates_cont_full", "gates_cont_rp512"]:
            X = gates
        elif mode in ["mag_posfrac_full", "mag_posfrac_rp512"]:
            X = mag
        elif mode in ["gates_bin_full", "gates_bin_rp512"]:
            bins = []
            gm = str(gate_mode).lower()
            for s in gate_extractor.sites:
                g_s = gate_extractor._posfrac[s]
                m_s = gate_extractor._magfeat[s]
                if gm == "relu":
                    b = g_s > 0.0
                elif gm == "tau":
                    b = m_s > float(tau)
                else:
                    b = _stable_topk_mask(m_s, k=int(topk))
                bins.append(b.to(torch.float32))
            X = torch.cat(bins, dim=1)
        elif mode == "gates_plus_mag_full":
            X = torch.cat([gates, mag], dim=1)
        elif mode == "gates_plus_mag_rp512":
            X = torch.cat([proj["gates_cont_rp512"](gates), proj["mag_posfrac_rp512"](mag)], dim=1)
        elif mode == "gates_plus_mag_joint_rp512":
            X = proj["gates_plus_mag_joint_rp512"](torch.cat([gates, mag], dim=1))
        else:
            raise ValueError(f"Unknown mode: {feature_mode}")

        if mode == "gates_cont_rp512":
            X = proj["gates_cont_rp512"](X)
        elif mode == "gates_bin_rp512":
            X = proj["gates_bin_rp512"](X)
        elif mode == "mag_posfrac_rp512":
            X = proj["mag_posfrac_rp512"](X)
        if feature_idx is not None:
            idx = feature_idx.to(device=X.device, dtype=torch.long, non_blocking=True)
            X = X.index_select(1, idx)
        return X

    if mode in ["penult", "linear_penult"]:
        X = run_forward_features_maybe_causal()
        if feature_idx is not None:
            idx = feature_idx.to(device=X.device, dtype=torch.long, non_blocking=True)
            X = X.index_select(1, idx)
        return X

    raise ValueError("feature_mode must be penult/linear_penult/gates_*/mag_*")


@torch.no_grad()
def fit_ridge_probe_streaming(
    model: FFNNTrueGates,
    train_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    ridge_lambda: float,
    train_max_items: int,
    amp_dtype: str,
    accum_dtype: str,
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    feature_idx: Optional[torch.LongTensor],
    scramble_enabled: bool,
    scramble_epoch: int,
    scramble_global_step: int,
    scramble_tag: str,
    causal_scramble: bool,
    causal_hooks: Optional[CausalScrambleHooks],
    gate_perm_hooks: Optional[GatePermutationHooks],
    gate_perm_enabled: bool,
):
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    A_dtype = torch.float64 if accum_dtype.lower() == "fp64" else torch.float32

    x0, _, idx0 = next(iter(train_loader))
    x0 = x0.to(device, non_blocking=True)
    use_no_relu = feature_mode.lower() == "linear_penult"
    patch_ctx = ReLUPatcher(model) if use_no_relu else None
    if patch_ctx is not None:
        patch_ctx.__enter__()

    try:
        with _autocast_ctx(device, amp):
            if gate_perm_hooks is not None:
                gate_perm_hooks.set_runtime(gate_perm_enabled, idx0)
            if gate_extractor is not None:
                gate_extractor.set_scramble_runtime(scramble_enabled, scramble_epoch, scramble_global_step, 0, scramble_tag)
            X0 = extract_features(
                model,
                x0,
                feature_mode,
                gate_extractor,
                gate_mode,
                tau,
                topk,
                projectors,
                use_no_relu,
                feature_idx=feature_idx,
                causal_scramble=causal_scramble,
                causal_hooks=causal_hooks,
            )

        if X0.dim() > 2:
            X0 = X0.view(X0.size(0), -1)
        D = int(X0.size(1))
        C = int(num_classes)
        Daug = D + 1
        A = torch.zeros((Daug, Daug), device=device, dtype=A_dtype)
        B = torch.zeros((Daug, C), device=device, dtype=A_dtype)

        diag = torch.full((Daug,), float(ridge_lambda), device=device, dtype=A_dtype)
        diag[-1] = max(float(ridge_lambda) * 1e-3, 1e-6)
        A.diagonal().add_(diag)

        seen = 0
        for batch_idx, (x, y, idx) in enumerate(train_loader):
            if train_max_items > 0 and seen >= train_max_items:
                break
            x = x.to(device, non_blocking=True)
            y = _as_long(y, device)

            with _autocast_ctx(device, amp):
                if gate_perm_hooks is not None:
                    gate_perm_hooks.set_runtime(gate_perm_enabled, idx)
                if gate_extractor is not None:
                    gate_extractor.set_scramble_runtime(scramble_enabled, scramble_epoch, scramble_global_step, batch_idx, scramble_tag)
                X = extract_features(
                    model,
                    x,
                    feature_mode,
                    gate_extractor,
                    gate_mode,
                    tau,
                    topk,
                    projectors,
                    use_no_relu,
                    feature_idx=feature_idx,
                    causal_scramble=causal_scramble,
                    causal_hooks=causal_hooks,
                )

            if X.dim() > 2:
                X = X.view(X.size(0), -1)
            if train_max_items > 0:
                take = min(X.size(0), train_max_items - seen)
                X = X[:take]
                y = y[:take]

            X = X.to(A_dtype)
            Xaug = torch.cat([X, torch.ones((X.size(0), 1), device=device, dtype=A_dtype)], dim=1)
            Y = F.one_hot(y, num_classes=C).to(A_dtype)
            A.add_(Xaug.transpose(0, 1) @ Xaug)
            B.add_(Xaug.transpose(0, 1) @ Y)
            seen += X.size(0)

        A = 0.5 * (A + A.transpose(0, 1))
        I = torch.eye(Daug, device=device, dtype=A_dtype)
        Waug = None
        for j in [0.0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5]:
            try:
                L = torch.linalg.cholesky(A + j * I)
                Waug = torch.cholesky_solve(B, L)
                break
            except RuntimeError:
                pass
        if Waug is None:
            Waug = torch.linalg.lstsq(A, B).solution

        return Waug[:D, :].to(torch.float32).contiguous(), Waug[D, :].to(torch.float32).contiguous()
    finally:
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(False, 0, 0, 0, "off")
        if gate_perm_hooks is not None:
            gate_perm_hooks.set_runtime(False, None)
        if causal_hooks is not None:
            causal_hooks.set_mode("off")
            causal_hooks.set_runtime(False, 0, 0, 0)
        if patch_ctx is not None:
            patch_ctx.__exit__(None, None, None)


@torch.no_grad()
def eval_ridge_probe(
    model: FFNNTrueGates,
    loader: DataLoader,
    W: torch.Tensor,
    b: torch.Tensor,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    max_items: int,
    amp_dtype: str,
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    feature_idx: Optional[torch.LongTensor],
    scramble_enabled: bool,
    scramble_epoch: int,
    scramble_global_step: int,
    scramble_tag: str,
    causal_scramble: bool,
    causal_hooks: Optional[CausalScrambleHooks],
    gate_perm_hooks: Optional[GatePermutationHooks],
    gate_perm_enabled: bool,
):
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    W, b = W.to(device), b.to(device)

    use_no_relu = feature_mode.lower() == "linear_penult"
    patch_ctx = ReLUPatcher(model) if use_no_relu else None
    if patch_ctx is not None:
        patch_ctx.__enter__()

    correct = 0
    total = 0
    try:
        for batch_idx, (x, y, idx) in enumerate(loader):
            if max_items > 0 and total >= max_items:
                break
            x = x.to(device, non_blocking=True)
            y = _as_long(y, device)
            with _autocast_ctx(device, amp):
                if gate_perm_hooks is not None:
                    gate_perm_hooks.set_runtime(gate_perm_enabled, idx)
                if gate_extractor is not None:
                    gate_extractor.set_scramble_runtime(scramble_enabled, scramble_epoch, scramble_global_step, batch_idx, scramble_tag)
                X = extract_features(
                    model,
                    x,
                    feature_mode,
                    gate_extractor,
                    gate_mode,
                    tau,
                    topk,
                    projectors,
                    use_no_relu,
                    feature_idx=feature_idx,
                    causal_scramble=causal_scramble,
                    causal_hooks=causal_hooks,
                )
            if X.dim() > 2:
                X = X.view(X.size(0), -1)
            if max_items > 0:
                take = min(X.size(0), max_items - total)
                X = X[:take]
                y = y[:take]
            pred = (X.to(W.dtype) @ W + b).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
        return correct / max(1, total)
    finally:
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(False, 0, 0, 0, "off")
        if gate_perm_hooks is not None:
            gate_perm_hooks.set_runtime(False, None)
        if causal_hooks is not None:
            causal_hooks.set_mode("off")
            causal_hooks.set_runtime(False, 0, 0, 0)
        if patch_ctx is not None:
            patch_ctx.__exit__(None, None, None)


def run_probe(
    model: FFNNTrueGates,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    ridge_lambda: float,
    probe_train_max: int,
    probe_test_max: int,
    amp_dtype: str,
    accum_dtype: str,
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    scramble_enabled: bool,
    scramble_epoch: int,
    scramble_global_step: int,
    scramble_tag: str,
    causal_scramble: bool,
    causal_hooks: Optional[CausalScrambleHooks],
    gate_perm_hooks: Optional[GatePermutationHooks],
    gate_perm_enabled: bool,
    feature_idx: Optional[torch.LongTensor] = None,
):
    W, b = fit_ridge_probe_streaming(
        model,
        train_loader,
        num_classes,
        device,
        feature_mode,
        ridge_lambda,
        probe_train_max,
        amp_dtype,
        accum_dtype,
        gate_extractor,
        gate_mode,
        tau,
        topk,
        projectors,
        feature_idx,
        scramble_enabled,
        scramble_epoch,
        scramble_global_step,
        scramble_tag,
        causal_scramble,
        causal_hooks,
        gate_perm_hooks,
        gate_perm_enabled,
    )

    train_acc = eval_ridge_probe(
        model,
        train_loader,
        W,
        b,
        num_classes,
        device,
        feature_mode,
        probe_train_max,
        amp_dtype,
        gate_extractor,
        gate_mode,
        tau,
        topk,
        projectors,
        feature_idx,
        scramble_enabled,
        scramble_epoch,
        scramble_global_step,
        scramble_tag + "_train_eval",
        causal_scramble,
        causal_hooks,
        gate_perm_hooks,
        gate_perm_enabled,
    )
    test_acc = eval_ridge_probe(
        model,
        test_loader,
        W,
        b,
        num_classes,
        device,
        feature_mode,
        probe_test_max,
        amp_dtype,
        gate_extractor,
        gate_mode,
        tau,
        topk,
        projectors,
        feature_idx,
        scramble_enabled,
        scramble_epoch,
        scramble_global_step,
        scramble_tag + "_test_eval",
        causal_scramble,
        causal_hooks,
        gate_perm_hooks,
        gate_perm_enabled,
    )

    return RidgeProbeResult(feature_mode, ridge_lambda, tuple(W.shape), float(train_acc), float(test_acc))


def resolve_sites(mode: str, sites_used: List[str], custom_list: Optional[List[str]]) -> List[str]:
    mode = str(mode).lower()
    if mode == "all":
        return list(sites_used)
    if mode == "last":
        return [sites_used[-1]] if len(sites_used) else []
    if mode == "custom":
        return [] if custom_list is None else [s for s in custom_list if s in sites_used]
    raise ValueError(f"Unknown mode={mode}")


def compute_conditional_predictability_block(probes_dict: Dict[str, dict]) -> Dict[str, dict]:
    out = {}
    if all(k in probes_dict for k in ["gates_cont_full", "mag_posfrac_full", "gates_plus_mag_full"]):
        g = float(probes_dict["gates_cont_full"]["test_acc"])
        m = float(probes_dict["mag_posfrac_full"]["test_acc"])
        b = float(probes_dict["gates_plus_mag_full"]["test_acc"])
        out["full"] = {"delta": float(b - max(g, m)), "gates": g, "mag": m, "both": b}
    return out


@torch.no_grad()
def _collect_feature_matrix(
    model: FFNNTrueGates,
    loader: DataLoader,
    device: torch.device,
    feature_mode: str,
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    amp_dtype: str,
    max_items: int,
) -> torch.Tensor:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    out: List[torch.Tensor] = []
    total = 0
    for batch_idx, (x, _, _) in enumerate(loader):
        if max_items > 0 and total >= max_items:
            break
        x = x.to(device, non_blocking=True)
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(False, 0, 0, batch_idx, "feature_collect")
        with _autocast_ctx(device, amp):
            X = extract_features(
                model=model,
                x=x,
                feature_mode=feature_mode,
                gate_extractor=gate_extractor,
                gate_mode=gate_mode,
                tau=tau,
                topk=topk,
                projectors=None,
                use_no_relu=False,
                feature_idx=None,
                causal_scramble=False,
                causal_hooks=None,
            )
        if X.dim() > 2:
            X = X.view(X.size(0), -1)
        if max_items > 0:
            take = min(X.size(0), max_items - total)
            X = X[:take]
        # Keep features on-device for fully GPU kernel/rank analysis.
        out.append(X.detach().to(device=device, dtype=torch.float32))
        total += int(X.size(0))
    if gate_extractor is not None:
        gate_extractor.set_scramble_runtime(False, 0, 0, 0, "off")
    if len(out) == 0:
        return torch.empty((0, 0), dtype=torch.float32, device=device)
    return torch.cat(out, dim=0)


@torch.no_grad()
def _collect_feature_matrix_and_labels(
    model: FFNNTrueGates,
    loader: DataLoader,
    device: torch.device,
    feature_mode: str,
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    amp_dtype: str,
    max_items: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    total = 0
    for batch_idx, (x, y, _) in enumerate(loader):
        if max_items > 0 and total >= max_items:
            break
        x = x.to(device, non_blocking=True)
        y = _as_long(y, device)
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(False, 0, 0, batch_idx, "feature_collect_xy")
        with _autocast_ctx(device, amp):
            X = extract_features(
                model=model,
                x=x,
                feature_mode=feature_mode,
                gate_extractor=gate_extractor,
                gate_mode=gate_mode,
                tau=tau,
                topk=topk,
                projectors=None,
                use_no_relu=False,
                feature_idx=None,
                causal_scramble=False,
                causal_hooks=None,
            )
        if X.dim() > 2:
            X = X.view(X.size(0), -1)
        if max_items > 0:
            take = min(X.size(0), max_items - total)
            X = X[:take]
            y = y[:take]
        xs.append(X.detach().to(device=device, dtype=torch.float32))
        ys.append(y.detach().to(device=device, dtype=torch.long))
        total += int(X.size(0))
    if gate_extractor is not None:
        gate_extractor.set_scramble_runtime(False, 0, 0, 0, "off")
    if len(xs) == 0:
        return (
            torch.empty((0, 0), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def _kernel_rank_metrics(X: torch.Tensor, center: bool = False) -> Dict[str, Any]:
    if X.numel() == 0:
        return {"enabled": False, "reason": "empty_features"}
    if center:
        X = X - X.mean(dim=0, keepdim=True)
    K = X @ X.t()
    evals = torch.linalg.eigvalsh(K.to(torch.float64))
    evals = torch.clamp(evals, min=0.0)
    tr = float(evals.sum().item())
    if tr <= 0:
        return {"enabled": False, "reason": "non_positive_trace"}
    p = evals / tr
    p_pos = p[p > 0]
    entropy = float((-p_pos * torch.log(p_pos)).sum().item())
    effective_rank = float(torch.exp(torch.tensor(entropy, dtype=torch.float64)).item())
    lmax = float(evals[-1].item())
    fro2 = float((evals.square()).sum().item())
    stable_rank = float(fro2 / max(lmax * lmax, 1e-12))
    rank_tol = float((evals > (evals[-1] * 1e-6)).sum().item())
    return {
        "enabled": True,
        "centered": bool(center),
        "num_samples": int(X.size(0)),
        "feature_dim": int(X.size(1)),
        "kernel_trace": tr,
        "kernel_top_eigenvalue": lmax,
        "effective_rank": effective_rank,
        "stable_rank": stable_rank,
        "rank_tol_1e-6_lmax": rank_tol,
    }


def _parse_float_csv(values: str, default: str) -> List[float]:
    raw = default if values is None else str(values)
    out = []
    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        out.append(float(t))
    if len(out) == 0:
        out = [float(v.strip()) for v in default.split(",") if v.strip()]
    return sorted(set(out))


def _fit_linear_readout_from_features(
    X: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    ridge_lambda: float,
    accum_dtype: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if X.dim() != 2:
        raise ValueError(f"Expected X [N,D], got {tuple(X.shape)}")
    if y.dim() != 1:
        raise ValueError(f"Expected y [N], got {tuple(y.shape)}")
    if X.size(0) != y.size(0):
        raise ValueError("X and y must have same leading dimension")

    A_dtype = torch.float64 if str(accum_dtype).lower() == "fp64" else torch.float32
    X = X.to(dtype=A_dtype)
    y = y.to(dtype=torch.long, device=X.device)
    N, D = int(X.size(0)), int(X.size(1))
    C = int(num_classes)
    if N == 0 or D == 0:
        return torch.empty((D, C), device=X.device, dtype=torch.float32), torch.zeros((C,), device=X.device, dtype=torch.float32)

    Xaug = torch.cat([X, torch.ones((N, 1), device=X.device, dtype=A_dtype)], dim=1)
    Y = F.one_hot(y, num_classes=C).to(A_dtype)

    A = Xaug.transpose(0, 1) @ Xaug
    B = Xaug.transpose(0, 1) @ Y
    diag = torch.full((D + 1,), float(ridge_lambda), device=X.device, dtype=A_dtype)
    diag[-1] = max(float(ridge_lambda) * 1e-3, 1e-6)
    A.diagonal().add_(diag)
    A = 0.5 * (A + A.transpose(0, 1))

    I = torch.eye(D + 1, device=X.device, dtype=A_dtype)
    Waug = None
    for j in [0.0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5]:
        try:
            L = torch.linalg.cholesky(A + j * I)
            Waug = torch.cholesky_solve(B, L)
            break
        except RuntimeError:
            pass
    if Waug is None:
        Waug = torch.linalg.lstsq(A, B).solution
    return Waug[:D, :].to(torch.float32).contiguous(), Waug[D, :].to(torch.float32).contiguous()


def _eval_linear_readout_from_features(X: torch.Tensor, y: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> float:
    if X.numel() == 0 or y.numel() == 0:
        return 0.0
    logits = X.to(dtype=W.dtype) @ W + b
    pred = logits.argmax(dim=1)
    return float((pred == y).to(torch.float32).mean().item())


def _bit_flip_noise_curve(
    X_test_bin: torch.Tensor,
    y_test: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    probs: List[float],
    seed: int,
    flip_feature_idx: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    if X_test_bin.numel() == 0:
        return {"enabled": False, "reason": "empty_features"}
    probs = [float(max(0.0, min(1.0, p))) for p in probs]
    probs = sorted(set(probs + [0.0]))
    Xb = X_test_bin > 0.5
    flip_mask = None
    if flip_feature_idx is not None:
        idx = flip_feature_idx.to(device=Xb.device, dtype=torch.long)
        if idx.numel() == 0:
            return {"enabled": False, "reason": "empty_flip_index"}
        flip_mask = torch.zeros((int(Xb.size(1)),), device=Xb.device, dtype=torch.bool)
        flip_mask[idx] = True
    g = torch.Generator(device=Xb.device)
    g.manual_seed(int(seed))
    points: List[Dict[str, Any]] = []
    for p in probs:
        if p <= 0.0:
            Xn = Xb
            flip_rate = 0.0
        else:
            mask = torch.rand(Xb.shape, device=Xb.device, generator=g) < p
            if flip_mask is not None:
                mask = mask & flip_mask.unsqueeze(0)
            Xn = torch.logical_xor(Xb, mask)
            flip_rate = float(mask.to(torch.float32).mean().item())
        acc = _eval_linear_readout_from_features(Xn.to(torch.float32), y_test, W, b)
        points.append({"p": float(p), "actual_flip_rate": float(flip_rate), "test_acc": float(acc)})

    p_arr = np.array([v["p"] for v in points], dtype=np.float64)
    a_arr = np.array([v["test_acc"] for v in points], dtype=np.float64)
    area = float(np.trapz(a_arr, p_arr) / max(1e-12, p_arr[-1] - p_arr[0])) if len(points) > 1 else float(a_arr[0])

    small = p_arr <= 0.10
    if int(small.sum()) >= 2:
        slope_small = float(np.polyfit(p_arr[small], a_arr[small], deg=1)[0])
    elif len(points) >= 2:
        slope_small = float((a_arr[1] - a_arr[0]) / max(1e-12, p_arr[1] - p_arr[0]))
    else:
        slope_small = 0.0
    return {
        "enabled": True,
        "num_samples": int(Xb.size(0)),
        "feature_dim": int(Xb.size(1)),
        "num_flippable_features": int(flip_mask.sum().item()) if flip_mask is not None else int(Xb.size(1)),
        "curve": points,
        "small_p_slope_dacc_dp": float(slope_small),
        "normalized_auc": float(area),
    }


def _sample_hamming_distances(
    X_bool: torch.Tensor,
    y: torch.Tensor,
    max_pairs: int,
    seed: int,
    within_class: bool,
) -> torch.Tensor:
    if X_bool.numel() == 0 or y.numel() == 0 or max_pairs <= 0:
        return torch.empty((0,), dtype=torch.float32, device=X_bool.device)
    N = int(X_bool.size(0))
    D = int(X_bool.size(1))
    rng = np.random.default_rng(int(seed))
    target = int(max_pairs)
    dists: List[torch.Tensor] = []

    if within_class:
        y_np = y.detach().cpu().numpy()
        cls_vals, cls_counts = np.unique(y_np, return_counts=True)
        valid_mask = cls_counts >= 2
        cls_vals = cls_vals[valid_mask]
        cls_counts = cls_counts[valid_mask]
        if cls_vals.size == 0:
            return torch.empty((0,), dtype=torch.float32, device=X_bool.device)
        weights = (cls_counts * (cls_counts - 1)).astype(np.float64)
        weights /= weights.sum()
        cls_to_idx = {int(c): np.where(y_np == c)[0] for c in cls_vals.tolist()}
        remaining = target
        while remaining > 0:
            take = min(4096, remaining)
            sampled_cls = rng.choice(cls_vals, size=take, replace=True, p=weights)
            i_idx = np.empty((take,), dtype=np.int64)
            j_idx = np.empty((take,), dtype=np.int64)
            for k in range(take):
                arr = cls_to_idx[int(sampled_cls[k])]
                if arr.size == 2:
                    i_idx[k], j_idx[k] = int(arr[0]), int(arr[1])
                else:
                    a = int(rng.integers(0, arr.size))
                    b = int(rng.integers(0, arr.size - 1))
                    if b >= a:
                        b += 1
                    i_idx[k], j_idx[k] = int(arr[a]), int(arr[b])
            i_t = torch.from_numpy(i_idx).to(X_bool.device, non_blocking=True)
            j_t = torch.from_numpy(j_idx).to(X_bool.device, non_blocking=True)
            d = torch.logical_xor(X_bool.index_select(0, i_t), X_bool.index_select(0, j_t)).to(torch.float32).sum(dim=1) / max(1, D)
            dists.append(d)
            remaining -= take
    else:
        remaining = target
        while remaining > 0:
            take = min(8192, remaining * 2)
            i_idx = rng.integers(0, N, size=take, endpoint=False)
            j_idx = rng.integers(0, N, size=take, endpoint=False)
            keep = i_idx != j_idx
            if not np.any(keep):
                continue
            i_idx = i_idx[keep]
            j_idx = j_idx[keep]
            i_t = torch.from_numpy(i_idx).to(y.device, non_blocking=True)
            j_t = torch.from_numpy(j_idx).to(y.device, non_blocking=True)
            cls_keep = (y.index_select(0, i_t) != y.index_select(0, j_t)).detach().cpu().numpy()
            if not np.any(cls_keep):
                continue
            i_idx = i_idx[cls_keep]
            j_idx = j_idx[cls_keep]
            use = min(remaining, int(i_idx.shape[0]))
            i_t = torch.from_numpy(i_idx[:use]).to(X_bool.device, non_blocking=True)
            j_t = torch.from_numpy(j_idx[:use]).to(X_bool.device, non_blocking=True)
            d = torch.logical_xor(X_bool.index_select(0, i_t), X_bool.index_select(0, j_t)).to(torch.float32).sum(dim=1) / max(1, D)
            dists.append(d)
            remaining -= int(use)

    if len(dists) == 0:
        return torch.empty((0,), dtype=torch.float32, device=X_bool.device)
    return torch.cat(dists, dim=0)


def _summarize_dist(arr: torch.Tensor) -> Dict[str, Any]:
    if arr.numel() == 0:
        return {"count": 0}
    q = torch.quantile(arr, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=arr.device))
    return {
        "count": int(arr.numel()),
        "mean": float(arr.mean().item()),
        "std": float(arr.std(unbiased=False).item()),
        "q05": float(q[0].item()),
        "q25": float(q[1].item()),
        "q50": float(q[2].item()),
        "q75": float(q[3].item()),
        "q95": float(q[4].item()),
    }


def _hamming_separation_metrics(X_test_bin: torch.Tensor, y_test: torch.Tensor, max_pairs: int, seed: int) -> Dict[str, Any]:
    if X_test_bin.numel() == 0:
        return {"enabled": False, "reason": "empty_features"}
    Xb = X_test_bin > 0.5
    within = _sample_hamming_distances(Xb, y_test, max_pairs=max_pairs, seed=seed + 17, within_class=True)
    between = _sample_hamming_distances(Xb, y_test, max_pairs=max_pairs, seed=seed + 29, within_class=False)
    s_w = _summarize_dist(within)
    s_b = _summarize_dist(between)
    if s_w["count"] == 0 or s_b["count"] == 0:
        return {"enabled": False, "reason": "insufficient_pairs", "within": s_w, "between": s_b}
    mu_w, mu_b = float(s_w["mean"]), float(s_b["mean"])
    sd_w, sd_b = float(s_w["std"]), float(s_b["std"])
    pooled = math.sqrt(max(1e-12, 0.5 * (sd_w * sd_w + sd_b * sd_b)))
    return {
        "enabled": True,
        "num_samples": int(Xb.size(0)),
        "feature_dim": int(Xb.size(1)),
        "within": s_w,
        "between": s_b,
        "margin_mean": float(mu_b - mu_w),
        "cohen_d": float((mu_b - mu_w) / max(1e-12, pooled)),
    }


def _save_importance_heatmap(
    W: torch.Tensor,
    out_dir: str,
    epoch: int,
    top_k: int,
) -> Dict[str, Any]:
    W_np = W.detach().cpu().numpy()
    D, C = int(W_np.shape[0]), int(W_np.shape[1])
    if D == 0 or C == 0:
        return {"enabled": False, "reason": "empty_weights"}

    imp = np.linalg.norm(W_np, ord=2, axis=1)
    k = int(max(1, min(int(top_k), D)))
    top_idx = np.argsort(-imp)[:k]
    heat = W_np[top_idx, :].T  # [C, k]

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"gate_readout_coef_heatmap_epoch_{int(epoch):04d}.png")
    try:
        import matplotlib.pyplot as plt

        fig_w = max(8.0, min(22.0, 0.06 * k + 4.0))
        fig_h = max(3.0, min(12.0, 0.45 * C + 1.5))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        im = ax.imshow(heat, aspect="auto", cmap="RdBu_r")
        ax.set_xlabel("Top features by |w| (descending)")
        ax.set_ylabel("Class")
        ax.set_title(f"Gate Linear Readout Coefficients (epoch {int(epoch)})")
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label("Coefficient")
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        return {
            "enabled": True,
            "path": path,
            "top_k": int(k),
            "top_feature_idx": [int(v) for v in top_idx.tolist()],
        }
    except Exception as e:
        return {"enabled": False, "reason": f"heatmap_save_failed: {type(e).__name__}: {e}"}


def _sanitize_name_for_path(name: str) -> str:
    out = []
    for ch in str(name):
        if ch.isalnum() or ch in {"-", "_"}:
            out.append(ch)
        else:
            out.append("_")
    s = "".join(out).strip("_")
    return s if s else "layer"


def _save_importance_heatmaps_per_layer(
    W: torch.Tensor,
    out_dir: str,
    epoch: int,
    top_k: int,
    site_slices: List[Tuple[str, int, int]],
) -> Dict[str, Any]:
    W_np = W.detach().cpu().numpy()
    D, C = int(W_np.shape[0]), int(W_np.shape[1])
    if D == 0 or C == 0:
        return {"enabled": False, "reason": "empty_weights", "layers": []}
    if len(site_slices) == 0:
        return {"enabled": False, "reason": "no_site_slices", "layers": []}

    os.makedirs(out_dir, exist_ok=True)
    out_layers: List[Dict[str, Any]] = []

    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        return {"enabled": False, "reason": f"heatmap_import_failed: {type(e).__name__}: {e}", "layers": []}

    for layer_i, (site_name, s0, s1) in enumerate(site_slices, start=1):
        s0 = int(max(0, s0))
        s1 = int(min(D, s1))
        if s0 >= s1:
            continue
        W_layer = W_np[s0:s1, :]  # [d_layer, C]
        d_layer = int(W_layer.shape[0])
        imp = np.linalg.norm(W_layer, ord=2, axis=1)
        k = int(max(1, min(int(top_k), d_layer)))
        idx_local = np.argsort(-imp)[:k]
        idx_global = (idx_local + s0).astype(np.int64, copy=False)
        heat = W_layer[idx_local, :].T  # [C, k]

        safe_site = _sanitize_name_for_path(site_name)
        path = os.path.join(out_dir, f"gate_readout_coef_heatmap_epoch_{int(epoch):04d}_layer_{layer_i:02d}_{safe_site}.png")
        try:
            fig_w = max(8.0, min(22.0, 0.06 * k + 4.0))
            fig_h = max(3.0, min(12.0, 0.45 * C + 1.5))
            fig, ax = plt.subplots(figsize=(fig_w, fig_h))
            im = ax.imshow(heat, aspect="auto", cmap="RdBu_r")
            ax.set_xlabel(f"Layer-sorted features by |w| (top {k})")
            ax.set_ylabel("Class")
            ax.set_title(f"Gate Readout Coefficients | layer {layer_i}: {site_name} (epoch {int(epoch)})")
            cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
            cb.set_label("Coefficient")
            fig.tight_layout()
            fig.savefig(path, dpi=180)
            plt.close(fig)
            out_layers.append(
                {
                    "layer": int(layer_i),
                    "site": str(site_name),
                    "start": int(s0),
                    "end": int(s1),
                    "top_k": int(k),
                    "path": path,
                    "top_feature_idx": [int(v) for v in idx_global.tolist()],
                }
            )
        except Exception as e:
            out_layers.append(
                {
                    "layer": int(layer_i),
                    "site": str(site_name),
                    "start": int(s0),
                    "end": int(s1),
                    "enabled": False,
                    "reason": f"heatmap_save_failed: {type(e).__name__}: {e}",
                }
            )

    return {"enabled": True, "layers": out_layers}


def _gate_linear_importance_analysis(
    X_train_bin: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    out_dir: str,
    epoch: int,
    top_k: int,
    site_slices: Optional[List[Tuple[str, int, int]]] = None,
) -> Dict[str, Any]:
    if X_train_bin.numel() == 0:
        return {"enabled": False, "reason": "empty_train_features"}
    imp = torch.linalg.vector_norm(W, ord=2, dim=1)  # [D]
    imp_sum = float(imp.sum().item())
    if imp_sum <= 0.0:
        imp_norm = imp
    else:
        imp_norm = imp / imp_sum
    sort_imp, sort_idx = torch.sort(imp, descending=True)
    cum = torch.cumsum(sort_imp, dim=0) / max(1e-12, float(sort_imp.sum().item()))

    def _k_for_mass(m: float) -> int:
        if cum.numel() == 0:
            return 0
        hit = torch.where(cum >= float(m))[0]
        return int(hit[0].item() + 1) if hit.numel() > 0 else int(cum.numel())

    top_n = int(max(1, min(int(top_k), int(W.size(0)))))
    top_idx = sort_idx[:top_n]
    top_imp = sort_imp[:top_n]

    by_site = None
    if site_slices:
        rows = []
        for site_name, s0, s1 in site_slices:
            if s0 >= s1:
                continue
            v = imp[s0:s1]
            rows.append(
                {
                    "site": str(site_name),
                    "start": int(s0),
                    "end": int(s1),
                    "dim": int(s1 - s0),
                    "importance_sum_l2": float(v.sum().item()),
                    "importance_mean_l2": float(v.mean().item()),
                    "importance_frac_total": float(v.sum().item() / max(1e-12, imp_sum)),
                }
            )
        by_site = rows

    heatmap_meta = _save_importance_heatmap(W=W, out_dir=out_dir, epoch=epoch, top_k=top_k)
    layer_heatmaps = _save_importance_heatmaps_per_layer(
        W=W,
        out_dir=out_dir,
        epoch=epoch,
        top_k=top_k,
        site_slices=site_slices if site_slices is not None else [],
    )
    return {
        "enabled": True,
        "num_train_samples": int(X_train_bin.size(0)),
        "feature_dim": int(X_train_bin.size(1)),
        "num_classes": int(W.size(1)),
        "coeff_shape": [int(W.size(0)), int(W.size(1))],
        "bias_shape": [int(b.size(0))],
        "top_features": [{"idx": int(i.item()), "importance_l2": float(v.item()), "importance_frac": float(imp_norm[i].item())} for i, v in zip(top_idx, top_imp)],
        "k_for_cumulative_importance": {
            "50pct": _k_for_mass(0.50),
            "75pct": _k_for_mass(0.75),
            "90pct": _k_for_mass(0.90),
            "95pct": _k_for_mass(0.95),
            "99pct": _k_for_mass(0.99),
        },
        "by_site": by_site,
        "heatmap": heatmap_meta,
        "heatmap_per_layer": layer_heatmaps,
    }


class GradGateFeatureExtractor:
    """Capture gate features with gradients intact.

    This extractor reads pre-activations at ReLU sites and builds either:
    - gates_cont_full: sigmoid(preact) (continuous, differentiable proxy)
    - gates_bin_full: 1[preact > 0] (hard binary)
    """

    def __init__(self, model: nn.Module, sites: List[str], gate_mode: str, tau: float, topk: int):
        self.model = model
        self.sites = list(sites)
        self.gate_mode = str(gate_mode).lower()
        self.tau = float(tau)
        self.topk = int(topk)
        self._z: Dict[str, torch.Tensor] = {}
        self._handles = []
        for s in self.sites:
            relu = get_module_by_name(self.model, s)
            self._handles.append(relu.register_forward_pre_hook(self._make_hook(s)))

    def _make_hook(self, site_name: str):
        def pre_hook(module, inputs):
            self._z[site_name] = inputs[0]
            return None

        return pre_hook

    def reset(self):
        self._z = {}

    def _site_feature(self, z: torch.Tensor, site_mode: str) -> torch.Tensor:
        sm = str(site_mode).lower()
        if z.dim() == 2:
            if sm == "gates_cont_full":
                return torch.sigmoid(z.to(torch.float32))
            if sm == "gates_bin_full":
                return (z > 0).to(torch.float32)
            raise ValueError(f"Unknown site_mode={site_mode}")
        if z.dim() == 4:
            if sm == "gates_cont_full":
                return torch.sigmoid(z.to(torch.float32)).mean(dim=(2, 3))
            if sm == "gates_bin_full":
                return (z > 0).to(torch.float32).mean(dim=(2, 3))
            raise ValueError(f"Unknown site_mode={site_mode}")
        raise ValueError(f"Unsupported pre-activation shape: {tuple(z.shape)}")

    def extract(self, x: torch.Tensor, site_mode: str) -> torch.Tensor:
        self.reset()
        _ = self.model.forward_features(x)
        parts = []
        for s in self.sites:
            if s not in self._z:
                raise RuntimeError(f"Site not captured during forward: {s}")
            parts.append(self._site_feature(self._z[s], site_mode=site_mode))
        return torch.cat(parts, dim=1)

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []


def _parse_int_csv(values: str, default: str) -> List[int]:
    raw = default if values is None else str(values)
    out = []
    for tok in raw.split(","):
        t = tok.strip()
        if t:
            out.append(int(t))
    if len(out) == 0:
        out = [int(v.strip()) for v in default.split(",") if v.strip()]
    return sorted(set(out))


def _total_variation_loss(x: torch.Tensor) -> torch.Tensor:
    tv_h = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
    tv_w = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
    return tv_h + tv_w


def _random_jitter(x: torch.Tensor, max_shift: int) -> torch.Tensor:
    j = int(max_shift)
    if j <= 0:
        return x
    dy = int(torch.randint(low=-j, high=j + 1, size=(1,), device=x.device).item())
    dx = int(torch.randint(low=-j, high=j + 1, size=(1,), device=x.device).item())
    return torch.roll(x, shifts=(dy, dx), dims=(2, 3))


def _to_img_hwc01(x_chw: torch.Tensor) -> np.ndarray:
    x = x_chw.detach().to("cpu", dtype=torch.float32)
    if x.dim() != 3:
        raise ValueError(f"Expected CHW image, got {tuple(x.shape)}")
    arr = x.permute(1, 2, 0).numpy()
    lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr, 0.0, 1.0)


def _overlay_saliency(img01: np.ndarray, sal: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    if sal.ndim != 2:
        raise ValueError(f"Expected saliency [H,W], got {tuple(sal.shape)}")
    if plt is None:
        return img01
    s = sal.astype(np.float32)
    s = s - float(s.min())
    s = s / max(1e-12, float(s.max()))
    heat = plt.get_cmap("inferno")(s)[..., :3].astype(np.float32)
    out = (1.0 - alpha) * img01.astype(np.float32) + alpha * heat
    return np.clip(out, 0.0, 1.0)


def _save_panel_pair(path: str, x: torch.Tensor, sal: torch.Tensor, title: str):
    if plt is None:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = _to_img_hwc01(x)
    sal_np = sal.detach().to("cpu", dtype=torch.float32).numpy()
    ov = _overlay_saliency(img, sal_np)
    fig, ax = plt.subplots(1, 2, figsize=(5.2, 2.8))
    ax[0].imshow(img)
    ax[0].set_title("image")
    ax[0].axis("off")
    ax[1].imshow(ov)
    ax[1].set_title("saliency")
    ax[1].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_overlay_grid(path: str, samples: List[Dict[str, Any]], title: str, ncols: int = 8):
    if plt is None or len(samples) == 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = len(samples)
    c = max(1, int(ncols))
    r = int(math.ceil(n / c))
    fig, ax = plt.subplots(r, c, figsize=(2.0 * c, 2.2 * r))
    ax_arr = np.atleast_1d(ax).reshape(r, c)
    for i in range(r * c):
        a = ax_arr[i // c, i % c]
        a.axis("off")
        if i >= n:
            continue
        s = samples[i]
        img = _to_img_hwc01(s["x"])
        ov = _overlay_saliency(img, s["sal"].detach().to("cpu", dtype=torch.float32).numpy())
        a.imshow(ov)
        a.set_title(f"y={int(s['y'])} s={float(s['score']):.3f}", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_label_hist(path: str, y_top: List[int], y_bottom: List[int], num_classes: int, title: str):
    if plt is None:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cls = np.arange(int(num_classes))
    ht = np.bincount(np.asarray(y_top, dtype=np.int64), minlength=int(num_classes))
    hb = np.bincount(np.asarray(y_bottom, dtype=np.int64), minlength=int(num_classes))
    w = 0.42
    fig = plt.figure(figsize=(8, 3.5))
    plt.bar(cls - w / 2, ht, width=w, label="top")
    plt.bar(cls + w / 2, hb, width=w, label="bottom")
    plt.xlabel("class")
    plt.ylabel("count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def _resolve_factor_artifact(run_dir: str, requested_k: int) -> Optional[str]:
    fdir = os.path.join(run_dir, "analysis", "factors")
    if not os.path.isdir(fdir):
        return None
    exact = os.path.join(fdir, f"factors_K{int(requested_k)}.pt")
    if os.path.isfile(exact):
        return exact
    ks = []
    for fn in os.listdir(fdir):
        if not fn.startswith("factors_K") or not fn.endswith(".pt"):
            continue
        try:
            ks.append((int(fn[len("factors_K") : -3]), os.path.join(fdir, fn)))
        except Exception:
            continue
    if len(ks) == 0:
        return None
    ks.sort(key=lambda t: t[0])
    return ks[-1][1]


def _build_factor_adapter(
    run_dir: str,
    requested_k: int,
    full_feature_dim: int,
    device: torch.device,
) -> Dict[str, Any]:
    path = _resolve_factor_artifact(run_dir, requested_k=requested_k)
    if path is None:
        return {"enabled": False, "reason": "factor_artifact_not_found"}

    blob = torch.load(path, map_location="cpu")
    key_shapes = {}
    for k, v in blob.items():
        if torch.is_tensor(v):
            key_shapes[k] = list(v.shape)
    print(f"[analysis][factor_adapter] loaded {path}")
    print(f"[analysis][factor_adapter] keys={sorted(list(blob.keys()))}")
    print(f"[analysis][factor_adapter] tensor_shapes={key_shapes}")

    if "decoder_weight" in blob and torch.is_tensor(blob["decoder_weight"]):
        W = blob["decoder_weight"].to(torch.float32)
    elif "factor_to_gate" in blob and torch.is_tensor(blob["factor_to_gate"]):
        W = blob["factor_to_gate"].to(torch.float32)
    elif "V_bin" in blob and torch.is_tensor(blob["V_bin"]):
        W = blob["V_bin"].to(torch.float32)
    else:
        return {"enabled": False, "reason": "no_factor_to_gate_tensor_in_artifact", "path": path}

    if W.dim() != 2:
        return {"enabled": False, "reason": f"factor_weight_rank_mismatch: {tuple(W.shape)}", "path": path}

    k_decl = int(blob.get("K", W.size(0)))
    if W.size(0) != k_decl and W.size(1) == k_decl:
        W = W.t().contiguous()
    K, D = int(W.size(0)), int(W.size(1))

    feature_idx = None
    cache_path = os.path.join(run_dir, "analysis", "cache", "gate_cache.pt")
    if os.path.isfile(cache_path):
        try:
            cache = torch.load(cache_path, map_location="cpu")
            sel = cache.get("selected_feature_idx", None)
            if sel is not None:
                feature_idx = torch.as_tensor(sel, dtype=torch.long)
        except Exception:
            feature_idx = None

    if feature_idx is not None:
        if int(feature_idx.numel()) != D:
            feature_idx = None
    elif D == int(full_feature_dim):
        feature_idx = torch.arange(D, dtype=torch.long)
    else:
        return {
            "enabled": False,
            "reason": f"cannot_map_factor_dim_to_full_gates (factor_D={D}, full_D={full_feature_dim})",
            "path": path,
        }

    return {
        "enabled": True,
        "path": path,
        "K": K,
        "D": D,
        "factor_to_gate": W.to(device=device, dtype=torch.float32),
        "feature_idx": feature_idx.to(device=device, dtype=torch.long),
    }


def _factor_score_from_input(
    model: FFNNTrueGates,
    grad_extractor: GradGateFeatureExtractor,
    x: torch.Tensor,
    factor_adapter: Dict[str, Any],
    factor_id: int,
    site_mode: str,
) -> torch.Tensor:
    g_full = grad_extractor.extract(x, site_mode=site_mode)
    g_sel = g_full.index_select(1, factor_adapter["feature_idx"])
    w_k = factor_adapter["factor_to_gate"][int(factor_id)]  # [D]
    return g_sel @ w_k


@torch.no_grad()
def _collect_factor_scores(
    model: FFNNTrueGates,
    loader: DataLoader,
    device: torch.device,
    grad_extractor: GradGateFeatureExtractor,
    factor_adapter: Dict[str, Any],
    factor_id: int,
    site_mode: str,
    max_items: int,
) -> Dict[str, Any]:
    model.eval()
    scores: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    idxs: List[torch.Tensor] = []
    total = 0
    for x, y, idx in loader:
        if max_items > 0 and total >= max_items:
            break
        x = x.to(device, non_blocking=True)
        y = _as_long(y, device)
        s = _factor_score_from_input(
            model=model,
            grad_extractor=grad_extractor,
            x=x,
            factor_adapter=factor_adapter,
            factor_id=factor_id,
            site_mode=site_mode,
        )
        if max_items > 0:
            take = min(int(s.size(0)), max_items - total)
            s = s[:take]
            y = y[:take]
            idx = idx[:take]
        scores.append(s.detach().to("cpu", dtype=torch.float32))
        labels.append(y.detach().to("cpu", dtype=torch.long))
        idxs.append(idx.detach().to("cpu", dtype=torch.long))
        total += int(s.size(0))
    if len(scores) == 0:
        return {"scores": torch.empty((0,)), "labels": torch.empty((0,), dtype=torch.long), "idx": torch.empty((0,), dtype=torch.long)}
    return {
        "scores": torch.cat(scores, dim=0),
        "labels": torch.cat(labels, dim=0),
        "idx": torch.cat(idxs, dim=0),
    }


@torch.no_grad()
def _gather_images_by_idx(loader: DataLoader, wanted: List[int], device: torch.device) -> Dict[int, Tuple[torch.Tensor, int]]:
    needed = set(int(v) for v in wanted)
    out: Dict[int, Tuple[torch.Tensor, int]] = {}
    if len(needed) == 0:
        return out
    for x, y, idx in loader:
        for bi in range(int(idx.numel())):
            ii = int(idx[bi].item())
            if ii in needed and ii not in out:
                out[ii] = (x[bi].detach().to(device=device), int(y[bi].item()))
        if len(out) >= len(needed):
            break
    return out


def _compute_saliency(
    model: FFNNTrueGates,
    grad_extractor: GradGateFeatureExtractor,
    x: torch.Tensor,
    factor_adapter: Dict[str, Any],
    factor_id: int,
    site_mode: str,
    method: str,
    ig_steps: int,
) -> Tuple[torch.Tensor, float]:
    model.eval()
    xm = x.unsqueeze(0)
    if method == "grad":
        xin = xm.clone().detach().requires_grad_(True)
        s = _factor_score_from_input(model, grad_extractor, xin, factor_adapter, factor_id, site_mode=site_mode)[0]
        grad = torch.autograd.grad(s, xin, retain_graph=False, create_graph=False)[0]
        sal = grad.abs().sum(dim=1)[0]
        return sal.detach(), float(s.detach().item())

    # Integrated gradients baseline=0.
    steps = max(1, int(ig_steps))
    x0 = torch.zeros_like(xm)
    total_grad = torch.zeros_like(xm)
    final_score = 0.0
    for t in range(1, steps + 1):
        a = float(t) / float(steps)
        xt = (x0 + a * (xm - x0)).detach().requires_grad_(True)
        s = _factor_score_from_input(model, grad_extractor, xt, factor_adapter, factor_id, site_mode=site_mode)[0]
        g = torch.autograd.grad(s, xt, retain_graph=False, create_graph=False)[0]
        total_grad = total_grad + g
        final_score = float(s.detach().item())
    ig = (xm - x0) * (total_grad / float(steps))
    sal = ig.abs().sum(dim=1)[0]
    return sal.detach(), final_score


def run_factor_saliency(
    model: FFNNTrueGates,
    factor_data: Dict[str, Any],
    dataloader: DataLoader,
    cfg: Dict[str, Any],
    device: torch.device,
    sites: List[str],
    gate_mode: str,
    tau: float,
    topk: int,
    num_classes: int,
) -> Dict[str, Any]:
    """Run C1: factor-score saliency maps on real images."""
    if not bool(cfg.get("enabled", False)):
        return {"enabled": False}
    if not bool(factor_data.get("enabled", False)):
        return {"enabled": False, "reason": f"factor_adapter_unavailable: {factor_data.get('reason', 'unknown')}"}
    if plt is None:
        return {"enabled": False, "reason": "matplotlib_unavailable"}

    out_dir = str(cfg["output_dir"])
    os.makedirs(out_dir, exist_ok=True)
    factor_ids = [int(v) for v in cfg["factor_ids"] if int(v) >= 0 and int(v) < int(factor_data["K"])]
    if len(factor_ids) == 0:
        return {"enabled": False, "reason": "no_valid_factor_ids"}

    grad_extractor = GradGateFeatureExtractor(model=model, sites=sites, gate_mode=gate_mode, tau=tau, topk=topk)
    result: Dict[str, Any] = {"enabled": True, "factors": {}, "artifact_factor_file": factor_data["path"]}
    try:
        for k in factor_ids:
            scores = _collect_factor_scores(
                model=model,
                loader=dataloader,
                device=device,
                grad_extractor=grad_extractor,
                factor_adapter=factor_data,
                factor_id=k,
                site_mode=str(cfg["site_mode"]),
                max_items=int(cfg["max_items"]),
            )
            if int(scores["scores"].numel()) == 0:
                result["factors"][str(k)] = {"enabled": False, "reason": "empty_split"}
                continue
            n_pick = int(min(int(cfg["num_images"]), int(scores["scores"].numel())))
            order = torch.argsort(scores["scores"], descending=True)
            top_pos = order[:n_pick]
            bot_pos = order[-n_pick:]
            top_idx = [int(v) for v in scores["idx"][top_pos].tolist()]
            bot_idx = [int(v) for v in scores["idx"][bot_pos].tolist()]
            rand_n = int(min(n_pick, int(scores["scores"].numel())))
            perm = torch.randperm(int(scores["scores"].numel()))[:rand_n]
            rnd_idx = [int(v) for v in scores["idx"][perm].tolist()]

            fdir = os.path.join(out_dir, f"factor_{k}")
            os.makedirs(fdir, exist_ok=True)
            ims = _gather_images_by_idx(dataloader, wanted=top_idx + bot_idx + rnd_idx, device=device)

            def _make_samples(index_list: List[int], tag: str) -> List[Dict[str, Any]]:
                rows: List[Dict[str, Any]] = []
                for rank_i, ii in enumerate(index_list):
                    if ii not in ims:
                        continue
                    x, y = ims[ii]
                    sal, sc = _compute_saliency(
                        model=model,
                        grad_extractor=grad_extractor,
                        x=x,
                        factor_adapter=factor_data,
                        factor_id=k,
                        site_mode=str(cfg["site_mode"]),
                        method=str(cfg["method"]),
                        ig_steps=int(cfg["ig_steps"]),
                    )
                    rows.append({"idx": int(ii), "x": x.detach().to("cpu"), "y": int(y), "score": float(sc), "sal": sal.detach().to("cpu")})
                    _save_panel_pair(
                        path=os.path.join(fdir, f"{tag}_{rank_i:03d}_idx{ii}.png"),
                        x=x.detach().to("cpu"),
                        sal=sal.detach().to("cpu"),
                        title=f"factor {k} | {tag} | idx={ii} | y={y} | score={sc:.4f}",
                    )
                return rows

            top_samples = _make_samples(top_idx, "top")
            bot_samples = _make_samples(bot_idx, "bottom")
            rnd_samples = _make_samples(rnd_idx, "random")
            _save_overlay_grid(os.path.join(fdir, "top_grid.png"), top_samples, title=f"Factor {k}: top saliency")
            _save_overlay_grid(os.path.join(fdir, "bottom_grid.png"), bot_samples, title=f"Factor {k}: bottom saliency")
            if len(rnd_samples):
                _save_overlay_grid(os.path.join(fdir, "random_grid.png"), rnd_samples, title=f"Factor {k}: random saliency")

            y_top = [int(v["y"]) for v in top_samples]
            y_bot = [int(v["y"]) for v in bot_samples]
            _save_label_hist(
                path=os.path.join(fdir, "label_hist_top_vs_bottom.png"),
                y_top=y_top,
                y_bottom=y_bot,
                num_classes=num_classes,
                title=f"Factor {k}: label histogram (top vs bottom)",
            )
            with open(os.path.join(fdir, "metadata.json"), "w") as f:
                json.dump(
                    {
                        "factor_id": int(k),
                        "site_mode": str(cfg["site_mode"]),
                        "method": str(cfg["method"]),
                        "ig_steps": int(cfg["ig_steps"]),
                        "top_indices": top_idx,
                        "bottom_indices": bot_idx,
                        "random_indices": rnd_idx,
                    },
                    f,
                    indent=2,
                )
            result["factors"][str(k)] = {
                "enabled": True,
                "dir": fdir,
                "num_top": len(top_samples),
                "num_bottom": len(bot_samples),
                "num_random": len(rnd_samples),
                "top_grid": os.path.join(fdir, "top_grid.png"),
                "bottom_grid": os.path.join(fdir, "bottom_grid.png"),
                "label_hist": os.path.join(fdir, "label_hist_top_vs_bottom.png"),
            }
    finally:
        grad_extractor.close()
    return result


def run_factor_activation_max(
    model: FFNNTrueGates,
    factor_data: Dict[str, Any],
    dataloader: DataLoader,
    cfg: Dict[str, Any],
    device: torch.device,
    sites: List[str],
    gate_mode: str,
    tau: float,
    topk: int,
    width: int,
) -> Dict[str, Any]:
    """Run C2: activation maximization for factor scores."""
    if not bool(cfg.get("enabled", False)):
        return {"enabled": False}
    if not bool(factor_data.get("enabled", False)):
        return {"enabled": False, "reason": f"factor_adapter_unavailable: {factor_data.get('reason', 'unknown')}"}
    if plt is None:
        return {"enabled": False, "reason": "matplotlib_unavailable"}

    out_dir = str(cfg["output_dir"])
    os.makedirs(out_dir, exist_ok=True)
    factor_ids = [int(v) for v in cfg["factor_ids"] if int(v) >= 0 and int(v) < int(factor_data["K"])]
    if len(factor_ids) == 0:
        return {"enabled": False, "reason": "no_valid_factor_ids"}

    model.eval()
    grad_extractor = GradGateFeatureExtractor(model=model, sites=sites, gate_mode=gate_mode, tau=tau, topk=topk)
    try:
        x_ref, _, _ = next(iter(dataloader))
        x_ref = x_ref.to(device, non_blocking=True)
        x_shape = tuple(x_ref[:1].shape)
        x_mean = x_ref.mean(dim=0, keepdim=True).detach()
    except Exception:
        grad_extractor.close()
        return {"enabled": False, "reason": "could_not_initialize_input_shape"}

    result: Dict[str, Any] = {"enabled": True, "factors": {}, "artifact_factor_file": factor_data["path"]}
    try:
        for k in factor_ids:
            fdir = os.path.join(out_dir, f"factor_{k}")
            os.makedirs(fdir, exist_ok=True)
            init_mode = str(cfg["init"]).lower()
            if init_mode == "mean_image":
                x0 = x_mean.clone()
            elif init_mode == "random_real":
                ridx = int(torch.randint(low=0, high=max(1, int(x_ref.size(0))), size=(1,), device=device).item())
                x0 = x_ref[ridx : ridx + 1].clone()
            else:
                x0 = torch.rand(x_shape, device=device)

            bound_mode = str(cfg["bound"]).lower()
            if bound_mode == "tanh":
                x0c = x0.clamp(1e-4, 1.0 - 1e-4)
                p = torch.atanh(2.0 * x0c - 1.0).detach().clone().requires_grad_(True)
                params = [p]
            else:
                x = x0.detach().clone().requires_grad_(True)
                params = [x]

            opt = torch.optim.Adam(params, lr=float(cfg["lr"]))
            tr_obj: List[float] = []
            tr_score: List[float] = []

            steps = int(cfg["steps"])
            snap_every = int(cfg["snapshot_every"])
            for t in range(steps):
                opt.zero_grad(set_to_none=True)
                if bound_mode == "tanh":
                    x_cur = 0.5 * (torch.tanh(p) + 1.0)
                else:
                    x_cur = x
                x_eval = _random_jitter(x_cur, max_shift=int(cfg["jitter"]))
                s = _factor_score_from_input(
                    model=model,
                    grad_extractor=grad_extractor,
                    x=x_eval,
                    factor_adapter=factor_data,
                    factor_id=k,
                    site_mode=str(cfg["site_mode"]),
                )[0]
                l2 = x_cur.square().mean()
                tv = _total_variation_loss(x_cur)
                obj = s - float(cfg["l2"]) * l2 - float(cfg["tv"]) * tv
                (-obj).backward()
                opt.step()
                if bound_mode == "clamp":
                    with torch.no_grad():
                        x.clamp_(0.0, 1.0)

                tr_obj.append(float(obj.detach().item()))
                tr_score.append(float(s.detach().item()))
                if snap_every > 0 and ((t + 1) % snap_every == 0 or t == 0 or (t + 1) == steps):
                    x_save = (0.5 * (torch.tanh(p) + 1.0) if bound_mode == "tanh" else x).detach().to("cpu")[0]
                    if plt is not None:
                        fig = plt.figure(figsize=(2.6, 2.6))
                        plt.imshow(_to_img_hwc01(x_save))
                        plt.title(f"factor {k} step {t+1}")
                        plt.axis("off")
                        plt.tight_layout()
                        fig.savefig(os.path.join(fdir, f"snapshot_{t+1:04d}.png"), dpi=150)
                        plt.close(fig)

            x_final = (0.5 * (torch.tanh(p) + 1.0) if bound_mode == "tanh" else x).detach().to("cpu")[0]
            final_img_path = os.path.join(fdir, "synthesized.png")
            if plt is not None:
                fig = plt.figure(figsize=(3.0, 3.0))
                plt.imshow(_to_img_hwc01(x_final))
                plt.title(f"Factor {k} synthesis")
                plt.axis("off")
                plt.tight_layout()
                fig.savefig(final_img_path, dpi=160)
                plt.close(fig)

                fig = plt.figure(figsize=(6.0, 3.0))
                plt.plot(tr_obj, label="objective")
                plt.plot(tr_score, label="score")
                plt.xlabel("step")
                plt.legend()
                plt.tight_layout()
                curve_path = os.path.join(fdir, "optimization_curve.png")
                fig.savefig(curve_path, dpi=150)
                plt.close(fig)
            else:
                curve_path = os.path.join(fdir, "optimization_curve.png")

            w = factor_data["factor_to_gate"][k].detach().to("cpu")
            idx = factor_data["feature_idx"].detach().to("cpu")
            top_n = min(32, int(w.numel()))
            top = torch.topk(torch.abs(w), k=top_n, largest=True, sorted=True)
            top_local = top.indices
            top_rows = []
            for j in top_local.tolist():
                gj = int(idx[j].item())
                top_rows.append(
                    {
                        "local_idx": int(j),
                        "global_idx": int(gj),
                        "weight": float(w[j].item()),
                        "layer": int(gj // int(width)),
                        "unit": int(gj % int(width)),
                    }
                )
            with open(os.path.join(fdir, "top_gates.json"), "w") as f:
                json.dump({"factor_id": int(k), "top_gates": top_rows}, f, indent=2)
            top_plot = os.path.join(fdir, "top_gates_bar.png")
            if plt is not None and len(top_rows):
                nbar = min(20, len(top_rows))
                vals = [float(top_rows[i]["weight"]) for i in range(nbar)]
                labs = [f"L{int(top_rows[i]['layer'])}U{int(top_rows[i]['unit'])}" for i in range(nbar)]
                fig = plt.figure(figsize=(10, 3.4))
                plt.bar(np.arange(nbar), vals)
                plt.xticks(np.arange(nbar), labs, rotation=90)
                plt.ylabel("decoder weight")
                plt.title(f"Factor {k}: top contributing gates")
                plt.tight_layout()
                fig.savefig(top_plot, dpi=150)
                plt.close(fig)

            result["factors"][str(k)] = {
                "enabled": True,
                "dir": fdir,
                "final_image": final_img_path,
                "optimization_curve": curve_path,
                "top_gates_json": os.path.join(fdir, "top_gates.json"),
                "top_gates_plot": top_plot,
                "steps": int(steps),
                "final_score": float(tr_score[-1] if len(tr_score) else 0.0),
            }
    finally:
        grad_extractor.close()
    return result


def _binary_gates_from_extractor(gate_extractor: TrueGateHookExtractor, gate_mode: str, tau: float, topk: int) -> torch.Tensor:
    bins = []
    gm = str(gate_mode).lower()
    for s in gate_extractor.sites:
        g_s = gate_extractor._posfrac[s]
        m_s = gate_extractor._magfeat[s]
        if gm == "relu":
            b = g_s > 0.0
        elif gm == "tau":
            b = m_s > float(tau)
        else:
            b = _stable_topk_mask(m_s, k=int(topk))
        bins.append(b.to(torch.bool))
    if len(bins) == 0:
        return torch.empty((0, 0), device=next(iter(gate_extractor.model.parameters())).device, dtype=torch.bool)
    return torch.cat(bins, dim=1)


def _margin_true_vs_rest(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    y = y.to(dtype=torch.long, device=logits.device)
    true = logits.gather(1, y[:, None]).squeeze(1)
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask.scatter_(1, y[:, None], False)
    other = logits.masked_fill(~mask, float("-inf")).max(dim=1).values
    return true - other


def _pearson_corr_np(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return None
    a = a.astype(np.float64, copy=False)
    b = b.astype(np.float64, copy=False)
    am = a.mean()
    bm = b.mean()
    da = a - am
    db = b - bm
    va = float(np.dot(da, da))
    vb = float(np.dot(db, db))
    if va <= 1e-18 or vb <= 1e-18:
        return None
    return float(np.dot(da, db) / math.sqrt(va * vb))


def _perturb_gaussian_eps(x: torch.Tensor, sigma: float, eps: float) -> torch.Tensor:
    z = sigma * torch.randn_like(x)
    if eps > 0:
        z = z.clamp(min=-float(eps), max=float(eps))
    xp = x + z
    if eps > 0:
        d = (xp - x).clamp(min=-float(eps), max=float(eps))
        xp = x + d
    return xp.clamp(0.0, 1.0)


def _perturb_aug_eps(x: torch.Tensor, eps: float, shift: int, flip_prob: float, noise_std: float) -> torch.Tensor:
    B = int(x.size(0))
    xp = x.clone()
    if flip_prob > 0:
        fm = torch.rand((B,), device=x.device) < float(flip_prob)
        if bool(fm.any()):
            xp[fm] = torch.flip(xp[fm], dims=[3])
    s = int(max(0, shift))
    if s > 0:
        dx = torch.randint(low=-s, high=s + 1, size=(B,), device=x.device)
        dy = torch.randint(low=-s, high=s + 1, size=(B,), device=x.device)
        for i in range(B):
            xp[i] = torch.roll(xp[i], shifts=(int(dy[i].item()), int(dx[i].item())), dims=(1, 2))
    if noise_std > 0:
        xp = xp + float(noise_std) * torch.randn_like(xp)
    if eps > 0:
        d = (xp - x).clamp(min=-float(eps), max=float(eps))
        xp = x + d
    return xp.clamp(0.0, 1.0)


def _save_perturb_scatter(path: str, x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, title: str):
    if plt is None or x.size == 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig = plt.figure(figsize=(5.5, 4.2))
    plt.scatter(x, y, s=8, alpha=0.35)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_perturbation_gate_stability(
    model: FFNNTrueGates,
    test_loader: DataLoader,
    gate_extractor: TrueGateHookExtractor,
    device: torch.device,
    amp_dtype: str,
    gate_mode: str,
    tau: float,
    topk: int,
    W_code: torch.Tensor,
    b_code: torch.Tensor,
    num_samples: int,
    max_items: int,
    gauss_sigma: float,
    eps_ball: float,
    aug_shift: int,
    aug_flip_prob: float,
    aug_noise_std: float,
    out_dir: str,
) -> Dict[str, Any]:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    Wc = W_code.to(device=device, dtype=torch.float32)
    bc = b_code.to(device=device, dtype=torch.float32)

    gate_extractor.set_scramble_runtime(False, 0, 0, 0, "off")
    idx_all: List[torch.Tensor] = []
    y_all: List[torch.Tensor] = []
    margin_code_all: List[torch.Tensor] = []
    margin_nn_all: List[torch.Tensor] = []
    ham_g_all: List[torch.Tensor] = []
    ham_a_all: List[torch.Tensor] = []
    err_nn_g_all: List[torch.Tensor] = []
    err_nn_a_all: List[torch.Tensor] = []
    err_code_g_all: List[torch.Tensor] = []
    err_code_a_all: List[torch.Tensor] = []
    base_err_nn_all: List[torch.Tensor] = []
    base_err_code_all: List[torch.Tensor] = []

    seen = 0
    with torch.no_grad():
        for bidx, (x, y, idx) in enumerate(test_loader):
            if max_items > 0 and seen >= max_items:
                break
            x = x.to(device, non_blocking=True)
            y = _as_long(y, device)
            if max_items > 0:
                take = min(int(x.size(0)), max_items - seen)
                x = x[:take]
                y = y[:take]
                idx = idx[:take]
            B = int(x.size(0))
            if B <= 0:
                continue

            gate_extractor.reset()
            gate_extractor.set_scramble_runtime(False, 0, 0, bidx, "perturb_base")
            with _autocast_ctx(device, amp):
                logits0 = model(x)
            G0 = _binary_gates_from_extractor(gate_extractor, gate_mode=gate_mode, tau=tau, topk=topk)  # [B,D] bool
            pred_nn0 = logits0.argmax(dim=1)
            code_logits0 = G0.to(torch.float32) @ Wc + bc
            pred_code0 = code_logits0.argmax(dim=1)
            margin_nn0 = _margin_true_vs_rest(logits0.to(torch.float32), y)
            margin_code0 = _margin_true_vs_rest(code_logits0.to(torch.float32), y)

            ham_g = torch.zeros((B,), device=device, dtype=torch.float32)
            ham_a = torch.zeros((B,), device=device, dtype=torch.float32)
            err_nn_g = torch.zeros((B,), device=device, dtype=torch.float32)
            err_nn_a = torch.zeros((B,), device=device, dtype=torch.float32)
            err_code_g = torch.zeros((B,), device=device, dtype=torch.float32)
            err_code_a = torch.zeros((B,), device=device, dtype=torch.float32)

            for sidx in range(int(max(1, num_samples))):
                xg = _perturb_gaussian_eps(x, sigma=float(gauss_sigma), eps=float(eps_ball))
                xa = _perturb_aug_eps(
                    x,
                    eps=float(eps_ball),
                    shift=int(aug_shift),
                    flip_prob=float(aug_flip_prob),
                    noise_std=float(aug_noise_std),
                )
                for x_pert, ham_acc, nn_acc, code_acc, tag in [
                    (xg, ham_g, err_nn_g, err_code_g, "gauss"),
                    (xa, ham_a, err_nn_a, err_code_a, "aug"),
                ]:
                    gate_extractor.reset()
                    gate_extractor.set_scramble_runtime(False, 0, 0, sidx, f"perturb_{tag}")
                    with _autocast_ctx(device, amp):
                        logits_p = model(x_pert)
                    Gp = _binary_gates_from_extractor(gate_extractor, gate_mode=gate_mode, tau=tau, topk=topk)
                    ham_acc.add_(torch.logical_xor(G0, Gp).to(torch.float32).mean(dim=1))
                    pred_nn = logits_p.argmax(dim=1)
                    nn_acc.add_((pred_nn != y).to(torch.float32))
                    pred_code = (Gp.to(torch.float32) @ Wc + bc).argmax(dim=1)
                    code_acc.add_((pred_code != y).to(torch.float32))

            den = float(max(1, num_samples))
            ham_g /= den
            ham_a /= den
            err_nn_g /= den
            err_nn_a /= den
            err_code_g /= den
            err_code_a /= den

            idx_all.append(idx.detach().to("cpu", dtype=torch.long))
            y_all.append(y.detach().to("cpu", dtype=torch.long))
            margin_code_all.append(margin_code0.detach().to("cpu", dtype=torch.float32))
            margin_nn_all.append(margin_nn0.detach().to("cpu", dtype=torch.float32))
            ham_g_all.append(ham_g.detach().to("cpu", dtype=torch.float32))
            ham_a_all.append(ham_a.detach().to("cpu", dtype=torch.float32))
            err_nn_g_all.append(err_nn_g.detach().to("cpu", dtype=torch.float32))
            err_nn_a_all.append(err_nn_a.detach().to("cpu", dtype=torch.float32))
            err_code_g_all.append(err_code_g.detach().to("cpu", dtype=torch.float32))
            err_code_a_all.append(err_code_a.detach().to("cpu", dtype=torch.float32))
            base_err_nn_all.append((pred_nn0 != y).detach().to("cpu", dtype=torch.float32))
            base_err_code_all.append((pred_code0 != y).detach().to("cpu", dtype=torch.float32))

            seen += B

    if len(idx_all) == 0:
        return {"enabled": False, "reason": "no_samples"}

    idx_np = torch.cat(idx_all).numpy()
    y_np = torch.cat(y_all).numpy()
    margin_code_np = torch.cat(margin_code_all).numpy()
    margin_nn_np = torch.cat(margin_nn_all).numpy()
    ham_g_np = torch.cat(ham_g_all).numpy()
    ham_a_np = torch.cat(ham_a_all).numpy()
    err_nn_g_np = torch.cat(err_nn_g_all).numpy()
    err_nn_a_np = torch.cat(err_nn_a_all).numpy()
    err_code_g_np = torch.cat(err_code_g_all).numpy()
    err_code_a_np = torch.cat(err_code_a_all).numpy()
    base_err_nn_np = torch.cat(base_err_nn_all).numpy()
    base_err_code_np = torch.cat(base_err_code_all).numpy()

    os.makedirs(out_dir, exist_ok=True)
    _save_perturb_scatter(
        os.path.join(out_dir, "scatter_gauss_hamming_vs_nn_error.png"),
        ham_g_np,
        err_nn_g_np,
        "mean Hamming distance",
        "NN error rate under Gaussian",
        "Gaussian perturbation: gate drift vs NN error",
    )
    _save_perturb_scatter(
        os.path.join(out_dir, "scatter_aug_hamming_vs_nn_error.png"),
        ham_a_np,
        err_nn_a_np,
        "mean Hamming distance",
        "NN error rate under augmentation",
        "Aug perturbation: gate drift vs NN error",
    )
    _save_perturb_scatter(
        os.path.join(out_dir, "scatter_gauss_margin_vs_hamming.png"),
        margin_code_np,
        ham_g_np,
        "code margin (original)",
        "mean Hamming distance (Gaussian)",
        "Margin vs Gaussian gate drift",
    )
    _save_perturb_scatter(
        os.path.join(out_dir, "scatter_aug_margin_vs_hamming.png"),
        margin_code_np,
        ham_a_np,
        "code margin (original)",
        "mean Hamming distance (Aug)",
        "Margin vs Aug gate drift",
    )

    sort_g = np.argsort(-ham_g_np)
    sort_a = np.argsort(-ham_a_np)
    top_n = min(32, int(idx_np.shape[0]))
    top_unstable = {
        "gaussian": [{"idx": int(idx_np[i]), "y": int(y_np[i]), "hamming": float(ham_g_np[i]), "nn_err_rate": float(err_nn_g_np[i]), "code_err_rate": float(err_code_g_np[i])} for i in sort_g[:top_n]],
        "augmentation": [{"idx": int(idx_np[i]), "y": int(y_np[i]), "hamming": float(ham_a_np[i]), "nn_err_rate": float(err_nn_a_np[i]), "code_err_rate": float(err_code_a_np[i])} for i in sort_a[:top_n]],
    }
    with open(os.path.join(out_dir, "top_unstable_points.json"), "w") as f:
        json.dump(top_unstable, f, indent=2)

    return {
        "enabled": True,
        "num_points": int(idx_np.shape[0]),
        "num_samples_per_point": int(num_samples),
        "settings": {
            "gauss_sigma": float(gauss_sigma),
            "eps_ball": float(eps_ball),
            "aug_shift": int(aug_shift),
            "aug_flip_prob": float(aug_flip_prob),
            "aug_noise_std": float(aug_noise_std),
        },
        "mean_metrics": {
            "hamming_gaussian_mean": float(np.mean(ham_g_np)),
            "hamming_aug_mean": float(np.mean(ham_a_np)),
            "nn_error_gaussian_mean": float(np.mean(err_nn_g_np)),
            "nn_error_aug_mean": float(np.mean(err_nn_a_np)),
            "code_error_gaussian_mean": float(np.mean(err_code_g_np)),
            "code_error_aug_mean": float(np.mean(err_code_a_np)),
            "base_nn_error": float(np.mean(base_err_nn_np)),
            "base_code_error": float(np.mean(base_err_code_np)),
        },
        "correlations": {
            "gaussian_hamming_vs_nn_error": _pearson_corr_np(ham_g_np, err_nn_g_np),
            "gaussian_hamming_vs_code_error": _pearson_corr_np(ham_g_np, err_code_g_np),
            "aug_hamming_vs_nn_error": _pearson_corr_np(ham_a_np, err_nn_a_np),
            "aug_hamming_vs_code_error": _pearson_corr_np(ham_a_np, err_code_a_np),
            "gaussian_hamming_vs_base_nn_error": _pearson_corr_np(ham_g_np, base_err_nn_np),
            "aug_hamming_vs_base_nn_error": _pearson_corr_np(ham_a_np, base_err_nn_np),
            "gaussian_hamming_vs_base_code_error": _pearson_corr_np(ham_g_np, base_err_code_np),
            "aug_hamming_vs_base_code_error": _pearson_corr_np(ham_a_np, base_err_code_np),
            "margin_code_vs_hamming_gaussian": _pearson_corr_np(margin_code_np, ham_g_np),
            "margin_code_vs_hamming_aug": _pearson_corr_np(margin_code_np, ham_a_np),
            "margin_code_vs_nn_error_gaussian": _pearson_corr_np(margin_code_np, err_nn_g_np),
            "margin_code_vs_nn_error_aug": _pearson_corr_np(margin_code_np, err_nn_a_np),
            "margin_code_vs_code_error_gaussian": _pearson_corr_np(margin_code_np, err_code_g_np),
            "margin_code_vs_code_error_aug": _pearson_corr_np(margin_code_np, err_code_a_np),
            "margin_nn_vs_hamming_gaussian": _pearson_corr_np(margin_nn_np, ham_g_np),
            "margin_nn_vs_hamming_aug": _pearson_corr_np(margin_nn_np, ham_a_np),
        },
        "artifacts": {
            "scatter_gauss_hamming_vs_nn_error": os.path.join(out_dir, "scatter_gauss_hamming_vs_nn_error.png"),
            "scatter_aug_hamming_vs_nn_error": os.path.join(out_dir, "scatter_aug_hamming_vs_nn_error.png"),
            "scatter_gauss_margin_vs_hamming": os.path.join(out_dir, "scatter_gauss_margin_vs_hamming.png"),
            "scatter_aug_margin_vs_hamming": os.path.join(out_dir, "scatter_aug_margin_vs_hamming.png"),
            "top_unstable_points": os.path.join(out_dir, "top_unstable_points.json"),
        },
    }


def run_checkpoint_analysis(
    model: FFNNTrueGates,
    epoch: int,
    global_step: int,
    num_total_samples: int,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    args,
):
    t_start = time.time()
    print(f"[analysis][ep {epoch}] start")
    sites = args.sites
    scramble_sites = resolve_sites(args.mag_scramble_sites, sites, args.mag_scramble_sites_list) if len(sites) else []
    gate_extractor = TrueGateHookExtractor(
        model,
        sites=sites,
        mag_scramble_mode=args.mag_scramble_mode,
        mag_scramble_draw_mode=args.mag_scramble_draw_mode,
        mag_scramble_seed=args.mag_scramble_seed,
        mag_stat=args.mag_stat,
        debug_check=False,
        scramble_sites=scramble_sites,
    )
    causal_hooks = CausalScrambleHooks(
        model=model,
        sites=scramble_sites,
        mag_scramble_mode=args.mag_scramble_mode,
        mag_scramble_draw_mode=args.mag_scramble_draw_mode,
        mag_scramble_seed=args.mag_scramble_seed,
    ) if args.causal_scramble and len(scramble_sites) else None

    base_train = eval_model_acc(model, train_eval_loader, device, max_items=args.base_eval_max, amp_dtype=args.amp_dtype, gate_extractor=gate_extractor)
    base_test = eval_model_acc(model, test_loader, device, max_items=args.base_eval_max, amp_dtype=args.amp_dtype, gate_extractor=gate_extractor)
    print(f"[analysis][ep {epoch}] baseline train={base_train*100:.2f}% test={base_test*100:.2f}%")

    gate_perm_sites = resolve_sites(args.gate_perm_sites, sites, args.gate_perm_sites_list) if len(sites) else []
    gate_perm_hooks = None
    gate_perm_site_stats = {}
    if args.gate_perm_enable and len(gate_perm_sites):
        print(f"[analysis][ep {epoch}] building gate permutation hooks for {len(gate_perm_sites)} site(s)")
        swaps_target = int(round(float(args.gate_perm_swaps_per_row) * float(num_total_samples)))
        if args.gate_perm_forward:
            site_to_pi, gate_perm_site_stats = build_sequential_site_to_pi(
                model=model,
                ordered_sites=gate_perm_sites,
                loaders=[train_eval_loader, test_loader],
                num_samples_total=num_total_samples,
                device=device,
                gate_mode=args.gate_mode,
                tau=args.tau,
                topk=args.topk,
                amp_dtype=args.amp_dtype,
                swaps_target=swaps_target,
                gate_perm_seed=args.gate_perm_seed,
                gate_perm_max_tries_per_accept=args.gate_perm_max_tries_per_accept,
                gate_perm_curve_points=args.gate_perm_curve_points,
                gate_perm_move=args.gate_perm_move,
                gate_perm_cycle_L=args.gate_perm_cycle_L,
                gate_perm_objective=args.gate_perm_objective,
                gate_perm_temp0=args.gate_perm_temp0,
                gate_perm_temp_decay=args.gate_perm_temp_decay,
                gate_perm_bias_medium_rows=args.gate_perm_bias_medium_rows,
            )
        else:
            G_base_by_site, S_by_site = capture_gates_and_scores_multi_site(
                model=model,
                sites=gate_perm_sites,
                loaders=[train_eval_loader, test_loader],
                num_samples_total=num_total_samples,
                device=device,
                gate_mode=args.gate_mode,
                tau=args.tau,
                topk=args.topk,
                amp_dtype=args.amp_dtype,
            )
            site_to_pi = {}
            for site_i, s in enumerate(gate_perm_sites):
                rw, rw_stats = degree_preserving_rewire(
                    G_torch=G_base_by_site[s],
                    swaps_target=swaps_target,
                    seed=int(args.gate_perm_seed + 1009 * site_i),
                    max_tries_per_accept=args.gate_perm_max_tries_per_accept,
                    curve_points=args.gate_perm_curve_points,
                    move=args.gate_perm_move,
                    cycle_L=args.gate_perm_cycle_L,
                    objective=args.gate_perm_objective,
                    temp0=args.gate_perm_temp0,
                    temp_decay=args.gate_perm_temp_decay,
                    scores_S=S_by_site[s] if args.gate_perm_objective == "max_score" else None,
                    bias_medium_rows=args.gate_perm_bias_medium_rows,
                )
                floor = expected_overlap_floor_config_model(G_base_by_site[s])
                site_to_pi[s] = compute_pi_from_G(G_base_by_site[s], rw)
                gate_perm_site_stats[s] = {
                    "expected_overlap_floor": float(floor),
                    "achieved_overlap": float(rw_stats["edge_overlap_with_original"]),
                    "rewire_stats": rw_stats,
                }
        gate_perm_hooks = GatePermutationHooks(model=model, site_to_pi=site_to_pi)

    projectors: Dict[str, RandomProjector] = {}
    if args.do_gate_rp512 and len(sites) > 0:
        print(f"[analysis][ep {epoch}] preparing random projectors")
        x0, _, _ = next(iter(train_eval_loader))
        x0 = x0.to(device, non_blocking=True)
        with torch.no_grad():
            gate_extractor.reset()
            gate_extractor.set_scramble_runtime(False, epoch, global_step, 0, "proj_shape")
            _ = model.forward_features(x0)
            D_total = int(gate_extractor.concat_posfrac().size(1))
        projectors["gates_cont_rp512"] = RandomProjector(D_total, 512, device=device, seed=args.rp_seed, dtype=torch.float32)
        projectors["gates_bin_rp512"] = projectors["gates_cont_rp512"]
        projectors["mag_posfrac_rp512"] = RandomProjector(D_total, 512, device=device, seed=args.rp_seed + 1, dtype=torch.float32)
        projectors["gates_plus_mag_joint_rp512"] = RandomProjector(2 * D_total, 512, device=device, seed=args.rp_seed + 2, dtype=torch.float32)

    modes = ["penult", "linear_penult"]
    if args.do_gate_cont:
        modes += ["gates_cont_full"]
        if args.do_gate_rp512:
            modes += ["gates_cont_rp512"]
    if args.do_gate_bin:
        modes += ["gates_bin_full"]
        if args.do_gate_rp512:
            modes += ["gates_bin_rp512"]
    if args.do_mag:
        modes += ["mag_posfrac_full"]
        if args.do_gate_rp512:
            modes += ["mag_posfrac_rp512"]
    if args.do_gates_plus_mag:
        modes += ["gates_plus_mag_full"]
        if args.do_gate_rp512:
            modes += ["gates_plus_mag_rp512"]
            if args.do_gates_plus_mag_joint_rp512:
                modes += ["gates_plus_mag_joint_rp512"]
    print(f"[analysis][ep {epoch}] running {len(modes)} base probes")

    out = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "baseline": {"train_acc": float(base_train), "test_acc": float(base_test)},
        "gate_perm": {"sites": gate_perm_sites, "site_stats": gate_perm_site_stats} if gate_perm_hooks is not None else None,
        "probes": {},
        "conditional_predictability": {},
        "layerwise_probes": {},
        "circuit_finder": {"enabled": False},
        "region_factor_analysis": {
            "region_decomposition": {"enabled": False},
            "factorization": {"enabled": False},
        },
        "gate_code_analysis": {"enabled": False},
        "gate_linear_importance": {"enabled": False},
        "perturbation_gate_stability": {"enabled": False},
        "factor_saliency": {"enabled": False},
        "factor_activation_max": {"enabled": False},
    }

    for mode in modes:
        t_mode = time.time()
        pr = run_probe(
            model=model,
            train_loader=train_eval_loader,
            test_loader=test_loader,
            num_classes=num_classes,
            device=device,
            feature_mode=mode,
            ridge_lambda=args.ridge_lambda,
            probe_train_max=args.probe_train_max,
            probe_test_max=args.probe_test_max,
            amp_dtype=args.amp_dtype,
            accum_dtype=args.accum_dtype,
            gate_extractor=gate_extractor,
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            projectors=projectors,
            scramble_enabled=False,
            scramble_epoch=epoch,
            scramble_global_step=global_step,
            scramble_tag=f"analysis_{mode}_ep{epoch}",
            causal_scramble=args.causal_scramble,
            causal_hooks=causal_hooks,
            gate_perm_hooks=gate_perm_hooks if args.probe_under_gate_perm else None,
            gate_perm_enabled=bool(args.probe_under_gate_perm and gate_perm_hooks is not None),
        )
        out["probes"][mode] = {
            "train_acc": float(pr.train_acc),
            "test_acc": float(pr.test_acc),
            "W_shape": list(pr.W_shape),
        }
        print(
            f"[analysis][ep {epoch}] probe {mode}: "
            f"train={pr.train_acc*100:.2f}% test={pr.test_acc*100:.2f}% "
            f"({time.time() - t_mode:.1f}s)"
        )

    # Greedy minimal circuit finder (gate features only).
    if bool(getattr(args, "find_min_circuit", False)):
        circuit_mode = str(getattr(args, "circuit_feature_mode", "gates_cont_full"))
        if circuit_mode not in {"gates_cont_full", "gates_bin_full"}:
            raise ValueError(f"circuit_feature_mode must be gates_cont_full or gates_bin_full, got {circuit_mode}")
        if circuit_mode not in modes:
            raise ValueError(
                f"circuit_feature_mode={circuit_mode} is disabled by current probe flags; enable corresponding probe mode."
            )

        print(f"[analysis][ep {epoch}] circuit finder start (mode={circuit_mode})")
        c_train_max = int(getattr(args, "circuit_train_max", args.probe_train_max))
        c_test_max = int(getattr(args, "circuit_test_max", args.probe_test_max))

        Xtr_c, ytr_c = _collect_feature_matrix_and_labels(
            model=model,
            loader=train_eval_loader,
            device=device,
            feature_mode=circuit_mode,
            gate_extractor=gate_extractor,
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            amp_dtype=args.amp_dtype,
            max_items=c_train_max,
        )
        Xte_c, yte_c = _collect_feature_matrix_and_labels(
            model=model,
            loader=test_loader,
            device=device,
            feature_mode=circuit_mode,
            gate_extractor=gate_extractor,
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            amp_dtype=args.amp_dtype,
            max_items=c_test_max,
        )

        report = find_min_circuit_backward_refit(
            X_train_full=Xtr_c,
            y_train_full=ytr_c,
            X_test_full=Xte_c,
            y_test_full=yte_c,
            num_classes=num_classes,
            ridge_lambda=args.ridge_lambda,
            accum_dtype=args.accum_dtype,
            target_fraction=float(getattr(args, "circuit_target_frac", 0.95)),
            chunk_size=int(getattr(args, "circuit_chunk_size", 512)),
            eval_subsample_train=int(getattr(args, "circuit_eval_subsample_train", 10000)),
            eval_subsample_test=int(getattr(args, "circuit_eval_subsample_test", 2000)),
            confirm_every=int(getattr(args, "circuit_confirm_every", 5)),
            width=int(getattr(args, "width", 1024)),
            sites=list(sites),
            seed=int(getattr(args, "circuit_seed", 0)),
            cleanup_max_passes=int(getattr(args, "circuit_cleanup_max_passes", 2)),
            verbose=True,
        )

        selected_idx = report["selected_feature_idx"]
        paths = save_circuit_artifacts(
            run_dir=str(getattr(args, "run_dir", ".")),
            epoch=int(epoch),
            feature_mode=circuit_mode,
            target_fraction=float(getattr(args, "circuit_target_frac", 0.95)),
            width=int(getattr(args, "width", 1024)),
            sites=list(sites),
            full_test_acc=float(report["full_test_acc"]),
            final_test_acc=float(report["final_test_acc"]),
            selected_idx=selected_idx,
        )
        out["circuit_finder"] = {
            "enabled": True,
            "feature_mode": circuit_mode,
            "train_items": int(Xtr_c.size(0)),
            "test_items": int(Xte_c.size(0)),
            "report": {
                k: v for k, v in report.items() if k != "selected_feature_idx"
            },
            "selected_feature_idx": [int(v) for v in selected_idx.detach().cpu().tolist()],
            "artifact_paths": paths,
        }

    # Region decomposition + factorization modules on top of circuit/full gates.
    do_region = bool(getattr(args, "do_region_decomp", False))
    do_factor = bool(getattr(args, "do_factorization", False))
    if do_region or do_factor:
        print(f"[analysis][ep {epoch}] region/factor modules start")
        rf_mode = "gates_bin_full" if str(getattr(args, "circuit_feature_mode", "gates_cont_full")) == "gates_bin_full" else "gates_cont_full"
        rf_train_max = int(getattr(args, "circuit_train_max", args.probe_train_max))
        rf_test_max = int(getattr(args, "circuit_test_max", args.probe_test_max))
        Xtr_rf, ytr_rf = _collect_feature_matrix_and_labels(
            model=model,
            loader=train_eval_loader,
            device=device,
            feature_mode=rf_mode,
            gate_extractor=gate_extractor,
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            amp_dtype=args.amp_dtype,
            max_items=rf_train_max,
        )
        Xte_rf, yte_rf = _collect_feature_matrix_and_labels(
            model=model,
            loader=test_loader,
            device=device,
            feature_mode=rf_mode,
            gate_extractor=gate_extractor,
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            amp_dtype=args.amp_dtype,
            max_items=rf_test_max,
        )

        selected_idx_list: Optional[List[int]] = None
        use_circuit_for_region = bool(getattr(args, "region_use_circuit", True))
        use_circuit_for_factor = bool(getattr(args, "factor_use_circuit", True))
        if out["circuit_finder"].get("enabled", False):
            selected_idx_list = [int(v) for v in out["circuit_finder"]["selected_feature_idx"]]

        # If either module requests circuit and circuit exists, subset once.
        use_subset = selected_idx_list is not None and (use_circuit_for_region or use_circuit_for_factor)
        if use_subset:
            idx_t = torch.tensor(selected_idx_list, device=Xtr_rf.device, dtype=torch.long)
            Xtr_sub = Xtr_rf.index_select(1, idx_t)
            Xte_sub = Xte_rf.index_select(1, idx_t)
        else:
            Xtr_sub, Xte_sub = Xtr_rf, Xte_rf

        # Parse K sweep list.
        k_list = []
        for tok in str(getattr(args, "factor_K", "16,32,64")).split(","):
            t = tok.strip()
            if t:
                k_list.append(int(t))
        if len(k_list) == 0:
            k_list = [16, 32, 64]

        rf_out = run_region_and_factor_analysis(
            run_dir=str(getattr(args, "run_dir", ".")),
            X_train=Xtr_sub if (selected_idx_list is not None and (use_circuit_for_region or use_circuit_for_factor)) else Xtr_rf,
            y_train=ytr_rf,
            X_test=Xte_sub if (selected_idx_list is not None and (use_circuit_for_region or use_circuit_for_factor)) else Xte_rf,
            y_test=yte_rf,
            selected_feature_idx=selected_idx_list if (selected_idx_list is not None and (use_circuit_for_region or use_circuit_for_factor)) else None,
            width=int(getattr(args, "width", 1024)),
            num_classes=num_classes,
            ridge_lambda=args.ridge_lambda,
            accum_dtype=args.accum_dtype,
            do_region_decomp=do_region,
            do_factorization=do_factor,
            region_top_regions=int(getattr(args, "region_top_regions", 200)),
            region_cover_mass=float(getattr(args, "region_cover_mass", 0.90)),
            region_adj_hamming=int(getattr(args, "region_adj_hamming", 1)),
            rule_precision=float(getattr(args, "rule_precision", 0.95)),
            rule_max_literals=int(getattr(args, "rule_max_literals", 32)),
            factor_K=k_list,
            factor_steps=int(getattr(args, "factor_steps", 1200)),
            factor_batch_size=int(getattr(args, "factor_batch_size", 1024)),
            factor_lr=float(getattr(args, "factor_lr", 2e-3)),
            factor_weight_decay=float(getattr(args, "factor_weight_decay", 1e-6)),
            factor_sparse_v=float(getattr(args, "factor_sparse_v", 1e-4)),
            seed=int(getattr(args, "seed", 0)),
        )
        out["region_factor_analysis"] = rf_out

    # Factor post-hoc interpretability:
    # - C1 saliency maps of factor scores wrt input
    # - C2 activation maximization for factor scores
    fs_enable = bool(getattr(args, "factor_saliency_enable", False))
    fam_enable = bool(getattr(args, "factor_activation_max_enable", False))
    if fs_enable or fam_enable:
        print(f"[analysis][ep {epoch}] factor saliency/activation-max start")
        x_dim_probe, _, _ = next(iter(test_loader))
        x_dim_probe = x_dim_probe.to(device, non_blocking=True)
        gate_extractor.reset()
        gate_extractor.set_scramble_runtime(False, epoch, global_step, 0, "factor_shape")
        _ = model.forward_features(x_dim_probe)
        gate_extractor.set_scramble_runtime(False, 0, 0, 0, "off")
        full_gate_dim = int(gate_extractor.concat_posfrac().size(1))
        req_k = int(getattr(args, "factor_analysis_K", 64))
        factor_adapter = _build_factor_adapter(
            run_dir=str(getattr(args, "run_dir", ".")),
            requested_k=req_k,
            full_feature_dim=full_gate_dim,
            device=device,
        )

        sal_split = str(getattr(args, "factor_saliency_dataset_split", "test")).lower()
        sal_loader = train_eval_loader if sal_split == "train" else test_loader
        sal_out = str(getattr(args, "factor_saliency_output_dir", "")).strip()
        if not sal_out:
            sal_out = os.path.join(str(getattr(args, "run_dir", ".")), "analysis", "factor_saliency")
        fs_cfg = {
            "enabled": fs_enable,
            "factor_ids": _parse_int_csv(str(getattr(args, "factor_saliency_factor_ids", "0,1,2")), "0,1,2"),
            "num_images": int(getattr(args, "factor_saliency_num_images", 32)),
            "site_mode": str(getattr(args, "factor_saliency_site_mode", "gates_cont_full")),
            "method": str(getattr(args, "factor_saliency_method", "grad")),
            "ig_steps": int(getattr(args, "factor_saliency_ig_steps", 32)),
            "output_dir": sal_out,
            "max_items": int(getattr(args, "factor_saliency_max_items", 0)),
        }
        out["factor_saliency"] = run_factor_saliency(
            model=model,
            factor_data=factor_adapter,
            dataloader=sal_loader,
            cfg=fs_cfg,
            device=device,
            sites=list(sites),
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            num_classes=num_classes,
        )

        fam_split = str(getattr(args, "factor_activation_max_dataset_split", "test")).lower()
        fam_loader = train_eval_loader if fam_split == "train" else test_loader
        fam_out = str(getattr(args, "factor_activation_max_output_dir", "")).strip()
        if not fam_out:
            fam_out = os.path.join(str(getattr(args, "run_dir", ".")), "analysis", "factor_activation_max")
        fam_cfg = {
            "enabled": fam_enable,
            "factor_ids": _parse_int_csv(str(getattr(args, "factor_activation_max_factor_ids", "0,1,2")), "0,1,2"),
            "steps": int(getattr(args, "factor_activation_max_steps", 500)),
            "lr": float(getattr(args, "factor_activation_max_lr", 0.05)),
            "init": str(getattr(args, "factor_activation_max_init", "noise")),
            "jitter": int(getattr(args, "factor_activation_max_jitter", 2)),
            "l2": float(getattr(args, "factor_activation_max_l2", 1e-4)),
            "tv": float(getattr(args, "factor_activation_max_tv", 1e-3)),
            "bound": str(getattr(args, "factor_activation_max_bound", "clamp")),
            "output_dir": fam_out,
            "snapshot_every": int(getattr(args, "factor_activation_max_snapshot_every", 50)),
            "site_mode": str(getattr(args, "factor_activation_max_site_mode", "gates_cont_full")),
        }
        out["factor_activation_max"] = run_factor_activation_max(
            model=model,
            factor_data=factor_adapter,
            dataloader=fam_loader,
            cfg=fam_cfg,
            device=device,
            sites=list(sites),
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            width=int(getattr(args, "width", 1024)),
        )

    # Dimensional analysis: minimum projected dimensions needed to recover
    # selected fractions of full-feature probe test accuracy.
    out["dimensional_analysis"] = {"enabled": False}
    dim_enable = bool(getattr(args, "dim_analysis_enable", True))
    if dim_enable and ("gates_cont_full" in out["probes"] or "mag_posfrac_full" in out["probes"]):
        print(f"[analysis][ep {epoch}] dimensional analysis start")
        dim_targets_s = str(getattr(args, "dim_analysis_recovery", "50,75,90,95,100"))
        dim_list_s = str(getattr(args, "dim_analysis_dims", "8,16,32,64,128,256,512,1024,2048"))
        recovery_targets = [float(t.strip()) for t in dim_targets_s.split(",") if t.strip()]
        base_dims = sorted(set(int(d.strip()) for d in dim_list_s.split(",") if d.strip()))

        # Infer full feature dimension once from gates.
        x0, _, _ = next(iter(train_eval_loader))
        x0 = x0.to(device, non_blocking=True)
        gate_extractor.reset()
        gate_extractor.set_scramble_runtime(False, epoch, global_step, 0, "dim_shape")
        _ = model.forward_features(x0)
        full_dim = int(gate_extractor.concat_posfrac().size(1))
        dims = sorted(set([d for d in base_dims if d > 0 and d < full_dim] + [full_dim]))

        families: Dict[str, str] = {}
        if "gates_cont_full" in out["probes"]:
            families["gates"] = "gates_cont_full"
        if "mag_posfrac_full" in out["probes"]:
            families["weights"] = "mag_posfrac_full"

        dim_out: Dict[str, Any] = {"enabled": True, "recovery_targets_pct": recovery_targets, "dims_evaluated": dims, "by_family": {}}
        for family_name, full_mode in families.items():
            print(f"[analysis][ep {epoch}] dimensional family={family_name} full_mode={full_mode}")
            full_test = float(out["probes"][full_mode]["test_acc"])
            per_dim: Dict[str, Dict[str, Any]] = {}

            for d in dims:
                if d == full_dim:
                    mode = full_mode
                    projectors_local = None
                else:
                    if full_mode == "gates_cont_full":
                        mode = "gates_cont_rp512"
                        projectors_local = {
                            "gates_cont_rp512": RandomProjector(full_dim, d, device=device, seed=args.rp_seed, dtype=torch.float32)
                        }
                    else:
                        mode = "mag_posfrac_rp512"
                        projectors_local = {
                            "mag_posfrac_rp512": RandomProjector(full_dim, d, device=device, seed=args.rp_seed + 1, dtype=torch.float32)
                        }

                pr_d = run_probe(
                    model=model,
                    train_loader=train_eval_loader,
                    test_loader=test_loader,
                    num_classes=num_classes,
                    device=device,
                    feature_mode=mode,
                    ridge_lambda=args.ridge_lambda,
                    probe_train_max=args.probe_train_max,
                    probe_test_max=args.probe_test_max,
                    amp_dtype=args.amp_dtype,
                    accum_dtype=args.accum_dtype,
                    gate_extractor=gate_extractor,
                    gate_mode=args.gate_mode,
                    tau=args.tau,
                    topk=args.topk,
                    projectors=projectors_local,
                    scramble_enabled=False,
                    scramble_epoch=epoch,
                    scramble_global_step=global_step,
                    scramble_tag=f"dim_{family_name}_d{d}_ep{epoch}",
                    causal_scramble=args.causal_scramble,
                    causal_hooks=causal_hooks,
                    gate_perm_hooks=gate_perm_hooks if args.probe_under_gate_perm else None,
                    gate_perm_enabled=bool(args.probe_under_gate_perm and gate_perm_hooks is not None),
                )
                per_dim[str(d)] = {"train_acc": float(pr_d.train_acc), "test_acc": float(pr_d.test_acc)}

            min_dim_for_recovery: Dict[str, Optional[int]] = {}
            for r in recovery_targets:
                target_acc = full_test * (float(r) / 100.0)
                hit_dim = None
                for d in dims:
                    if float(per_dim[str(d)]["test_acc"]) >= target_acc:
                        hit_dim = int(d)
                        break
                min_dim_for_recovery[f"{int(r)}"] = hit_dim

            dim_out["by_family"][family_name] = {
                "full_mode": full_mode,
                "full_test_acc": full_test,
                "per_dim": per_dim,
                "min_dim_for_recovery_pct_of_full": min_dim_for_recovery,
            }

        out["dimensional_analysis"] = dim_out

    # Kernel-rank analysis for gate and weight feature kernels.
    out["kernel_rank_analysis"] = {"enabled": False}
    kr_enable = bool(getattr(args, "kernel_rank_enable", True))
    if kr_enable:
        print(f"[analysis][ep {epoch}] kernel-rank analysis start")
        kr_max_items = int(getattr(args, "kernel_rank_max_items", 512))
        gate_X = _collect_feature_matrix(
            model=model,
            loader=test_loader,
            device=device,
            feature_mode="gates_cont_full",
            gate_extractor=gate_extractor,
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            amp_dtype=args.amp_dtype,
            max_items=kr_max_items,
        ) if "gates_cont_full" in out["probes"] else torch.empty((0, 0), dtype=torch.float32)
        weight_X = _collect_feature_matrix(
            model=model,
            loader=test_loader,
            device=device,
            feature_mode="mag_posfrac_full",
            gate_extractor=gate_extractor,
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            amp_dtype=args.amp_dtype,
            max_items=kr_max_items,
        ) if "mag_posfrac_full" in out["probes"] else torch.empty((0, 0), dtype=torch.float32)
        out["kernel_rank_analysis"] = {
            "enabled": True,
            "max_items": int(kr_max_items),
            "gate_kernel": _kernel_rank_metrics(gate_X, center=True),
            "weight_kernel": _kernel_rank_metrics(weight_X, center=True),
            "gate_kernel_uncentered": _kernel_rank_metrics(gate_X, center=False),
            "weight_kernel_uncentered": _kernel_rank_metrics(weight_X, center=False),
        }

    # Gate-code diagnostics:
    # (1) bit-flip robustness curve
    # (2) within-vs-between class Hamming separation
    # (3) linear readout coefficient importance + heatmap
    # (4) perturbation gate-stability vs error/margin correlations
    do_gate_code = bool(getattr(args, "gate_code_analysis_enable", True))
    do_gate_importance = bool(getattr(args, "gate_importance_enable", True))
    do_perturb_stability = bool(getattr(args, "perturb_gate_stability_enable", False))
    W_gate: Optional[torch.Tensor] = None
    b_gate: Optional[torch.Tensor] = None
    if (do_gate_code or do_gate_importance or do_perturb_stability) and len(sites) > 0:
        print(f"[analysis][ep {epoch}] gate-code diagnostics start")
        gc_train_max = int(getattr(args, "gate_code_train_max", args.probe_train_max))
        gc_test_max = int(getattr(args, "gate_code_test_max", args.probe_test_max))
        Xtr_bin, ytr_bin = _collect_feature_matrix_and_labels(
            model=model,
            loader=train_eval_loader,
            device=device,
            feature_mode="gates_bin_full",
            gate_extractor=gate_extractor,
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            amp_dtype=args.amp_dtype,
            max_items=gc_train_max,
        )
        Xte_bin, yte_bin = _collect_feature_matrix_and_labels(
            model=model,
            loader=test_loader,
            device=device,
            feature_mode="gates_bin_full",
            gate_extractor=gate_extractor,
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
            amp_dtype=args.amp_dtype,
            max_items=gc_test_max,
        )

        if Xtr_bin.numel() == 0 or Xte_bin.numel() == 0:
            if do_gate_code:
                out["gate_code_analysis"] = {"enabled": False, "reason": "empty_gate_bin_features"}
            if do_gate_importance:
                out["gate_linear_importance"] = {"enabled": False, "reason": "empty_gate_bin_features"}
            if do_perturb_stability:
                out["perturbation_gate_stability"] = {"enabled": False, "reason": "empty_gate_bin_features"}
        else:
            W_gate, b_gate = _fit_linear_readout_from_features(
                X=Xtr_bin,
                y=ytr_bin,
                num_classes=num_classes,
                ridge_lambda=args.ridge_lambda,
                accum_dtype=args.accum_dtype,
            )
            clean_acc = _eval_linear_readout_from_features(Xte_bin, yte_bin, W_gate, b_gate)

            if do_gate_code:
                bitflip_probs = _parse_float_csv(
                    str(getattr(args, "bitflip_probs", "0,0.01,0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5")),
                    default="0,0.01,0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5",
                )
                hamming_pairs = int(getattr(args, "hamming_max_pairs", 20000))
                metric_seed = int(getattr(args, "seed", 0)) + 1009 * int(epoch)
                out["gate_code_analysis"] = {
                    "enabled": True,
                    "feature_mode": "gates_bin_full",
                    "train_items": int(Xtr_bin.size(0)),
                    "test_items": int(Xte_bin.size(0)),
                    "clean_test_acc": float(clean_acc),
                    "bitflip_noise_curve": _bit_flip_noise_curve(
                        X_test_bin=Xte_bin,
                        y_test=yte_bin,
                        W=W_gate,
                        b=b_gate,
                        probs=bitflip_probs,
                        seed=metric_seed + 1,
                    ),
                    "hamming_separation": _hamming_separation_metrics(
                        X_test_bin=Xte_bin,
                        y_test=yte_bin,
                        max_pairs=hamming_pairs,
                        seed=metric_seed + 2,
                    ),
                }
                circuit_idx = None
                if bool(out.get("circuit_finder", {}).get("enabled", False)):
                    idx_list = out["circuit_finder"].get("selected_feature_idx", [])
                    if isinstance(idx_list, list) and len(idx_list):
                        idx = torch.tensor(idx_list, device=Xte_bin.device, dtype=torch.long)
                        idx = idx[(idx >= 0) & (idx < int(Xte_bin.size(1)))]
                        if idx.numel() > 0:
                            circuit_idx = idx.unique(sorted=False)
                if circuit_idx is not None:
                    selected_curve = _bit_flip_noise_curve(
                        X_test_bin=Xte_bin,
                        y_test=yte_bin,
                        W=W_gate,
                        b=b_gate,
                        probs=bitflip_probs,
                        seed=metric_seed + 3,
                        flip_feature_idx=circuit_idx,
                    )
                    all_curve = _bit_flip_noise_curve(
                        X_test_bin=Xte_bin,
                        y_test=yte_bin,
                        W=W_gate,
                        b=b_gate,
                        probs=bitflip_probs,
                        seed=metric_seed + 4,
                        flip_feature_idx=None,
                    )
                    s_sel = float(selected_curve.get("small_p_slope_dacc_dp", 0.0)) if selected_curve.get("enabled", False) else 0.0
                    s_all = float(all_curve.get("small_p_slope_dacc_dp", 0.0)) if all_curve.get("enabled", False) else 0.0
                    out["gate_code_analysis"]["bitflip_selected_vs_all"] = {
                        "enabled": True,
                        "selected_feature_count": int(circuit_idx.numel()),
                        "total_feature_count": int(Xte_bin.size(1)),
                        "selected_only_curve": selected_curve,
                        "all_features_curve": all_curve,
                        "small_p_slope_ratio_selected_over_all": float(s_sel / max(1e-12, s_all)),
                    }
                else:
                    out["gate_code_analysis"]["bitflip_selected_vs_all"] = {
                        "enabled": False,
                        "reason": "circuit_finder_selected_feature_idx_unavailable",
                    }

            if do_gate_importance:
                x0_imp, _, _ = next(iter(train_eval_loader))
                x0_imp = x0_imp.to(device, non_blocking=True)
                gate_extractor.reset()
                gate_extractor.set_scramble_runtime(False, epoch, global_step, 0, "importance_shape")
                _ = model.forward_features(x0_imp)
                gate_extractor.set_scramble_runtime(False, 0, 0, 0, "off")
                site_slices: List[Tuple[str, int, int]] = []
                cursor = 0
                for s in gate_extractor.sites:
                    d = int(gate_extractor._posfrac[s].size(1))
                    site_slices.append((s, cursor, cursor + d))
                    cursor += d
                if cursor != int(Xtr_bin.size(1)):
                    site_slices = []
                heatmap_dir = os.path.join(str(getattr(args, "run_dir", ".")), "analysis", "importance")
                top_k = int(getattr(args, "gate_importance_top_k", 256))
                out["gate_linear_importance"] = _gate_linear_importance_analysis(
                    X_train_bin=Xtr_bin,
                    W=W_gate,
                    b=b_gate,
                    out_dir=heatmap_dir,
                    epoch=epoch,
                    top_k=top_k,
                    site_slices=site_slices if len(site_slices) else None,
                )
                out["gate_linear_importance"]["clean_test_acc"] = float(clean_acc)

            if do_perturb_stability and W_gate is not None and b_gate is not None:
                pert_out_dir = str(getattr(args, "perturb_gate_stability_output_dir", "")).strip()
                if not pert_out_dir:
                    pert_out_dir = os.path.join(str(getattr(args, "run_dir", ".")), "analysis", "perturbation_gate_stability")
                out["perturbation_gate_stability"] = run_perturbation_gate_stability(
                    model=model,
                    test_loader=test_loader,
                    gate_extractor=gate_extractor,
                    device=device,
                    amp_dtype=args.amp_dtype,
                    gate_mode=args.gate_mode,
                    tau=args.tau,
                    topk=args.topk,
                    W_code=W_gate,
                    b_code=b_gate,
                    num_samples=int(getattr(args, "perturb_gate_stability_num_samples", 32)),
                    max_items=int(getattr(args, "perturb_gate_stability_max_items", 10000)),
                    gauss_sigma=float(getattr(args, "perturb_gate_stability_gauss_sigma", 0.05)),
                    eps_ball=float(getattr(args, "perturb_gate_stability_eps", 0.10)),
                    aug_shift=int(getattr(args, "perturb_gate_stability_aug_shift", 2)),
                    aug_flip_prob=float(getattr(args, "perturb_gate_stability_aug_flip_prob", 0.5)),
                    aug_noise_std=float(getattr(args, "perturb_gate_stability_aug_noise_std", 0.01)),
                    out_dir=pert_out_dir,
                )

    # Layerwise and cumulative-site probes for gates/magnitudes.
    # single: layer_i only
    # cumulative: layers 1..i
    original_sites = list(gate_extractor.sites)

    def _run_probe_on_subset(feature_mode: str, subset_sites: List[str], tag: str) -> RidgeProbeResult:
        prev_sites = list(gate_extractor.sites)
        gate_extractor.sites = list(subset_sites)
        try:
            return run_probe(
                model=model,
                train_loader=train_eval_loader,
                test_loader=test_loader,
                num_classes=num_classes,
                device=device,
                feature_mode=feature_mode,
                ridge_lambda=args.ridge_lambda,
                probe_train_max=args.probe_train_max,
                probe_test_max=args.probe_test_max,
                amp_dtype=args.amp_dtype,
                accum_dtype=args.accum_dtype,
                gate_extractor=gate_extractor,
                gate_mode=args.gate_mode,
                tau=args.tau,
                topk=args.topk,
                projectors=None,  # subset dimensions differ; run full-dim per subset
                scramble_enabled=False,
                scramble_epoch=epoch,
                scramble_global_step=global_step,
                scramble_tag=tag,
                causal_scramble=args.causal_scramble,
                causal_hooks=causal_hooks,
                gate_perm_hooks=gate_perm_hooks if args.probe_under_gate_perm else None,
                gate_perm_enabled=bool(args.probe_under_gate_perm and gate_perm_hooks is not None),
            )
        finally:
            gate_extractor.sites = prev_sites

    if len(original_sites) > 0:
        for feature_mode in ["gates_cont_full", "mag_posfrac_full"]:
            if feature_mode not in modes:
                continue
            print(f"[analysis][ep {epoch}] layerwise probes for {feature_mode} ({len(original_sites)} layers)")

            per_single: Dict[str, Dict[str, Any]] = {}
            per_cumulative: Dict[str, Dict[str, Any]] = {}
            best_single = {"layer": None, "site": None, "test_acc": -1.0}
            best_cumulative_boost = {"added_layer": None, "added_site": None, "delta_test_acc": float("-inf")}
            prev_cum_test: Optional[float] = None

            for i, site_name in enumerate(original_sites, start=1):
                pr_single = _run_probe_on_subset(
                    feature_mode=feature_mode,
                    subset_sites=[site_name],
                    tag=f"layerwise_single_{feature_mode}_L{i}_ep{epoch}",
                )
                per_single[f"layer_{i}"] = {
                    "sites": [site_name],
                    "train_acc": float(pr_single.train_acc),
                    "test_acc": float(pr_single.test_acc),
                    "W_shape": list(pr_single.W_shape),
                }
                if pr_single.test_acc > float(best_single["test_acc"]):
                    best_single = {"layer": int(i), "site": str(site_name), "test_acc": float(pr_single.test_acc)}

                subset_sites = original_sites[:i]
                pr_cum = _run_probe_on_subset(
                    feature_mode=feature_mode,
                    subset_sites=subset_sites,
                    tag=f"layerwise_cum_{feature_mode}_L{i}_ep{epoch}",
                )
                delta = None if prev_cum_test is None else float(pr_cum.test_acc - prev_cum_test)
                per_cumulative[f"up_to_layer_{i}"] = {
                    "sites": list(subset_sites),
                    "train_acc": float(pr_cum.train_acc),
                    "test_acc": float(pr_cum.test_acc),
                    "delta_test_acc_vs_prev": delta,
                    "W_shape": list(pr_cum.W_shape),
                }
                if delta is not None and delta > float(best_cumulative_boost["delta_test_acc"]):
                    best_cumulative_boost = {
                        "added_layer": int(i),
                        "added_site": str(site_name),
                        "delta_test_acc": float(delta),
                    }
                prev_cum_test = float(pr_cum.test_acc)

            out["layerwise_probes"][feature_mode] = {
                "single": per_single,
                "cumulative": per_cumulative,
                "best_single_layer": best_single,
                "best_cumulative_boost": best_cumulative_boost,
            }

    gate_extractor.sites = original_sites
    out["conditional_predictability"] = compute_conditional_predictability_block(out["probes"])

    if gate_perm_hooks is not None:
        gate_perm_hooks.close()
    if causal_hooks is not None:
        causal_hooks.close()
    gate_extractor.close()
    print(f"[analysis][ep {epoch}] done in {time.time() - t_start:.1f}s")
    return out
