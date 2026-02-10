#!/usr/bin/env python3
"""
Rebuild routing/gate/edge metrics A..H directly from *your* modadd checkpoints.

- Uses src.data.modular_addition.ModularAdditionDataset/Spec/make_splits
- Uses src.models.mlp.ReLUMLP + forward_with_aux for gates
- Reads config.resolved.json from --logdir
- Reads checkpoints from:
    <logdir>/analysis/checkpoints/*.pt  (preferred)
    plus <logdir>/checkpoints/model_init.pt if present

Outputs in --output_dir:
  A_accuracy.png
  B_code_diversity.png
  C_code_label_alignment.png
  D_routing_geometry.png
  E_pruning_inactivity.png
  F_support_weight_alignment.png
  G_edge_retention.png
  G_sameclass_transfer_w2.png
  G_sameclass_transfer_w3.png
  H_init_purity_vs_grad_w2.png
  H_init_purity_vs_grad_w3.png
  metrics_A_to_H.npz
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# --- repo path ---
ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP


# -----------------------------
# helpers
# -----------------------------

POPCOUNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def parse_epoch_from_name(name: str) -> int:
    # handles model_epoch_19500.pt, model_epoch_1.pt, model_init.pt
    if "model_init" in name:
        return 0
    m = re.search(r"model_epoch_(\d+)", name)
    if m:
        return int(m.group(1))
    # fallback: last int
    nums = re.findall(r"(\d+)", name)
    return int(nums[-1]) if nums else -1

def discover_checkpoints(logdir: Path, max_checkpoints: int) -> List[Tuple[int, Path]]:
    ckpts: List[Tuple[int, Path]] = []

    # prefer analysis/checkpoints
    ana = logdir / "analysis" / "checkpoints"
    if ana.exists():
        for p in ana.glob("model_*.pt"):
            ckpts.append((parse_epoch_from_name(p.name), p))

    # also include base init checkpoint if present
    base_init = logdir / "checkpoints" / "model_init.pt"
    if base_init.exists():
        ckpts.append((0, base_init))

    # de-dupe by path
    seen = {}
    for ep, p in ckpts:
        seen[str(p.resolve())] = (ep, p)
    ckpts = list(seen.values())

    # keep only epochs >=0 and sort
    ckpts = [(ep, p) for ep, p in ckpts if ep >= 0]
    ckpts.sort(key=lambda t: (t[0], str(t[1])))

    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found under {logdir} (expected analysis/checkpoints/model_*.pt).")

    if max_checkpoints > 0 and len(ckpts) > max_checkpoints:
        idx = np.linspace(0, len(ckpts) - 1, max_checkpoints).round().astype(int)
        idx = np.unique(idx)
        ckpts = [ckpts[i] for i in idx]

    return ckpts

def load_checkpoint_into(model: ReLUMLP, ckpt_path: Path, device: torch.device) -> None:
    payload = torch.load(ckpt_path, map_location=device)
    state = payload.get("model_state", payload)
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint {ckpt_path} does not contain a dict state.")
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)

def rank_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(np.float64).ravel()
    y = y.astype(np.float64).ravel()
    if x.size < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    if denom == 0:
        return float("nan")
    return float((rx @ ry) / denom)

def entropy_bits(p: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())

def mutual_information_code_label(code_group_ids: np.ndarray, labels: np.ndarray, n_labels: int) -> float:
    # code_group_ids: 0..(n_codes-1), labels: 0..(n_labels-1)
    N = labels.shape[0]
    py = np.bincount(labels, minlength=n_labels).astype(np.float64)
    Hy = entropy_bits(py)

    order = np.argsort(code_group_ids)
    c_sorted = code_group_ids[order]
    y_sorted = labels[order]
    boundaries = np.flatnonzero(np.diff(c_sorted)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [N]))

    Hy_given_c = 0.0
    for s, e in zip(starts, ends):
        ys = y_sorted[s:e]
        pc = (e - s) / max(N, 1)
        cnt = np.bincount(ys, minlength=n_labels).astype(np.float64)
        Hy_given_c += pc * entropy_bits(cnt)
    return float(Hy - Hy_given_c)

def packbits_bool(x01: np.ndarray) -> np.ndarray:
    # x01: uint8 0/1 (N,D) -> packed (N,ceil(D/8))
    return np.packbits(x01.astype(np.uint8), axis=1)

def hamming_from_packed(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(pa, pb)
    return POPCOUNT_TABLE[x].sum(axis=1).astype(np.int32)

def hash_packed_rows(packed: np.ndarray) -> np.ndarray:
    # stable 64-bit rolling hash -> int64
    primes = np.uint64(11400714819323198485)
    h = np.zeros((packed.shape[0],), dtype=np.uint64)
    for i in range(packed.shape[1]):
        h = h * primes + packed[:, i].astype(np.uint64) + np.uint64(1)
    return h.view(np.int64)

def sample_pairs(rng: np.random.Generator, N: int, pairs: int) -> Tuple[np.ndarray, np.ndarray]:
    i = rng.integers(0, N, size=pairs, dtype=np.int64)
    j = rng.integers(0, N, size=pairs, dtype=np.int64)
    return i, j

def sample_within_between(rng: np.random.Generator, y: np.ndarray, pairs: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    by = {}
    for idx, lbl in enumerate(y):
        by.setdefault(int(lbl), []).append(idx)
    keys = list(by.keys())
    for k in keys:
        by[k] = np.array(by[k], dtype=np.int64)

    iw, jw, ib, jb = [], [], [], []
    for _ in range(pairs):
        c = int(rng.choice(keys))
        arr = by[c]
        if arr.size >= 2:
            a, b = rng.choice(arr, size=2, replace=False)
            iw.append(a); jw.append(b)
    for _ in range(pairs):
        c1, c2 = rng.choice(keys, size=2, replace=False)
        a = int(rng.choice(by[int(c1)]))
        b = int(rng.choice(by[int(c2)]))
        ib.append(a); jb.append(b)

    return (np.array(iw, dtype=np.int64), np.array(jw, dtype=np.int64),
            np.array(ib, dtype=np.int64), np.array(jb, dtype=np.int64))


# -----------------------------
# gate/code extraction + streaming supports
# -----------------------------

@torch.no_grad()
def eval_split(
    model: ReLUMLP,
    loader: DataLoader,
    device: torch.device,
    width: int,
    want_edges: bool,
    want_store_A: bool,
) -> Dict:
    """
    Returns:
      acc
      y (N,)
      packed (N,B)
      code_hash (N,)
      (optional) A1,A2,A3 uint8 (N,W)
      (optional) S12,S23 int32 (W,W)
      dead_fracs per layer
      zero_edge_fracs
    """
    model.eval()
    correct = 0
    total = 0

    ys: List[np.ndarray] = []
    packed_list: List[np.ndarray] = []

    # streaming stats
    # deadness
    sum_L1 = np.zeros((width,), dtype=np.int32)
    sum_L2 = np.zeros((width,), dtype=np.int32)
    sum_L3 = np.zeros((width,), dtype=np.int32)

    # edge supports
    S12 = np.zeros((width, width), dtype=np.int32) if want_edges else None
    S23 = np.zeros((width, width), dtype=np.int32) if want_edges else None

    # optionally store A matrices for later label-dominance (G/H)
    A1_all: List[np.ndarray] = []
    A2_all: List[np.ndarray] = []
    A3_all: List[np.ndarray] = []

    for xb, yb in loader:
        xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
        yb = yb.to(device=device, non_blocking=True)

        logits, gates, _, _ = model.forward_with_aux(xb)
        pred = logits.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += yb.numel()

        g1, g2, g3 = gates[:3]
        # ensure 0/1 uint8 on CPU
        A1 = (g1 > 0).to(torch.uint8).cpu().numpy()
        A2 = (g2 > 0).to(torch.uint8).cpu().numpy()
        A3 = (g3 > 0).to(torch.uint8).cpu().numpy()

        sum_L1 += A1.sum(axis=0).astype(np.int32)
        sum_L2 += A2.sum(axis=0).astype(np.int32)
        sum_L3 += A3.sum(axis=0).astype(np.int32)

        if want_edges:
            S12 += (A1.T @ A2).astype(np.int32)
            S23 += (A2.T @ A3).astype(np.int32)

        if want_store_A:
            A1_all.append(A1); A2_all.append(A2); A3_all.append(A3)

        gcat = np.concatenate([A1, A2, A3], axis=1)  # (B, 3W)
        packed = packbits_bool(gcat)
        packed_list.append(packed)

        ys.append(yb.cpu().numpy().astype(np.int64))

    y = np.concatenate(ys, axis=0)
    packed_all = np.concatenate(packed_list, axis=0)
    code_hash = hash_packed_rows(packed_all)

    dead_fracs = [
        float((sum_L1 == 0).mean()),
        float((sum_L2 == 0).mean()),
        float((sum_L3 == 0).mean()),
    ]

    out = {
        "acc": correct / max(total, 1),
        "y": y,
        "packed": packed_all,
        "code_hash": code_hash,
        "dead_fracs": np.array(dead_fracs, dtype=np.float64),
    }

    if want_edges:
        out["S12"] = S12
        out["S23"] = S23
        out["zero_edge_12"] = float((S12 == 0).mean())
        out["zero_edge_23"] = float((S23 == 0).mean())

    if want_store_A:
        out["A1"] = np.concatenate(A1_all, axis=0)
        out["A2"] = np.concatenate(A2_all, axis=0)
        out["A3"] = np.concatenate(A3_all, axis=0)

    return out


def code_stats(code_hash: np.ndarray, y: np.ndarray, n_labels: int) -> Tuple[int, float, float, float]:
    N = y.shape[0]
    uniq, inv, counts = np.unique(code_hash, return_inverse=True, return_counts=True)
    n_codes = int(uniq.shape[0])
    p_code = counts.astype(np.float64) / max(N, 1)
    Hc = entropy_bits(p_code)
    perplex = 2.0 ** Hc

    # avg purity weighted by code freq
    order = np.argsort(inv)
    inv_s = inv[order]
    y_s = y[order]
    boundaries = np.flatnonzero(np.diff(inv_s)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [N]))
    purity_sum = 0.0
    for s, e in zip(starts, ends):
        ys = y_s[s:e]
        cnt = np.bincount(ys, minlength=n_labels)
        pur = cnt.max() / max(cnt.sum(), 1)
        purity_sum += (e - s) * pur
    avg_purity = purity_sum / max(N, 1)

    mi = mutual_information_code_label(inv, y, n_labels)
    return n_codes, float(perplex), float(avg_purity), float(mi)


# -----------------------------
# Edge label dominance (G/H)
# -----------------------------

def edge_label_dominance(A_prev: np.ndarray, A_next: np.ndarray, y: np.ndarray, n_labels: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = (A_prev.T @ A_next).astype(np.int32)          # (Wprev,Wnext)
    dom = np.zeros_like(total, dtype=np.int32)
    domlbl = np.full_like(total, -1, dtype=np.int32)
    for lbl in range(n_labels):
        idx = (y == lbl)
        if not np.any(idx):
            continue
        S = (A_prev[idx].T @ A_next[idx]).astype(np.int32)
        m = S > dom
        dom[m] = S[m]
        domlbl[m] = lbl
    return total, dom, domlbl

def sameclass_support_at_t1(A_prev_t1: np.ndarray, A_next_t1: np.ndarray, y1: np.ndarray, n_labels: int, domlbl0: np.ndarray) -> np.ndarray:
    out = np.zeros_like(domlbl0, dtype=np.int32)
    for lbl in range(n_labels):
        idx = (y1 == lbl)
        if not np.any(idx):
            continue
        S = (A_prev_t1[idx].T @ A_next_t1[idx]).astype(np.int32)
        m = (domlbl0 == lbl)
        out[m] = S[m]
    return out

def binned_quantile_transfer(x0: np.ndarray, x1: np.ndarray, bins: int = 20):
    x0 = x0.astype(np.float64).ravel()
    x1 = x1.astype(np.float64).ravel()
    valid = np.isfinite(x0) & np.isfinite(x1)
    x0 = x0[valid]; x1 = x1[valid]
    if x0.size < 100:
        return np.array([]), np.array([]), np.array([]), np.array([])
    qs = np.unique(np.quantile(x0, np.linspace(0, 1, bins + 1)))
    if qs.size < 3:
        return np.array([]), np.array([]), np.array([]), np.array([])
    centers=[]; mean=[]; p10=[]; p90=[]
    for a, b in zip(qs[:-1], qs[1:]):
        m = (x0 >= a) & (x0 <= b)
        if m.sum() < 50:
            continue
        vals = x1[m]
        centers.append((a + b) / 2)
        mean.append(vals.mean())
        p10.append(np.quantile(vals, 0.10))
        p90.append(np.quantile(vals, 0.90))
    return np.array(centers), np.array(mean), np.array(p10), np.array(p90)

def mean_abs_grads(model: ReLUMLP, loader: DataLoader, device: torch.device, max_batches: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    model.train()
    for p in model.parameters():
        if p.grad is not None:
            p.grad = None

    nb = 0
    for xb, yb in loader:
        xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
        yb = yb.to(device=device, non_blocking=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        loss.backward()
        nb += 1
        if nb >= max_batches:
            break

    g2 = None
    g3 = None
    # your ReLUMLP has hidden[1], hidden[2] for w2,w3
    if hasattr(model, "hidden") and len(model.hidden) >= 3:
        if model.hidden[1].weight.grad is not None:
            g2 = model.hidden[1].weight.grad.detach().abs().cpu().numpy() / max(nb, 1)
        if model.hidden[2].weight.grad is not None:
            g3 = model.hidden[2].weight.grad.detach().abs().cpu().numpy() / max(nb, 1)

    model.eval()
    return g2, g3


# -----------------------------
# Main
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True, type=str)
    ap.add_argument("--output_dir", required=True, type=str)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--n_train", type=int, default=4096)
    ap.add_argument("--n_test", type=int, default=4096)
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--within_pairs", type=int, default=10000)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--max_checkpoints", type=int, default=40)
    ap.add_argument("--top_support_frac", type=float, default=0.05)
    ap.add_argument("--grad_batches", type=int, default=20)

    args = ap.parse_args()
    logdir = Path(args.logdir)
    outdir = Path(args.output_dir)
    ensure_dir(outdir)
    device = torch.device(args.device)

    cfg = load_json(logdir / "config.resolved.json")
    p = int(cfg["data"]["p"])
    train_fraction = float(cfg["data"]["train_fraction"])
    split_seed = int(cfg["data"].get("split_seed", 0))

    # dataset + splits using your code
    spec = ModularAdditionSpec(p=p, train_fraction=train_fraction, split_seed=split_seed)
    train_idx, test_idx = make_splits(spec)

    full_ds = ModularAdditionDataset(p=p, indices=torch.arange(p * p, dtype=torch.long))

    # subsample indices deterministically
    rng = np.random.default_rng(0)
    if args.n_train and args.n_train > 0 and args.n_train < len(train_idx):
        train_idx = train_idx[rng.choice(len(train_idx), size=args.n_train, replace=False)]
    if args.n_test and args.n_test > 0 and args.n_test < len(test_idx):
        test_idx = test_idx[rng.choice(len(test_idx), size=args.n_test, replace=False)]

    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    test_ds = ModularAdditionDataset(p=p, indices=test_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # build model from cfg
    model_cfg = cfg.get("model", {})
    width = int(model_cfg.get("width", 256))
    depth = int(model_cfg.get("depth", 3))
    if depth != 3:
        raise SystemExit(f"This script expects depth=3, got depth={depth}")

    mlp_cfg = MLPConfig(
        d_in=full_ds.d_in,
        d_out=p,
        width=width,
        depth=depth,
        bias=bool(model_cfg.get("bias", True)),
        init_scale=float(model_cfg.get("init_scale", 1.0)),
        init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
        alpha=float(model_cfg.get("alpha", 1.0)),
        use_bn=bool(model_cfg.get("use_bn", False)),
    )
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32).eval()

    # checkpoints
    ckpts = discover_checkpoints(logdir, args.max_checkpoints)
    print(f"Found {len(ckpts)} checkpoints.")
    print("First/last:", ckpts[0], ckpts[-1])

    # init packed for drift
    init_ep, init_path = ckpts[0]
    load_checkpoint_into(model, init_path, device)
    init_train = eval_split(model, train_loader, device, width, want_edges=True, want_store_A=True)
    init_test = eval_split(model, test_loader, device, width, want_edges=False, want_store_A=False)

    packed0_train = init_train["packed"]
    packed0_test = init_test["packed"]

    # time series arrays
    epochs = []
    A_train = []
    A_test = []
    n_codes_tr = []
    n_codes_te = []
    perplex_tr = []
    perplex_te = []
    purity_tr = []
    purity_te = []
    mi_tr = []
    mi_te = []
    pair_h_tr = []
    pair_h_te = []
    drift_tr = []
    drift_te = []
    within_tr = []
    between_tr = []
    dead_mat = []
    zero12 = []
    zero23 = []
    spe12 = []
    spe23 = []
    mass12 = []
    mass23 = []

    # store final for G/H
    final_train_store = None
    final_model_state = None

    rng_pairs = np.random.default_rng(123)

    for ep, path in ckpts:
        load_checkpoint_into(model, path, device)

        tr = eval_split(model, train_loader, device, width, want_edges=True, want_store_A=(ep == init_ep))
        te = eval_split(model, test_loader, device, width, want_edges=False, want_store_A=False)

        # NOTE: for G/H we want init and final A's; init already stored, so store final later
        tr_storeA = eval_split(model, train_loader, device, width, want_edges=True, want_store_A=True) if (ep == ckpts[-1][0]) else None
        if tr_storeA is not None:
            final_train_store = tr_storeA
            final_model_state = path

        epochs.append(ep)
        A_train.append(tr["acc"])
        A_test.append(te["acc"])

        # B/C code stats
        nc, px, pur, mi = code_stats(tr["code_hash"], tr["y"], n_labels=p)
        n_codes_tr.append(nc); perplex_tr.append(px); purity_tr.append(pur); mi_tr.append(mi)

        nc, px, pur, mi = code_stats(te["code_hash"], te["y"], n_labels=p)
        n_codes_te.append(nc); perplex_te.append(px); purity_te.append(pur); mi_te.append(mi)

        # D: hamming geometry
        Ntr = tr["y"].shape[0]
        Nte = te["y"].shape[0]
        i, j = sample_pairs(rng_pairs, Ntr, args.pairs)
        pair_h_tr.append(float(hamming_from_packed(tr["packed"][i], tr["packed"][j]).mean()))
        i, j = sample_pairs(rng_pairs, Nte, args.pairs)
        pair_h_te.append(float(hamming_from_packed(te["packed"][i], te["packed"][j]).mean()))

        drift_tr.append(float(hamming_from_packed(tr["packed"], packed0_train).mean()))
        drift_te.append(float(hamming_from_packed(te["packed"], packed0_test).mean()))

        iw, jw, ib, jb = sample_within_between(rng_pairs, tr["y"], args.within_pairs)
        within_tr.append(float(hamming_from_packed(tr["packed"][iw], tr["packed"][jw]).mean()) if iw.size else float("nan"))
        between_tr.append(float(hamming_from_packed(tr["packed"][ib], tr["packed"][jb]).mean()) if ib.size else float("nan"))

        # E
        dead_mat.append(tr["dead_fracs"])
        zero12.append(tr["zero_edge_12"])
        zero23.append(tr["zero_edge_23"])

        # F: support-weight alignment
        S12 = tr["S12"].astype(np.float64)  # (W,W) with (i,j)
        S23 = tr["S23"].astype(np.float64)

        # weights: hidden[1] is (W,W) out=j,in=i => transpose to (i,j)
        W12_abs = np.abs(model.hidden[1].weight.detach().cpu().numpy().T).astype(np.float64)
        W23_abs = np.abs(model.hidden[2].weight.detach().cpu().numpy().T).astype(np.float64)

        spe12.append(rank_spearman(S12, W12_abs))
        spe23.append(rank_spearman(S23, W23_abs))

        def top_mass(S, W, frac):
            s = S.reshape(-1)
            w = W.reshape(-1)
            k = max(1, int(frac * s.size))
            idx = np.argpartition(s, -k)[-k:]
            return float(w[idx].sum() / max(w.sum(), 1e-12))

        mass12.append(top_mass(S12, W12_abs, args.top_support_frac))
        mass23.append(top_mass(S23, W23_abs, args.top_support_frac))

    # to numpy
    epochs = np.array(epochs, dtype=np.int64)
    train_acc = np.array(A_train, dtype=np.float64)
    test_acc = np.array(A_test, dtype=np.float64)

    n_codes_tr = np.array(n_codes_tr); n_codes_te = np.array(n_codes_te)
    perplex_tr = np.array(perplex_tr); perplex_te = np.array(perplex_te)
    purity_tr = np.array(purity_tr); purity_te = np.array(purity_te)
    mi_tr = np.array(mi_tr); mi_te = np.array(mi_te)

    pair_h_tr = np.array(pair_h_tr); pair_h_te = np.array(pair_h_te)
    drift_tr = np.array(drift_tr); drift_te = np.array(drift_te)
    within_tr = np.array(within_tr); between_tr = np.array(between_tr)

    dead_mat = np.vstack(dead_mat)
    zero12 = np.array(zero12); zero23 = np.array(zero23)
    spe12 = np.array(spe12); spe23 = np.array(spe23)
    mass12 = np.array(mass12); mass23 = np.array(mass23)

    # ---------------- plots A..F ----------------
    plt.figure(figsize=(10,5))
    plt.title("A) Accuracy")
    plt.plot(epochs, train_acc, label="train")
    plt.plot(epochs, test_acc, label="test")
    plt.xlabel("epoch"); plt.ylabel("acc"); plt.legend(); plt.tight_layout()
    plt.savefig(outdir / "A_accuracy.png"); plt.close()

    plt.figure(figsize=(10,5))
    plt.title("B) Code diversity")
    plt.plot(epochs, n_codes_tr, label="#codes train")
    plt.plot(epochs, n_codes_te, label="#codes test")
    plt.plot(epochs, perplex_tr, label="perplex train")
    plt.plot(epochs, perplex_te, label="perplex test")
    plt.xlabel("epoch"); plt.legend(); plt.tight_layout()
    plt.savefig(outdir / "B_code_diversity.png"); plt.close()

    plt.figure(figsize=(10,5))
    plt.title("C) Code↔label alignment")
    ax1 = plt.gca()
    ax1.plot(epochs, purity_tr, label="purity train")
    ax1.plot(epochs, purity_te, label="purity test")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("purity")
    ax2 = ax1.twinx()
    ax2.plot(epochs, mi_tr, "--", label="MI train (bits)")
    ax2.plot(epochs, mi_te, "--", label="MI test (bits)")
    ax2.set_ylabel("MI (bits)")
    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(l1+l2, lab1+lab2, loc="best")
    plt.tight_layout()
    plt.savefig(outdir / "C_code_label_alignment.png"); plt.close()

    plt.figure(figsize=(10,5))
    plt.title("D) Routing geometry")
    plt.plot(epochs, pair_h_tr, label="pairwise hamming train")
    plt.plot(epochs, pair_h_te, label="pairwise hamming test")
    plt.plot(epochs, drift_tr, "--", label="drift vs init train")
    plt.plot(epochs, drift_te, "--", label="drift vs init test")
    plt.plot(epochs, within_tr, ":", label="within-class hamming (train)")
    plt.plot(epochs, between_tr, ":", label="between-class hamming (train)")
    plt.xlabel("epoch"); plt.ylabel("bits"); plt.legend(); plt.tight_layout()
    plt.savefig(outdir / "D_routing_geometry.png"); plt.close()

    plt.figure(figsize=(10,5))
    plt.title("E) Inactivity / pruning")
    plt.plot(epochs, dead_mat[:,0], label="dead frac L1")
    plt.plot(epochs, dead_mat[:,1], label="dead frac L2")
    plt.plot(epochs, dead_mat[:,2], label="dead frac L3")
    plt.plot(epochs, zero12, "--", label="zero-support edges 1→2")
    plt.plot(epochs, zero23, "--", label="zero-support edges 2→3")
    plt.xlabel("epoch"); plt.ylabel("fraction"); plt.legend(); plt.tight_layout()
    plt.savefig(outdir / "E_pruning_inactivity.png"); plt.close()

    plt.figure(figsize=(10,5))
    plt.title("F) Support↔weight alignment (train)")
    ax1 = plt.gca()
    ax1.plot(epochs, spe12, label="Spearman(support,|w2|)")
    ax1.plot(epochs, spe23, label="Spearman(support,|w3|)")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("Spearman")
    ax2 = ax1.twinx()
    ax2.plot(epochs, mass12, "--", label="mass top-support (w2)")
    ax2.plot(epochs, mass23, "--", label="mass top-support (w3)")
    ax2.set_ylabel("mass fraction")
    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(l1+l2, lab1+lab2, loc="best")
    plt.tight_layout()
    plt.savefig(outdir / "F_support_weight_alignment.png"); plt.close()

    # ---------------- G/H (init vs final label-aware edge tests) ----------------
    if final_train_store is None:
        print("[warn] Could not store final A-matrices; skipping G/H.")
    else:
        A1_0, A2_0, A3_0, y0 = init_train["A1"], init_train["A2"], init_train["A3"], init_train["y"]
        A1_1, A2_1, A3_1, y1 = final_train_store["A1"], final_train_store["A2"], final_train_store["A3"], final_train_store["y"]

        total12_0, dom12_0, domlbl12_0 = edge_label_dominance(A1_0, A2_0, y0, n_labels=p)
        total23_0, dom23_0, domlbl23_0 = edge_label_dominance(A2_0, A3_0, y0, n_labels=p)

        total12_1, dom12_1, domlbl12_1 = edge_label_dominance(A1_1, A2_1, y1, n_labels=p)
        total23_1, dom23_1, domlbl23_1 = edge_label_dominance(A2_1, A3_1, y1, n_labels=p)

        def retention_curve(dom0, lbl0, lbl1, total0, ks):
            ret=[]; cnt=[]
            for k in ks:
                m = (dom0 >= k) & (total0 > 0)
                cnt.append(int(m.sum()))
                ret.append(float((lbl1[m] == lbl0[m]).mean()) if m.any() else float("nan"))
            return np.array(ret), np.array(cnt)

        ks = np.array([1,2,5,10,20,40,80,160], dtype=np.int32)
        ret12, cnt12 = retention_curve(dom12_0, domlbl12_0, domlbl12_1, total12_0, ks)
        ret23, cnt23 = retention_curve(dom23_0, domlbl23_0, domlbl23_1, total23_0, ks)

        plt.figure(figsize=(10,6))
        plt.title("G) Dominant-label retention vs seed size (edges, train)")
        ax1 = plt.gca()
        ax1.plot(ks, ret12, marker="o", label="1→2 retention")
        ax1.plot(ks, ret23, marker="o", label="2→3 retention")
        ax1.set_xlabel("k (init dominant support threshold)")
        ax1.set_ylabel("P(dom_label(t1)=dom_label(t0))")
        ax1.legend(loc="upper left")
        ax2 = ax1.twinx()
        ax2.plot(ks, cnt12, "--", label="#edges 1→2")
        ax2.plot(ks, cnt23, "--", label="#edges 2→3")
        ax2.set_ylabel("count")
        ax2.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(outdir / "G_edge_retention.png"); plt.close()

        same12_1 = sameclass_support_at_t1(A1_1, A2_1, y1, p, domlbl12_0)
        same23_1 = sameclass_support_at_t1(A2_1, A3_1, y1, p, domlbl23_0)

        for name, s0, s1 in [("w2", dom12_0, same12_1), ("w3", dom23_0, same23_1)]:
            centers, mean, p10, p90 = binned_quantile_transfer(s0, s1, bins=20)
            plt.figure(figsize=(10,6))
            plt.title(f"G) Same-class support transfer ({name}, train)")
            if centers.size:
                plt.plot(centers, mean, label="mean")
                plt.fill_between(centers, p10, p90, alpha=0.2, label="10/90")
                plt.legend()
                plt.xlabel("init dominant support (binned)")
                plt.ylabel("final support in same init class")
            else:
                plt.text(0.5,0.5,"Not enough data", ha="center", va="center")
            plt.tight_layout()
            plt.savefig(outdir / f"G_sameclass_transfer_{name}.png"); plt.close()

        # H: init purity vs later gradients (measured at final checkpoint)
        load_checkpoint_into(model, final_model_state, device)
        grad_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
        g2, g3 = mean_abs_grads(model, grad_loader, device, max_batches=args.grad_batches)

        def plot_purity_vs_grad(dom0, total0, grad_abs, name):
            if grad_abs is None:
                return
            purity = (dom0.astype(np.float64) / np.maximum(total0.astype(np.float64), 1.0))
            # grad_abs is (Wnext,Wprev) -> transpose to (Wprev,Wnext)
            g = grad_abs.T.astype(np.float64)
            sp = rank_spearman(purity, g)
            centers, mean, p10, p90 = binned_quantile_transfer(purity, g, bins=10)
            plt.figure(figsize=(10,6))
            plt.title(f"H) Init purity vs final |grad| ({name}, train)  Spearman={sp:.3f}")
            if centers.size:
                plt.plot(centers, mean, label="mean |grad|")
                plt.fill_between(centers, p10, p90, alpha=0.2, label="10/90")
                plt.legend()
            plt.xlabel("init purity = dom_support / total_support")
            plt.ylabel("final mean |grad|")
            plt.tight_layout()
            plt.savefig(outdir / f"H_init_purity_vs_grad_{name}.png"); plt.close()

        plot_purity_vs_grad(dom12_0, total12_0, g2, "w2")
        plot_purity_vs_grad(dom23_0, total23_0, g3, "w3")

    # save npz
    np.savez(
        outdir / "metrics_A_to_H.npz",
        epochs=epochs,
        train_acc=train_acc,
        test_acc=test_acc,
        n_codes_train=n_codes_tr,
        n_codes_test=n_codes_te,
        perplex_train=perplex_tr,
        perplex_test=perplex_te,
        purity_train=purity_tr,
        purity_test=purity_te,
        mi_train=mi_tr,
        mi_test=mi_te,
        pair_hamm_train=pair_h_tr,
        pair_hamm_test=pair_h_te,
        drift_train=drift_tr,
        drift_test=drift_te,
        within_hamm_train=within_tr,
        between_hamm_train=between_tr,
        dead_fracs=dead_mat,
        zero_edge_frac_12=zero12,
        zero_edge_frac_23=zero23,
        spearman_12=spe12,
        spearman_23=spe23,
        mass_top_12=mass12,
        mass_top_23=mass23,
        meta=json.dumps({"p": p, "train_fraction": train_fraction, "split_seed": split_seed, "width": width}),
    )

    print(f"Done. Wrote outputs to: {outdir}")


if __name__ == "__main__":
    main()
