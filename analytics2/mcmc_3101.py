#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
bundle_mcmc_sa.py

Degree-preserving MCMC/Simulated Annealing over binary gate masks to optimize
"bundle" structure (label-aligned overlap) WITHOUT gradients, then apply a
deterministic sign-consistent intervention at one ReLU layer and refit downstream.

Key guarantees (single intervened layer ℓ):
- Exact row sums preserved (per-sample #active gates)
- Exact column sums preserved (per-neuron usage frequency)
- Deterministic intervention: never turns on negative preactivations
- Preserves per-sample activation magnitude multiset (by top-k scatter)
- Refitting downstream tests causal "routing vs weights" story

Tested dependencies: torch, torchvision, numpy, matplotlib
"""

import os
import json
import time
import math
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision
import torchvision.transforms as T

import matplotlib.pyplot as plt


# ----------------------------
# Utilities
# ----------------------------

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == y).float().mean().item()


# ----------------------------
# Indexed datasets (return idx)
# ----------------------------

class IndexedDataset(Dataset):
    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx: int):
        x, y = self.base[idx]
        return x, y, idx


def make_datasets(root: str, dataset: str):
    if dataset == "mnist":
        tfm = T.Compose([T.ToTensor()])
        train_base = torchvision.datasets.MNIST(root, train=True, download=True, transform=tfm)
        test_base  = torchvision.datasets.MNIST(root, train=False, download=True, transform=tfm)
        in_dim = 28 * 28
        n_classes = 10
        return train_base, test_base, in_dim, n_classes

    if dataset == "svhn":
        tfm = T.Compose([T.ToTensor()])
        train_base = torchvision.datasets.SVHN(root, split="train", download=True, transform=tfm)
        test_base  = torchvision.datasets.SVHN(root, split="test", download=True, transform=tfm)
        in_dim = 32 * 32 * 3
        n_classes = 10
        return train_base, test_base, in_dim, n_classes

    raise ValueError(f"Unknown dataset: {dataset}")


def collate_flatten(batch):
    # batch: list of (x,y,idx) where x is CHW tensor
    xs, ys, idxs = zip(*batch)
    x = torch.stack(xs, dim=0)
    x = x.view(x.size(0), -1)  # flatten
    y = torch.tensor(ys, dtype=torch.long)
    idx = torch.tensor(idxs, dtype=torch.long)
    return x, y, idx


# ----------------------------
# MLP model with access to layer activations
# ----------------------------

class MLP(nn.Module):
    def __init__(self, in_dim: int, width: int, depth: int, n_classes: int):
        super().__init__()
        assert depth >= 1
        self.in_dim = in_dim
        self.width = width
        self.depth = depth
        self.n_classes = n_classes

        self.fcs = nn.ModuleList()
        self.fcs.append(nn.Linear(in_dim, width))
        for _ in range(depth - 1):
            self.fcs.append(nn.Linear(width, width))
        self.head = nn.Linear(width, n_classes)

    def forward(self, x: torch.Tensor, return_h: bool = False):
        hs = []
        for fc in self.fcs:
            z = fc(x)
            h = F.relu(z)
            hs.append(h)
            x = h
        logits = self.head(x)
        if return_h:
            return logits, hs
        return logits


# ----------------------------
# Training / evaluation
# ----------------------------

@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: str) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x, y, _idx in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction="sum").item()
        acc = (logits.argmax(dim=1) == y).float().sum().item()
        total_loss += loss
        total_acc += acc
        n += y.numel()
    return {"loss": total_loss / n, "acc": total_acc / n}


def train_model(model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
                device: str, epochs: int, lr: float, wd: float,
                outdir: str, log_every: int = 1) -> Dict[str, Dict[str, float]]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    for ep in range(1, epochs + 1):
        model.train()
        for x, y, _idx in train_loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

        if ep % log_every == 0:
            tr = eval_model(model, train_loader, device)
            te = eval_model(model, test_loader, device)
            print(f"[train] ep {ep:4d}/{epochs}  train acc {tr['acc']:.4f}  test acc {te['acc']:.4f}")

    tr = eval_model(model, train_loader, device)
    te = eval_model(model, test_loader, device)
    ensure_dir(outdir)
    torch.save(model.state_dict(), os.path.join(outdir, "baseline.pt"))
    return {"train": tr, "test": te}


# ----------------------------
# Gate extraction (baseline mask)
# ----------------------------

@torch.no_grad()
def extract_layer_gates(model: MLP, loader: DataLoader, device: str, layer: int,
                        n_total: int, d: int, out_path_mask: str, out_path_labels: str) -> Dict:
    """
    Extract G (N x d) for a specific layer (1..depth), where G_ij = 1[h_ij > 0].
    Writes mask as uint8 memmap and labels as int64 .npy
    """
    assert 1 <= layer <= model.depth
    model.eval()

    mask_mm = np.memmap(out_path_mask, mode="w+", dtype=np.uint8, shape=(n_total, d))
    labels = np.zeros((n_total,), dtype=np.int64)

    filled = 0
    for x, y, idx in loader:
        x = x.to(device)
        logits, hs = model(x, return_h=True)
        h = hs[layer - 1].detach().cpu().numpy()  # (B, d)
        g = (h > 0).astype(np.uint8)

        idx_np = idx.numpy()
        mask_mm[idx_np, :] = g
        labels[idx_np] = y.numpy()
        filled += x.size(0)

    mask_mm.flush()
    np.save(out_path_labels, labels)
    return {"filled": filled, "mask_path": out_path_mask, "labels_path": out_path_labels}


def build_active_padded(mask_mm: np.memmap) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Build:
      k[i] = row sum
      active_pad[i, :k[i]] = indices of ones
    """
    N, d = mask_mm.shape
    k = mask_mm.sum(axis=1).astype(np.int16)
    kmax = int(k.max())
    active_pad = np.full((N, kmax), fill_value=-1, dtype=np.int16)
    for i in range(N):
        cols = np.flatnonzero(mask_mm[i])
        active_pad[i, :cols.size] = cols.astype(np.int16)
    return active_pad, k, kmax


# ----------------------------
# Bundle-sensitive mask metrics
# ----------------------------

def _center_gram(K: torch.Tensor) -> torch.Tensor:
    # K: (n,n)
    mean_row = K.mean(dim=1, keepdim=True)
    mean_col = K.mean(dim=0, keepdim=True)
    mean_all = K.mean()
    return K - mean_row - mean_col + mean_all


@torch.no_grad()
def mask_metrics(mask_uint8: np.ndarray,
                 labels: np.ndarray,
                 idx: np.ndarray,
                 device: str,
                 eps: float = 1e-12) -> Dict[str, float]:
    """
    Compute metrics on subset idx:
      - cka: centered CKA between gate kernel and label kernel
      - eigenmass: trace fraction in class-indicator subspace (uncentered K)
      - block: within/between similarity ratio
      - effrank: effective rank of K (uncentered)
    """
    y = labels[idx]
    n = idx.size
    d = mask_uint8.shape[1]

    G = torch.from_numpy(mask_uint8[idx].astype(np.float32)).to(device)  # (n,d)
    K = (G @ G.t()) / float(d)  # (n,n), uncentered gate kernel

    # Label kernel
    classes = int(np.max(labels) + 1)
    Y = torch.zeros((n, classes), device=device, dtype=torch.float32)
    Y[torch.arange(n, device=device), torch.from_numpy(y).to(device)] = 1.0
    L = Y @ Y.t()

    # CKA (centered)
    Kc = _center_gram(K)
    Lc = _center_gram(L)

    hsic_KL = (Kc * Lc).sum()
    hsic_KK = (Kc * Kc).sum()
    hsic_LL = (Lc * Lc).sum()
    cka = (hsic_KL / (torch.sqrt(hsic_KK * hsic_LL) + eps)).item()

    # Eigenmass in span of class indicators
    # Build orthonormal basis Q for centered class indicators
    C0 = Y - Y.mean(dim=0, keepdim=True)
    # QR gives Q with rank <= classes-1 typically
    Q, _ = torch.linalg.qr(C0, mode="reduced")  # (n,r)
    trK = torch.trace(K) + eps
    proj = torch.trace(Q.t() @ K @ Q)
    eigenmass = (proj / trK).item()

    # Blockiness: within / between (exclude diagonal)
    y_t = torch.from_numpy(y).to(device)
    eq = (y_t.view(-1, 1) == y_t.view(1, -1))
    eye = torch.eye(n, device=device, dtype=torch.bool)
    within = K[eq & (~eye)].mean()
    between = K[(~eq)].mean()
    block = (within / (between + eps)).item()

    # Effective rank
    # Symmetrize for numerical stability
    Ks = 0.5 * (K + K.t())
    evals = torch.linalg.eigvalsh(Ks).clamp(min=0)
    s = evals.sum() + eps
    p = evals / s
    entropy = -(p * (p + eps).log()).sum()
    effrank = torch.exp(entropy).item()

    return {"cka": cka, "eigenmass": eigenmass, "block": block, "effrank": effrank}


# ----------------------------
# Degree-preserving swaps (double-edge swaps)
# ----------------------------

@dataclass
class SwapMove:
    i1: int
    p1: int
    a: int
    b: int
    i2: int
    p2: int

def try_double_edge_swap(mask_mm: np.ndarray,
                         active_pad: np.ndarray,
                         k: np.ndarray,
                         rng: np.random.Generator,
                         row_pool: np.ndarray,
                         max_tries: int = 50) -> Optional[SwapMove]:
    """
    Propose and APPLY one valid double-edge swap, preserving row and col degrees.

    We store active sets per row in active_pad (ragged via k[i]).
    Move picks:
      row i1, pos p1 -> column a (active)
      row i2, pos p2 -> column b (active)
    Requires b not active in i1 and a not active in i2, then swaps edges:
      (i1,a)=1,(i2,b)=1,(i1,b)=0,(i2,a)=0 -> (i1,b)=1,(i2,a)=1,(i1,a)=0,(i2,b)=0
    """
    N, d = mask_mm.shape
    for _ in range(max_tries):
        i1 = int(rng.choice(row_pool))
        i2 = int(rng.choice(row_pool))
        if i1 == i2:
            continue
        k1 = int(k[i1]); k2 = int(k[i2])
        if k1 == 0 or k2 == 0:
            continue
        p1 = int(rng.integers(0, k1))
        p2 = int(rng.integers(0, k2))
        a = int(active_pad[i1, p1])
        b = int(active_pad[i2, p2])
        if a == b or a < 0 or b < 0:
            continue
        # check non-edges
        if mask_mm[i1, b] != 0:
            continue
        if mask_mm[i2, a] != 0:
            continue

        # apply swap in mask
        mask_mm[i1, a] = 0
        mask_mm[i2, b] = 0
        mask_mm[i1, b] = 1
        mask_mm[i2, a] = 1

        # update active lists by replacement (positions known)
        active_pad[i1, p1] = b
        active_pad[i2, p2] = a

        return SwapMove(i1=i1, p1=p1, a=a, b=b, i2=i2, p2=p2)
    return None


def undo_swap(mask_mm: np.ndarray, active_pad: np.ndarray, move: SwapMove):
    # reverse the applied swap
    i1, p1, a, b, i2, p2 = move.i1, move.p1, move.a, move.b, move.i2, move.p2

    mask_mm[i1, b] = 0
    mask_mm[i2, a] = 0
    mask_mm[i1, a] = 1
    mask_mm[i2, b] = 1

    active_pad[i1, p1] = a
    active_pad[i2, p2] = b


def edge_overlap(mask_a: np.ndarray, mask_b: np.ndarray, idx: Optional[np.ndarray] = None) -> float:
    """
    Overlap = |E_a ∩ E_b| / |E_b|
    (fraction of baseline 1-edges retained)
    """
    if idx is not None:
        A = mask_a[idx]
        B = mask_b[idx]
    else:
        A = mask_a
        B = mask_b
    inter = np.logical_and(A != 0, B != 0).sum()
    denom = (B != 0).sum()
    return float(inter) / float(max(1, denom))


# ----------------------------
# SA / MCMC runner
# ----------------------------

@dataclass
class SAConfig:
    steps: int
    T0: float
    T1: float
    alpha: float
    beta: float
    gamma: float
    score_subset: int
    eval_subset: int
    max_tries: int
    log_every: int

def temp_schedule(t: int, steps: int, T0: float, T1: float) -> float:
    if steps <= 1:
        return T1
    # geometric
    r = t / (steps - 1)
    return T0 * ((T1 / T0) ** r)


def stratified_subset(labels: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    classes = int(labels.max() + 1)
    per = max(1, n // classes)
    idxs = []
    for c in range(classes):
        where = np.flatnonzero(labels == c)
        if where.size == 0:
            continue
        take = min(per, where.size)
        idxs.append(rng.choice(where, size=take, replace=False))
    idx = np.concatenate(idxs, axis=0)
    if idx.size < n:
        rest = rng.choice(np.arange(labels.size), size=n - idx.size, replace=False)
        idx = np.concatenate([idx, rest], axis=0)
    rng.shuffle(idx)
    return idx[:n]


def run_sa(mask_mm: np.ndarray,
           active_pad: np.ndarray,
           k: np.ndarray,
           labels: np.ndarray,
           device: str,
           rng: np.random.Generator,
           sa: SAConfig,
           outdir: str,
           baseline_mask: np.ndarray,
           row_pool: np.ndarray,
           n_train: int) -> Dict:
    """
    Simulated annealing in mask space (degree-preserving swaps) to maximize J(G).
    Only modifies rows in row_pool (typically train rows only).
    """
    ensure_dir(outdir)

    # Sample from TRAIN rows only for scoring/evaluation
    train_labels = labels[:n_train]
    score_idx = stratified_subset(train_labels, min(sa.score_subset, n_train), rng)
    eval_idx  = stratified_subset(train_labels, min(sa.eval_subset, n_train), rng)

    # initial metrics (on train rows only, where rewiring will happen)
    m0s = mask_metrics(mask_mm, labels, score_idx, device=device)
    m0e = mask_metrics(mask_mm, labels, eval_idx,  device=device)

    def J(m: Dict[str, float]) -> float:
        # log(block) so "noisy block" doesn't dominate
        return sa.alpha * m["cka"] + sa.beta * m["eigenmass"] + sa.gamma * math.log(max(1e-12, m["block"]))

    J_cur = J(m0s)
    best = {"J_eval": J(m0e), "mask_snapshot_step": 0, "metrics_eval": m0e}
    # store best mask snapshot
    best_mask_path = os.path.join(outdir, "best_mask.npy")
    np.save(best_mask_path, np.array(mask_mm, copy=True, dtype=np.uint8))

    trace = {
        "step": [],
        "T": [],
        "J_score": [],
        "cka_score": [],
        "eigenmass_score": [],
        "block_score": [],
        "acc_rate": [],
        "overlap": [],
        "J_eval": [],
        "cka_eval": [],
        "eigenmass_eval": [],
        "block_eval": [],
    }

    accepted = 0
    attempted = 0
    t0 = time.time()

    for t in range(sa.steps):
        T = temp_schedule(t, sa.steps, sa.T0, sa.T1)
        attempted += 1
        move = try_double_edge_swap(mask_mm, active_pad, k, rng, row_pool=row_pool, max_tries=sa.max_tries)
        if move is None:
            # couldn't find a legal swap quickly
            continue

        # compute score on subset (cheap)
        ms = mask_metrics(mask_mm, labels, score_idx, device=device)
        J_new = J(ms)
        dJ = J_new - J_cur

        accept = (dJ >= 0) or (rng.random() < math.exp(dJ / max(1e-12, T)))
        if accept:
            accepted += 1
            J_cur = J_new
        else:
            # revert
            undo_swap(mask_mm, active_pad, move)

        if (t + 1) % sa.log_every == 0:
            acc_rate = accepted / max(1, attempted)
            ov = edge_overlap(mask_mm, baseline_mask, idx=eval_idx)

            me = mask_metrics(mask_mm, labels, eval_idx, device=device)
            Je = J(me)

            trace["step"].append(t + 1)
            trace["T"].append(T)
            trace["J_score"].append(J_cur)
            trace["cka_score"].append(ms["cka"])
            trace["eigenmass_score"].append(ms["eigenmass"])
            trace["block_score"].append(ms["block"])
            trace["acc_rate"].append(acc_rate)
            trace["overlap"].append(ov)
            trace["J_eval"].append(Je)
            trace["cka_eval"].append(me["cka"])
            trace["eigenmass_eval"].append(me["eigenmass"])
            trace["block_eval"].append(me["block"])

            if Je > best["J_eval"]:
                best = {"J_eval": Je, "mask_snapshot_step": t + 1, "metrics_eval": me}
                np.save(best_mask_path, np.array(mask_mm, copy=True, dtype=np.uint8))

            dt = time.time() - t0
            print(f"[SA] step {t+1:6d}/{sa.steps}  T {T:.4g}  acc_rate {acc_rate:.3f}  "
                  f"J_eval {Je:.4f}  overlap {ov:.3f}  time {dt:.1f}s")

    # Save trace
    with open(os.path.join(outdir, "sa_trace.json"), "w") as f:
        json.dump(trace, f, indent=2)

    with open(os.path.join(outdir, "sa_best.json"), "w") as f:
        json.dump(best, f, indent=2)

    # plots
    plot_sa_trace(trace, outdir)

    return {
        "best_mask_path": best_mask_path,
        "best": best,
        "trace_path": os.path.join(outdir, "sa_trace.json"),
    }


def plot_sa_trace(trace: Dict, outdir: str):
    steps = np.array(trace["step"])
    if steps.size == 0:
        return

    def _plot(ykey: str, title: str, fname: str):
        y = np.array(trace[ykey], dtype=np.float64)
        plt.figure()
        plt.plot(steps, y)
        plt.xlabel("SA step")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, fname), dpi=160)
        plt.close()

    _plot("J_eval", "Objective J (eval subset)", "sa_J_eval.png")
    _plot("overlap", "Edge overlap with baseline (eval subset)", "sa_overlap.png")
    _plot("acc_rate", "Acceptance rate", "sa_accept.png")
    _plot("cka_eval", "CKA with labels (eval subset)", "sa_cka_eval.png")
    _plot("eigenmass_eval", "Eigenmass in class subspace (eval subset)", "sa_eigenmass_eval.png")
    _plot("block_eval", "Blockiness (eval subset)", "sa_block_eval.png")


# ----------------------------
# Deterministic sign-consistent intervention wrapper
# ----------------------------

class IntervenedMLP(nn.Module):
    """
    Wraps an MLP and intervenes at layer `layer` (1..depth) using a fixed rewired mask.

    For each sample i:
      k_i = baseline #positives at that layer (row sum)
      new_active indices = active_pad[i, :k_i] (precomputed, deterministic)
      h = ReLU(z)
      v = topk(h, kmax) values; keep first k_i (others zero)
      scatter v[:k_i] onto new_active

    This preserves:
      - exact k_i nonzeros
      - exact multiset of magnitudes (top-k_i of h, which equals the positives if k_i matches)
      - sign-consistency (all values >= 0)
    """
    def __init__(self, base: MLP, layer: int,
                 active_pad_all: np.ndarray, k_all: np.ndarray, kmax: int,
                 device: str):
        super().__init__()
        self.base = base
        self.layer = layer
        self.device = device

        # store routing tensors on CPU; fetch per-batch
        self.active_pad_all = torch.from_numpy(active_pad_all.astype(np.int16))  # (N,kmax), CPU
        self.k_all = torch.from_numpy(k_all.astype(np.int16))                    # (N,), CPU
        self.kmax = int(kmax)

    def forward(self, x: torch.Tensor, idx: torch.Tensor):
        # x: (B,in_dim) on device
        # idx: (B,) on device or CPU
        if idx.is_cuda:
            idx_cpu = idx.detach().cpu()
        else:
            idx_cpu = idx

        # gather routing for this batch
        active_pad = self.active_pad_all.index_select(0, idx_cpu)  # CPU
        k = self.k_all.index_select(0, idx_cpu)                    # CPU
        active_pad = active_pad.to(x.device, non_blocking=True).long()  # (B,kmax)
        k = k.to(x.device, non_blocking=True).long()                    # (B,)

        h = x
        for li, fc in enumerate(self.base.fcs, start=1):
            z = fc(h)
            h = F.relu(z)

            if li == self.layer:
                # topk values (deterministic)
                # Note: torch.topk sorts descending
                topv, _ = torch.topk(h, k=self.kmax, dim=1, largest=True, sorted=True)  # (B,kmax)

                # mask beyond k_i
                ar = torch.arange(self.kmax, device=h.device).view(1, -1)
                valid = (ar < k.view(-1, 1)).float()  # (B,kmax)
                vals = topv * valid

                # avoid out-of-range indices: set invalid to 0
                active_safe = active_pad.clone()
                active_safe[ar >= k.view(-1, 1)] = 0

                # scatter
                h_new = torch.zeros_like(h)
                h_new.scatter_(1, active_safe, vals)
                h = h_new

        logits = self.base.head(h)
        return logits


# ----------------------------
# Refit downstream weights (trainability control)
# ----------------------------

def set_trainable(model: MLP, layer: int, mode: str):
    """
    mode:
      - "head": train only final classifier head
      - "downstream": train layers > layer plus head
      - "full": train everything (NOTE: upstream changes may make k_i mismatch; use with care)
    """
    for p in model.parameters():
        p.requires_grad_(False)

    if mode == "head":
        for p in model.head.parameters():
            p.requires_grad_(True)
        return

    if mode == "downstream":
        # layers are 1..depth
        for li in range(layer + 1, model.depth + 1):
            for p in model.fcs[li - 1].parameters():
                p.requires_grad_(True)
        for p in model.head.parameters():
            p.requires_grad_(True)
        return

    if mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        return

    raise ValueError(f"Unknown refit mode: {mode}")


def refit_with_fixed_routing(base_model: MLP,
                             layer: int,
                             active_pad_all: np.ndarray,
                             k_all: np.ndarray,
                             kmax: int,
                             train_loader: DataLoader,
                             test_loader: DataLoader,
                             device: str,
                             epochs: int,
                             lr: float,
                             wd: float,
                             mode: str,
                             log_every: int = 5) -> Dict[str, Dict[str, float]]:
    """
    Refits base_model parameters according to mode, while routing is fixed by IntervenedMLP wrapper.
    """
    base_model.to(device)
    set_trainable(base_model, layer=layer, mode=mode)
    opt = torch.optim.AdamW([p for p in base_model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)

    wrapped = IntervenedMLP(base_model, layer=layer,
                            active_pad_all=active_pad_all, k_all=k_all, kmax=kmax,
                            device=device).to(device)

    for ep in range(1, epochs + 1):
        wrapped.train()
        for x, y, idx in train_loader:
            x = x.to(device)
            y = y.to(device)
            idx = idx.to(device)

            opt.zero_grad(set_to_none=True)
            logits = wrapped(x, idx)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

        if ep % log_every == 0:
            tr = eval_wrapped(wrapped, train_loader, device)
            te = eval_wrapped(wrapped, test_loader, device)
            print(f"[refit:{mode}] ep {ep:4d}/{epochs}  train acc {tr['acc']:.4f}  test acc {te['acc']:.4f}")

    tr = eval_wrapped(wrapped, train_loader, device)
    te = eval_wrapped(wrapped, test_loader, device)
    return {"train": tr, "test": te}


@torch.no_grad()
def eval_wrapped(wrapped: IntervenedMLP, loader: DataLoader, device: str) -> Dict[str, float]:
    wrapped.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x, y, idx in loader:
        x = x.to(device)
        y = y.to(device)
        idx = idx.to(device)
        logits = wrapped(x, idx)
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        total_acc += (logits.argmax(dim=1) == y).float().sum().item()
        n += y.numel()
    return {"loss": total_loss / n, "acc": total_acc / n}


# ----------------------------
# Main
# ----------------------------

def main():
    """
    Bundle-causal experiment with proper train-test routing separation.
    
    KEY FIX FOR CAUSAL INTERPRETATION:
    - Extract baseline gates from BOTH train and test using baseline model
    - Run SA/MCMC to rewire ONLY train routing masks (test stays at baseline)
    - During intervention:
        * Train samples use rewired routing (testing "what if bundles changed")
        * Test samples use baseline routing (deterministic from their own ReLU gates)
    - This prevents catastrophic train-test mismatch where test gets wrong routing keys
    - Enables valid test of: "does bundle structure (train routing) affect generalization?"
    
    Without this fix, test would use rewired train masks → wrong routing → memorization artifact.
    """
    ap = argparse.ArgumentParser()

    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_bundle_sa")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)

    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    ap.add_argument("--layer", type=int, default=3, help="intervene layer ℓ (1..depth)")

    # SA/MCMC params
    ap.add_argument("--sa_steps", type=int, default=50000)
    ap.add_argument("--T0", type=float, default=0.05)
    ap.add_argument("--T1", type=float, default=0.001)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--score_subset", type=int, default=512)
    ap.add_argument("--eval_subset", type=int, default=2000)
    ap.add_argument("--swap_max_tries", type=int, default=50)
    ap.add_argument("--sa_log_every", type=int, default=200)

    # refit
    ap.add_argument("--refit_epochs", type=int, default=80)
    ap.add_argument("--refit_lr", type=float, default=1e-3)
    ap.add_argument("--refit_weight_decay", type=float, default=1e-4)
    ap.add_argument("--refit_mode", type=str, default="downstream", choices=["head", "downstream", "full"])

    args = ap.parse_args()
    set_seed(args.seed)
    ensure_dir(args.outdir)

    # Data
    train_base, test_base, in_dim, n_classes = make_datasets(args.root, args.dataset)
    train_ds = IndexedDataset(train_base)
    test_ds  = IndexedDataset(test_base)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, collate_fn=collate_flatten)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=4, pin_memory=True, collate_fn=collate_flatten)

    # Baseline model
    model = MLP(in_dim=in_dim, width=args.width, depth=args.depth, n_classes=n_classes)
    print("Training baseline...")
    baseline_stats = train_model(model, train_loader, test_loader, args.device,
                                 epochs=args.epochs, lr=args.lr, wd=args.weight_decay,
                                 outdir=args.outdir, log_every=1)

    # Extract gates on concatenated train+test for consistency
    print("Extracting baseline gates (concat train+test)...")
    # make concat loader with consistent global indices: train idx 0..Ntr-1, test idx Ntr..Ntr+Nte-1
    Ntr = len(train_base)
    Nte = len(test_base)
    Ntot = Ntr + Nte

    # Build concat datasets that shift test indices
    class ShiftedIndexed(Dataset):
        def __init__(self, base, offset: int):
            self.base = base
            self.offset = offset
        def __len__(self): return len(self.base)
        def __getitem__(self, i):
            x, y = self.base[i]
            return x, y, i + self.offset

    train_shift = ShiftedIndexed(train_base, offset=0)
    test_shift  = ShiftedIndexed(test_base,  offset=Ntr)
    concat = torch.utils.data.ConcatDataset([train_shift, test_shift])
    concat_loader = DataLoader(concat, batch_size=args.batch_size, shuffle=False,
                               num_workers=4, pin_memory=True, collate_fn=collate_flatten)

    mask_path = os.path.join(args.outdir, f"gates_layer{args.layer}.dat")
    lab_path  = os.path.join(args.outdir, f"labels_layer{args.layer}.npy")

    extract_layer_gates(model.to(args.device), concat_loader, args.device, layer=args.layer,
                        n_total=Ntot, d=args.width, out_path_mask=mask_path, out_path_labels=lab_path)

    labels = np.load(lab_path)
    mask_mm = np.memmap(mask_path, mode="r+", dtype=np.uint8, shape=(Ntot, args.width))

    baseline_mask_copy = np.array(mask_mm, copy=True, dtype=np.uint8)

    # Build active padded
    print("Building active-pad representation...")
    active_pad, k, kmax = build_active_padded(mask_mm)
    print(f"Layer {args.layer}: kmax={kmax}, mean k={k.mean():.2f}")

    # SA config
    sa_cfg = SAConfig(
        steps=args.sa_steps,
        T0=args.T0,
        T1=args.T1,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        score_subset=args.score_subset,
        eval_subset=args.eval_subset,
        max_tries=args.swap_max_tries,
        log_every=args.sa_log_every
    )
    rng = np.random.default_rng(args.seed)

    # Row pool: restrict swaps to TRAIN rows only.
    # CRITICAL: Test masks must remain at baseline gates (not rewired) so that:
    #   1. Test routing is deterministic from test inputs (via baseline ReLU gates)
    #   2. We avoid train-test routing mismatch that causes catastrophic memorization
    #   3. The causal story "bundle structure → generalization" becomes testable
    # After SA, we'll use: rewired train routing + baseline test routing for intervention.
    train_rows = np.arange(0, Ntr, dtype=np.int64)

    print("Running SA/MCMC over degree-preserving swaps...")
    sa_out = run_sa(mask_mm=mask_mm,
                    active_pad=active_pad,
                    k=k,
                    labels=labels,
                    device=args.device,
                    rng=rng,
                    sa=sa_cfg,
                    outdir=os.path.join(args.outdir, "sa"),
                    baseline_mask=baseline_mask_copy,
                    row_pool=train_rows,
                    n_train=Ntr)

    best_mask = np.load(sa_out["best_mask_path"]).astype(np.uint8)

    # CRITICAL FIX: Test masks should remain at baseline (not rewired)
    # SA only modifies train rows, but we need to restore test rows to baseline
    # Create intervention mask: rewired train + baseline test
    intervention_mask = np.empty_like(best_mask)
    intervention_mask[:Ntr] = best_mask[:Ntr]  # rewired train routing
    intervention_mask[Ntr:] = baseline_mask_copy[Ntr:]  # baseline test routing (unchanged)

    # For intervention we need active_pad/k built from the intervention mask
    # Train uses rewired routing, test uses baseline routing (deterministic per-example)
    print("Rebuilding active-pad for intervention mask (rewired train + baseline test)...")
    active_pad_best, k_best, kmax_best = build_active_padded(intervention_mask)

    # Evaluate no-refit intervened performance
    print("Evaluating no-refit performance under best routing...")
    # load a fresh baseline model copy (so refit starts from baseline weights)
    base2 = MLP(in_dim=in_dim, width=args.width, depth=args.depth, n_classes=n_classes)
    base2.load_state_dict(torch.load(os.path.join(args.outdir, "baseline.pt"), map_location="cpu"))

    wrapped = IntervenedMLP(base2.to(args.device), layer=args.layer,
                            active_pad_all=active_pad_best, k_all=k_best, kmax=kmax_best,
                            device=args.device).to(args.device)

    # Make loaders that yield idx consistent with concat indexing
    # For train/test, we need idx to match [0..Ntr-1] and [Ntr..Ntr+Nte-1]
    train_shift2 = IndexedDataset(train_base)  # idx 0..Ntr-1
    test_shift2  = ShiftedIndexed(test_base, offset=Ntr)
    train_loader2 = DataLoader(train_shift2, batch_size=args.batch_size, shuffle=False,
                               num_workers=4, pin_memory=True, collate_fn=collate_flatten)
    test_loader2  = DataLoader(test_shift2,  batch_size=args.batch_size, shuffle=False,
                               num_workers=4, pin_memory=True, collate_fn=collate_flatten)

    no_refit_train = eval_wrapped(wrapped, train_loader2, args.device)
    no_refit_test  = eval_wrapped(wrapped, test_loader2,  args.device)
    print(f"[no-refit] train acc {no_refit_train['acc']:.4f}  test acc {no_refit_test['acc']:.4f}")

    # Refit (trainability control)
    print(f"Refitting ({args.refit_mode}) under fixed routing...")
    base3 = MLP(in_dim=in_dim, width=args.width, depth=args.depth, n_classes=n_classes)
    base3.load_state_dict(torch.load(os.path.join(args.outdir, "baseline.pt"), map_location="cpu"))

    refit_stats = refit_with_fixed_routing(base_model=base3,
                                          layer=args.layer,
                                          active_pad_all=active_pad_best,
                                          k_all=k_best,
                                          kmax=kmax_best,
                                          train_loader=train_loader2,
                                          test_loader=test_loader2,
                                          device=args.device,
                                          epochs=args.refit_epochs,
                                          lr=args.refit_lr,
                                          wd=args.refit_weight_decay,
                                          mode=args.refit_mode,
                                          log_every=5)

    # Save summary JSON
    summary = {
        "config": vars(args),
        "baseline": baseline_stats,
        "sa_best": sa_out["best"],
        "no_refit": {"train": no_refit_train, "test": no_refit_test},
        "refit": refit_stats,
    }
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved:", os.path.join(args.outdir, "summary.json"))


if __name__ == "__main__":
    main()
