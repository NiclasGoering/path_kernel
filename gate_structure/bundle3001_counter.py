#!/usr/bin/env python3
"""
Algorithm 3 (Gate-only recovery + downstream-only refit), implemented on top of your script.

Pipeline:
  1) Train baseline normally.
  2) Capture layer-ℓ gates on concatenated [train; test].
  3) Degree-preserving scramble (row+col degrees EXACT) at layer ℓ (your current ablation).
  4) Gate recovery (NO weight updates): run degree-preserving MCMC on gates to increase a
     bundle objective on randomly refreshed probe subsets (stochastic gate MCMC).
     - uses deterministic reassignment at inference/training time (same as your intervention)
     - uses ONLY training labels in the supervised term (no test label leakage)
     - optionally adds an unsupervised "feature-similarity" term from baseline layer activations
       to encourage recovered gates to generalize to unseen/test samples.
  5) Downstream-only refit (freeze layers <= ℓ) with recovered intervention active.
  6) Report baseline / scrambled / recovered metrics + accuracies. Save JSON.

Run example:
  python bundle_single_layer_rewire_recover.py --dataset svhn --layer 3 --width 512 --depth 4 \
      --epochs 200 --refit_epochs 120 --swaps_per_row 64 --rewire_chains 3 \
      --recover_rounds 20 --recover_probe 2048 --recover_accepts_per_round 2000 \
      --recover_alpha_label 1.0 --recover_beta_feat 0.2 --device cuda

Notes:
  - The recovery MCMC optimizes a fast *pairwise* objective J = sum_{i<j} W_ij K_ij on probes,
    where K = G G^T is the gate kernel on the probe and W mixes:
      * supervised term (+1 same-label, -1 diff-label) for TRAIN-TRAIN pairs only
      * optional unsupervised term from baseline feature similarity (train+test) to propagate structure.
  - This is intentionally cheap enough to run inside MCMC (no SVD, no spectral clustering).
"""

import argparse
import os
import time
import math
import random
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


# -------------------------
# Utilities: reproducibility
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------
# Dataset wrappers (return idx)
# -------------------------
class IndexedDataset(Dataset):
    def __init__(self, base: Dataset, offset: int = 0):
        self.base = base
        self.offset = int(offset)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx: int):
        x, y = self.base[idx]
        return x, y, idx + self.offset


def make_dataset(root: str, name: str):
    name = name.lower()
    if name == "mnist":
        tfm = transforms.Compose([transforms.ToTensor()])
        train = datasets.MNIST(root, train=True, download=True, transform=tfm)
        test = datasets.MNIST(root, train=False, download=True, transform=tfm)
        input_dim = 28 * 28
        num_classes = 10
    elif name == "svhn":
        tfm = transforms.Compose([transforms.ToTensor()])
        train = datasets.SVHN(root, split="train", download=True, transform=tfm)
        test = datasets.SVHN(root, split="test", download=True, transform=tfm)
        input_dim = 32 * 32 * 3
        num_classes = 10
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return train, test, input_dim, num_classes


# -------------------------
# MLP with hookable layers
# -------------------------
class MLP(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, num_classes: int):
        super().__init__()
        assert depth >= 1
        layers = []
        in_dim = input_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, width))
            in_dim = width
        self.fcs = nn.ModuleList(layers)
        self.head = nn.Linear(width, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        idx: Optional[torch.Tensor] = None,
        intervention: Optional["SingleLayerIntervention"] = None,
        return_layer_stats: bool = False,
    ):
        x = x.view(x.size(0), -1)
        layer_stats = []  # (preact z, postact h, gate bool) per hidden layer
        h = x
        for li, fc in enumerate(self.fcs, start=1):
            z = fc(h)
            h_relu = F.relu(z)

            if intervention is not None and li == intervention.layer:
                assert idx is not None, "Need idx for intervention"
                h = intervention.apply(h_relu, idx)
                if return_layer_stats:
                    gate = (h > 0)
                    layer_stats.append((z.detach(), h.detach(), gate.detach()))
            else:
                h = h_relu
                if return_layer_stats:
                    gate = (h > 0)
                    layer_stats.append((z.detach(), h.detach(), gate.detach()))

        logits = self.head(h)
        if return_layer_stats:
            return logits, layer_stats
        return logits


# -------------------------
# Intervention: deterministic reassignment on ONE layer
# -------------------------
class SingleLayerIntervention:
    """
    Stores a fixed target support S'_i per sample i for ONE layer ℓ.

    Applies: take original ReLU outputs h (nonnegative), which have support S_i (k_i positives),
    and reassign those k_i positive values to the target support S'_i deterministically
    (sorted source indices -> sorted target indices).

    This preserves EXACT per-sample number of nonzeros (k_i) and EXACT multiset of positive values.
    """

    def __init__(
        self,
        layer: int,
        orig_idx_padded: torch.Tensor,   # [N_total, Kmax] int16/int32, -1 padded
        rew_idx_padded: torch.Tensor,    # [N_total, Kmax] int16/int32, -1 padded
        valid_mask: torch.Tensor,        # [N_total, Kmax] bool
        device: torch.device,
    ):
        self.layer = int(layer)
        self.orig_idx = orig_idx_padded.to(device)
        self.rew_idx = rew_idx_padded.to(device)
        self.valid = valid_mask.to(device)

    @torch.no_grad()
    def apply(self, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        B, d = h.shape
        orig = self.orig_idx[idx]          # [B, Kmax]
        rew = self.rew_idx[idx]            # [B, Kmax]
        m = self.valid[idx]                # [B, Kmax]

        orig_safe = orig.clamp(min=0).to(torch.long)
        rew_safe = rew.clamp(min=0).to(torch.long)

        vals = h.gather(1, orig_safe)      # [B, Kmax]
        vals = vals * m

        out = torch.zeros_like(h)
        out.scatter_add_(1, rew_safe, vals)
        return out


# -------------------------
# Training / evaluation
# -------------------------
@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: torch.device, intervention=None) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    for x, y, idx in loader:
        x = x.to(device)
        y = y.to(device)
        idx = idx.to(device)
        logits = model(x, idx=idx, intervention=intervention)
        loss = F.cross_entropy(logits, y, reduction="sum")
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        loss_sum += loss.item()
        total += y.size(0)
    return {"acc": correct / total, "loss": loss_sum / total}


def train(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    intervention=None,
    freeze_param_prefixes: Optional[List[str]] = None,
    log_every: int = 1,
    eval_loader: Optional[DataLoader] = None,
):
    if freeze_param_prefixes:
        for n, p in model.named_parameters():
            if any(n.startswith(pref) for pref in freeze_param_prefixes):
                p.requires_grad_(False)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    for ep in range(1, epochs + 1):
        model.train()
        for x, y, idx in loader:
            x = x.to(device)
            y = y.to(device)
            idx = idx.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(x, idx=idx, intervention=intervention)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

        if (ep % log_every == 0) and (eval_loader is not None):
            tr = eval_model(model, loader, device, intervention=intervention)
            te = eval_model(model, eval_loader, device, intervention=intervention)
            print(f"[epoch {ep:4d}] train acc {tr['acc']:.4f} loss {tr['loss']:.4f} | "
                  f"test acc {te['acc']:.4f} loss {te['loss']:.4f}")


# -------------------------
# Gate capture for ONE layer
# -------------------------
@torch.no_grad()
def capture_layer_gates(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    layer: int,
    N_total: int,
    width: int,
) -> Tuple[List[np.ndarray], torch.Tensor]:
    """
    Returns:
      row_cols: list length N_total; each element is np.ndarray of active column indices for that sample
      adj_bool: torch.bool [N_total, width] on CPU (for fast membership checks & swaps)
    """
    model.eval()
    row_cols: List[Optional[np.ndarray]] = [None] * N_total
    adj = torch.zeros((N_total, width), dtype=torch.bool, device="cpu")

    for x, y, idx in loader:
        x = x.to(device)
        idx_np = idx.cpu().numpy().astype(np.int64)  # global indices

        _, stats = model(x, idx=None, intervention=None, return_layer_stats=True)
        gate = stats[layer - 1][2].to("cpu")  # [B, width] bool

        for bi, gi in enumerate(idx_np):
            cols = torch.nonzero(gate[bi], as_tuple=False).squeeze(1).numpy().astype(np.int16)
            row_cols[gi] = cols
            adj[gi, cols] = True

    missing = sum(1 for r in row_cols if r is None)
    assert missing == 0, f"Missing gates for {missing} samples (idx mismatch?)"
    return [r for r in row_cols], adj


# -------------------------
# Degree-preserving rewiring via double-edge swaps (single layer)
# -------------------------
@dataclass
class RewireStats:
    swaps_attempted: int
    swaps_accepted: int
    acceptance_rate: float
    edge_overlap_with_original: float
    row_sum_maxdiff: int
    col_sum_maxdiff: int
    time_sec: float


def compute_edge_overlap(adj_a: torch.Tensor, adj_b: torch.Tensor) -> float:
    inter = (adj_a & adj_b).sum().item()
    denom = adj_a.sum().item()
    return float(inter) / float(max(1, denom))


def rewire_degree_preserving(
    row_cols_orig: List[np.ndarray],
    adj_orig: torch.Tensor,         # CPU bool [N, d]
    swaps_per_row: float,
    seed: int,
    max_tries_per_accept: int = 50,
    log_curve: bool = True,
    curve_points: int = 10,
) -> Tuple[List[np.ndarray], torch.Tensor, RewireStats, Optional[List[Tuple[int, float]]]]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    N, d = adj_orig.shape

    adj = adj_orig.clone()  # CPU bool
    row_cols = [cols.copy() for cols in row_cols_orig]

    target_accepts = int(round(swaps_per_row * N))
    accepted = 0
    attempted = 0

    curve = []
    marks = set()
    if log_curve and curve_points > 0:
        for k in range(1, curve_points + 1):
            marks.add(int(k * target_accepts / curve_points))

    while accepted < target_accepts:
        success = False
        for _ in range(max_tries_per_accept):
            attempted += 1
            r1 = int(rng.integers(0, N))
            r2 = int(rng.integers(0, N))
            if r1 == r2:
                continue
            cols1 = row_cols[r1]
            cols2 = row_cols[r2]
            if cols1.size == 0 or cols2.size == 0:
                continue

            p1 = int(rng.integers(0, cols1.size))
            p2 = int(rng.integers(0, cols2.size))
            c1 = int(cols1[p1])
            c2 = int(cols2[p2])
            if c1 == c2:
                continue

            if adj[r1, c2] or adj[r2, c1]:
                continue

            # Accept swap
            adj[r1, c1] = False
            adj[r2, c2] = False
            adj[r1, c2] = True
            adj[r2, c1] = True
            cols1[p1] = c2
            cols2[p2] = c1
            success = True
            break

        if not success:
            continue

        accepted += 1
        if log_curve and accepted in marks:
            curve.append((accepted, compute_edge_overlap(adj_orig, adj)))

    row_sum_maxdiff = int((adj.sum(dim=1) - adj_orig.sum(dim=1)).abs().max().item())
    col_sum_maxdiff = int((adj.sum(dim=0) - adj_orig.sum(dim=0)).abs().max().item())

    overlap = compute_edge_overlap(adj_orig, adj)
    t1 = time.time()
    stats = RewireStats(
        swaps_attempted=attempted,
        swaps_accepted=accepted,
        acceptance_rate=float(accepted) / float(max(1, attempted)),
        edge_overlap_with_original=overlap,
        row_sum_maxdiff=row_sum_maxdiff,
        col_sum_maxdiff=col_sum_maxdiff,
        time_sec=t1 - t0,
    )
    return row_cols, adj, stats, curve


# -------------------------
# Build padded index tensors for fast intervention
# -------------------------
def build_padded_indices(row_cols: List[np.ndarray], width: int) -> Tuple[torch.Tensor, torch.Tensor]:
    N = len(row_cols)
    lengths = np.array([len(c) for c in row_cols], dtype=np.int32)
    Kmax = int(lengths.max()) if N > 0 else 0
    idx = -np.ones((N, Kmax), dtype=np.int16)
    for i, cols in enumerate(row_cols):
        cols_sorted = np.array(cols, copy=True)
        cols_sorted.sort()
        idx[i, : cols_sorted.size] = cols_sorted
    idx_t = torch.from_numpy(idx)
    valid = idx_t >= 0
    return idx_t, valid


# -------------------------
# Bundle-ish metrics (as in your script)
# -------------------------
def _center_gram(K: torch.Tensor) -> torch.Tensor:
    n = K.size(0)
    H = torch.eye(n, device=K.device) - (1.0 / n) * torch.ones((n, n), device=K.device)
    return H @ K @ H


@torch.no_grad()
def gate_kernel_from_indices(
    idx_padded: torch.Tensor,
    valid: torch.Tensor,
    subset_idx: torch.Tensor,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    idx_sub = idx_padded[subset_idx].to(device)
    valid_sub = valid[subset_idx].to(device)
    n, Kmax = idx_sub.shape

    G = torch.zeros((n, width), device=device, dtype=torch.float32)
    idx_safe = idx_sub.clamp(min=0).to(torch.long)
    vals = valid_sub.to(torch.float32)
    G.scatter_add_(1, idx_safe, vals)
    G = (G > 0).to(torch.float32)
    K = G @ G.t()
    return K


@torch.no_grad()
def label_kernel(y: torch.Tensor, num_classes: int, device: torch.device) -> torch.Tensor:
    y = y.to(device)
    Y = F.one_hot(y, num_classes=num_classes).float()
    return Y @ Y.t()


@torch.no_grad()
def cka(K: torch.Tensor, L: torch.Tensor, eps: float = 1e-12) -> float:
    Kc = _center_gram(K)
    Lc = _center_gram(L)
    hsic = (Kc * Lc).sum()
    norm = torch.sqrt((Kc * Kc).sum() * (Lc * Lc).sum() + eps)
    return float((hsic / (norm + eps)).item())


@torch.no_grad()
def effective_rank(K: torch.Tensor, eps: float = 1e-12) -> float:
    evals = torch.linalg.eigvalsh(_center_gram(K))
    evals = torch.clamp(evals, min=0.0)
    s1 = evals.sum()
    s2 = (evals * evals).sum()
    return float(((s1 * s1) / (s2 + eps) + eps).item())


@torch.no_grad()
def class_subspace_eigenmass(K: torch.Tensor, y: torch.Tensor, num_classes: int, eps: float = 1e-12) -> float:
    device = K.device
    Kc = _center_gram(K)

    Y = F.one_hot(y.to(device), num_classes=num_classes).float()
    Yc = Y - Y.mean(dim=0, keepdim=True)
    Q, _ = torch.linalg.qr(Yc, mode="reduced")
    proj_energy = torch.trace(Q.t() @ Kc @ Q)
    total_energy = torch.trace(Kc)
    return float((proj_energy / (total_energy + eps)).item())


@torch.no_grad()
def blockiness(K: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> float:
    device = K.device
    y = y.to(device)
    n = K.size(0)
    yy = y.view(-1, 1)
    same = (yy == yy.t())
    offdiag = ~torch.eye(n, device=device, dtype=torch.bool)

    within = K[same & offdiag]
    between = K[(~same) & offdiag]
    if within.numel() == 0 or between.numel() == 0:
        return 0.0
    mw = within.mean()
    mb = between.mean()
    sb = between.std(unbiased=False) + eps
    return float(((mw - mb) / sb).item())


@torch.no_grad()
def within_class_hamming(idx_padded: torch.Tensor, valid: torch.Tensor, y_all: torch.Tensor,
                        subset_idx: torch.Tensor, width: int, pairs_per_class: int,
                        device: torch.device) -> float:
    idx_sub = idx_padded[subset_idx].to(device)
    valid_sub = valid[subset_idx].to(device)
    y_sub = y_all[subset_idx].to(device)

    n, Kmax = idx_sub.shape
    G = torch.zeros((n, width), device=device, dtype=torch.float32)
    G.scatter_add_(1, idx_sub.clamp(min=0).long(), valid_sub.float())
    G = (G > 0).to(torch.int8)

    total_pairs = 0
    total_dis = 0.0
    for c in torch.unique(y_sub):
        inds = torch.nonzero(y_sub == c, as_tuple=False).squeeze(1)
        if inds.numel() < 2:
            continue
        m = min(pairs_per_class, inds.numel() * (inds.numel() - 1) // 2)
        a = inds[torch.randint(0, inds.numel(), (m,), device=device)]
        b = inds[torch.randint(0, inds.numel(), (m,), device=device)]
        mask = (a != b)
        a = a[mask]
        b = b[mask]
        if a.numel() == 0:
            continue
        diff = (G[a] ^ G[b]).float().mean(dim=1)
        total_dis += diff.sum().item()
        total_pairs += diff.numel()

    return float(total_dis / max(1, total_pairs))


@torch.no_grad()
def compute_metrics_one_layer(
    idx_padded: torch.Tensor,
    valid: torch.Tensor,
    y_all: torch.Tensor,
    num_classes: int,
    width: int,
    metrics_subset: int,
    pairs_per_class: int,
    device: torch.device,
) -> Dict[str, float]:
    N_total = idx_padded.size(0)
    n = min(metrics_subset, N_total)
    subset_idx = torch.randperm(N_total)[:n]

    K = gate_kernel_from_indices(idx_padded, valid, subset_idx, width, device)
    y_sub = y_all[subset_idx]
    Ky = label_kernel(y_sub, num_classes, device)

    out = {
        "effrank": effective_rank(K),
        "cka": cka(K, Ky),
        "eigenmass": class_subspace_eigenmass(K, y_sub, num_classes),
        "block": blockiness(K, y_sub),
        "hamming": within_class_hamming(idx_padded, valid, y_all, subset_idx, width, pairs_per_class, device),
    }
    return out


# -------------------------
# Gate recovery MCMC (stochastic probes)
# -------------------------
@dataclass
class RecoverStats:
    rounds: int
    accepts_total: int
    attempts_total: int
    acceptance_rate: float
    time_sec: float


@torch.no_grad()
def collect_layer_features_for_indices(
    model: nn.Module,
    full_ds: Dataset,
    indices: np.ndarray,
    device: torch.device,
    layer: int,
    width: int,
    batch_size: int,
    num_workers: int,
) -> torch.Tensor:
    """
    Collect baseline post-ReLU activations h^{(layer)} for specific global indices.
    Returns features [len(indices), width] on GPU (float32), ordered to match indices.
    """
    model.eval()
    idx_list = indices.tolist()
    subset = Subset(full_ds, idx_list)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    pos = {int(gidx): i for i, gidx in enumerate(idx_list)}
    feats = torch.zeros((len(idx_list), width), dtype=torch.float32, device="cpu")

    for x, y, idx in loader:
        x = x.to(device)
        idx_np = idx.cpu().numpy().astype(np.int64)
        _, stats = model(x, idx=None, intervention=None, return_layer_stats=True)
        h_layer = stats[layer - 1][1].detach().to("cpu")  # [B,width] postact at layer ℓ (baseline)
        for bi, gidx in enumerate(idx_np):
            feats[pos[int(gidx)]] = h_layer[bi]

    return feats.to(device)


def build_probe_weight_matrix(
    y_probe: torch.Tensor,           # [n] labels for train rows; -1 for unlabeled/test rows
    feats_probe: Optional[torch.Tensor],  # [n,width] baseline activations; can be None if beta_feat=0
    alpha_label: float,
    beta_feat: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Build symmetric W [n,n] (diag=0) used in objective J = sum_{i<j} W_ij K_ij.
    Label term:
      +1 for same-label TRAIN-TRAIN pairs
      -1 for diff-label TRAIN-TRAIN pairs
      0 otherwise (pairs involving unlabeled)
    Feature term (optional):
      cosine similarity between baseline activations (train+test), diag=0.
    """
    y = y_probe.to(device)
    n = y.numel()
    W = torch.zeros((n, n), device=device, dtype=torch.float32)

    labeled = (y >= 0)
    if alpha_label != 0.0 and labeled.any():
        # labeled pairs
        yy = y.view(-1, 1)
        same = (yy == yy.t()) & labeled.view(-1, 1) & labeled.view(1, -1)
        diff = (yy != yy.t()) & labeled.view(-1, 1) & labeled.view(1, -1)
        eye = torch.eye(n, device=device, dtype=torch.bool)
        same = same & ~eye
        diff = diff & ~eye

        # normalize so within and between contribute comparable mass
        within_cnt = same.sum().clamp(min=1).float()
        between_cnt = diff.sum().clamp(min=1).float()
        W_label = (same.float() / within_cnt) - (diff.float() / between_cnt)
        W = W + alpha_label * W_label

    if beta_feat != 0.0 and feats_probe is not None:
        Fp = feats_probe.to(device)
        Fp = Fp / (Fp.norm(dim=1, keepdim=True) + 1e-8)
        Kfeat = Fp @ Fp.t()
        Kfeat.fill_diagonal_(0.0)
        # normalize feature term to comparable scale
        denom = (Kfeat.abs().sum().clamp(min=1.0))
        W = W + beta_feat * (Kfeat / denom)

    # ensure symmetry
    W = 0.5 * (W + W.t())
    W.fill_diagonal_(0.0)
    return W


def mcmc_recover_bundles_stochastic_probes(
    row_cols_start: List[np.ndarray],
    adj_start: torch.Tensor,   # CPU bool [N_total, width]
    y_all: torch.Tensor,       # [N_total] labels (train labels valid; test labels exist but we will not use them)
    N_train: int,
    width: int,
    model: nn.Module,
    full_ds: Dataset,
    device: torch.device,
    seed: int,
    rounds: int,
    probe_size: int,
    accepts_per_round: int,
    max_tries_per_accept: int,
    temp0: float,
    temp_decay: float,
    alpha_label: float,
    beta_feat: float,
    feature_batch: int,
    num_workers: int,
    log_every_round: int = 1,
) -> Tuple[List[np.ndarray], torch.Tensor, RecoverStats, List[Dict[str, float]]]:
    """
    Stochastic-probe MCMC:
      For each round:
        - sample a probe set of rows (mix train/test)
        - build G_probe and K_probe
        - build symmetric W from train labels (no test-label term) + optional feature similarity
        - do degree-preserving swaps restricted to probe rows with MH acceptance based on delta J
      Updates are applied to global (row_cols, adj) upon acceptance.

    Returns updated row_cols/adj and a per-round history.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)

    N_total = adj_start.shape[0]
    row_cols = [cols.copy() for cols in row_cols_start]
    adj = adj_start.clone()  # CPU bool

    accepts_total = 0
    attempts_total = 0
    history: List[Dict[str, float]] = []

    # Pre-build an index array for sampling probes
    all_indices = np.arange(N_total, dtype=np.int64)

    for r in range(1, rounds + 1):
        # sample probe indices
        probe_idx = rng.choice(all_indices, size=min(probe_size, N_total), replace=False).astype(np.int64)
        probe_idx_t = torch.from_numpy(probe_idx).to(device=device, dtype=torch.long)
        n = probe_idx.shape[0]

        # y_probe: use train labels only; mark test as unlabeled (-1) to avoid leakage
        y_probe = y_all[probe_idx].clone()
        y_probe = y_probe.to(torch.long)
        is_train = (torch.from_numpy(probe_idx) < N_train)
        y_probe[~is_train] = -1  # unlabeled

        feats_probe = None
        if beta_feat != 0.0:
            feats_probe = collect_layer_features_for_indices(
                model=model,
                full_ds=full_ds,
                indices=probe_idx,
                device=device,
                layer=args.layer,
                width=width,
                batch_size=feature_batch,
                num_workers=num_workers,
            )

        # Build W and G_probe
        W = build_probe_weight_matrix(
            y_probe=y_probe.to(device),
            feats_probe=feats_probe,
            alpha_label=alpha_label,
            beta_feat=beta_feat,
            device=device,
        )

        # G_probe from global adj
        G_probe = adj[probe_idx].to(device=device).to(torch.float32)  # [n,width]
        K = G_probe @ G_probe.t()  # [n,n], symmetric

        # current objective J = sum_{i<j} W_ij K_ij = (W*K).sum()/2
        J = float((W * K).sum().item()) * 0.5

        # map global row -> probe position
        pos_map = {int(g): i for i, g in enumerate(probe_idx.tolist())}

        # For faster proposal sampling within probe
        probe_rows = probe_idx  # np array of global indices

        accepted = 0
        attempted = 0

        # MH loop
        while accepted < accepts_per_round:
            success = False
            for _ in range(max_tries_per_accept):
                attempted += 1
                attempts_total += 1

                # choose two distinct probe rows (global indices)
                r1 = int(probe_rows[int(rng.integers(0, n))])
                r2 = int(probe_rows[int(rng.integers(0, n))])
                if r1 == r2:
                    continue

                cols1 = row_cols[r1]
                cols2 = row_cols[r2]
                if cols1.size == 0 or cols2.size == 0:
                    continue

                p1 = int(rng.integers(0, cols1.size))
                p2 = int(rng.integers(0, cols2.size))
                c1 = int(cols1[p1])
                c2 = int(cols2[p2])
                if c1 == c2:
                    continue

                # duplicate check in global adj
                if adj[r1, c2] or adj[r2, c1]:
                    continue

                # we will compute deltaJ on probe K using incremental updates.
                i1 = pos_map.get(r1, None)
                i2 = pos_map.get(r2, None)
                if i1 is None or i2 is None:
                    continue  # should not happen

                # old K rows
                v1_old = K[i1].clone()
                v2_old = K[i2].clone()

                # Apply swap in G_probe (4 bit flips)
                # (we know G_probe[i1,c1]=1, G_probe[i1,c2]=0 etc in ideal case,
                #  but because we draw c1 from active set of r1 and ensure c2 not active in r1,
                #  this holds.)
                G_probe[i1, c1] = 0.0
                G_probe[i1, c2] = 1.0
                G_probe[i2, c2] = 0.0
                G_probe[i2, c1] = 1.0

                # Compute new dot vectors for affected rows (O(n*width))
                v1_new = (G_probe @ G_probe[i1].t()).contiguous()
                v2_new = (G_probe @ G_probe[i2].t()).contiguous()

                # Update K rows/cols
                K[i1, :] = v1_new
                K[:, i1] = v1_new
                K[i2, :] = v2_new
                K[:, i2] = v2_new

                # delta objective (with pairwise symmetric form) using row deltas
                d1 = (v1_new - v1_old)
                d2 = (v2_new - v2_old)
                deltaJ = float((W[i1] * d1).sum().item() + (W[i2] * d2).sum().item()) * 0.5

                # MH accept (maximize J)
                T = max(1e-8, temp0 * (temp_decay ** attempted))
                accept_prob = 1.0 if deltaJ >= 0 else math.exp(deltaJ / T)
                if rng.random() < accept_prob:
                    # accept: commit swap to global adj/row_cols too
                    adj[r1, c1] = False
                    adj[r2, c2] = False
                    adj[r1, c2] = True
                    adj[r2, c1] = True
                    cols1[p1] = c2
                    cols2[p2] = c1

                    J += deltaJ
                    accepted += 1
                    accepts_total += 1
                    success = True
                    break
                else:
                    # reject: revert G_probe and K rows/cols
                    G_probe[i1, c1] = 1.0
                    G_probe[i1, c2] = 0.0
                    G_probe[i2, c2] = 1.0
                    G_probe[i2, c1] = 0.0

                    K[i1, :] = v1_old
                    K[:, i1] = v1_old
                    K[i2, :] = v2_old
                    K[:, i2] = v2_old

            if not success:
                # couldn't find valid swap quickly
                continue

        # Per-round logging: compute a few expensive diagnostics on probe (optional)
        if (r % log_every_round) == 0:
            # quick proxy diagnostics:
            # - objective J
            # - train-labeled blockiness on probe if there are enough labeled points
            with torch.no_grad():
                labeled_mask = (y_probe.to(device) >= 0)
                diag0 = ~torch.eye(n, device=device, dtype=torch.bool)
                if labeled_mask.sum() >= 16:
                    # compute blockiness on labeled subset only
                    lab_idx = torch.nonzero(labeled_mask, as_tuple=False).squeeze(1)
                    K_lab = K[lab_idx][:, lab_idx]
                    y_lab = y_probe.to(device)[lab_idx]
                    blk = blockiness(K_lab, y_lab)
                else:
                    blk = 0.0
            history.append({
                "round": r,
                "J": float(J),
                "probe_block_labeled": float(blk),
                "accepted": int(accepted),
                "attempted": int(attempted),
                "accept_rate": float(accepted / max(1, attempted)),
            })
            print(f"[recover round {r:3d}/{rounds}] J={J:.6f} blk(labeled)={blk:.4f} "
                  f"acc={accepted}/{attempted} ({accepted/max(1,attempted):.3f})")

    t1 = time.time()
    stats = RecoverStats(
        rounds=rounds,
        accepts_total=accepts_total,
        attempts_total=attempts_total,
        acceptance_rate=float(accepts_total / max(1, attempts_total)),
        time_sec=t1 - t0,
    )
    return row_cols, adj, stats, history


# -------------------------
# Main experiment
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_single_layer_bundle_recover_0602")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--layer", type=int, default=3, help="Which hidden layer ℓ to intervene (1..depth)")

    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)

    ap.add_argument("--swaps_per_row", type=float, default=64.0)
    ap.add_argument("--max_tries_per_accept", type=int, default=50)
    ap.add_argument("--rewire_chains", type=int, default=3)

    # Recovery MCMC
    ap.add_argument("--recover_rounds", type=int, default=20)
    ap.add_argument("--recover_probe", type=int, default=2048)
    ap.add_argument("--recover_accepts_per_round", type=int, default=2000)
    ap.add_argument("--recover_max_tries", type=int, default=50)
    ap.add_argument("--recover_temp0", type=float, default=0.05)
    ap.add_argument("--recover_temp_decay", type=float, default=0.9995)
    ap.add_argument("--recover_alpha_label", type=float, default=1.0, help="supervised weight (train labels only)")
    ap.add_argument("--recover_beta_feat", type=float, default=0.2, help="unsupervised feature-sim weight")
    ap.add_argument("--recover_feature_batch", type=int, default=512)
    ap.add_argument("--recover_log_every_round", type=int, default=1)

    ap.add_argument("--refit_epochs", type=int, default=120)
    ap.add_argument("--refit_lr", type=float, default=5e-4)
    ap.add_argument("--refit_weight_decay", type=float, default=1e-4)

    ap.add_argument("--metrics_subset", type=int, default=2000)
    ap.add_argument("--pairs_per_class", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=5)

    ap.add_argument("--skip_scrambled_refit", action="store_true",
                    help="If set, skip refitting on scrambled gates (saves time).")

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load datasets
    train_base, test_base, input_dim, num_classes = make_dataset(args.root, args.dataset)
    N_train = len(train_base)
    N_test = len(test_base)
    train_ds = IndexedDataset(train_base, offset=0)
    test_ds = IndexedDataset(test_base, offset=N_train)
    N_total = N_train + N_test

    class ConcatIndexDataset(Dataset):
        def __init__(self, train_ds, test_ds):
            self.train_ds = train_ds
            self.test_ds = test_ds
            self.Nt = len(train_ds)

        def __len__(self):
            return self.Nt + len(self.test_ds)

        def __getitem__(self, idx):
            if idx < self.Nt:
                x, y, _ = self.train_ds[idx]
                return x, y, idx
            else:
                j = idx - self.Nt
                x, y, _ = self.test_ds[j]
                return x, y, idx

    full_ds = ConcatIndexDataset(train_ds, test_ds)

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    full_loader = DataLoader(full_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Build baseline model
    model = MLP(input_dim=input_dim, width=args.width, depth=args.depth, num_classes=num_classes).to(device)

    print("== Train baseline ==")
    train(model, train_loader, device, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
          intervention=None, freeze_param_prefixes=None, log_every=args.log_every, eval_loader=test_loader)

    baseline_train = eval_model(model, train_loader, device, intervention=None)
    baseline_test = eval_model(model, test_loader, device, intervention=None)
    print(f"[baseline] train acc {baseline_train['acc']:.4f} loss {baseline_train['loss']:.4f} | "
          f"test acc {baseline_test['acc']:.4f} loss {baseline_test['loss']:.4f}")

    # Labels in global index space
    y_all = torch.empty((N_total,), dtype=torch.long)
    for i in range(N_train):
        _, y, _ = train_ds[i]
        y_all[i] = int(y)
    for j in range(N_test):
        _, y, _ = test_ds[j]
        y_all[N_train + j] = int(y)

    # Capture original gates at target layer ℓ
    print(f"\n== Capture gates at layer {args.layer} on concatenated [train;test] ==")
    row_cols_orig, adj_orig = capture_layer_gates(
        model=model,
        loader=full_loader,
        device=device,
        layer=args.layer,
        N_total=N_total,
        width=args.width,
    )

    orig_idx_padded, orig_valid = build_padded_indices(row_cols_orig, args.width)
    metrics_before = compute_metrics_one_layer(
        orig_idx_padded, orig_valid, y_all, num_classes, args.width,
        args.metrics_subset, args.pairs_per_class, device
    )
    print(f"[metrics before] {metrics_before}")

    # Scramble (degree-preserving) — multiple chains, pick most mixed
    print(f"\n== Degree-preserving SCRAMBLE ONE layer (ℓ={args.layer}) with {args.rewire_chains} chains ==")
    chain_results = []
    for c in range(args.rewire_chains):
        seed_c = args.seed + 1000 + c
        scr_row_cols, scr_adj, stats, curve = rewire_degree_preserving(
            row_cols_orig=row_cols_orig,
            adj_orig=adj_orig,
            swaps_per_row=args.swaps_per_row,
            seed=seed_c,
            max_tries_per_accept=args.max_tries_per_accept,
            log_curve=True,
            curve_points=10,
        )
        print(f"[scramble chain {c}] {stats}")
        if curve:
            print(f"  overlap curve (accepted, overlap): {curve}")
        chain_results.append((stats.edge_overlap_with_original, scr_row_cols, scr_adj, stats, curve))

    chain_results.sort(key=lambda t: t[0])
    scr_overlap, row_cols_scr, adj_scr, scramble_stats, scramble_curve = chain_results[0]
    print(f"\n== Pick scrambled chain with smallest overlap: {scr_overlap:.4f} ==")
    assert scramble_stats.row_sum_maxdiff == 0, "Row degrees not preserved!"
    assert scramble_stats.col_sum_maxdiff == 0, "Column degrees not preserved!"

    scr_idx_padded, scr_valid = build_padded_indices(row_cols_scr, args.width)
    assert torch.equal(orig_valid.sum(dim=1), scr_valid.sum(dim=1)), "Row degrees changed after scramble (shouldn't)."

    intervention_scr = SingleLayerIntervention(
        layer=args.layer,
        orig_idx_padded=orig_idx_padded,
        rew_idx_padded=scr_idx_padded,
        valid_mask=orig_valid,
        device=device,
    )

    print("\n== Evaluate SCRAMBLED (no refit) ==")
    scr_train = eval_model(model, train_loader, device, intervention=intervention_scr)
    scr_test = eval_model(model, test_loader, device, intervention=intervention_scr)
    print(f"[scrambled no-refit] train acc {scr_train['acc']:.4f} loss {scr_train['loss']:.4f} | "
          f"test acc {scr_test['acc']:.4f} loss {scr_test['loss']:.4f}")

    metrics_scrambled = compute_metrics_one_layer(
        scr_idx_padded, scr_valid, y_all, num_classes, args.width,
        args.metrics_subset, args.pairs_per_class, device
    )
    print(f"[metrics scrambled] {metrics_scrambled}")

    # Optional: refit on scrambled (for baseline comparison)
    refit_scrambled_train = None
    refit_scrambled_test = None
    if not args.skip_scrambled_refit:
        freeze_prefixes = [f"fcs.{i}." for i in range(args.layer)]
        print("\n== Refit downstream ONLY on SCRAMBLED gates (freeze layers <= ℓ) ==")
        refit_scr = MLP(input_dim, args.width, args.depth, num_classes).to(device)
        refit_scr.load_state_dict(model.state_dict())
        train(
            refit_scr,
            train_loader,
            device,
            epochs=args.refit_epochs,
            lr=args.refit_lr,
            weight_decay=args.refit_weight_decay,
            intervention=intervention_scr,
            freeze_param_prefixes=freeze_prefixes,
            log_every=args.log_every,
            eval_loader=test_loader,
        )
        refit_scrambled_train = eval_model(refit_scr, train_loader, device, intervention=intervention_scr)
        refit_scrambled_test = eval_model(refit_scr, test_loader, device, intervention=intervention_scr)
        print(f"[refit scrambled] train acc {refit_scrambled_train['acc']:.4f} loss {refit_scrambled_train['loss']:.4f} | "
              f"test acc {refit_scrambled_test['acc']:.4f} loss {refit_scrambled_test['loss']:.4f}")

    # -------------------------
    # Gate-only RECOVERY (NO weight updates): MCMC on gates
    # -------------------------
    print("\n== Gate-only RECOVERY via stochastic-probe MCMC (NO weight updates) ==")
    row_cols_rec, adj_rec, recover_stats, recover_history = mcmc_recover_bundles_stochastic_probes(
        row_cols_start=row_cols_scr,
        adj_start=adj_scr,
        y_all=y_all,
        N_train=N_train,
        width=args.width,
        model=model,
        full_ds=full_ds,
        device=device,
        seed=args.seed + 9000,
        rounds=args.recover_rounds,
        probe_size=args.recover_probe,
        accepts_per_round=args.recover_accepts_per_round,
        max_tries_per_accept=args.recover_max_tries,
        temp0=args.recover_temp0,
        temp_decay=args.recover_temp_decay,
        alpha_label=args.recover_alpha_label,
        beta_feat=args.recover_beta_feat,
        feature_batch=args.recover_feature_batch,
        num_workers=2,
        log_every_round=args.recover_log_every_round,
    )
    print(f"[recover stats] {recover_stats}")

    rec_idx_padded, rec_valid = build_padded_indices(row_cols_rec, args.width)
    assert torch.equal(orig_valid.sum(dim=1), rec_valid.sum(dim=1)), "Row degrees changed after recovery (shouldn't)."
    # Column degrees should remain exact too (because we only used degree-preserving swaps)
    col_diff = int((adj_rec.sum(dim=0) - adj_orig.sum(dim=0)).abs().max().item())
    row_diff = int((adj_rec.sum(dim=1) - adj_orig.sum(dim=1)).abs().max().item())
    print(f"[recovery exactness] row_maxdiff={row_diff} col_maxdiff={col_diff}")

    intervention_rec = SingleLayerIntervention(
        layer=args.layer,
        orig_idx_padded=orig_idx_padded,
        rew_idx_padded=rec_idx_padded,
        valid_mask=orig_valid,
        device=device,
    )

    print("\n== Evaluate RECOVERED gates (no refit) ==")
    rec_train = eval_model(model, train_loader, device, intervention=intervention_rec)
    rec_test = eval_model(model, test_loader, device, intervention=intervention_rec)
    print(f"[recovered no-refit] train acc {rec_train['acc']:.4f} loss {rec_train['loss']:.4f} | "
          f"test acc {rec_test['acc']:.4f} loss {rec_test['loss']:.4f}")

    metrics_recovered = compute_metrics_one_layer(
        rec_idx_padded, rec_valid, y_all, num_classes, args.width,
        args.metrics_subset, args.pairs_per_class, device
    )
    print(f"[metrics recovered] {metrics_recovered}")

    # -------------------------
    # Downstream-only refit on RECOVERED gates
    # -------------------------
    freeze_prefixes = [f"fcs.{i}." for i in range(args.layer)]
    print("\n== Refit downstream ONLY on RECOVERED gates (freeze layers <= ℓ) ==")
    refit_rec = MLP(input_dim, args.width, args.depth, num_classes).to(device)
    refit_rec.load_state_dict(model.state_dict())

    train(
        refit_rec,
        train_loader,
        device,
        epochs=args.refit_epochs,
        lr=args.refit_lr,
        weight_decay=args.refit_weight_decay,
        intervention=intervention_rec,
        freeze_param_prefixes=freeze_prefixes,
        log_every=args.log_every,
        eval_loader=test_loader,
    )
    refit_recovered_train = eval_model(refit_rec, train_loader, device, intervention=intervention_rec)
    refit_recovered_test = eval_model(refit_rec, test_loader, device, intervention=intervention_rec)
    print(f"[refit recovered] train acc {refit_recovered_train['acc']:.4f} loss {refit_recovered_train['loss']:.4f} | "
          f"test acc {refit_recovered_test['acc']:.4f} loss {refit_recovered_test['loss']:.4f}")

    # Save summary JSON
    summary = {
        "config": vars(args),
        "baseline": {"train": baseline_train, "test": baseline_test},
        "metrics_before": metrics_before,

        "scramble_stats": scramble_stats.__dict__,
        "scramble_overlap_curve": scramble_curve,
        "scrambled_no_refit": {"train": scr_train, "test": scr_test},
        "metrics_scrambled": metrics_scrambled,
        "refit_scrambled": {
            "train": refit_scrambled_train,
            "test": refit_scrambled_test,
            "skipped": bool(args.skip_scrambled_refit),
        },

        "recover_stats": recover_stats.__dict__,
        "recover_history": recover_history,
        "recovery_exactness": {"row_maxdiff_vs_orig": row_diff, "col_maxdiff_vs_orig": col_diff},
        "recovered_no_refit": {"train": rec_train, "test": rec_test},
        "metrics_recovered": metrics_recovered,
        "refit_recovered": {"train": refit_recovered_train, "test": refit_recovered_test},
    }

    outpath = os.path.join(args.outdir, f"summary_{args.dataset}_L{args.layer}_seed{args.seed}.json")
    with open(outpath, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to: {outpath}")


if __name__ == "__main__":
    # Let recovery code access args.layer in feature extraction (keeps signature small)
    # (This is safe because main() runs immediately.)
    global args
    args = None
    # Hack: parse once to expose args.layer to recovery feature extraction,
    # then re-parse in main() for normal flow.
    # (Keeps this file standalone and avoids threading args through many helpers.)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--layer", type=int, default=3)
    args, _ = parser.parse_known_args()
    main()
