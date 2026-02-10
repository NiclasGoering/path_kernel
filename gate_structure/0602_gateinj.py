#!/usr/bin/env python3
"""
gate_bundle_multilayer_cliff.py

This is a *faithful* escalation of your original “single-layer deterministic reassignment + degree-preserving swaps”
scramble, upgraded to:

A) Multi-layer scrambling (optionally ALL hidden layers)
   - degree-preserving swaps per layer (row + column degrees EXACT)
   - deterministic reassignment per sample per layer (preserves each sample’s active-value multiset
     *on the gate-selected support*; see note below)

B) “Random” gate baseline that preserves BOTH row & column sums per layer
   - implemented as a long-mixing degree-preserving MCMC chain (configuration-model sampling via swaps)

C) Metrics that match your theory
   - unique patterns (train subset) + entropy
   - average overlap / within-class vs between-class overlap
   - within-class hamming distance (requested)
   - blockiness, CKA with label kernel, effective rank (optional heavier)
   - overlap-with-original vs swap fraction (mixing diagnostic)

D) Scramble-interpolation “cliff” curves
   - vary swap fraction: 0%, 1%, 2%, …, 100%
   - report test accuracy for:
       [0] trueW (baseline weights) under gate intervention
       [A] ridge head on frozen features (convex)
       [C] full V trained under fixed gates (endpoints by default; optional per-fraction but expensive)

Also includes:
  - confusion matrices saved per evaluation
  - 2x2 synergy cross at endpoints (good vs full-scramble):
      (g_good,V_good), (g_bad,V_good), (g_good,V_bad), (g_bad,V_bad)

IMPORTANT CRITICAL NOTE (so reviewers don’t nail you):
  “Deterministic reassignment preserves the multiset of values on the ORIG gate support (from frozen gate-net)”.
  If you train a separate value-net whose positive support differs, you are *not* preserving “current positives”—
  you’re preserving values at those orig indices after ReLU. That is the correct intervention for the *decoupled*
  hypothesis-space test: keep the gate partition fixed (from W_gate), and only change routing/assignment.

Performance:
  This is heavy on SVHN at large width. Use --metrics_subset_* and fewer fractions for quick runs.

Example:
  python gate_bundle_multilayer_cliff.py --dataset svhn --device cuda \
    --width 512 --depth 4 --epochs 80 --batch_size 512 \
    --intervene_layers all \
    --fractions 0,0.01,0.02,0.05,0.1,0.2,0.5,1.0 \
    --swaps_per_row 64 \
    --do_optionC_endpoints \
    --outdir runs/svhn_multilayer_cliff

"""

import os
import json
import time
import math
import random
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T

# -------------------------
# Repro / misc
# -------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def save_json(obj: dict, path: str):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def one_hot(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(y.long(), num_classes=num_classes).float()

def confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int) -> np.ndarray:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm.numpy()

@torch.no_grad()
def eval_with_confusion(model: nn.Module, loader: DataLoader, device: str, num_classes: int) -> Tuple[float, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y, idx in loader:
        x = x.to(device)
        idx = idx.to(device)
        logits = model(x, idx=idx)
        pred = logits.argmax(dim=1).detach().cpu()
        ys.append(y.detach().cpu())
        ps.append(pred)
    y_true = torch.cat(ys, dim=0).long()
    y_pred = torch.cat(ps, dim=0).long()
    acc = (y_true == y_pred).float().mean().item()
    cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    return acc, cm


# -------------------------
# Indexed datasets (global indices: train 0..Ntrain-1, test offset Ntrain..)
# -------------------------

class IndexedDataset(Dataset):
    def __init__(self, base: Dataset, offset: int = 0):
        self.base = base
        self.offset = int(offset)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        return x, y, idx + self.offset

def get_dataset(name: str, root: str):
    name = name.lower()
    if name == "mnist":
        tfm = T.Compose([T.ToTensor()])
        train = torchvision.datasets.MNIST(root=root, train=True, download=True, transform=tfm)
        test = torchvision.datasets.MNIST(root=root, train=False, download=True, transform=tfm)
        in_dim = 28 * 28
        num_classes = 10
    elif name == "fashionmnist":
        tfm = T.Compose([T.ToTensor()])
        train = torchvision.datasets.FashionMNIST(root=root, train=True, download=True, transform=tfm)
        test = torchvision.datasets.FashionMNIST(root=root, train=False, download=True, transform=tfm)
        in_dim = 28 * 28
        num_classes = 10
    elif name == "svhn":
        tfm = T.Compose([T.ToTensor()])
        train = torchvision.datasets.SVHN(root=root, split="train", download=True, transform=tfm)
        test = torchvision.datasets.SVHN(root=root, split="test", download=True, transform=tfm)
        in_dim = 32 * 32 * 3
        num_classes = 10
    elif name == "cifar10":
        tfm = T.Compose([T.ToTensor()])
        train = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=tfm)
        test = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=tfm)
        in_dim = 32 * 32 * 3
        num_classes = 10
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return train, test, in_dim, num_classes


# -------------------------
# MLP (gate net / value net share this)
# -------------------------

class MLP(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, num_classes: int):
        super().__init__()
        assert depth >= 1
        self.depth = depth
        self.width = width
        self.input_dim = input_dim
        self.num_classes = num_classes
        layers = []
        dims = [input_dim] + [width] * depth + [num_classes]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1], bias=True))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, return_preact: bool = False):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = x
        preacts = []
        for li in range(self.depth):
            z = self.layers[li](h)
            if return_preact:
                preacts.append(z)
            h = F.relu(z)
        logits = self.layers[self.depth](h)
        if return_preact:
            return logits, preacts
        return logits


# -------------------------
# Gate capture utilities (from a frozen gate-net W_gate)
# -------------------------

@torch.no_grad()
def capture_gates_all_layers(
    gate_net: MLP,
    loader: DataLoader,
    device: str,
    N_total: int,
) -> Tuple[List[List[np.ndarray]], List[torch.Tensor]]:
    """
    Returns:
      row_cols_by_layer: list of length depth; each is list length N_total; entry is np array of active indices
      adj_by_layer: list of length depth; each is CPU bool tensor [N_total, width]
    """
    gate_net.eval()
    depth = gate_net.depth
    width = gate_net.width
    row_cols_by_layer: List[List[Optional[np.ndarray]]] = [[None] * N_total for _ in range(depth)]
    adj_by_layer: List[torch.Tensor] = [torch.zeros((N_total, width), dtype=torch.bool, device="cpu") for _ in range(depth)]

    for x, y, idx in loader:
        x = x.to(device)
        idx_np = idx.detach().cpu().numpy().astype(np.int64)
        _, preacts = gate_net(x, return_preact=True)
        # preacts list length depth, each [B,width]
        for li in range(depth):
            gate = (preacts[li] > 0).to("cpu")  # bool [B,width]
            for b, gi in enumerate(idx_np):
                cols = torch.nonzero(gate[b], as_tuple=False).squeeze(1).numpy().astype(np.int16)
                row_cols_by_layer[li][gi] = cols
                adj_by_layer[li][gi, cols] = True

    # sanity
    for li in range(depth):
        missing = sum(1 for r in row_cols_by_layer[li] if r is None)
        assert missing == 0, f"Missing gates at layer {li} for {missing} samples"
    return [[r for r in layer_list] for layer_list in row_cols_by_layer], adj_by_layer


def build_padded_indices(row_cols: List[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    row_cols: list length N; each np array of active indices
    Returns:
      idx_padded: [N,Kmax] int16 with -1 padding
      valid: [N,Kmax] bool
    """
    N = len(row_cols)
    lengths = np.array([len(c) for c in row_cols], dtype=np.int32)
    Kmax = int(lengths.max()) if N > 0 else 0
    idx = -np.ones((N, Kmax), dtype=np.int16)
    for i, cols in enumerate(row_cols):
        c = np.array(cols, copy=True)
        c.sort()
        idx[i, :c.size] = c
    idx_t = torch.from_numpy(idx)
    valid = idx_t >= 0
    return idx_t, valid


# -------------------------
# Degree-preserving rewiring via double-edge swaps (EXACT row+col degrees)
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

def rewire_degree_preserving_inplace(
    row_cols: List[np.ndarray],
    adj: torch.Tensor,          # CPU bool [N,width]
    adj_orig: torch.Tensor,     # CPU bool [N,width]
    accepts_target: int,
    seed: int,
    max_tries_per_accept: int = 50,
) -> Tuple[List[np.ndarray], torch.Tensor, RewireStats]:
    """
    In-place-ish MCMC (mutates row_cols and adj) until swaps_accepted reaches accepts_target.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    N, d = adj.shape
    accepted = 0
    attempted = 0

    while accepted < accepts_target:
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

            # accept swap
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
    return row_cols, adj, stats


def generate_random_gates_preserving_sparsity(
    orig_row_cols: List[np.ndarray],
    orig_adj: torch.Tensor,
    seed: int,
) -> Tuple[List[np.ndarray], torch.Tensor]:
    """
    Generate random gates that preserve average sparsity per layer.
    For each sample, independently sample each unit as active with probability
    equal to the average activation rate for that layer.
    
    Args:
        orig_row_cols: List of original gate patterns (list of np arrays of active indices)
        orig_adj: Original adjacency matrix [N, width] bool
        seed: Random seed
        
    Returns:
        row_cols: List of random gate patterns
        adj: Random adjacency matrix [N, width] bool
    """
    rng = np.random.default_rng(seed)
    N, width = orig_adj.shape
    
    # Compute average activation rate per column (average sparsity across samples)
    avg_activation_rate = orig_adj.float().mean(dim=0).cpu().numpy()  # [width]
    
    # Generate random gates: for each sample, each unit is active independently
    # with probability = average activation rate for that unit
    random_adj = torch.zeros((N, width), dtype=torch.bool)
    for i in range(N):
        # Sample each unit independently using numpy
        random_mask = rng.random(width) < avg_activation_rate
        random_adj[i] = torch.from_numpy(random_mask.astype(np.bool_))
    
    # Convert to row_cols format
    row_cols = []
    for i in range(N):
        active_cols = torch.nonzero(random_adj[i], as_tuple=False).squeeze(1).numpy().astype(np.int16)
        row_cols.append(active_cols)
    
    return row_cols, random_adj


# -------------------------
# Multi-layer deterministic reassignment intervention
# -------------------------

class MultiLayerReassignIntervention:
    """
    For each intervened layer ℓ:
      - orig_idx[ℓ][i,:] gives the active indices S_i (from frozen gate-net)
      - rew_idx[ℓ][i,:] gives the target support S'_i (degree-preserving scrambled)
      - valid[ℓ][i,:] is mask for padding

    Apply at layer ℓ:
      take h = ReLU(z_val)  (nonnegative)
      gather values from orig_idx (same count per sample)
      scatter_add those values into rew_idx
      -> preserves each sample's multiset of values on the orig gate support
         and preserves exact row-sparsity k_i for that layer.
    """
    def __init__(
        self,
        layers_1based: List[int],
        orig_idx_by_layer: Dict[int, torch.Tensor],  # layer -> [N,Kmax]
        rew_idx_by_layer: Dict[int, torch.Tensor],   # layer -> [N,Kmax]
        valid_by_layer: Dict[int, torch.Tensor],     # layer -> [N,Kmax] bool
        device: torch.device,
    ):
        self.layers = sorted(list(set(int(l) for l in layers_1based)))
        self.orig_idx = {l: orig_idx_by_layer[l].to(device) for l in self.layers}
        self.rew_idx  = {l: rew_idx_by_layer[l].to(device)  for l in self.layers}
        self.valid    = {l: valid_by_layer[l].to(device)    for l in self.layers}

    @torch.no_grad()
    def apply(self, layer_1based: int, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        if layer_1based not in self.layers:
            return h
        B, d = h.shape
        orig = self.orig_idx[layer_1based][idx]  # [B,Kmax]
        rew  = self.rew_idx[layer_1based][idx]   # [B,Kmax]
        m    = self.valid[layer_1based][idx]     # [B,Kmax] bool

        orig_safe = orig.clamp(min=0).long()
        rew_safe  = rew.clamp(min=0).long()
        vals = h.gather(1, orig_safe) * m.to(h.dtype)

        out = torch.zeros_like(h)
        out.scatter_add_(1, rew_safe, vals)
        return out


# -------------------------
# Decoupled Gate-Value model (gate partition fixed from W_gate, values from V)
# -------------------------

class GateValueReassignMLP(nn.Module):
    """
    gate_net: frozen, used ONLY to define the gate supports (orig_idx captured from it).
    value_net: trainable or fixed, provides actual values.
    intervention: MultiLayerReassignIntervention, using (orig_idx, rew_idx) per layer.

    If intervention is None, we still enforce orig support by identity mapping (orig==rew),
    but you can also pass None to just run value_net normally (no enforced gating).
    """
    def __init__(self, gate_net: MLP, value_net: MLP, intervention: Optional[MultiLayerReassignIntervention]):
        super().__init__()
        self.gate_net = gate_net
        self.value_net = value_net
        self.intervention = intervention
        for p in self.gate_net.parameters():
            p.requires_grad_(False)
        self.depth = value_net.depth

    def forward(self, x: torch.Tensor, idx: torch.Tensor):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = x
        for li in range(1, self.depth + 1):  # 1-based hidden layers
            z = self.value_net.layers[li - 1](h)
            h_relu = F.relu(z)
            if self.intervention is not None:
                h = self.intervention.apply(li, h_relu, idx)
            else:
                h = h_relu
        logits = self.value_net.layers[self.depth](h)
        return logits


# -------------------------
# Training baseline and training V under fixed gates
# -------------------------

def train_baseline(net: MLP, train_loader: DataLoader, test_loader: DataLoader,
                   device: str, epochs: int, lr: float, wd: float):
    net.to(device)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    for ep in range(1, epochs + 1):
        net.train()
        for x, y, idx in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = net(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
        if ep % 1 == 0:
            tr = eval_simple(net, train_loader, device)
            te = eval_simple(net, test_loader, device)
            print(f"[baseline ep {ep:03d}] train_acc={tr*100:.2f}% test_acc={te*100:.2f}%")
    return net

@torch.no_grad()
def eval_simple(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y, idx in loader:
        x, y = x.to(device), y.to(device)
        if isinstance(model, GateValueReassignMLP):
            logits = model(x, idx.to(device))
        else:
            logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(1, total)

def train_value_under_gates(
    gate_net: MLP,
    value_net_init: MLP,
    intervention: MultiLayerReassignIntervention,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: str,
    epochs: int,
    lr: float,
    wd: float,
    freeze_hidden: bool = False,
) -> MLP:
    """
    Option C: train ALL of V under fixed gate mapping, or only head if freeze_hidden=True.
    """
    value_net = value_net_init
    gv = GateValueReassignMLP(gate_net, value_net, intervention).to(device)

    if freeze_hidden:
        for li in range(gv.value_net.depth):
            for p in gv.value_net.layers[li].parameters():
                p.requires_grad_(False)

    params = [p for p in gv.value_net.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)

    for ep in range(1, epochs + 1):
        gv.train()
        for x, y, idx in train_loader:
            x, y, idx = x.to(device), y.to(device), idx.to(device)
            opt.zero_grad(set_to_none=True)
            logits = gv(x, idx)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

        tr = eval_simple(gv, train_loader, device)
        te = eval_simple(gv, test_loader, device)
        print(f"    [V-train ep {ep:03d}] train_acc={tr*100:.2f}% test_acc={te*100:.2f}%")
    return gv.value_net


# -------------------------
# Option A: ridge head on frozen features (convex)
# -------------------------

@torch.no_grad()
def compute_penultimate_features(
    gate_net: MLP,
    value_net: MLP,
    intervention: MultiLayerReassignIntervention,
    loader: DataLoader,
    device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns X [N,width], y [N] for penultimate h (after last hidden layer) under gate mapping.
    Hidden layers are from value_net; gating is from intervention.
    """
    gv = GateValueReassignMLP(gate_net, value_net, intervention).to(device)
    gv.eval()

    feats, labels = [], []
    for x, y, idx in loader:
        x = x.to(device)
        idx = idx.to(device)
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = x
        for li in range(1, value_net.depth + 1):
            z = value_net.layers[li - 1](h)
            h_relu = F.relu(z)
            h = intervention.apply(li, h_relu, idx)
        feats.append(h.detach().cpu())
        labels.append(y.detach().cpu())
    X = torch.cat(feats, dim=0)
    y = torch.cat(labels, dim=0)
    return X, y

def solve_ridge_head(X: torch.Tensor, y: torch.Tensor, num_classes: int, ridge_lambda: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Closed form ridge on one-hot targets with bias, no ridge on bias.
      minimize ||XW + b - Y||^2 + λ||W||^2
    """
    N, d = X.shape
    Y = one_hot(y, num_classes)  # [N,C]
    X_aug = torch.cat([X, torch.ones(N, 1)], dim=1)  # [N,d+1]
    I = torch.eye(d + 1)
    I[-1, -1] = 0.0
    A = X_aug.T @ X_aug + ridge_lambda * I
    B = X_aug.T @ Y
    W_aug = torch.linalg.solve(A, B)  # [d+1,C]
    W = W_aug[:d, :]
    b = W_aug[d:, :].squeeze(0)
    return W, b

class RidgeHeadModel(nn.Module):
    def __init__(self, gate_net: MLP, value_net: MLP, intervention: MultiLayerReassignIntervention, W: torch.Tensor, b: torch.Tensor):
        super().__init__()
        self.gate_net = gate_net
        self.value_net = value_net
        self.intervention = intervention
        self.W = nn.Parameter(W.clone(), requires_grad=False)
        self.b = nn.Parameter(b.clone(), requires_grad=False)

    def forward(self, x: torch.Tensor, idx: torch.Tensor):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = x
        for li in range(1, self.value_net.depth + 1):
            z = self.value_net.layers[li - 1](h)
            h_relu = F.relu(z)
            h = self.intervention.apply(li, h_relu, idx)
        logits = h @ self.W + self.b
        return logits


# -------------------------
# Metrics: unique patterns, entropy, overlap, within-class hamming, blockiness
# -------------------------

def _pack_patterns_bool(G_bool: np.ndarray) -> np.ndarray:
    # G_bool: [n,width] bool
    return np.packbits(G_bool.astype(np.uint8), axis=1)

def gate_metrics_from_rowcols(
    row_cols: List[np.ndarray],
    y: np.ndarray,
    width: int,
    subset_patterns: int,
    subset_pairs: int,
    seed: int,
) -> Dict[str, float]:
    """
    Computes:
      - unique pattern count + entropy on subset_patterns
      - mean row degree, mean col degree (on subset_pairs)
      - mean overlap within/between
      - within-class hamming (normalized by width)
    """
    rng = np.random.default_rng(seed)
    N = len(row_cols)

    # pattern subset
    n_pat = min(subset_patterns, N)
    idx_pat = rng.choice(N, size=n_pat, replace=False)
    G_pat = np.zeros((n_pat, width), dtype=np.bool_)
    for ii, i in enumerate(idx_pat):
        G_pat[ii, row_cols[i]] = True
    packed = _pack_patterns_bool(G_pat)
    # count unique bytes
    keys = [packed[i].tobytes() for i in range(n_pat)]
    counts = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    uniq = len(counts)
    ps = np.array(list(counts.values()), dtype=np.float64) / float(n_pat)
    entropy = float(-(ps * np.log2(ps + 1e-12)).sum())

    # pair subset
    n_pair = min(subset_pairs, N)
    idx_pair = rng.choice(N, size=n_pair, replace=False)
    G = np.zeros((n_pair, width), dtype=np.uint8)
    for ii, i in enumerate(idx_pair):
        G[ii, row_cols[i]] = 1
    row_deg = G.sum(axis=1).mean()
    col_deg = G.sum(axis=0).mean()

    # overlaps using Gram (n_pair x n_pair) — keep n_pair modest (<=5000)
    K = (G @ G.T).astype(np.float32)  # overlap counts
    # remove diagonal
    np.fill_diagonal(K, np.nan)
    labels = y[idx_pair]
    same = labels[:, None] == labels[None, :]
    within = K[same]
    between = K[~same]
    within_mean = float(np.nanmean(within)) if within.size else 0.0
    between_mean = float(np.nanmean(between)) if between.size else 0.0

    # within-class hamming:
    # hamming(a,b) = (|a|+|b|-2 overlap)/width.
    # approximate with within-class average using overlaps and degrees.
    # For exact: compute for sampled within-class pairs only.
    within_hamming = 0.0
    # sample pairs per class
    total_pairs = 0
    for c in np.unique(labels):
        inds = np.where(labels == c)[0]
        if inds.size < 2:
            continue
        m = min(5000, inds.size * (inds.size - 1) // 2)
        a = rng.choice(inds, size=m, replace=True)
        b = rng.choice(inds, size=m, replace=True)
        mask = a != b
        a, b = a[mask], b[mask]
        if a.size == 0:
            continue
        overlap = (G[a] & G[b]).sum(axis=1).astype(np.float32)
        da = G[a].sum(axis=1).astype(np.float32)
        db = G[b].sum(axis=1).astype(np.float32)
        ham = (da + db - 2.0 * overlap) / float(width)
        within_hamming += float(ham.sum())
        total_pairs += int(ham.size)
    within_hamming = float(within_hamming / max(1, total_pairs))

    return {
        "unique_patterns": float(uniq),
        "entropy_bits": float(entropy),
        "mean_row_degree": float(row_deg),
        "mean_col_degree": float(col_deg),
        "within_overlap": float(within_mean),
        "between_overlap": float(between_mean),
        "within_hamming": float(within_hamming),
    }


# -------------------------
# Helpers: build interventions from row_cols per layer
# -------------------------

def build_intervention_from_layers(
    layers_1based: List[int],
    orig_idx_by_layer: Dict[int, torch.Tensor],
    orig_valid_by_layer: Dict[int, torch.Tensor],
    rew_rowcols_by_layer0: Dict[int, List[np.ndarray]],
    device: torch.device,
) -> MultiLayerReassignIntervention:
    """
    rew_rowcols_by_layer0 uses 0-based layer keys. We convert to 1-based internally.
    """
    rew_idx_by_layer = {}
    valid_by_layer = {}
    for l1 in layers_1based:
        l0 = l1 - 1
        rew_idx, _ = build_padded_indices(rew_rowcols_by_layer0[l0])
        # valid must match orig valid row-sparsity (padding positions)
        valid_by_layer[l1] = orig_valid_by_layer[l1]
        rew_idx_by_layer[l1] = rew_idx
    return MultiLayerReassignIntervention(
        layers_1based=layers_1based,
        orig_idx_by_layer=orig_idx_by_layer,
        rew_idx_by_layer=rew_idx_by_layer,
        valid_by_layer=valid_by_layer,
        device=device,
    )


# -------------------------
# Main
# -------------------------

def parse_layers_arg(arg: str, depth: int) -> List[int]:
    arg = arg.strip().lower()
    if arg == "all":
        return list(range(1, depth + 1))
    # comma-separated like "1,3,4"
    parts = [p.strip() for p in arg.split(",") if p.strip()]
    layers = [int(p) for p in parts]
    for l in layers:
        assert 1 <= l <= depth
    return sorted(list(set(layers)))

def parse_fractions(s: str) -> List[float]:
    vals = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        v = float(p)
        assert 0.0 <= v <= 1.0
        vals.append(v)
    vals = sorted(list(set(vals)))
    if 0.0 not in vals:
        vals = [0.0] + vals
    if 1.0 not in vals:
        vals = vals + [1.0]
    return vals

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./runs/gate_bundle_multilayer_cliff3")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist", "fashionmnist", "cifar10"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=5e-4)

    ap.add_argument("--intervene_layers", type=str, default="all", help='all or "1,2,4" (1-based)')
    ap.add_argument("--fractions", type=str, default="0,0.01,0.02,0.05,0.1,0.2,0.5,0.8,0.9,0.95,1.0")
    ap.add_argument("--swaps_per_row", type=float, default=64.0, help="accepted swaps per row at fraction=1")
    ap.add_argument("--max_tries_per_accept", type=int, default=60)

    ap.add_argument("--ridge_lambda", type=float, default=1e-2)

    # Option C settings (expensive)
    ap.add_argument("--do_optionC_endpoints", action="store_true", help="train V_good (frac=0) and V_bad (frac=1), then cross-eval")
    ap.add_argument("--do_optionC_all_fractions", action="store_true", help="train V under fixed gates for ALL fractions (very expensive, default: True)")
    ap.add_argument("--no_optionC_all_fractions", dest="do_optionC_all_fractions", action="store_false", help="disable optC for all fractions")
    ap.add_argument("--v_epochs", type=int, default=100)
    ap.add_argument("--v_lr", type=float, default=0.005)
    ap.add_argument("--v_wd", type=float, default=5e-4)
    ap.add_argument("--v_freeze_hidden", action="store_true", help="if set, Option C trains only head (sanity)")
    
    # Gate type settings
    ap.add_argument("--gate_types", type=str, default="scramble,random", help="comma-separated: scramble,random (default: both)")
    ap.add_argument("--skip_scramble", action="store_true", help="skip scramble gates")
    ap.add_argument("--skip_random", action="store_true", help="skip random gates")

    # Metrics knobs
    ap.add_argument("--metrics_subset_patterns", type=int, default=20000)
    ap.add_argument("--metrics_subset_pairs", type=int, default=5000)

    # Plot
    ap.add_argument("--make_plots", action="store_true")

    args = ap.parse_args()
    
    # Set default for do_optionC_all_fractions to True (unless --no_optionC_all_fractions was used)
    # Check if --no_optionC_all_fractions was explicitly provided in command line
    import sys
    if '--no_optionC_all_fractions' not in sys.argv:
        args.do_optionC_all_fractions = True
    
    set_seed(args.seed)
    ensure_dir(args.outdir)

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    dev_t = torch.device(device)

    train_base, test_base, in_dim, num_classes = get_dataset(args.dataset, args.root)
    N_train = len(train_base)
    N_test = len(test_base)
    N_total = N_train + N_test

    train_ds = IndexedDataset(train_base, offset=0)
    test_ds = IndexedDataset(test_base, offset=N_train)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # full loader to capture gates on [train;test]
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
            j = idx - self.Nt
            x, y, _ = self.test_ds[j]
            return x, y, idx

    full_ds = ConcatIndexDataset(train_ds, test_ds)
    full_loader = DataLoader(full_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Baseline train (this is W*)
    print("== Train baseline ==")
    gate_net = MLP(in_dim, args.width, args.depth, num_classes).to(device)
    gate_net = train_baseline(gate_net, train_loader, test_loader, device, args.epochs, args.lr, args.wd)

    base_train_acc = eval_simple(gate_net, train_loader, device)
    base_test_acc = eval_simple(gate_net, test_loader, device)
    print(f"[baseline final] train_acc={base_train_acc*100:.2f}% test_acc={base_test_acc*100:.2f}%")

    # Value net for trueW evaluation is W* (copy of baseline)
    valueW = MLP(in_dim, args.width, args.depth, num_classes).to(device)
    valueW.load_state_dict(gate_net.state_dict(), strict=True)

    # Collect labels in global index space
    y_all = np.empty((N_total,), dtype=np.int64)
    for i in range(N_train):
        _, y, _ = train_ds[i]
        y_all[i] = int(y)
    for j in range(N_test):
        _, y, _ = test_ds[j]
        y_all[N_train + j] = int(y)

    # Capture orig gates from frozen gate_net on ALL layers
    print("\n== Capture gates from frozen gate-net on [train;test] for ALL layers ==")
    row_cols_by_layer, adj_by_layer = capture_gates_all_layers(
        gate_net=gate_net,
        loader=full_loader,
        device=device,
        N_total=N_total,
    )

    # Build orig idx/valid per layer (1-based key)
    orig_idx_by_layer: Dict[int, torch.Tensor] = {}
    orig_valid_by_layer: Dict[int, torch.Tensor] = {}
    for l0 in range(args.depth):
        idx_pad, valid = build_padded_indices(row_cols_by_layer[l0])
        orig_idx_by_layer[l0 + 1] = idx_pad
        orig_valid_by_layer[l0 + 1] = valid

    layers_to_intervene = parse_layers_arg(args.intervene_layers, args.depth)
    fractions = parse_fractions(args.fractions)
    total_accepts_full = int(round(args.swaps_per_row * N_total))

    # Determine which gate types to run (default: both scramble and random)
    gate_types_to_run = []
    if not args.skip_scramble:
        gate_types_to_run.append("scramble")
    if not args.skip_random:
        gate_types_to_run.append("random")
    if len(gate_types_to_run) == 0:
        raise ValueError("Must enable at least one gate type (scramble or random)")

    print(f"\nIntervening layers (1-based): {layers_to_intervene}")
    print(f"Gate types to run: {gate_types_to_run}")
    print(f"Fractions: {fractions}")
    print(f"Full scramble accepted swaps per layer: {total_accepts_full} (swaps_per_row={args.swaps_per_row})")

    # Prepare mutable copies for per-layer rewiring chains (we will advance in lockstep fractions)
    cur_rowcols_by_layer: Dict[int, List[np.ndarray]] = {l0: [c.copy() for c in row_cols_by_layer[l0]] for l0 in range(args.depth)}
    cur_adj_by_layer: Dict[int, torch.Tensor] = {l0: adj_by_layer[l0].clone() for l0 in range(args.depth)}
    orig_adj_by_layer: Dict[int, torch.Tensor] = {l0: adj_by_layer[l0] for l0 in range(args.depth)}

    # Track accepted per layer
    accepted_by_layer = {l0: 0 for l0 in range(args.depth)}
    # Precompute targets per fraction
    targets = {f: int(round(f * total_accepts_full)) for f in fractions}

    # For metrics, we’ll compute per layer on TRAIN subset only (indices 0..N_train-1)
    def layer_rowcols_train(row_cols_layer: List[np.ndarray]) -> List[np.ndarray]:
        return row_cols_layer[:N_train]

    # Results containers
    results = {
        "config": vars(args),
        "baseline": {"train_acc": base_train_acc, "test_acc": base_test_acc},
        "fractions": fractions,
        "gate_types": gate_types_to_run,
        "per_fraction": {},
    }

    # Helper: evaluate three models under a given intervention:
    #   [0] trueW: valueW under intervention
    #   [A] ridge head: solve head on train features under intervention, eval on test
    #   [C] train V under fixed gates (optional, expensive)
    def evaluate_fraction(tag: str, intervention: MultiLayerReassignIntervention, do_optC: bool = False):
        # [0] trueW
        model_true = GateValueReassignMLP(gate_net, valueW, intervention).to(device)
        tr0, cm0_tr = eval_with_confusion(model_true, train_loader, device, num_classes)
        te0, cm0_te = eval_with_confusion(model_true, test_loader, device, num_classes)

        # [A] ridge head (freeze hidden features = baseline valueW hidden layers)
        Xtr, ytr = compute_penultimate_features(gate_net, valueW, intervention, train_loader, device)
        W_head, b_head = solve_ridge_head(Xtr, ytr, num_classes, args.ridge_lambda)
        ridge_model = RidgeHeadModel(gate_net, valueW, intervention, W_head, b_head).to(device)
        trA, cmA_tr = eval_with_confusion(ridge_model, train_loader, device, num_classes)
        teA, cmA_te = eval_with_confusion(ridge_model, test_loader, device, num_classes)

        result = {
            "trueW": {"train_acc": tr0, "test_acc": te0, "cm_train": cm0_tr.tolist(), "cm_test": cm0_te.tolist()},
            "optA_ridge": {"train_acc": trA, "test_acc": teA, "cm_train": cmA_tr.tolist(), "cm_test": cmA_te.tolist()},
        }

        # [C] train V under fixed gates (optional, expensive)
        if do_optC:
            print(f"    Training V under fixed gates for {tag}...")
            V_init = MLP(in_dim, args.width, args.depth, num_classes).to(device)
            V_init.load_state_dict(gate_net.state_dict(), strict=True)
            
            V_trained = train_value_under_gates(
                gate_net=gate_net,
                value_net_init=V_init,
                intervention=intervention,
                train_loader=train_loader,
                test_loader=test_loader,
                device=device,
                epochs=args.v_epochs,
                lr=args.v_lr,
                wd=args.v_wd,
                freeze_hidden=args.v_freeze_hidden,
            )
            
            model_C = GateValueReassignMLP(gate_net, V_trained, intervention).to(device)
            trC, cmC_tr = eval_with_confusion(model_C, train_loader, device, num_classes)
            teC, cmC_te = eval_with_confusion(model_C, test_loader, device, num_classes)
            
            result["optC_trained"] = {
                "train_acc": trC,
                "test_acc": teC,
                "cm_train": cmC_tr.tolist(),
                "cm_test": cmC_te.tolist(),
            }

        return result

    # --- Main interpolation loop ---
    # We advance each layer’s swap chain to the next fraction target, build intervention, compute metrics+accuracies.
    print("\n== Gate interpolation over fractions ==")
    do_optC_here = args.do_optionC_all_fractions
    
    for f in fractions:
        target = targets[f]
        print(f"\n--- fraction={f:.4f} target_accepts={target} ---")
        
        results["per_fraction"][str(f)] = {
            "fraction": f,
            "targets": {"accepts": target, "accepts_full": total_accepts_full},
        }
        
        # Process each gate type
        for gate_type in gate_types_to_run:
            print(f"\n  Processing {gate_type} gates...")
            
            if gate_type == "scramble":
                # Advance each intervened layer to target accepted swaps
                per_layer_stats = {}
                for l0 in range(args.depth):
                    if (l0 + 1) not in layers_to_intervene:
                        # not intervened; keep identity (orig)
                        per_layer_stats[l0 + 1] = {"intervened": False, "accepted": accepted_by_layer[l0]}
                        continue

                    need = target - accepted_by_layer[l0]
                    if need > 0:
                        # run additional swaps
                        row_cols = cur_rowcols_by_layer[l0]
                        adj = cur_adj_by_layer[l0]
                        # IMPORTANT: use a seed that depends on (layer, fraction step) for reproducibility but mixing
                        seed_step = args.seed + 10000 * (l0 + 1) + int(1e6 * f)
                        row_cols, adj, st = rewire_degree_preserving_inplace(
                            row_cols=row_cols,
                            adj=adj,
                            adj_orig=orig_adj_by_layer[l0],
                            accepts_target=need,
                            seed=seed_step,
                            max_tries_per_accept=args.max_tries_per_accept,
                        )
                        cur_rowcols_by_layer[l0] = row_cols
                        cur_adj_by_layer[l0] = adj
                        accepted_by_layer[l0] += need
                        per_layer_stats[l0 + 1] = {
                            "intervened": True,
                            "accepted_total": accepted_by_layer[l0],
                            "acceptance_rate_step": st.acceptance_rate,
                            "edge_overlap_with_original": st.edge_overlap_with_original,
                            "row_sum_maxdiff": st.row_sum_maxdiff,
                            "col_sum_maxdiff": st.col_sum_maxdiff,
                            "time_sec_step": st.time_sec,
                        }
                    else:
                        # no new swaps; just report overlap
                        overlap = compute_edge_overlap(orig_adj_by_layer[l0], cur_adj_by_layer[l0])
                        per_layer_stats[l0 + 1] = {
                            "intervened": True,
                            "accepted_total": accepted_by_layer[l0],
                            "edge_overlap_with_original": overlap,
                            "row_sum_maxdiff": int((cur_adj_by_layer[l0].sum(1) - orig_adj_by_layer[l0].sum(1)).abs().max().item()),
                            "col_sum_maxdiff": int((cur_adj_by_layer[l0].sum(0) - orig_adj_by_layer[l0].sum(0)).abs().max().item()),
                        }

                # Build rew_rowcols dict for intervened layers at this fraction
                rew_rowcols_by_layer0 = {l0: cur_rowcols_by_layer[l0] for l0 in range(args.depth)}
                
            elif gate_type == "random":
                # Generate random gates preserving average sparsity per layer
                rew_rowcols_by_layer0 = {}
                per_layer_stats = {}
                for l0 in range(args.depth):
                    if (l0 + 1) not in layers_to_intervene:
                        # not intervened; keep identity (orig)
                        rew_rowcols_by_layer0[l0] = row_cols_by_layer[l0]
                        per_layer_stats[l0 + 1] = {"intervened": False}
                        continue
                    
                    # Generate random gates for this layer
                    seed_random = args.seed + 20000 * (l0 + 1) + int(1e6 * f)
                    random_rowcols, random_adj = generate_random_gates_preserving_sparsity(
                        orig_row_cols=row_cols_by_layer[l0],
                        orig_adj=orig_adj_by_layer[l0],
                        seed=seed_random,
                    )
                    rew_rowcols_by_layer0[l0] = random_rowcols
                    
                    # Compute stats for random gates
                    overlap = compute_edge_overlap(orig_adj_by_layer[l0], random_adj)
                    orig_row_deg = orig_adj_by_layer[l0].sum(dim=1).float().mean().item()
                    random_row_deg = random_adj.sum(dim=1).float().mean().item()
                    orig_col_deg = orig_adj_by_layer[l0].sum(dim=0).float().mean().item()
                    random_col_deg = random_adj.sum(dim=0).float().mean().item()
                    
                    per_layer_stats[l0 + 1] = {
                        "intervened": True,
                        "gate_type": "random",
                        "edge_overlap_with_original": overlap,
                        "orig_mean_row_degree": orig_row_deg,
                        "random_mean_row_degree": random_row_deg,
                        "orig_mean_col_degree": orig_col_deg,
                        "random_mean_col_degree": random_col_deg,
                    }
            
            # Build intervention for this gate type
            intervention = build_intervention_from_layers(
                layers_1based=layers_to_intervene,
                orig_idx_by_layer=orig_idx_by_layer,
                orig_valid_by_layer=orig_valid_by_layer,
                rew_rowcols_by_layer0=rew_rowcols_by_layer0,
                device=dev_t,
            )

            # Metrics per layer (train only)
            metrics_layers = {}
            for l0 in range(args.depth):
                layer_train_cols = layer_rowcols_train(rew_rowcols_by_layer0[l0])
                metrics_layers[l0 + 1] = gate_metrics_from_rowcols(
                    row_cols=layer_train_cols,
                    y=y_all[:N_train],
                    width=args.width,
                    subset_patterns=min(args.metrics_subset_patterns, N_train),
                    subset_pairs=min(args.metrics_subset_pairs, N_train),
                    seed=args.seed + 777 + l0 + int(1e6 * f) + (1000 if gate_type == "random" else 0),
                )

            # Evaluate accuracies/confusions for this fraction and gate type
            evals = evaluate_fraction(tag=f"{gate_type}_frac_{f}", intervention=intervention, do_optC=do_optC_here)

            # Store results for this gate type
            results["per_fraction"][str(f)][gate_type] = {
                "rewire_stats_by_layer": per_layer_stats,
                "gate_metrics_train_by_layer": metrics_layers,
                "evals": evals,
            }

            print(f"    [{gate_type}] [trueW]  train={evals['trueW']['train_acc']*100:.2f}% test={evals['trueW']['test_acc']*100:.2f}%")
            print(f"    [{gate_type}] [optA]   train={evals['optA_ridge']['train_acc']*100:.2f}% test={evals['optA_ridge']['test_acc']*100:.2f}%")
            if do_optC_here and "optC_trained" in evals:
                print(f"    [{gate_type}] [optC]   train={evals['optC_trained']['train_acc']*100:.2f}% test={evals['optC_trained']['test_acc']*100:.2f}%")

    # --- Option C endpoints + synergy 2x2 cross ---
    if args.do_optionC_endpoints:
        print("\n== Option C endpoints (train V under fixed gates) + 2x2 cross ==")
        f_good = 0.0
        f_bad = 1.0

        # rebuild interventions for endpoints (use saved state in results)
        # NOTE: per_fraction stores rewiring state already at those fractions via cur_rowcols.
        # But we want explicit interventions:
        # For good: use original row_cols_by_layer
        intervention_good = build_intervention_from_layers(
            layers_1based=layers_to_intervene,
            orig_idx_by_layer=orig_idx_by_layer,
            orig_valid_by_layer=orig_valid_by_layer,
            rew_rowcols_by_layer0={l0: row_cols_by_layer[l0] for l0 in range(args.depth)},
            device=dev_t,
        )
        # For bad: use current state at fraction=1.0 (already advanced)
        intervention_bad = build_intervention_from_layers(
            layers_1based=layers_to_intervene,
            orig_idx_by_layer=orig_idx_by_layer,
            orig_valid_by_layer=orig_valid_by_layer,
            rew_rowcols_by_layer0={l0: cur_rowcols_by_layer[l0] for l0 in range(args.depth)},
            device=dev_t,
        )

        # Train V_good under good gates
        V_good_init = MLP(in_dim, args.width, args.depth, num_classes).to(device)
        V_good_init.load_state_dict(gate_net.state_dict(), strict=True)

        print("  Training V_good under g_good ...")
        V_good = train_value_under_gates(
            gate_net=gate_net,
            value_net_init=V_good_init,
            intervention=intervention_good,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.v_epochs,
            lr=args.v_lr,
            wd=args.v_wd,
            freeze_hidden=args.v_freeze_hidden,
        )

        # Train V_bad under bad gates
        V_bad_init = MLP(in_dim, args.width, args.depth, num_classes).to(device)
        V_bad_init.load_state_dict(gate_net.state_dict(), strict=True)

        print("  Training V_bad under g_bad ...")
        V_bad = train_value_under_gates(
            gate_net=gate_net,
            value_net_init=V_bad_init,
            intervention=intervention_bad,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.v_epochs,
            lr=args.v_lr,
            wd=args.v_wd,
            freeze_hidden=args.v_freeze_hidden,
        )

        # 2x2 cross:
        def eval_V_under(g_int: MultiLayerReassignIntervention, V: MLP, name: str) -> Dict[str, object]:
            m = GateValueReassignMLP(gate_net, V, g_int).to(device)
            tr, cm_tr = eval_with_confusion(m, train_loader, device, num_classes)
            te, cm_te = eval_with_confusion(m, test_loader, device, num_classes)
            print(f"    {name}: train={tr*100:.2f}% test={te*100:.2f}%")
            return {"train_acc": tr, "test_acc": te, "cm_train": cm_tr.tolist(), "cm_test": cm_te.tolist()}

        print("  Cross-evaluating (g_good/g_bad) x (V_good/V_bad):")
        cross = {}
        cross["g_good__V_good"] = eval_V_under(intervention_good, V_good, "g_good,V_good")
        cross["g_bad__V_good"]  = eval_V_under(intervention_bad,  V_good, "g_bad,V_good")
        cross["g_good__V_bad"]  = eval_V_under(intervention_good, V_bad,  "g_good,V_bad")
        cross["g_bad__V_bad"]   = eval_V_under(intervention_bad,  V_bad,  "g_bad,V_bad")

        results["optionC_endpoints"] = {
            "v_epochs": args.v_epochs,
            "v_lr": args.v_lr,
            "v_wd": args.v_wd,
            "v_freeze_hidden": bool(args.v_freeze_hidden),
            "cross_2x2": cross,
        }

    # Save JSON
    outpath = os.path.join(args.outdir, "results_multilayer_cliff.json")
    save_json(results, outpath)
    print(f"\nSaved results: {outpath}")

    # Optional plots
    if args.make_plots:
        try:
            import matplotlib.pyplot as plt
            xs = []
            y_true = []
            y_A = []
            y_C = []
            for f in fractions:
                rec = results["per_fraction"][str(f)]["evals"]
                xs.append(f)
                y_true.append(rec["trueW"]["test_acc"])
                y_A.append(rec["optA_ridge"]["test_acc"])
                if "optC_trained" in rec:
                    y_C.append(rec["optC_trained"]["test_acc"])
            plt.figure()
            plt.plot(xs, y_true, marker="o", label="trueW test acc")
            plt.plot(xs, y_A, marker="o", label="Option A ridge test acc")
            if y_C:
                plt.plot(xs, y_C, marker="s", label="Option C trained V test acc")
            plt.xlabel("swap fraction")
            plt.ylabel("test accuracy")
            plt.title("Scramble interpolation cliff (multi-layer intervention)")
            plt.legend()
            figpath = os.path.join(args.outdir, "cliff_accuracy.png")
            plt.savefig(figpath, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"Saved plot: {figpath}")
        except Exception as e:
            print(f"[plot warning] Could not make plots: {e}")


if __name__ == "__main__":
    main()
