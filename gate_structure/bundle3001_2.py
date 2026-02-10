#!/usr/bin/env python3
"""
Single-layer degree-preserving gate rewiring (row+col degrees EXACT),
sign-consistent, with DETERMINISTIC value assignment (no per-forward randomness),
and refit that can actually converge.

Key design choices to make the causal claim "waterproof":
  1) Rewire ONE layer ℓ at a time, leaving layers < ℓ unchanged.
     -> guarantees the number of positives at layer ℓ matches stored row degrees,
        so fill_frac should be ~0 (no epsilon filler confound).

  2) Deterministic assignment of values onto the rewired active set.
     -> the intervened network is fixed, so refit is well-posed.

  3) Refitting freezes layers <= ℓ (to keep "amount of gating" fixed exactly),
     and trains only downstream layers (>ℓ), plus optional ablations (head only / last2).

Dataset: SVHN(flat), MNIST(flat), or CIFAR-10(flat).

Outputs:
  - baseline train/test metrics
  - rewired (no refit) train/test metrics
  - refit results (head / last2 / downstream) train/test metrics
  - mixing diagnostics: acceptance rate, edge overlap curve, exact row/col sum checks
  - bundle-ish metrics on a subset: effrank, label CKA, eigenmass, blockiness, within-class hamming

Run example:
  python bundle_single_layer_rewire.py --dataset svhn --layer 3 --width 512 --depth 4 \
      --epochs 40 --refit_epochs 80 --swaps_per_row 32 --rewire_chains 3 --device cuda

Notes:
  - This uses a simple, scalable double-edge-swap that preserves row & column degrees exactly.
  - Uses a boolean adjacency matrix (N x d) on CPU for O(1) membership tests.
"""

import argparse
import os
import time
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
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
    elif name == "cifar10":
        tfm = transforms.Compose([transforms.ToTensor()])
        train = datasets.CIFAR10(root, train=True, download=True, transform=tfm)
        test = datasets.CIFAR10(root, train=False, download=True, transform=tfm)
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
        # Flatten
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
    Stores a fixed rewired mask (active indices) per sample for ONE layer.
    Applies: take original ReLU outputs h (nonnegative), which have support S_i (k_i positives),
    and reassign those k_i positive values to the rewired support S'_i deterministically.

    Deterministic assignment strategy:
      - use S_i sorted by neuron index as "source order"
      - use S'_i sorted by neuron index as "target order"
      - set h_tilde[i, S'_i[j]] = h[i, S_i[j]] for j=0..k_i-1

    This preserves EXACT per-sample number of nonzeros (k_i) and EXACT multiset of positive values.
    No per-forward randomness. No eps filler (should be unnecessary if layer<ℓ frozen).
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
        # Move to device for fast batch indexing
        self.orig_idx = orig_idx_padded.to(device)
        self.rew_idx = rew_idx_padded.to(device)
        self.valid = valid_mask.to(device)

    @torch.no_grad()
    def apply(self, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """
        h: [B, d] nonnegative ReLU outputs at layer ℓ
        idx: [B] global sample indices in the concatenated dataset space
        """
        B, d = h.shape
        orig = self.orig_idx[idx]          # [B, Kmax]
        rew = self.rew_idx[idx]            # [B, Kmax]
        m = self.valid[idx]                # [B, Kmax]

        # Replace padding -1 with 0 for gather/scatter safety
        # gather/scatter require int64 indices
        orig_safe = orig.clamp(min=0).to(torch.long)
        rew_safe = rew.clamp(min=0).to(torch.long)

        # Gather source values and zero-out invalids
        vals = h.gather(1, orig_safe)      # [B, Kmax]
        vals = vals * m

        # Scatter into new positions
        out = torch.zeros_like(h)
        out.scatter_add_(1, rew_safe, vals)  # add zeros on padding doesn't hurt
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
    # Freeze selected params by name prefix (e.g., freeze layers <=ℓ)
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
      adj_bool: torch.bool [N_total, width] on CPU (for fast membership checks & overlap computation)
    """
    model.eval()
    row_cols: List[Optional[np.ndarray]] = [None] * N_total
    adj = torch.zeros((N_total, width), dtype=torch.bool, device="cpu")

    for x, y, idx in loader:
        x = x.to(device)
        idx = idx.cpu().numpy().astype(np.int64)  # global indices

        # forward with layer stats
        logits, stats = model(x, idx=None, intervention=None, return_layer_stats=True)
        # stats is list for each hidden layer
        gate = stats[layer - 1][2].to("cpu")  # [B, width] bool

        for bi, gi in enumerate(idx):
            cols = torch.nonzero(gate[bi], as_tuple=False).squeeze(1).numpy().astype(np.int16)
            row_cols[gi] = cols
            adj[gi, cols] = True

    # Sanity: no missing rows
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
    # overlap = |E∩E'| / |E|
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
    """
    Returns rewired row_cols and adj, with EXACT row and col degrees preserved.
    Algorithm:
      - randomly pick two distinct rows r1,r2
      - pick random active edge from each: (r1,c1), (r2,c2)
      - propose swapping endpoints to (r1,c2), (r2,c1)
      - accept if it doesn't create duplicate edges
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    N, d = adj_orig.shape

    # Copy current state
    adj = adj_orig.clone()  # CPU bool
    row_cols = [cols.copy() for cols in row_cols_orig]

    target_accepts = int(round(swaps_per_row * N))
    accepted = 0
    attempted = 0

    # For overlap curve
    curve = []
    next_mark = 1
    marks = set()
    if log_curve and curve_points > 0:
        for k in range(1, curve_points + 1):
            marks.add(int(k * target_accepts / curve_points))

    while accepted < target_accepts:
        # Try up to max_tries_per_accept proposals per needed acceptance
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

            # Check duplicates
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
            # couldn't find a valid swap quickly; continue (graph may be near-saturated in some rows)
            continue

        accepted += 1
        if log_curve and accepted in marks:
            curve.append((accepted, compute_edge_overlap(adj_orig, adj)))

    # Exact degree checks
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
    """
    Returns:
      idx_padded: int16 tensor [N, Kmax] with -1 padding, rows sorted ascending
      valid_mask: bool tensor [N, Kmax]
    """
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
# Bundle-ish metrics on a subset
# -------------------------
def _center_gram(K: torch.Tensor) -> torch.Tensor:
    # K: [n,n]
    n = K.size(0)
    H = torch.eye(n, device=K.device) - (1.0 / n) * torch.ones((n, n), device=K.device)
    return H @ K @ H


@torch.no_grad()
def gate_kernel_from_indices(
    idx_padded: torch.Tensor,  # [N, Kmax] int16/-1 padded
    valid: torch.Tensor,       # [N, Kmax] bool
    subset_idx: torch.Tensor,  # [n] long
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Build gate matrix G_sub [n,width] bool from padded indices, then K = G G^T (float).
    """
    idx_sub = idx_padded[subset_idx].to(device)  # [n,Kmax]
    valid_sub = valid[subset_idx].to(device)
    n, Kmax = idx_sub.shape

    # Create G as float (0/1) using scatter
    G = torch.zeros((n, width), device=device, dtype=torch.float32)
    idx_safe = idx_sub.clamp(min=0).to(torch.long)
    vals = valid_sub.to(torch.float32)
    G.scatter_add_(1, idx_safe, vals)  # sums (no duplicates expected)
    # Convert to 0/1
    G = (G > 0).to(torch.float32)
    K = G @ G.t()
    return K


@torch.no_grad()
def label_kernel(y: torch.Tensor, num_classes: int, device: torch.device) -> torch.Tensor:
    y = y.to(device)
    Y = F.one_hot(y, num_classes=num_classes).float()  # [n,C]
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
    # Participation ratio of eigenvalues (nonnegative)
    # Use symmetric eigvalsh
    evals = torch.linalg.eigvalsh(_center_gram(K))
    evals = torch.clamp(evals, min=0.0)
    s1 = evals.sum()
    s2 = (evals * evals).sum()
    return float(((s1 * s1) / (s2 + eps) + eps).item())


@torch.no_grad()
def class_subspace_eigenmass(K: torch.Tensor, y: torch.Tensor, num_classes: int, eps: float = 1e-12) -> float:
    """
    Fraction of centered kernel energy captured by class-indicator subspace.
    """
    device = K.device
    n = K.size(0)
    Kc = _center_gram(K)

    Y = F.one_hot(y.to(device), num_classes=num_classes).float()  # [n,C]
    # Orthonormalize columns of centered Y
    Yc = Y - Y.mean(dim=0, keepdim=True)
    # QR for orthonormal basis (may drop rank)
    Q, _ = torch.linalg.qr(Yc, mode="reduced")  # [n,r]
    proj_energy = torch.trace(Q.t() @ Kc @ Q)
    total_energy = torch.trace(Kc)
    return float((proj_energy / (total_energy + eps)).item())


@torch.no_grad()
def blockiness(K: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Simple "blockiness": (mean within-class - mean between-class) / (std between-class).
    Larger means more label-block structure.
    """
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
    """
    Approx average Hamming disagreement rate within-class for gate vectors on subset.
    Uses random pairs per class.
    """
    # Build gate matrix for subset (bool)
    idx_sub = idx_padded[subset_idx].to(device)
    valid_sub = valid[subset_idx].to(device)
    y_sub = y_all[subset_idx].to(device)

    n, Kmax = idx_sub.shape
    G = torch.zeros((n, width), device=device, dtype=torch.float32)
    G.scatter_add_(1, idx_sub.clamp(min=0).long(), valid_sub.float())
    G = (G > 0).to(torch.int8)  # 0/1

    # Sample pairs within each class
    total_pairs = 0
    total_dis = 0.0
    for c in torch.unique(y_sub):
        inds = torch.nonzero(y_sub == c, as_tuple=False).squeeze(1)
        if inds.numel() < 2:
            continue
        m = min(pairs_per_class, inds.numel() * (inds.numel() - 1) // 2)
        # random pairs
        a = inds[torch.randint(0, inds.numel(), (m,), device=device)]
        b = inds[torch.randint(0, inds.numel(), (m,), device=device)]
        mask = (a != b)
        a = a[mask]
        b = b[mask]
        if a.numel() == 0:
            continue
        diff = (G[a] ^ G[b]).float().mean(dim=1)  # fraction bits differ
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
# Main experiment
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./gate_structure/out_single_layer_bundle2_cifar10")
    ap.add_argument("--dataset", type=str, default="cifar10", choices=["svhn", "mnist", "cifar10"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--layer", type=int, default=3, help="Which hidden layer ℓ to rewire (1..depth)")

    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    ap.add_argument("--swaps_per_row", type=float, default=64.0)
    ap.add_argument("--max_tries_per_accept", type=int, default=50)
    ap.add_argument("--rewire_chains", type=int, default=3)

    ap.add_argument("--refit_epochs", type=int, default=120)
    ap.add_argument("--refit_lr", type=float, default=5e-4)
    ap.add_argument("--refit_weight_decay", type=float, default=1e-4)

    ap.add_argument("--metrics_subset", type=int, default=2000)
    ap.add_argument("--pairs_per_class", type=int, default=200)

    ap.add_argument("--log_every", type=int, default=5)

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

    # IMPORTANT: create a concatenated index space [0..N_total-1]
    # We'll map test idx by offset so that intervention tables are global.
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
                x, y, i = self.train_ds[idx]
                return x, y, idx
            else:
                j = idx - self.Nt
                x, y, _ = self.test_ds[j]
                return x, y, idx

    full_ds = ConcatIndexDataset(train_ds, test_ds)

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # For gate capture, use full_ds loader (no shuffle)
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

    # Collect labels in global index space
    y_all = torch.empty((N_total,), dtype=torch.long)
    # Fill train labels
    for i in range(N_train):
        _, y, _ = train_ds[i]
        y_all[i] = int(y)
    # Fill test labels
    for j in range(N_test):
        _, y, _ = test_ds[j]
        y_all[N_train + j] = int(y)

    # Capture gates at target layer ℓ
    print(f"\n== Capture gates at layer {args.layer} on concatenated [train;test] ==")
    row_cols_orig, adj_orig = capture_layer_gates(
        model=model,
        loader=full_loader,
        device=device,
        layer=args.layer,
        N_total=N_total,
        width=args.width,
    )

    # Build orig padded indices and metrics BEFORE
    orig_idx_padded, orig_valid = build_padded_indices(row_cols_orig, args.width)
    metrics_before = compute_metrics_one_layer(
        orig_idx_padded, orig_valid, y_all, num_classes, args.width,
        args.metrics_subset, args.pairs_per_class, device
    )
    print(f"[metrics before] {metrics_before}")

    # Rewire: multiple chains, pick "most mixed" (lowest overlap)
    print(f"\n== Degree-preserving rewire ONE layer (ℓ={args.layer}) with {args.rewire_chains} chains ==")
    chain_results = []
    for c in range(args.rewire_chains):
        seed_c = args.seed + 1000 + c
        rew_row_cols, rew_adj, stats, curve = rewire_degree_preserving(
            row_cols_orig=row_cols_orig,
            adj_orig=adj_orig,
            swaps_per_row=args.swaps_per_row,
            seed=seed_c,
            max_tries_per_accept=args.max_tries_per_accept,
            log_curve=True,
            curve_points=10,
        )
        print(f"[chain {c}] {stats}")
        if curve:
            print(f"  overlap curve (accepted, overlap): {curve}")
        chain_results.append((stats.edge_overlap_with_original, rew_row_cols, rew_adj, stats, curve))

    chain_results.sort(key=lambda t: t[0])  # smallest overlap = most mixed
    best_overlap, row_cols_rew, adj_rew, rewire_stats, rewire_curve = chain_results[0]
    print(f"\n== Pick chain with smallest overlap: {best_overlap:.4f} ==")
    assert rewire_stats.row_sum_maxdiff == 0, "Row degrees not preserved!"
    assert rewire_stats.col_sum_maxdiff == 0, "Column degrees not preserved!"

    # Build rewired indices (sorted) for deterministic mapping
    rew_idx_padded, rew_valid = build_padded_indices(row_cols_rew, args.width)
    # Valid masks should match exactly (same per-row degrees)
    assert torch.equal(orig_valid.sum(dim=1), rew_valid.sum(dim=1)), "Row degrees changed after rewiring (shouldn't)."

    # Create intervention object on GPU
    intervention = SingleLayerIntervention(
        layer=args.layer,
        orig_idx_padded=orig_idx_padded,
        rew_idx_padded=rew_idx_padded,
        valid_mask=orig_valid,  # same as rew_valid by construction
        device=device,
    )

    # Evaluate rewired (no refit)
    print("\n== Evaluate rewired (no refit) ==")
    rew_train = eval_model(model, train_loader, device, intervention=intervention)
    rew_test = eval_model(model, test_loader, device, intervention=intervention)
    print(f"[rewired no-refit] train acc {rew_train['acc']:.4f} loss {rew_train['loss']:.4f} | "
          f"test acc {rew_test['acc']:.4f} loss {rew_test['loss']:.4f}")

    # Metrics AFTER (using rewired gate kernel at that layer)
    metrics_after = compute_metrics_one_layer(
        rew_idx_padded, rew_valid, y_all, num_classes, args.width,
        args.metrics_subset, args.pairs_per_class, device
    )
    print(f"[metrics after] {metrics_after}")

    # ---------
    # Refit (freeze layers <= ℓ to keep gating amount fixed EXACTLY)
    # ---------
    # Naming scheme:
    #   fcs.{i}.weight/bias for hidden layers (0-indexed)
    # We'll freeze fcs.0..fcs.(ℓ-1) inclusive.
    freeze_prefixes = [f"fcs.{i}." for i in range(args.layer)]  # includes layer ℓ (0-indexed layer-1)
    print("\n== Refit downstream ONLY (freeze layers <= ℓ) with deterministic intervention active ==")
    # Fresh copy from baseline weights for fair refit
    refit_model = MLP(input_dim, args.width, args.depth, num_classes).to(device)
    refit_model.load_state_dict(model.state_dict())

    train(
        refit_model,
        train_loader,
        device,
        epochs=args.refit_epochs,
        lr=args.refit_lr,
        weight_decay=args.refit_weight_decay,
        intervention=intervention,
        freeze_param_prefixes=freeze_prefixes,
        log_every=args.log_every,
        eval_loader=test_loader,
    )

    refit_train = eval_model(refit_model, train_loader, device, intervention=intervention)
    refit_test = eval_model(refit_model, test_loader, device, intervention=intervention)
    print(f"[refit downstream] train acc {refit_train['acc']:.4f} loss {refit_train['loss']:.4f} | "
          f"test acc {refit_test['acc']:.4f} loss {refit_test['loss']:.4f}")

    # Optional: head-only & last2 ablations
    print("\n== Refit head-only (freeze all hidden layers) ==")
    refit_head = MLP(input_dim, args.width, args.depth, num_classes).to(device)
    refit_head.load_state_dict(model.state_dict())
    freeze_all_hidden = [f"fcs.{i}." for i in range(args.depth)]
    train(refit_head, train_loader, device, epochs=args.refit_epochs, lr=args.refit_lr, weight_decay=args.refit_weight_decay,
          intervention=intervention, freeze_param_prefixes=freeze_all_hidden, log_every=args.log_every, eval_loader=test_loader)
    refit_head_train = eval_model(refit_head, train_loader, device, intervention=intervention)
    refit_head_test = eval_model(refit_head, test_loader, device, intervention=intervention)
    print(f"[refit head] train acc {refit_head_train['acc']:.4f} | test acc {refit_head_test['acc']:.4f}")

    print("\n== Refit last2 (train last hidden layer + head; freeze earlier hidden layers) ==")
    refit_last2 = MLP(input_dim, args.width, args.depth, num_classes).to(device)
    refit_last2.load_state_dict(model.state_dict())
    freeze_early = [f"fcs.{i}." for i in range(max(0, args.depth - 1))]  # freeze layers 0..depth-2
    train(refit_last2, train_loader, device, epochs=args.refit_epochs, lr=args.refit_lr, weight_decay=args.refit_weight_decay,
          intervention=intervention, freeze_param_prefixes=freeze_early, log_every=args.log_every, eval_loader=test_loader)
    refit_last2_train = eval_model(refit_last2, train_loader, device, intervention=intervention)
    refit_last2_test = eval_model(refit_last2, test_loader, device, intervention=intervention)
    print(f"[refit last2] train acc {refit_last2_train['acc']:.4f} | test acc {refit_last2_test['acc']:.4f}")

    # Save summary JSON
    summary = {
        "config": vars(args),
        "baseline": {"train": baseline_train, "test": baseline_test},
        "rewire_stats": rewire_stats.__dict__,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "rewired_no_refit": {"train": rew_train, "test": rew_test},
        "refit_downstream": {"train": refit_train, "test": refit_test},
        "refit_head": {"train": refit_head_train, "test": refit_head_test},
        "refit_last2": {"train": refit_last2_train, "test": refit_last2_test},
        "rewire_curve": rewire_curve,
    }

    import json
    outpath = os.path.join(args.outdir, f"summary_{args.dataset}_L{args.layer}_seed{args.seed}.json")
    with open(outpath, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to: {outpath}")

    # What you should look for to make the causal claim:
    #   (i) fill_frac is implicitly 0 because we didn't do any filler;
    #       the intervention uses exactly the k_i positives mapped to k_i new slots.
    #   (ii) refit_downstream reaches train acc close to baseline;
    #   (iii) test acc remains substantially lower ONLY under rewiring (not baseline).
    #
    # If (ii) happens but (iii) doesn't (test recovers too), then "bundles necessary for generalization"
    # is in trouble for this setting.


if __name__ == "__main__":
    main()
