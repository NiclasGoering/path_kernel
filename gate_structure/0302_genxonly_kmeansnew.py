#!/usr/bin/env python3
"""
X-only, i.i.d.-valid analogue of the idx-table routing:

- We STILL build a per-training-example routing table (scrambled supports) using TRAIN ONLY.
- At inference, we choose which training row to use via a memory router i*(x) computed from x
  (approx nearest neighbor in baseline h_l(x) space).
- Then we deterministically reassign x's top-k positive ReLU values into the target support S'_{i*(x)}.

This keeps the "per-example combinatorial object" that made the idx version strong,
but removes explicit dataset-index side information.

Pipeline:
  1) Train baseline.
  2) Capture TRAIN gates + baseline projected features at layer l.
  3) Degree-preserving scramble on TRAIN adjacency (row+col exact on train).
  4) Build memory router structure: k-means regions in projected feature space + region member lists.
  5) Evaluate scrambled (no refit) using memory router.
  6) Downstream-only refit (freeze layers < l; allow layer l and above to adapt) with router active.
  7) Save JSON summary.

Key knobs:
  --router_C            # regions for organizing train examples (exact NN search within region)
  --proj_dim            # projection dimension for router features
  --swaps_per_row       # scramble strength on train bipartite graph
  --layer               # intervene at layer l

Example:
  python 0302_genxonly_kmeansnew.py --dataset svhn --layer 3 --width 512 --depth 4 \
      --epochs 200 --router_C 256 --proj_dim 64 \
      --swaps_per_row 64 --refit_epochs 120 --device cuda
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
# Repro
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------
# Datasets
# -------------------------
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
# MLP
# -------------------------
class MLP(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, num_classes: int):
        super().__init__()
        assert depth >= 1
        self.input_dim = input_dim
        self.width = width
        layers = []
        in_dim = input_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, width))
            in_dim = width
        self.fcs = nn.ModuleList(layers)
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor, intervention: Optional["MemoryRouterIntervention"] = None,
                return_layer_stats: bool = False):
        x = x.view(x.size(0), -1)
        h = x
        layer_stats = []
        for li, fc in enumerate(self.fcs, start=1):
            z = fc(h)
            h_relu = F.relu(z)

            if intervention is not None and li == intervention.layer:
                h = intervention.apply(h_relu)
            else:
                h = h_relu

            if return_layer_stats:
                gate = (h > 0)
                layer_stats.append((z.detach(), h.detach(), gate.detach()))
        logits = self.head(h)
        if return_layer_stats:
            return logits, layer_stats
        return logits

    @torch.no_grad()
    def layer_postact(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        h = x
        for li, fc in enumerate(self.fcs, start=1):
            z = fc(h)
            h = F.relu(z)
            if li == layer:
                return h
        raise ValueError("layer out of range")


# -------------------------
# Train/eval
# -------------------------
@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: torch.device,
               intervention=None) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x, intervention=intervention)
        loss = F.cross_entropy(logits, y, reduction="sum")
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        loss_sum += loss.item()
        total += y.size(0)
    return {"acc": correct / total, "loss": loss_sum / total}


def train(model: nn.Module, loader: DataLoader, device: torch.device,
          epochs: int, lr: float, weight_decay: float,
          intervention=None,
          freeze_param_prefixes: Optional[List[str]] = None,
          log_every: int = 5,
          eval_loader: Optional[DataLoader] = None):
    if freeze_param_prefixes:
        for n, p in model.named_parameters():
            if any(n.startswith(pref) for pref in freeze_param_prefixes):
                p.requires_grad_(False)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x, intervention=intervention)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

        if (ep % log_every == 0) and (eval_loader is not None):
            tr = eval_model(model, loader, device, intervention=intervention)
            te = eval_model(model, eval_loader, device, intervention=intervention)
            print(f"[epoch {ep:4d}] train acc {tr['acc']:.4f} loss {tr['loss']:.4f} | "
                  f"test acc {te['acc']:.4f} loss {te['loss']:.4f}")


# -------------------------
# Capture TRAIN gates + router features
# -------------------------
@torch.no_grad()
def capture_train_gates_and_proj(
    model: MLP,
    train_loader_noshuffle: DataLoader,
    device: torch.device,
    layer: int,
    width: int,
    proj_dim: int,
    seed: int,
) -> Tuple[List[np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
      row_cols: list of active indices per train sample (length N_train)
      adj:      bool [N_train, width] on CPU
      proj:     float16 [N_train, proj_dim] on CPU (normalized projected features)
      y_all:    long [N_train] on CPU
      R:        float32 [width, proj_dim] on CPU (projection matrix)
    """
    model.eval()
    rng = np.random.default_rng(seed)

    # random projection matrix R: [width, proj_dim]
    R = torch.randn((width, proj_dim), device=device, dtype=torch.float32)
    R = R / (R.norm(dim=0, keepdim=True) + 1e-8)

    # determine N_train
    N_train = len(train_loader_noshuffle.dataset)
    row_cols: List[Optional[np.ndarray]] = [None] * N_train
    adj = torch.zeros((N_train, width), dtype=torch.bool, device="cpu")
    proj = torch.zeros((N_train, proj_dim), dtype=torch.float16, device="cpu")
    y_all = torch.zeros((N_train,), dtype=torch.long, device="cpu")

    idx_cursor = 0
    for x, y in train_loader_noshuffle:
        B = x.size(0)
        x = x.to(device)
        h = model.layer_postact(x, layer=layer)  # [B,width]
        gate = (h > 0).to("cpu")                 # [B,width] bool

        # store gates
        for bi in range(B):
            gi = idx_cursor + bi
            cols = torch.nonzero(gate[bi], as_tuple=False).squeeze(1).numpy().astype(np.int16)
            row_cols[gi] = cols
            if cols.size > 0:
                adj[gi, cols] = True
            y_all[gi] = int(y[bi])

        # router feature: normalized h projected to proj_dim
        h_norm = h / (h.norm(dim=1, keepdim=True) + 1e-8)
        p = (h_norm @ R).to(torch.float16).to("cpu")
        proj[idx_cursor:idx_cursor + B] = p

        idx_cursor += B

    assert idx_cursor == N_train
    assert all(rc is not None for rc in row_cols), "Missing gate rows!"
    return [rc for rc in row_cols], adj, proj, y_all, R.detach().to("cpu")


# -------------------------
# Degree-preserving rewiring on TRAIN bipartite graph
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
) -> Tuple[List[np.ndarray], torch.Tensor, RewireStats]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    N, d = adj_orig.shape

    adj = adj_orig.clone()  # CPU bool
    row_cols = [cols.copy() for cols in row_cols_orig]

    target_accepts = int(round(swaps_per_row * N))
    accepted = 0
    attempted = 0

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


def build_padded_indices(row_cols: List[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor]:
    N = len(row_cols)
    lengths = np.array([len(c) for c in row_cols], dtype=np.int32)
    Kmax = int(lengths.max()) if N > 0 else 0
    idx = -np.ones((N, Kmax), dtype=np.int16)
    for i, cols in enumerate(row_cols):
        cc = np.array(cols, copy=True)
        # FIX: Don't sort - preserve scrambled order for stronger effect
        # (sorting makes the mapping more structured and easier to undo)
        idx[i, :cc.size] = cc
    idx_t = torch.from_numpy(idx)
    valid = idx_t >= 0
    return idx_t, valid


# -------------------------
# Router k-means in projected space (train only)
# -------------------------
@torch.no_grad()
def assign_regions_proj(p: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    # p: [B,P], centers: [C,P]
    p2 = (p * p).sum(dim=1, keepdim=True)
    c2 = (centers * centers).sum(dim=1)
    pc = p @ centers.t()
    dist2 = p2 + c2.unsqueeze(0) - 2.0 * pc
    return dist2.argmin(dim=1)


@torch.no_grad()
def fit_kmeans_centers_proj(
    proj_train: torch.Tensor,   # CPU float16 [N,P]
    C: int,
    iters: int,
    seed: int,
    device: torch.device,
    batch_size: int = 4096,
) -> torch.Tensor:
    """
    Simple k-means on projected features in torch.
    """
    rng = np.random.default_rng(seed)
    X = proj_train.to(device=device, dtype=torch.float32)  # [N,P]
    N, P = X.shape

    # init
    init_idx = torch.from_numpy(rng.choice(N, size=C, replace=False)).to(device)
    centers = X[init_idx].clone()

    for it in range(1, iters + 1):
        sums = torch.zeros((C, P), device=device)
        counts = torch.zeros((C,), device=device, dtype=torch.long)

        perm = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = perm[s:s+batch_size]
            xb = X[idx]
            rid = assign_regions_proj(xb, centers)
            sums.index_add_(0, rid, xb)
            counts.index_add_(0, rid, torch.ones_like(rid, dtype=torch.long))

        nonempty = counts > 0
        centers[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(1).float()
        # reinit empty
        empty = (~nonempty).nonzero(as_tuple=False).squeeze(1)
        if empty.numel() > 0:
            rp = torch.from_numpy(rng.choice(N, size=empty.numel(), replace=False)).to(device)
            centers[empty] = X[rp]
        print(f"[kmeans router] iter {it}/{iters} done (nonempty={int(nonempty.sum().item())}/{C})")

    return centers


@torch.no_grad()
def build_region_members(
    proj_train: torch.Tensor,     # CPU float16 [N,P]
    centers: torch.Tensor,        # GPU float32 [C,P]
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      members_padded: [C, Lmax] int64 on GPU, -1 padded
      lengths: [C] int64 on GPU
    """
    X = proj_train.to(device=device, dtype=torch.float32)
    rid = assign_regions_proj(X, centers)  # [N]
    C = centers.size(0)
    lists = [[] for _ in range(C)]
    for i in range(rid.numel()):
        lists[int(rid[i].item())].append(i)
    lengths = torch.tensor([len(lst) for lst in lists], device=device, dtype=torch.long)
    Lmax = int(lengths.max().item()) if C > 0 else 0
    members = -torch.ones((C, Lmax), device=device, dtype=torch.long)
    for c in range(C):
        if lengths[c] > 0:
            members[c, :lengths[c]] = torch.tensor(lists[c], device=device, dtype=torch.long)
    return members, lengths


# -------------------------
# Memory-router intervention
# -------------------------
class MemoryRouterIntervention:
    """
    For each input x at layer l:
      - compute k(x) = number of positive activations in h (post-ReLU)
      - compute projected feature p(x) from h using stored projection matrix R
      - pick region c(x) via k-means centers in projected space
      - do EXACT NN search over all members in that region (no sampling)
      - select i* = argmax cosine_sim(p(x), proj_train[i]) with constraint k_i >= k(x) if possible
      - take target indices = scrambled_support[i*] (padded), use first k(x) slots
      - take top-k(x) values from h, scatter into target indices

    No dataset idx input. Predictor is f_S(x): depends on stored train set structures.
    Routing is deterministic and stable (uses same R projection as during capture).
    """

    def __init__(
        self,
        layer: int,
        centers: torch.Tensor,            # [C,P] float32 GPU
        proj_train: torch.Tensor,         # [N,P] float16 GPU
        region_members: torch.Tensor,     # [C,Lmax] long GPU
        region_lengths: torch.Tensor,     # [C] long GPU
        tgt_idx_padded: torch.Tensor,     # [N,Kmax] int16/32 CPU or GPU -> stored on GPU long
        tgt_valid: torch.Tensor,          # [N,Kmax] bool CPU or GPU -> stored on GPU bool
        k_train: torch.Tensor,            # [N] long GPU
        R: torch.Tensor,                  # [width, proj_dim] float32 projection matrix
        nearest_nonempty: torch.Tensor,   # [C] long GPU - nearest nonempty region for each region
        device: torch.device,
    ):
        self.layer = int(layer)
        self.centers = centers.to(device=device, dtype=torch.float32)
        self.proj_train = proj_train.to(device=device)
        self.region_members = region_members.to(device=device)
        self.region_lengths = region_lengths.to(device=device)
        self.tgt_idx = tgt_idx_padded.to(device=device, dtype=torch.long)
        self.tgt_valid = tgt_valid.to(device=device)
        self.k_train = k_train.to(device=device, dtype=torch.long)
        self.R = R.to(device=device, dtype=torch.float32)  # [width, proj_dim]
        self.nearest_nonempty = nearest_nonempty.to(device=device, dtype=torch.long)
        self.device = device
        self.Kmax = self.tgt_idx.size(1)

    @torch.no_grad()
    def apply(self, h: torch.Tensor, return_i_star: bool = False):
        """
        h: [B,d] post-ReLU
        return_i_star: if True, returns (out, i_star) for debugging
        """
        B, d = h.shape
        Kmax = self.Kmax

        # k(x)
        k = (h > 0).sum(dim=1).clamp(min=0, max=Kmax)  # [B]

        # FIX 1: Use the SAME projection matrix R that was used during capture
        h_norm = h / (h.norm(dim=1, keepdim=True) + 1e-8)
        p = (h_norm @ self.R).to(self.proj_train.dtype)  # [B,P]

        # region assignment
        rid = assign_regions_proj(p.to(torch.float32), self.centers)  # [B]
        
        # FIX: if region is empty, jump to nearest nonempty region
        rid = torch.where(self.region_lengths[rid] > 0, rid, self.nearest_nonempty[rid])

        # FIX 2: Exact NN search within region (no random sampling)
        # Get all members for each region
        members = self.region_members[rid]          # [B, Lmax]
        lengths = self.region_lengths[rid]          # [B]
        cand = members.clamp(min=0)                 # [B, Lmax]

        # Get projected features for all candidates
        cand_proj = self.proj_train[cand]           # [B, Lmax, P]
        
        # Compute cosine similarities (in float32 for stability)
        p32 = p.to(torch.float32)
        p32 = p32 / (p32.norm(dim=1, keepdim=True) + 1e-8)
        
        c32 = cand_proj.to(torch.float32)
        c32 = c32 / (c32.norm(dim=2, keepdim=True) + 1e-8)
        sims = (c32 * p32.unsqueeze(1)).sum(dim=2)  # [B, Lmax]

        # Mask padded entries beyond lengths
        Lmax = members.size(1)
        pos = torch.arange(Lmax, device=h.device).unsqueeze(0)
        valid = pos < lengths.unsqueeze(1)
        sims = sims.masked_fill(~valid, float("-inf"))

        # Enforce k_train >= k(x) constraint
        kcand = self.k_train[cand]                  # [B, Lmax]
        ok = kcand >= k.unsqueeze(1)
        sims = sims.masked_fill(~ok, float("-inf"))

        # If all candidates violate k constraint, fall back to ignoring it
        all_bad = torch.isinf(sims).all(dim=1)
        if all_bad.any():
            # Recompute sims without k constraint for bad rows
            sims_fallback = (c32 * p32.unsqueeze(1)).sum(dim=2)
            sims_fallback = sims_fallback.masked_fill(~valid, float("-inf"))
            sims = torch.where(all_bad.unsqueeze(1), sims_fallback, sims)

        best = sims.argmax(dim=1)                   # [B]
        i_star = cand[torch.arange(B, device=h.device), best]  # [B]

        # target indices for i_star
        tgt = self.tgt_idx[i_star]        # [B,Kmax] long
        vmask = self.tgt_valid[i_star]    # [B,Kmax] bool

        # take top-Kmax values from h (sorted desc), then keep first k(x)
        vals_sorted, _ = torch.sort(h, dim=1, descending=True)
        vals = vals_sorted[:, :Kmax]
        ar = torch.arange(Kmax, device=h.device).unsqueeze(0)
        keep = (ar < k.unsqueeze(1))
        vals = vals * keep.to(vals.dtype)

        # also zero out where target is padding (vmask false)
        vals = vals * vmask.to(vals.dtype)

        out = torch.zeros_like(h)
        out.scatter_add_(1, tgt.clamp(min=0), vals)
        
        if return_i_star:
            return out, i_star
        return out


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_xonly_memory_router")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--layer", type=int, default=3)

    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)

    # scramble
    ap.add_argument("--swaps_per_row", type=float, default=64.0)
    ap.add_argument("--max_tries_per_accept", type=int, default=50)

    # router
    ap.add_argument("--proj_dim", type=int, default=64)
    ap.add_argument("--router_C", type=int, default=256)
    ap.add_argument("--router_kmeans_iters", type=int, default=5)

    # refit
    ap.add_argument("--refit_epochs", type=int, default=120)
    ap.add_argument("--refit_lr", type=float, default=5e-4)
    ap.add_argument("--refit_weight_decay", type=float, default=1e-4)

    ap.add_argument("--log_every", type=int, default=5)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # data
    train_ds, test_ds, input_dim, num_classes = make_dataset(args.root, args.dataset)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    train_loader_noshuffle = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # baseline
    model = MLP(input_dim=input_dim, width=args.width, depth=args.depth, num_classes=num_classes).to(device)
    print("== Train baseline ==")
    train(model, train_loader, device, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
          intervention=None, freeze_param_prefixes=None, log_every=args.log_every, eval_loader=test_loader)
    baseline_train = eval_model(model, train_loader, device, intervention=None)
    baseline_test = eval_model(model, test_loader, device, intervention=None)
    print(f"[baseline] train acc {baseline_train['acc']:.4f} loss {baseline_train['loss']:.4f} | "
          f"test acc {baseline_test['acc']:.4f} loss {baseline_test['loss']:.4f}")

    # capture train gates + proj
    print(f"\n== Capture TRAIN gates + proj at layer {args.layer} ==")
    row_cols_train, adj_train, proj_train_cpu, y_train_cpu, R_cpu = capture_train_gates_and_proj(
        model=model,
        train_loader_noshuffle=train_loader_noshuffle,
        device=device,
        layer=args.layer,
        width=args.width,
        proj_dim=args.proj_dim,
        seed=args.seed + 77,
    )
    k_train = torch.tensor([len(rc) for rc in row_cols_train], dtype=torch.long, device=device)

    # scramble train adjacency (degree-preserving)
    print("\n== Degree-preserving SCRAMBLE on TRAIN only ==")
    row_cols_scr, adj_scr, scr_stats = rewire_degree_preserving(
        row_cols_orig=row_cols_train,
        adj_orig=adj_train,
        swaps_per_row=args.swaps_per_row,
        seed=args.seed + 1234,
        max_tries_per_accept=args.max_tries_per_accept,
    )
    print(f"[scramble stats] {scr_stats}")
    assert scr_stats.row_sum_maxdiff == 0, "Row degrees not preserved!"
    assert scr_stats.col_sum_maxdiff == 0, "Col degrees not preserved (on train)!"

    tgt_idx_padded, tgt_valid = build_padded_indices(row_cols_scr)

    # fit router centers on proj_train (train only)
    print(f"\n== Fit router k-means in projected space: C={args.router_C}, iters={args.router_kmeans_iters} ==")
    centers = fit_kmeans_centers_proj(
        proj_train=proj_train_cpu,
        C=args.router_C,
        iters=args.router_kmeans_iters,
        seed=args.seed + 999,
        device=device,
    )

    # region member lists
    print("\n== Build region members ==")
    region_members, region_lengths = build_region_members(
        proj_train=proj_train_cpu,
        centers=centers,
        device=device,
    )
    nonempty = int((region_lengths > 0).sum().item())
    print(f"[router] nonempty regions: {nonempty}/{args.router_C}, max region size: {int(region_lengths.max().item())}")
    
    # FIX: Precompute nearest nonempty region for every region (handles empty region edge case)
    nonempty_mask = (region_lengths > 0)
    nonempty_ids = torch.nonzero(nonempty_mask, as_tuple=False).squeeze(1)
    
    cent = centers  # [C,P] on GPU
    cent2 = (cent * cent).sum(dim=1, keepdim=True)  # [C,1]
    cent_non = cent[nonempty_ids]                   # [Cne,P]
    cent_non2 = (cent_non * cent_non).sum(dim=1)    # [Cne]
    dist2 = cent2 + cent_non2.unsqueeze(0) - 2.0 * (cent @ cent_non.t())  # [C, Cne]
    nearest_nonempty = nonempty_ids[dist2.argmin(dim=1)]  # [C]
    print(f"[router] precomputed nearest nonempty region mapping (prevents routing to idx 0 on empty regions)")

    # intervention
    proj_train_gpu = proj_train_cpu.to(device=device)  # float16
    intervention = MemoryRouterIntervention(
        layer=args.layer,
        centers=centers,
        proj_train=proj_train_gpu,
        region_members=region_members,
        region_lengths=region_lengths,
        tgt_idx_padded=tgt_idx_padded,
        tgt_valid=tgt_valid,
        k_train=k_train,
        R=R_cpu,
        nearest_nonempty=nearest_nonempty,
        device=device,
    )

    # DIAGNOSTIC: Check router quality on a single train batch before refit
    print("\n== Router diagnostic on train batch ==")
    with torch.no_grad():
        model.eval()
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            
            # Get h at layer l and use intervention.apply to get i_star
            # This ensures we test the EXACT routing logic used during training
            h = model.layer_postact(x_batch, layer=args.layer)
            _, i_star = intervention.apply(h, return_i_star=True)
            
            # Check label agreement: y[i*] == y
            y_routed = y_train_cpu[i_star.cpu()]
            label_agreement = (y_routed == y_batch.cpu()).float().mean().item()
            
            print(f"[router diagnostic] label agreement y[i*]==y: {label_agreement:.4f}")
            print(f"  (should be ~0.6-0.9 for meaningful routing; ~0.1 means random)")
            break  # Only check first batch
    
    # evaluate scrambled no refit
    print("\n== Evaluate SCRAMBLED via memory router (no refit) ==")
    scr_train = eval_model(model, train_loader, device, intervention=intervention)
    scr_test = eval_model(model, test_loader, device, intervention=intervention)
    print(f"[scrambled no-refit] train acc {scr_train['acc']:.4f} loss {scr_train['loss']:.4f} | "
          f"test acc {scr_test['acc']:.4f} loss {scr_test['loss']:.4f}")

    # downstream refit: freeze layers 1..l to prevent router drift
    # This keeps the routing stable while allowing downstream adaptation
    # Note: fcs.0 is layer 1, fcs.1 is layer 2, etc.
    freeze_prefixes = [f"fcs.{i}." for i in range(args.layer)]
    print(f"\n== Refit downstream with router active (freeze layers 1..{args.layer}, train layers {args.layer+1}..end) ==")
    refit = MLP(input_dim, args.width, args.depth, num_classes).to(device)
    refit.load_state_dict(model.state_dict())
    train(
        refit,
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
    refit_train = eval_model(refit, train_loader, device, intervention=intervention)
    refit_test = eval_model(refit, test_loader, device, intervention=intervention)
    print(f"[refit] train acc {refit_train['acc']:.4f} loss {refit_train['loss']:.4f} | "
          f"test acc {refit_test['acc']:.4f} loss {refit_test['loss']:.4f}")

    # save
    summary = {
        "config": vars(args),
        "baseline": {"train": baseline_train, "test": baseline_test},
        "scramble_stats": scr_stats.__dict__,
        "scrambled_no_refit": {"train": scr_train, "test": scr_test},
        "refit": {"train": refit_train, "test": refit_test},
        "notes": [
            "train-only degree-preserving scramble (row+col exact on train)",
            "x-only memory router chooses train row i*(x) from baseline h_l(x) features",
            "predictor is f_S(x) (depends on training sample S), i.i.d.-valid",
        ],
    }
    outpath = os.path.join(args.outdir, f"summary_{args.dataset}_L{args.layer}_seed{args.seed}.json")
    with open(outpath, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to: {outpath}")


if __name__ == "__main__":
    main()
