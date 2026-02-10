#!/usr/bin/env python3
"""
Piecewise-constant (C-region) x-only routing intervention + optional gate-only recovery
+ downstream-only refit.

This is the i.i.d.-clean version of your intervention:
  - No dataset-index lookup in the predictor.
  - Router c(x) is learned on TRAIN ONLY (k-means on h_l(x)).
  - Each region c has a fixed permutation pi_c over width d.
  - At layer l, we apply h <- h[:, pi_{c(x)}] (a per-sample gather), which permutes the
    activation coordinates (and therefore the gate topology) in a piecewise-constant way.

Pipeline:
  1) Train baseline normally.
  2) Fit k-means router on TRAIN h_l(x) (train only).
  3) Build SCRAMBLED region permutations (random pi_c).
  4) Evaluate scrambled (no refit).
  5) OPTIONAL: Gate-only recovery of region permutations (NO weight updates):
     stochastic MCMC that swaps two coordinates inside a chosen region permutation to
     increase a cheap label-alignment objective computed on train probes.
     (No test labels; probes are from TRAIN only by default.)
  6) Downstream-only refit (freeze layers <= l) with intervention active.
  7) Report accuracies + topology metrics (computed on TRAIN only by default). Save JSON.

Run example:
  python piecewise_router_perm_recover.py --dataset svhn --layer 3 --width 512 --depth 4 \
      --epochs 200 --C 64 --kmeans_iters 5 \
      --refit_epochs 120 --device cuda

With recovery:
  python piecewise_router_perm_recover.py --dataset svhn --layer 3 --width 512 --depth 4 \
      --epochs 200 --C 64 --kmeans_iters 5 \
      --do_recover --recover_rounds 15 --recover_probe 2048 --recover_accepts_per_round 1500 \
      --recover_pair_samples 4096 --device cuda

Notes / honesty:
  - Column-degree preservation is NOT enforced (inherently dataset-global). Row sparsity is preserved:
    permuting a ReLU vector preserves its multiset of values and the number of nonzeros.
  - Metrics are computed on TRAIN only by default to avoid “measure uses test labels” issues.
"""

import argparse
import os
import time
import math
import random
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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
# MLP with hookable layers
# -------------------------
class MLP(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, num_classes: int):
        super().__init__()
        assert depth >= 1
        self.input_dim = input_dim
        self.width = width
        self.depth = depth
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
        intervention: Optional["RegionPermutationIntervention"] = None,
        return_layer_stats: bool = False,
    ):
        x = x.view(x.size(0), -1)
        layer_stats = []  # (preact z, postact h, gate bool) per hidden layer
        h = x
        for li, fc in enumerate(self.fcs, start=1):
            z = fc(h)
            h_relu = F.relu(z)

            if intervention is not None and li == intervention.layer:
                h = intervention.apply(h_relu)  # x-only routing, no idx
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
        """Return post-ReLU activation h^{(layer)} for baseline model (no intervention)."""
        x = x.view(x.size(0), -1)
        h = x
        for li, fc in enumerate(self.fcs, start=1):
            z = fc(h)
            h = F.relu(z)
            if li == layer:
                return h
        raise ValueError(f"layer {layer} out of range (1..{len(self.fcs)})")

    @torch.no_grad()
    def layer_gate(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        """Return gate mask at a layer for baseline model (no intervention)."""
        h = self.layer_postact(x, layer)
        return (h > 0)


# -------------------------
# Region router + intervention
# -------------------------
@torch.no_grad()
def assign_regions(h: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """
    h: [B, d]
    centers: [C, d]
    returns: region ids [B]
    Uses squared distance: ||h - c||^2 = ||h||^2 + ||c||^2 - 2 h c^T
    """
    # [B,1]
    h2 = (h * h).sum(dim=1, keepdim=True)
    # [C]
    c2 = (centers * centers).sum(dim=1)
    # [B,C]
    hc = h @ centers.t()
    dist2 = h2 + c2.unsqueeze(0) - 2.0 * hc
    return dist2.argmin(dim=1)


class RegionPermutationIntervention:
    """
    mode="permute":      h <- h[:, perm[c(x)]] (bijective; downstream can adapt well)
    mode="canonical":    sort values desc; keep exactly k positives; put them into the
                         first k slots of perm[c(x)] (non-invertible wrt feature identity)
    mode="blockcanon":   like canonical, but within small blocks of channels (preserves coarse feature identity)
    mode="orthogonal":   h <- h @ BlockDiag(Q_c) with orthogonal rotations Q (preserves norms, destroys sparsity)
    """

    def __init__(self, layer, centers, perm_bank, device, mode: str = "permute", 
                 block_size: Optional[int] = None, block_perm_bank: Optional[torch.Tensor] = None,
                 rotation_bank: Optional[torch.Tensor] = None):
        self.layer = int(layer)
        self.centers = centers.to(device=device, dtype=torch.float32)
        self.device = device
        self.perm_bank = perm_bank.to(device=device, dtype=torch.long)
        assert mode in ("permute", "canonical", "blockcanon", "orthogonal")
        self.mode = mode
        self.block_size = block_size
        if block_perm_bank is not None:
            self.block_perm_bank = block_perm_bank.to(device=device, dtype=torch.long)
        else:
            self.block_perm_bank = None
        if rotation_bank is not None:
            self.rotation_bank = rotation_bank.to(device=device, dtype=torch.float32)
        else:
            self.rotation_bank = None

    def apply(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B,d] post-ReLU, nonnegative
        B, d = h.shape
        region = assign_regions(h, self.centers)      # [B]

        if self.mode == "permute":
            with torch.no_grad():
                order = self.perm_bank[region]            # [B,d]
                return torch.gather(h, dim=1, index=order)

        if self.mode == "canonical":
            with torch.no_grad():
                # canonical mode:
                # 1) count positives
                k = (h > 0).sum(dim=1)                         # [B]
                # 2) sort values desc; positives come first, zeros last
                vals_sorted, _ = torch.sort(h, dim=1, descending=True)  # [B,d]
                # 3) mask keeps first k entries per row
                ar = torch.arange(d, device=h.device).unsqueeze(0)      # [1,d]
                m = (ar < k.unsqueeze(1)).to(h.dtype)                   # [B,d]
                vals = vals_sorted * m

                order = self.perm_bank[region]                # [B,d]
                out = torch.zeros_like(h)
                # scatter into region-specific slots; order is a permutation so no collisions
                out.scatter_add_(1, order, vals)
                return out

        if self.mode == "blockcanon":
            with torch.no_grad():
                # block-canonical mode: canonicalize within small blocks
                assert self.block_size is not None, "block_size must be set for blockcanon mode"
                assert self.block_perm_bank is not None, "block_perm_bank must be set for blockcanon mode"
                
                bs = self.block_size
                nb = d // bs
                h_blk = h.view(B, nb, bs)  # [B,nb,bs]
                
                # region ids
                slot = self.block_perm_bank[region]  # [B,nb,bs], each is a perm of 0..bs-1
                
                # count positives per block
                k = (h_blk > 0).sum(dim=2)  # [B,nb]
                
                # sort values within each block desc
                vals_sorted, _ = torch.sort(h_blk, dim=2, descending=True)
                
                # mask keeps first k entries per block
                ar = torch.arange(bs, device=h.device).view(1, 1, bs)
                m = (ar < k.unsqueeze(2)).to(h.dtype)
                vals = vals_sorted * m
                
                # scatter into block-specific slots (within-block placement; no collisions)
                out_blk = torch.zeros_like(h_blk)
                out_blk.scatter_add_(2, slot, vals)
                return out_blk.view(B, d)

        if self.mode == "orthogonal":
            # orthogonal mode: apply block-diagonal orthogonal rotations
            # This is DIFFERENTIABLE (no @torch.no_grad() wrapper)
            assert self.block_size is not None, "block_size must be set for orthogonal mode"
            assert self.rotation_bank is not None, "rotation_bank must be set for orthogonal mode"
            
            bs = self.block_size
            nb = d // bs
            
            # Reshape h to blocks: [B, nb, bs]
            h_blocks = h.view(B, nb, bs)
            
            # Fetch rotations for each sample's region: [B, nb, bs, bs]
            rots = self.rotation_bank[region]  # [B, nb, bs, bs]
            
            # Apply rotation: h_new = h_old @ Rotation
            # [B, nb, 1, bs] @ [B, nb, bs, bs] -> [B, nb, 1, bs]
            h_rotated = torch.matmul(h_blocks.unsqueeze(2), rots).squeeze(2)
            
            # Flatten back: [B, d]
            return h_rotated.view(B, d)
        
        raise ValueError(f"Unknown mode: {self.mode}")



def make_random_perm_bank(C: int, d: int, seed: int, device: torch.device) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    perms = []
    base = np.arange(d, dtype=np.int64)
    for _ in range(C):
        p = base.copy()
        rng.shuffle(p)
        perms.append(p)
    perm_bank = torch.from_numpy(np.stack(perms, axis=0))
    return perm_bank.to(device=device, dtype=torch.long)


def make_random_block_perm_bank(C: int, d: int, block_size: int, seed: int, device: torch.device) -> torch.Tensor:
    """
    Generate per-region per-block slot ordering.
    Returns: [C, nb, bs] where nb = d // block_size, bs = block_size
    Each entry is a permutation of 0..bs-1 for within-block placement.
    """
    assert d % block_size == 0, "width must be divisible by block_size"
    rng = np.random.default_rng(seed)
    nb = d // block_size
    perms = np.empty((C, nb, block_size), dtype=np.int64)
    base = np.arange(block_size, dtype=np.int64)
    for c in range(C):
        for b in range(nb):
            p = base.copy()
            rng.shuffle(p)
            perms[c, b] = p
    return torch.from_numpy(perms).to(device=device, dtype=torch.long)  # [C, nb, bs]


def make_random_rotation_bank(C: int, d: int, block_size: int, seed: int, device: torch.device) -> torch.Tensor:
    """
    Generate per-region per-block orthogonal rotation matrices via QR decomposition.
    Returns: [C, nb, bs, bs] where nb = d // block_size, bs = block_size
    Each [bs, bs] matrix is orthogonal (Q from QR decomposition).
    
    Properties:
    - Preserves norms: ||h @ Q|| = ||h||
    - Destroys sparsity: sparse ReLU vectors become dense
    - Differentiable: gradients flow perfectly through matrix multiplication
    """
    assert d % block_size == 0, "width must be divisible by block_size"
    nb = d // block_size
    
    # Generate random matrices and apply QR decomposition
    rng = torch.Generator(device=device).manual_seed(seed)
    rand_mat = torch.randn(C, nb, block_size, block_size, device=device, generator=rng)
    
    # Flatten batch dimensions for QR
    rand_flat = rand_mat.view(-1, block_size, block_size)
    Q_flat, _ = torch.linalg.qr(rand_flat)
    
    # Reshape back to [C, nb, bs, bs]
    rotations = Q_flat.view(C, nb, block_size, block_size)
    return rotations


def identity_perm_bank(C: int, d: int, device: torch.device) -> torch.Tensor:
    p = torch.arange(d, device=device, dtype=torch.long)
    return p.unsqueeze(0).repeat(C, 1)


# -------------------------
# Training / evaluation
# -------------------------
@torch.no_grad()
def eval_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    intervention: Optional[RegionPermutationIntervention] = None,
) -> Dict[str, float]:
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


def train(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    intervention: Optional[RegionPermutationIntervention] = None,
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
# K-means on train h_l(x) (train-only router)
# -------------------------
@torch.no_grad()
def fit_kmeans_centers(
    model: MLP,
    train_loader: DataLoader,
    device: torch.device,
    layer: int,
    d: int,
    C: int,
    iters: int,
    init_pool: int = 4096,
    reinit_empty: bool = True,
) -> torch.Tensor:
    """
    Mini-batch k-means with full passes (iters).
    - Initializes centers from a random pool of train activations (train-only).
    - Updates centers via sums/counts per iteration.

    Returns centers [C,d] on device.
    """
    model.eval()

    # Build init pool
    pool_feats = []
    seen = 0
    for x, _ in train_loader:
        x = x.to(device)
        h = model.layer_postact(x, layer=layer)  # [B,d]
        pool_feats.append(h.detach())
        seen += h.size(0)
        if seen >= init_pool:
            break
    pool = torch.cat(pool_feats, dim=0)
    if pool.size(0) < C:
        raise ValueError(f"Init pool too small ({pool.size(0)}) for C={C}. Increase init_pool.")

    # Random init from pool
    perm = torch.randperm(pool.size(0), device=device)[:C]
    centers = pool[perm].clone()  # [C,d]

    for it in range(1, iters + 1):
        sums = torch.zeros((C, d), device=device, dtype=torch.float32)
        counts = torch.zeros((C,), device=device, dtype=torch.long)

        for x, _ in train_loader:
            x = x.to(device)
            h = model.layer_postact(x, layer=layer).detach()  # [B,d]
            rid = assign_regions(h, centers)                  # [B]
            sums.index_add_(0, rid, h)
            counts.index_add_(0, rid, torch.ones_like(rid, dtype=torch.long))

        # Update
        new_centers = centers.clone()
        nonempty = counts > 0
        new_centers[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(1).float()

        # Reinitialize empty clusters if needed
        empty = (~nonempty).nonzero(as_tuple=False).squeeze(1)
        if reinit_empty and empty.numel() > 0:
            rp = torch.randperm(pool.size(0), device=device)[: empty.numel()]
            new_centers[empty] = pool[rp]
            print(f"[kmeans] iter {it}: reinit {empty.numel()} empty clusters")

        centers = new_centers
        print(f"[kmeans] iter {it}/{iters} done (nonempty={int((counts>0).sum().item())}/{C})")

    return centers


# -------------------------
# Topology metrics on gate matrices (train-only by default)
# -------------------------
def _center_gram(K: torch.Tensor) -> torch.Tensor:
    n = K.size(0)
    H = torch.eye(n, device=K.device) - (1.0 / n) * torch.ones((n, n), device=K.device)
    return H @ K @ H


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
def label_kernel(y: torch.Tensor, num_classes: int, device: torch.device) -> torch.Tensor:
    Y = F.one_hot(y.to(device), num_classes=num_classes).float()
    return Y @ Y.t()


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
def within_class_hamming_from_G(G: torch.Tensor, y: torch.Tensor, pairs_per_class: int, device: torch.device) -> float:
    """
    G: [n,d] bool/int8 on device
    """
    y = y.to(device)
    G = G.to(device=device)
    total_pairs = 0
    total_dis = 0.0
    for c in torch.unique(y):
        inds = torch.nonzero(y == c, as_tuple=False).squeeze(1)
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
        diff = (G[a].to(torch.int8) ^ G[b].to(torch.int8)).float().mean(dim=1)
        total_dis += diff.sum().item()
        total_pairs += diff.numel()
    return float(total_dis / max(1, total_pairs))


@torch.no_grad()
def capture_gate_matrix(
    model: MLP,
    loader: DataLoader,
    device: torch.device,
    layer: int,
    intervention: Optional[RegionPermutationIntervention],
    max_samples: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      G: [n,width] bool on CPU
      y: [n] long on CPU
    Captures the gate at the intervened layer (i.e., after intervention if active).
    """
    model.eval()
    Gs = []
    ys = []
    seen = 0
    for x, y in loader:
        x = x.to(device)
        logits, stats = model(x, intervention=intervention, return_layer_stats=True)
        gate = stats[layer - 1][2].detach().to("cpu")  # [B,width] bool
        Gs.append(gate)
        ys.append(y.detach().to("cpu"))
        seen += x.size(0)
        if seen >= max_samples:
            break
    G = torch.cat(Gs, dim=0)[:max_samples]
    y = torch.cat(ys, dim=0)[:max_samples]
    return G, y


@torch.no_grad()
def compute_metrics_from_gate_matrix(
    G_cpu: torch.Tensor,          # [n,width] bool CPU
    y_cpu: torch.Tensor,          # [n] CPU
    num_classes: int,
    pairs_per_class: int,
    device: torch.device,
) -> Dict[str, float]:
    """
    Computes:
      - effrank of gate kernel
      - CKA(gate kernel, label kernel)
      - class-subspace eigenmass
      - blockiness
      - within-class hamming distance (sampled)
    """
    G = G_cpu.to(device=device, dtype=torch.float32)  # [n,d]
    y = y_cpu.to(device=device, dtype=torch.long)
    K = G @ G.t()
    Ky = label_kernel(y, num_classes, device)

    # also keep a bool copy for hamming
    Gb = (G_cpu.to(torch.bool)).to(device=device)

    out = {
        "effrank": effective_rank(K),
        "cka": cka(K, Ky),
        "eigenmass": class_subspace_eigenmass(K, y, num_classes),
        "block": blockiness(K, y),
        "hamming": within_class_hamming_from_G(Gb, y, pairs_per_class, device),
    }
    return out


# -------------------------
# Optional: gate-only recovery for region permutations (NO weight updates)
# -------------------------
@dataclass
class RecoverStats:
    rounds: int
    accepts_total: int
    attempts_total: int
    acceptance_rate: float
    time_sec: float


@torch.no_grad()
def build_pair_weight_batch(y: torch.Tensor, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """
    y: [n]
    i,j: [m]
    returns w in {+1,-1} float
    """
    same = (y[i] == y[j]).float()
    w = same * 2.0 - 1.0  # +1 same, -1 diff
    return w


@torch.no_grad()
def recover_region_permutations_stochastic(
    model: MLP,
    train_dataset: Dataset,
    device: torch.device,
    layer: int,
    centers: torch.Tensor,        # [C,d] on device
    perm_bank_init: torch.Tensor, # [C,d] on device
    num_classes: int,
    seed: int,
    rounds: int,
    probe_size: int,
    accepts_per_round: int,
    pair_samples: int,
    temp0: float,
    temp_decay: float,
    feature_batch: int,
    num_workers: int,
) -> Tuple[torch.Tensor, RecoverStats, List[Dict[str, float]]]:
    """
    Heuristic stochastic MCMC:
      - Probe is TRAIN ONLY (i.i.d.-clean).
      - Cache baseline gate matrix G0 at layer l for probe, and region ids via centers.
      - Current gate matrix G is obtained by applying region permutation to G0 (gather).
      - Propose: pick region c, swap two output coordinates a,b in perm_bank[c].
        This swaps columns a,b of G for probe samples in region c.
      - Score: sampled-pair objective J = E[w_ij * overlap_ij] where overlap_ij = dot(g_i, g_j).
        We estimate delta using only the two swapped columns and random cross-pairs.

    This is intentionally cheap/plot-friendly, not a “perfect optimizer”.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # Sample probe indices from TRAIN
    N_train = len(train_dataset)
    probe_idx = rng.choice(np.arange(N_train), size=min(probe_size, N_train), replace=False)
    probe_subset = Subset(train_dataset, probe_idx.tolist())
    probe_loader = DataLoader(probe_subset, batch_size=feature_batch, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    # Collect baseline gates and baseline h for region assignment
    model.eval()
    G0_list = []
    y_list = []
    h_list = []
    for x, y in probe_loader:
        x = x.to(device)
        # baseline stats (no intervention)
        _, stats = model(x, intervention=None, return_layer_stats=True)
        h = stats[layer - 1][1]         # postact [B,d]
        gate = (h > 0).to(torch.bool)   # baseline gate at layer l
        G0_list.append(gate.detach().to("cpu"))
        y_list.append(y.detach().to("cpu"))
        h_list.append(h.detach().to("cpu"))

    G0 = torch.cat(G0_list, dim=0).to(device=device)               # [n,d] bool
    y = torch.cat(y_list, dim=0).to(device=device, dtype=torch.long)  # [n]
    h_probe = torch.cat(h_list, dim=0).to(device=device, dtype=torch.float32)  # [n,d]

    n, d = G0.shape
    C = centers.shape[0]

    # region ids for probe (piecewise constant)
    region = assign_regions(h_probe, centers)  # [n] in 0..C-1

    # perm bank (mutable)
    perm_bank = perm_bank_init.clone()

    # Build current G by applying region-based gather to G0
    idx = perm_bank[region]                       # [n,d]
    G = torch.gather(G0.to(torch.float32), 1, idx).to(torch.bool)  # [n,d] bool

    # Precompute region membership lists on probe
    members: List[torch.Tensor] = []
    for c in range(C):
        inds = torch.nonzero(region == c, as_tuple=False).squeeze(1)
        members.append(inds)

    accepts_total = 0
    attempts_total = 0
    history: List[Dict[str, float]] = []

    # Helper for a quick scalar “objective” estimate (for logging only)
    @torch.no_grad()
    def estimate_J(G_bool: torch.Tensor, y: torch.Tensor, m: int) -> float:
        if m <= 0:
            return 0.0
        i = torch.randint(0, n, (m,), device=device)
        j = torch.randint(0, n, (m,), device=device)
        mask = (i != j)
        i = i[mask]; j = j[mask]
        if i.numel() == 0:
            return 0.0
        w = build_pair_weight_batch(y, i, j)  # +/-1
        overlap = (G_bool[i].to(torch.float32) * G_bool[j].to(torch.float32)).sum(dim=1)  # dot
        return float((w * overlap).mean().item())

    J_est = estimate_J(G, y, m=min(5000, max(1000, pair_samples)))

    for r in range(1, rounds + 1):
        accepted = 0
        attempted = 0

        # anneal temperature within a round
        while accepted < accepts_per_round:
            attempts_total += 1
            attempted += 1

            # pick a region with >=1 member (on probe)
            c = int(rng.integers(0, C))
            S = members[c]
            if S.numel() == 0:
                continue

            # pick two output coordinates to swap
            a = int(rng.integers(0, d))
            b = int(rng.integers(0, d))
            if a == b:
                continue

            # To estimate delta cheaply, sample cross-pairs: i in S, j outside S
            m = min(pair_samples, S.numel() * max(1, (n - S.numel())))
            if m <= 0:
                continue

            # sample i from S
            ii = S[torch.randint(0, S.numel(), (m,), device=device)]
            # sample j from outside S
            # build outside index by rejection sampling (cheap for moderate S)
            jj = torch.randint(0, n, (m,), device=device)
            bad = (region[jj] == c)
            # resample a few times (not perfect but ok)
            tries = 0
            while bad.any() and tries < 5:
                jj[bad] = torch.randint(0, n, (bad.sum().item(),), device=device)
                bad = (region[jj] == c)
                tries += 1
            # if still bad, filter
            good = (region[jj] != c) & (ii != jj)
            ii = ii[good]
            jj = jj[good]
            if ii.numel() == 0:
                continue

            # delta overlap for swapping columns a,b in rows S:
            # For pair (i in S, j not in S):
            #   delta = (g_i[b]-g_i[a]) * (g_j[a]-g_j[b])
            gi_a = G[ii, a].to(torch.float32)
            gi_b = G[ii, b].to(torch.float32)
            gj_a = G[jj, a].to(torch.float32)
            gj_b = G[jj, b].to(torch.float32)
            delta_overlap = (gi_b - gi_a) * (gj_a - gj_b)

            # weight: +1 same label, -1 diff label (train only)
            w = build_pair_weight_batch(y, ii, jj)
            deltaJ = float((w * delta_overlap).mean().item())  # stochastic estimate

            # MH accept (maximize)
            T = max(1e-8, temp0 * (temp_decay ** attempts_total))
            accept_prob = 1.0 if deltaJ >= 0 else math.exp(deltaJ / T)

            if rng.random() < accept_prob:
                # accept: swap in perm bank for region c at positions a,b
                pa = perm_bank[c, a].item()
                pb = perm_bank[c, b].item()
                perm_bank[c, a] = pb
                perm_bank[c, b] = pa

                # update G for rows in S by swapping columns a,b
                tmp = G[S, a].clone()
                G[S, a] = G[S, b]
                G[S, b] = tmp

                J_est += deltaJ
                accepted += 1
                accepts_total += 1

        history.append({
            "round": r,
            "J_est": float(J_est),
            "accepted": int(accepted),
            "attempted": int(attempted),
            "accept_rate": float(accepted / max(1, attempted)),
        })
        print(f"[recover round {r:3d}/{rounds}] J_est={J_est:.6f} "
              f"acc={accepted}/{attempted} ({accepted/max(1,attempted):.3f})")

    t1 = time.time()
    stats = RecoverStats(
        rounds=rounds,
        accepts_total=accepts_total,
        attempts_total=attempts_total,
        acceptance_rate=float(accepts_total / max(1, attempts_total)),
        time_sec=t1 - t0,
    )
    return perm_bank, stats, history


# -------------------------
# Main experiment
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_piecewise_router_perm2")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", type=str, default="permute", choices=["permute", "canonical", "blockcanon", "orthogonal"])
    ap.add_argument("--block_size", type=int, default=16, help="Block size for blockcanon/orthogonal modes")


    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--layer", type=int, default=3, help="Which hidden layer l to intervene (1..depth)")

    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)

    # Router / regions
    ap.add_argument("--C", type=int, default=1024, help="Number of regions (k-means clusters)")
    ap.add_argument("--kmeans_iters", type=int, default=10)
    ap.add_argument("--kmeans_init_pool", type=int, default=4096)

    # Refitting
    ap.add_argument("--refit_epochs", type=int, default=120)
    ap.add_argument("--refit_lr", type=float, default=5e-4)
    ap.add_argument("--refit_weight_decay", type=float, default=1e-4)

    # Metrics (train-only by default)
    ap.add_argument("--metrics_subset", type=int, default=2000)
    ap.add_argument("--pairs_per_class", type=int, default=200)

    # Optional recovery
    ap.add_argument("--do_recover", action="store_true")
    ap.add_argument("--recover_rounds", type=int, default=15)
    ap.add_argument("--recover_probe", type=int, default=2048)
    ap.add_argument("--recover_accepts_per_round", type=int, default=1500)
    ap.add_argument("--recover_pair_samples", type=int, default=4096)
    ap.add_argument("--recover_temp0", type=float, default=0.05)
    ap.add_argument("--recover_temp_decay", type=float, default=0.9995)

    ap.add_argument("--log_every", type=int, default=5)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load data
    train_ds, test_ds, input_dim, num_classes = make_dataset(args.root, args.dataset)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Baseline model
    model = MLP(input_dim=input_dim, width=args.width, depth=args.depth, num_classes=num_classes).to(device)

    print("== Train baseline ==")
    train(model, train_loader, device, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
          intervention=None, freeze_param_prefixes=None, log_every=args.log_every, eval_loader=test_loader)

    baseline_train = eval_model(model, train_loader, device, intervention=None)
    baseline_test = eval_model(model, test_loader, device, intervention=None)
    print(f"[baseline] train acc {baseline_train['acc']:.4f} loss {baseline_train['loss']:.4f} | "
          f"test acc {baseline_test['acc']:.4f} loss {baseline_test['loss']:.4f}")

    # Fit router centers on TRAIN ONLY
    print(f"\n== Fit k-means router on TRAIN h_l(x): C={args.C}, iters={args.kmeans_iters} ==")
    centers = fit_kmeans_centers(
        model=model,
        train_loader=DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True),
        device=device,
        layer=args.layer,
        d=args.width,
        C=args.C,
        iters=args.kmeans_iters,
        init_pool=args.kmeans_init_pool,
    )

    # Build SCRAMBLED permutations (random per region)
    perm_scr = make_random_perm_bank(args.C, args.width, seed=args.seed + 1234, device=device)
    
    # Build block perm bank if using blockcanon mode
    block_perm_scr = None
    rotation_scr = None
    
    if args.mode == "blockcanon":
        if args.width % args.block_size != 0:
            raise ValueError(f"width ({args.width}) must be divisible by block_size ({args.block_size})")
        block_perm_scr = make_random_block_perm_bank(
            args.C, args.width, args.block_size, seed=args.seed + 1234, device=device
        )
        print(f"[blockcanon] Built block perm bank: C={args.C}, nb={args.width//args.block_size}, bs={args.block_size}")
    
    if args.mode == "orthogonal":
        if args.width % args.block_size != 0:
            raise ValueError(f"width ({args.width}) must be divisible by block_size ({args.block_size})")
        rotation_scr = make_random_rotation_bank(
            args.C, args.width, args.block_size, seed=args.seed + 1234, device=device
        )
        print(f"[orthogonal] Built rotation bank: C={args.C}, nb={args.width//args.block_size}, bs={args.block_size}")
        print(f"[orthogonal] Rotation properties: norm-preserving, sparsity-destroying, differentiable")
    
    intervention_scr = RegionPermutationIntervention(
        layer=args.layer, centers=centers, perm_bank=perm_scr, device=device, mode=args.mode,
        block_size=args.block_size if args.mode in ("blockcanon", "orthogonal") else None,
        block_perm_bank=block_perm_scr,
        rotation_bank=rotation_scr
    )

    print("\n== Evaluate SCRAMBLED region-permutation (no refit) ==")
    scr_train = eval_model(model, train_loader, device, intervention=intervention_scr)
    scr_test = eval_model(model, test_loader, device, intervention=intervention_scr)
    print(f"[scrambled no-refit] train acc {scr_train['acc']:.4f} loss {scr_train['loss']:.4f} | "
          f"test acc {scr_test['acc']:.4f} loss {scr_test['loss']:.4f}")

    # Metrics on TRAIN ONLY (baseline vs scrambled)
    print("\n== Topology metrics on TRAIN ONLY (subset) ==")
    train_for_metrics = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)

    G_base, y_base = capture_gate_matrix(model, train_for_metrics, device, args.layer, intervention=None,
                                         max_samples=args.metrics_subset)
    metrics_base = compute_metrics_from_gate_matrix(G_base, y_base, num_classes, args.pairs_per_class, device)
    print(f"[metrics baseline/train] {metrics_base}")

    G_scr, y_scr = capture_gate_matrix(model, train_for_metrics, device, args.layer, intervention=intervention_scr,
                                       max_samples=args.metrics_subset)
    metrics_scr = compute_metrics_from_gate_matrix(G_scr, y_scr, num_classes, args.pairs_per_class, device)
    print(f"[metrics scrambled/train] {metrics_scr}")

    # Optional recovery (train-only) -> new perm bank
    recover_stats = None
    recover_history = None
    perm_rec = None
    intervention_rec = None
    rec_train = None
    rec_test = None
    metrics_rec = None

    if args.do_recover:
        print("\n== Gate-only RECOVERY of region permutations (TRAIN ONLY; no weight updates) ==")
        perm_rec, recover_stats, recover_history = recover_region_permutations_stochastic(
            model=model,
            train_dataset=train_ds,
            device=device,
            layer=args.layer,
            centers=centers,
            perm_bank_init=perm_scr,
            num_classes=num_classes,
            seed=args.seed + 9000,
            rounds=args.recover_rounds,
            probe_size=args.recover_probe,
            accepts_per_round=args.recover_accepts_per_round,
            pair_samples=args.recover_pair_samples,
            temp0=args.recover_temp0,
            temp_decay=args.recover_temp_decay,
            feature_batch=args.batch_size,
            num_workers=2,
        )
        print(f"[recover stats] {recover_stats}")
        intervention_rec = RegionPermutationIntervention(
            layer=args.layer, centers=centers, perm_bank=perm_rec, device=device, mode=args.mode,
            block_size=args.block_size if args.mode in ("blockcanon", "orthogonal") else None,
            block_perm_bank=block_perm_scr,
            rotation_bank=rotation_scr
        )

        print("\n== Evaluate RECOVERED permutations (no refit) ==")
        rec_train = eval_model(model, train_loader, device, intervention=intervention_rec)
        rec_test = eval_model(model, test_loader, device, intervention=intervention_rec)
        print(f"[recovered no-refit] train acc {rec_train['acc']:.4f} loss {rec_train['loss']:.4f} | "
              f"test acc {rec_test['acc']:.4f} loss {rec_test['loss']:.4f}")

        G_rec, y_rec = capture_gate_matrix(model, train_for_metrics, device, args.layer, intervention=intervention_rec,
                                           max_samples=args.metrics_subset)
        metrics_rec = compute_metrics_from_gate_matrix(G_rec, y_rec, num_classes, args.pairs_per_class, device)
        print(f"[metrics recovered/train] {metrics_rec}")

    # Downstream-only refit (freeze layers <= l)
    assert args.layer >= 2, "Need layer>=2 to unfreeze the intervened layer safely"
    freeze_prefixes = [f"fcs.{i}." for i in range(args.layer - 1)]

    print("\n== Refit downstream ONLY on SCRAMBLED permutations (freeze layers <= l) ==")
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
    refit_scr_train = eval_model(refit_scr, train_loader, device, intervention=intervention_scr)
    refit_scr_test = eval_model(refit_scr, test_loader, device, intervention=intervention_scr)
    print(f"[refit scrambled] train acc {refit_scr_train['acc']:.4f} loss {refit_scr_train['loss']:.4f} | "
          f"test acc {refit_scr_test['acc']:.4f} loss {refit_scr_test['loss']:.4f}")

    refit_rec_train = None
    refit_rec_test = None
    if args.do_recover and intervention_rec is not None:
        print("\n== Refit downstream ONLY on RECOVERED permutations (freeze layers <= l) ==")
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
        refit_rec_train = eval_model(refit_rec, train_loader, device, intervention=intervention_rec)
        refit_rec_test = eval_model(refit_rec, test_loader, device, intervention=intervention_rec)
        print(f"[refit recovered] train acc {refit_rec_train['acc']:.4f} loss {refit_rec_train['loss']:.4f} | "
              f"test acc {refit_rec_test['acc']:.4f} loss {refit_rec_test['loss']:.4f}")

    # Save summary JSON
    summary = {
        "config": vars(args),

        "baseline": {"train": baseline_train, "test": baseline_test},
        "scrambled_no_refit": {"train": scr_train, "test": scr_test},

        "metrics_train_baseline": metrics_base,
        "metrics_train_scrambled": metrics_scr,

        "recovered_enabled": bool(args.do_recover),
        "recover_stats": (recover_stats.__dict__ if recover_stats is not None else None),
        "recover_history": recover_history,
        "recovered_no_refit": ({"train": rec_train, "test": rec_test} if rec_train is not None else None),
        "metrics_train_recovered": metrics_rec,

        "refit_scrambled": {"train": refit_scr_train, "test": refit_scr_test},
        "refit_recovered": ({"train": refit_rec_train, "test": refit_rec_test} if refit_rec_train is not None else None),
    }

    outpath = os.path.join(args.outdir, f"summary_{args.dataset}_L{args.layer}_C{args.C}_seed{args.seed}.json")
    with open(outpath, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to: {outpath}")


if __name__ == "__main__":
    main()
