#!/usr/bin/env python3
"""
X-ONLY ROUTING (publishable form) + explicit routing description length

Goal:
  Demonstrate that "routing degrees of freedom" (φ + routing table) can drive
  generalization failure unless the theory/bound explicitly accounts for routing complexity.

Key properties:
  - No dataset-index routing table at inference.
  - Intervention is x-only: region r = φ(x) computed on-the-fly from x (or chosen feature),
    and routing uses region-specific permutation P_r.
  - Output gate pattern at intervention layer is g_tgt = g_src[:, P_r] (a column permutation),
    and we reassign ON values to ON slots deterministically (ON->ON and OFF->OFF).
  - Routing capacity is explicit:
      * phi_bits controls number of regions (piecewise-constant partition)
      * swaps_per_region controls routing-table complexity per region
  - Recovery is x-only: optimize ONLY the region permutations (swap-lists) via MCMC
    using TRAIN labels only (no test label leakage), on stochastic probes.

Pipeline per (phi_bits, swaps_per_region):
  1) Train baseline MLP.
  2) Capture baseline gates at target layer ℓ on concatenated [train; test] (for recovery objective only).
  3) Define φ(x) partition (SimHash). Compute region IDs for all samples (depends only on x).
  4) SCRAMBLE: initialize region permutations P_r via swap-lists.
  5) Evaluate scrambled (no refit).
  6) RECOVER (routing-only): MCMC updates swap-lists to improve a bundle objective on probes
     using train labels only (+ optional feature similarity term).
  7) Evaluate recovered (no refit).
  8) Downstream-only refit (freeze layers <= ℓ) with recovered intervention active.
  9) Record accuracies + gate-metrics + routing description length (bits).

Notes:
  - The recovery objective uses baseline gates captured once; the final model does NOT require them.
  - Increasing phi_bits increases the routing "expressivity" (more regions => more degrees of freedom).
  - Increasing swaps_per_region increases the per-region routing complexity.

Run example:
  python xonly_phi_capacity_bundle.py \
    --dataset svhn --layer 3 --width 512 --depth 4 \
    --epochs 200 --lr 5e-4 --weight_decay 1e-5 \
    --phi_bits_list 2 4 6 8 \
    --phi_regions_cap 256 \
    --swaps_per_region 32 \
    --recover_rounds 10 --recover_probe 2048 --recover_accepts_per_round 200 \
    --refit_epochs 120 --refit_lr 5e-4 --refit_weight_decay 1e-4 \
    --device cuda

If you want a very “strong” overfitting attack, increase:
  - phi_bits (more regions), and/or
  - swaps_per_region (more routing-table degrees of freedom), and/or
  - recover_accepts_per_round, recover_rounds (more routing optimization),
then downstream refit often restores train acc while test may drop.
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
# Dataset wrappers (return idx for bookkeeping only)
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
        intervention: Optional["XOnlyRoutingIntervention"] = None,
        return_layer_stats: bool = False,
    ):
        x_flat = x.view(x.size(0), -1)
        layer_stats = []  # (preact z, postact h, gate bool) per hidden layer
        h = x_flat
        for li, fc in enumerate(self.fcs, start=1):
            z = fc(h)
            h_relu = F.relu(z)

            if intervention is not None and li == intervention.layer:
                # routing feature used by φ: choose among {"input", "preact", "postact"}
                if intervention.phi_source == "input":
                    feat = x_flat
                elif intervention.phi_source == "preact":
                    feat = z
                elif intervention.phi_source == "postact":
                    feat = h_relu
                else:
                    raise ValueError(f"Unknown phi_source={intervention.phi_source}")

                h = intervention.apply(h_relu, feat)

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
# Training / evaluation
# -------------------------
@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: torch.device, intervention=None) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    for x, y, _idx in loader:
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
        for x, y, _idx in loader:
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
# φ(x): piecewise-constant regions via SimHash (random hyperplanes)
# -------------------------
class SimHashPhi:
    """
    φ: Rademacher random hyperplanes -> m-bit code -> region id in [0, R-1]
    """

    def __init__(
        self,
        input_dim: int,
        phi_bits: int,
        regions_cap: int,
        seed: int,
        device: torch.device,
    ):
        self.input_dim = int(input_dim)
        self.phi_bits = int(phi_bits)
        self.R_full = int(2 ** phi_bits)
        self.R = int(min(self.R_full, regions_cap)) if regions_cap > 0 else int(self.R_full)
        self.seed = int(seed)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)

        # Random ±1 hyperplanes (store explicitly so bits_phi can be counted if desired)
        # shape [m, input_dim]
        W = torch.randint(0, 2, (self.phi_bits, self.input_dim), generator=gen, dtype=torch.int8)
        W = 2 * W - 1  # { -1, +1 }
        self.W = W.to(torch.int8)  # stored on CPU; used on device via to()

        # bit weights for code -> int
        self.bit_weights = (2 ** torch.arange(self.phi_bits, dtype=torch.long)).to(torch.long)

        self.device = device

    @torch.no_grad()
    def regions(self) -> int:
        return self.R

    @torch.no_grad()
    def compute_region_id(self, feat: torch.Tensor) -> torch.Tensor:
        """
        feat: [B, D] float
        returns: [B] int64 region id
        """
        B, D = feat.shape
        if D != self.input_dim:
            raise ValueError(f"phi expected input_dim={self.input_dim}, got D={D}")

        W = self.W.to(device=feat.device, dtype=torch.float32)
        proj = feat @ W.t()  # [B, m]
        bits = (proj > 0).to(torch.long)  # [B, m]
        code = (bits * self.bit_weights.to(feat.device)).sum(dim=1)  # [B]
        if self.R != self.R_full:
            code = code % self.R
        return code.to(torch.long)

    def description_bits(self, cost_mode: str) -> int:
        """
        cost_mode:
          - "seed": treat φ as specified by a 32-bit seed + small metadata (phi_bits)
          - "explicit": store hyperplanes explicitly as 1 bit per weight (+ phi_bits overhead)
        """
        if cost_mode == "seed":
            return 32 + 16  # seed + tiny metadata
        elif cost_mode == "explicit":
            # 1 bit per ±1 weight
            return int(self.phi_bits * self.input_dim)
        else:
            raise ValueError(f"Unknown cost_mode={cost_mode}")


# -------------------------
# Routing table = swap-lists per region -> permutation P_r
# -------------------------
def make_swaplist(width: int, num_swaps: int, rng: np.random.Generator) -> np.ndarray:
    """
    Return array shape [num_swaps, 2] of distinct index pairs.
    """
    swaps = np.zeros((num_swaps, 2), dtype=np.int16)
    for i in range(num_swaps):
        a = int(rng.integers(0, width))
        b = int(rng.integers(0, width))
        while b == a:
            b = int(rng.integers(0, width))
        swaps[i, 0] = a
        swaps[i, 1] = b
    return swaps


def swaplist_to_perm(width: int, swaps: np.ndarray) -> np.ndarray:
    """
    Apply swaps to identity permutation.
    """
    p = np.arange(width, dtype=np.int64)
    for (a, b) in swaps:
        a = int(a); b = int(b)
        p[a], p[b] = p[b], p[a]
    return p


def routing_table_bits(width: int, R: int, swaps_per_region: int) -> int:
    """
    Store each swap as two indices in [0,width-1].
    bits per index = ceil(log2(width)).
    """
    bits_idx = int(math.ceil(math.log2(max(2, width))))
    return int(R * swaps_per_region * 2 * bits_idx)


# -------------------------
# X-only routing intervention at ONE layer
# -------------------------
class XOnlyRoutingIntervention(nn.Module):
    """
    For each sample:
      r = φ(feat)  (feat chosen from input/preact/postact)
      P = P_r (region permutation)
      g_src = (h > 0)
      g_tgt = g_src[:, P]
      π maps ON->ON and OFF->OFF by sorted matching
      output = take_along_dim(h, π)  (reassign values accordingly)

    This depends only on x through feat and current activations; no dataset index.
    """

    def __init__(
        self,
        layer: int,
        phi: SimHashPhi,
        phi_source: str,
        width: int,
        swaps_by_region: np.ndarray,   # [R, S, 2]
        device: torch.device,
    ):
        super().__init__()
        self.layer = int(layer)
        self.phi = phi
        self.phi_source = str(phi_source)
        self.width = int(width)
        self.device = device

        # store swap-lists and perms
        self.swaps_by_region = swaps_by_region.astype(np.int16, copy=True)  # CPU
        self._rebuild_perms()

    def _rebuild_perms(self):
        R = self.phi.regions()
        perms = np.zeros((R, self.width), dtype=np.int64)
        for r in range(R):
            perms[r] = swaplist_to_perm(self.width, self.swaps_by_region[r])
        self.perm_by_region = torch.from_numpy(perms).to(torch.long)  # CPU

    def set_swaps(self, swaps_by_region: np.ndarray):
        self.swaps_by_region = swaps_by_region.astype(np.int16, copy=True)
        self._rebuild_perms()

    @torch.no_grad()
    def apply(self, h: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        """
        h: [B, width] post-ReLU nonnegative activations at the intervention layer
        feat: [B, D] feature used by φ
        """
        B, C = h.shape
        assert C == self.width
        region = self.phi.compute_region_id(feat)  # [B] long
        out = h.clone()

        # process region by region
        for r in torch.unique(region):
            r = int(r.item())
            mask = (region == r)
            idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
            if idxs.numel() == 0:
                continue

            h_sub = h[idxs]  # [m, C]
            g_src = (h_sub > 0)  # bool [m, C]

            P = self.perm_by_region[r].to(device=h.device, dtype=torch.long)
            g_tgt = g_src[:, P]  # bool [m, C]

            m = h_sub.size(0)
            pi = torch.empty((m, C), device=h.device, dtype=torch.long)

            # deterministic sorted matching ON->ON, OFF->OFF
            for i in range(m):
                src_on = torch.nonzero(g_src[i], as_tuple=False).squeeze(1)
                tgt_on = torch.nonzero(g_tgt[i], as_tuple=False).squeeze(1)
                src_off = torch.nonzero(~g_src[i], as_tuple=False).squeeze(1)
                tgt_off = torch.nonzero(~g_tgt[i], as_tuple=False).squeeze(1)

                # counts must match because g_tgt is a column permutation of g_src
                if src_on.numel() != tgt_on.numel():
                    raise RuntimeError("ON-count mismatch (unexpected).")

                if tgt_on.numel() > 0:
                    pi[i, tgt_on] = src_on
                if tgt_off.numel() > 0:
                    pi[i, tgt_off] = src_off

            out[idxs] = torch.take_along_dim(h_sub, pi, dim=1)

        return out


# -------------------------
# Capture baseline gates for recovery objective (training-time only)
# -------------------------
@torch.no_grad()
def capture_gate_matrix(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    layer: int,
    N_total: int,
    width: int,
) -> torch.Tensor:
    """
    Return bool gates [N_total, width] for the specified layer (baseline, no intervention),
    stored on CPU in global index order.
    """
    model.eval()
    G = torch.zeros((N_total, width), dtype=torch.bool, device="cpu")
    filled = torch.zeros((N_total,), dtype=torch.bool, device="cpu")

    for x, _y, idx in loader:
        x = x.to(device)
        idx_np = idx.cpu().numpy().astype(np.int64)

        _logits, stats = model(x, intervention=None, return_layer_stats=True)
        gate = stats[layer - 1][2].to("cpu")  # [B, width] bool

        for bi, gi in enumerate(idx_np):
            G[gi] = gate[bi]
            filled[gi] = True

    if not bool(filled.all().item()):
        missing = int((~filled).sum().item())
        raise RuntimeError(f"Missing gates for {missing} samples (idx mismatch?)")
    return G


@torch.no_grad()
def compute_region_ids_all(
    phi: SimHashPhi,
    loader: DataLoader,
    device: torch.device,
    phi_source: str,
    layer_for_feat: int,
    model_for_feat: Optional[nn.Module],
    N_total: int,
) -> torch.Tensor:
    """
    Compute region ids for all samples in concatenated [train; test] in global index order.
    region = φ(feat), where feat is chosen from:
      - input: x_flat
      - preact/postact: requires a model forward to get z or h at layer_for_feat
    Returns CPU long tensor [N_total].
    """
    phi_source = str(phi_source)
    region_all = torch.empty((N_total,), dtype=torch.long, device="cpu")
    filled = torch.zeros((N_total,), dtype=torch.bool, device="cpu")

    for x, _y, idx in loader:
        x = x.to(device)
        idx_np = idx.cpu().numpy().astype(np.int64)

        if phi_source == "input":
            feat = x.view(x.size(0), -1)
        else:
            if model_for_feat is None:
                raise ValueError("model_for_feat required for preact/postact phi_source")
            _logits, stats = model_for_feat(x, intervention=None, return_layer_stats=True)
            z = stats[layer_for_feat - 1][0].to(device)  # preact
            h = stats[layer_for_feat - 1][1].to(device)  # postact
            feat = z if phi_source == "preact" else h

        rid = phi.compute_region_id(feat).detach().to("cpu")  # [B]
        for bi, gi in enumerate(idx_np):
            region_all[gi] = rid[bi]
            filled[gi] = True

    if not bool(filled.all().item()):
        missing = int((~filled).sum().item())
        raise RuntimeError(f"Missing regions for {missing} samples")
    return region_all


# -------------------------
# Bundle-ish metrics (computed from actual intervention gates on a subset)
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
def compute_gate_metrics_subset(
    model: nn.Module,
    full_ds: Dataset,
    device: torch.device,
    layer: int,
    width: int,
    num_classes: int,
    subset_size: int,
    seed: int,
    intervention: Optional[XOnlyRoutingIntervention],
) -> Dict[str, float]:
    """
    Compute simple gate-kernel metrics on a random subset using actual forward passes.
    """
    rng = np.random.default_rng(seed)
    N = len(full_ds)
    n = int(min(subset_size, N))
    subset_idx = rng.choice(np.arange(N), size=n, replace=False).astype(np.int64)
    subset = Subset(full_ds, subset_idx.tolist())
    loader = DataLoader(subset, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    # collect gates and labels
    G_rows = []
    y_rows = []
    model.eval()
    for x, y, _idx in loader:
        x = x.to(device)
        y = y.to(device)
        _logits, stats = model(x, intervention=intervention, return_layer_stats=True)
        gate = stats[layer - 1][2].to(device).to(torch.float32)  # [B,width]
        G_rows.append(gate)
        y_rows.append(y)

    G = torch.cat(G_rows, dim=0)  # [n,width]
    y = torch.cat(y_rows, dim=0)  # [n]
    K = G @ G.t()

    Y = F.one_hot(y, num_classes=num_classes).float()
    Ky = Y @ Y.t()

    return {
        "effrank": effective_rank(K),
        "cka": cka(K, Ky),
        "block": blockiness(K, y),
    }


# -------------------------
# Recovery MCMC: optimize region swap-lists using baseline gates (train labels only)
# -------------------------
@dataclass
class RecoverStats:
    rounds: int
    accepts_total: int
    attempts_total: int
    acceptance_rate: float
    time_sec: float


@torch.no_grad()
def build_probe_weight_matrix_train_only(
    y_probe: torch.Tensor,     # [n] labels; -1 for unlabeled/test
    alpha_label: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Symmetric W for objective J = sum_{i<j} W_ij K_ij, using TRAIN labels only.
      +1 same-label, -1 diff-label for labeled pairs; 0 otherwise.
    """
    y = y_probe.to(device)
    n = y.numel()
    W = torch.zeros((n, n), device=device, dtype=torch.float32)

    labeled = (y >= 0)
    if alpha_label != 0.0 and labeled.any():
        yy = y.view(-1, 1)
        same = (yy == yy.t()) & labeled.view(-1, 1) & labeled.view(1, -1)
        diff = (yy != yy.t()) & labeled.view(-1, 1) & labeled.view(1, -1)

        eye = torch.eye(n, device=device, dtype=torch.bool)
        same = same & ~eye
        diff = diff & ~eye

        within_cnt = same.sum().clamp(min=1).float()
        between_cnt = diff.sum().clamp(min=1).float()
        W_label = (same.float() / within_cnt) - (diff.float() / between_cnt)
        W = W + alpha_label * W_label

    W = 0.5 * (W + W.t())
    W.fill_diagonal_(0.0)
    return W


@torch.no_grad()
def recover_region_permutations_mcmc(
    G_base_all: torch.Tensor,        # CPU bool [N_total,width] baseline gates at layer ℓ
    region_all: torch.Tensor,        # CPU long [N_total] region ids
    y_all: torch.Tensor,             # CPU long [N_total] true labels (train+test); we will mask test
    N_train: int,
    width: int,
    swaps_by_region_init: np.ndarray,   # [R,S,2]
    rounds: int,
    probe_size: int,
    accepts_per_round: int,
    max_tries_per_accept: int,
    temp0: float,
    temp_decay: float,
    alpha_label: float,
    beta_feat: float,
    seed: int,
    device: torch.device,
) -> Tuple[np.ndarray, RecoverStats, List[Dict[str, float]]]:
    """
    Optimize region swap-lists to increase J on stochastic probes.

    Probe data:
      - sample rows from full set
      - use train labels only; test rows are unlabeled (-1)

    Proposal:
      - pick region r
      - pick swap index s
      - resample (a,b) pair
      - recompute G_out rows in probe belonging to region r (fast column perm on baseline gates)
      - update K columns/rows for those rows using matmul
      - MH accept by deltaJ

    Returns new swaps_by_region.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)

    G_base_all = G_base_all.to(torch.bool)
    region_all = region_all.to(torch.long)
    y_all = y_all.to(torch.long)

    N_total = int(G_base_all.size(0))
    # current swaps
    swaps = swaps_by_region_init.astype(np.int16, copy=True)
    R = int(swaps.shape[0])
    S = int(swaps.shape[1])

    # Maintain current perms explicitly for fast access: perms[r] is np int64 [width]
    perms = np.zeros((R, width), dtype=np.int64)
    for r in range(R):
        perms[r] = swaplist_to_perm(width, swaps[r])

    accepts_total = 0
    attempts_total = 0
    history: List[Dict[str, float]] = []

    all_indices = np.arange(N_total, dtype=np.int64)

    # Helper: build probe W with optional feature similarity
    def build_W(
        y_probe: torch.Tensor,                # [n], -1 unlabeled
        feat_probe: Optional[torch.Tensor],   # [n,d], already normalized, on device
    ) -> torch.Tensor:
        W = build_probe_weight_matrix_train_only(y_probe=y_probe, alpha_label=alpha_label, device=device)
        if feat_probe is not None:
            # cosine kernel term
            Kfeat = feat_probe @ feat_probe.t()
            Kfeat.fill_diagonal_(0.0)
            denom = Kfeat.abs().sum().clamp(min=1.0)
            W = W + float(beta_feat) * (Kfeat / denom)
            W = 0.5 * (W + W.t())
            W.fill_diagonal_(0.0)
        return W

    # Decide matmul dtype for speed
    fast_dtype = torch.float16 if (device.type == "cuda") else torch.float32

    for rd in range(1, rounds + 1):
        # ---- sample probe indices
        probe_idx = rng.choice(all_indices, size=min(probe_size, N_total), replace=False).astype(np.int64)
        n = int(probe_idx.shape[0])

        probe_idx_t = torch.from_numpy(probe_idx).to(device=device, dtype=torch.long)

        # Labels: train labels only; test rows marked -1
        y_probe = y_all[probe_idx].clone()  # CPU
        y_probe = y_probe.to(torch.long)
        is_train = (torch.from_numpy(probe_idx) < int(N_train))
        y_probe[~is_train] = -1
        y_probe = y_probe.to(device)

        # Regions for probe
        region_probe = region_all[probe_idx].clone().to(torch.long)  # CPU
        region_probe_t = region_probe.to(device=device)

        # Baseline gates for probe
        G_base_probe = G_base_all[probe_idx].to(device=device)  # bool [n,width]

        # Optional feature similarity term (expects normalized features on device)
        feat_probe = None
        if beta_feat != 0.0:
            # We interpret y_all and region_all as CPU; feature sketch should be supplied externally.
            # If you want beta_feat, you MUST pass a global feature matrix via closure.
            # We'll detect it through a global variable set in main().
            if "_FEATURE_SKETCH_ALL_CPU" not in globals() or globals()["_FEATURE_SKETCH_ALL_CPU"] is None:
                raise RuntimeError("beta_feat != 0 but no global _FEATURE_SKETCH_ALL_CPU provided.")
            F_all_cpu = globals()["_FEATURE_SKETCH_ALL_CPU"]  # CPU float16 [N_total, d]
            feat_probe = F_all_cpu[probe_idx].to(device=device, dtype=torch.float32)
            feat_probe = feat_probe / (feat_probe.norm(dim=1, keepdim=True) + 1e-8)

        # Build W
        W = build_W(y_probe=y_probe, feat_probe=feat_probe)

        # ---- Build current routed gates G_out on probe: G_out[i] = G_base[i, P_{region_i}]
        G_out = torch.empty((n, width), device=device, dtype=torch.float32)

        unique_regions = torch.unique(region_probe_t).tolist()
        rows_by_region: Dict[int, torch.Tensor] = {}
        for r in unique_regions:
            r_int = int(r)
            rows = torch.nonzero(region_probe_t == r_int, as_tuple=False).squeeze(1)
            rows_by_region[r_int] = rows

            P = torch.from_numpy(perms[r_int]).to(device=device, dtype=torch.long)
            G_out[rows] = G_base_probe[rows].to(torch.float32)[:, P]

        # Use fast dtype for matmuls; keep K float32
        G_out_f = G_out.to(dtype=fast_dtype)
        K = (G_out_f @ G_out_f.t()).to(torch.float32)
        # objective
        J = float((W * K).sum().item()) * 0.5

        accepted = 0
        attempted = 0

        while accepted < accepts_per_round:
            success = False
            for _ in range(max_tries_per_accept):
                attempted += 1
                attempts_total += 1

                # pick a region among those present in probe
                r = int(unique_regions[int(rng.integers(0, len(unique_regions)))])
                rows = rows_by_region.get(r, None)
                if rows is None or rows.numel() == 0:
                    continue

                # pick a swap slot in that region
                s = int(rng.integers(0, S))

                # propose new swap endpoints (a,b)
                a_new = int(rng.integers(0, width))
                b_new = int(rng.integers(0, width))
                while b_new == a_new:
                    b_new = int(rng.integers(0, width))

                # store old swap to revert on reject
                a_old = int(swaps[r, s, 0])
                b_old = int(swaps[r, s, 1])

                # Apply proposal to swaps (in-place), compute new perm for region r
                swaps[r, s, 0] = a_new
                swaps[r, s, 1] = b_new
                P_new_np = swaplist_to_perm(width, swaps[r])
                P_new = torch.from_numpy(P_new_np).to(device=device, dtype=torch.long)

                # Compute new routed gates for rows in this region
                # G_new = G_base_probe[rows][:, P_new]
                G_new = G_base_probe[rows].to(torch.float32)[:, P_new]
                G_new_f = G_new.to(dtype=fast_dtype)

                # Old K rows and RR block
                K_old_rows = K[rows, :].clone()
                K_old_RR = K_old_rows[:, rows].clone()

                # Compute new dot-products rows x all
                # First with old G_out; then fix RR to use new-new
                K_rows_new = (G_new_f @ G_out_f.t()).to(torch.float32)  # [m,n]
                K_RR_new = (G_new_f @ G_new_f.t()).to(torch.float32)    # [m,m]
                K_rows_new[:, rows] = K_RR_new

                dK_rows = K_rows_new - K_old_rows
                term1 = (W[rows, :] * dK_rows).sum()

                dK_RR = K_RR_new - K_old_RR
                termRR = (W[rows][:, rows] * dK_RR).sum()

                deltaJ = float((term1 - 0.5 * termRR).item())

                # MH accept (maximize J)
                Tcur = max(1e-8, float(temp0) * (float(temp_decay) ** float(attempts_total)))
                accept_prob = 1.0 if deltaJ >= 0 else math.exp(deltaJ / Tcur)

                if rng.random() < accept_prob:
                    # accept: update perm + G_out + K
                    perms[r] = P_new_np

                    # update G_out (float32) and G_out_f (fast dtype) rows
                    G_out[rows] = G_new
                    G_out_f[rows] = G_new_f

                    # update K rows and cols
                    K[rows, :] = K_rows_new
                    K[:, rows] = K_rows_new.t()

                    J += deltaJ
                    accepted += 1
                    accepts_total += 1
                    success = True
                    break
                else:
                    # reject: revert swap entry
                    swaps[r, s, 0] = a_old
                    swaps[r, s, 1] = b_old
                    success = True
                    break

            if not success:
                continue

        history.append({
            "round": int(rd),
            "J": float(J),
            "accepted": int(accepted),
            "attempted": int(attempted),
            "accept_rate": float(accepted / max(1, attempted)),
        })
        print(f"[recover round {rd:3d}/{rounds}] J={J:.6f} acc={accepted}/{attempted} ({accepted/max(1,attempted):.3f})")

    t1 = time.time()
    stats = RecoverStats(
        rounds=int(rounds),
        accepts_total=int(accepts_total),
        attempts_total=int(attempts_total),
        acceptance_rate=float(accepts_total / max(1, attempts_total)),
        time_sec=float(t1 - t0),
    )
    return swaps, stats, history


# -------------------------
# Feature sketch precompute (optional beta_feat)
# -------------------------
@torch.no_grad()
def precompute_feature_sketch_all(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    layer: int,
    width: int,
    N_total: int,
    proj_dim: int,
    proj_seed: int,
) -> torch.Tensor:
    """
    Precompute a low-dim sketch of baseline postact features at layer ℓ:
      h_layer: [B,width]
      sketch = h_layer @ R, where R is Rademacher [width, proj_dim]
    Store on CPU float16 [N_total, proj_dim].

    This is only used to build an UNSUPERVISED similarity term during recovery;
    it does NOT change inference-time behavior.
    """
    model.eval()
    out = torch.zeros((N_total, proj_dim), dtype=torch.float16, device="cpu")
    filled = torch.zeros((N_total,), dtype=torch.bool, device="cpu")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(proj_seed))
    R = torch.randint(0, 2, (width, proj_dim), generator=gen, dtype=torch.int8)
    R = 2 * R - 1  # ±1
    R = R.to(torch.float32).to(device)

    for x, _y, idx in loader:
        x = x.to(device)
        idx_np = idx.cpu().numpy().astype(np.int64)

        _logits, stats = model(x, intervention=None, return_layer_stats=True)
        h_layer = stats[layer - 1][1].to(device).to(torch.float32)  # postact [B,width]

        sk = (h_layer @ R).detach().to("cpu").to(torch.float16)  # [B,proj_dim]
        for bi, gi in enumerate(idx_np):
            out[gi] = sk[bi]
            filled[gi] = True

    if not bool(filled.all().item()):
        missing = int((~filled).sum().item())
        raise RuntimeError(f"Missing features for {missing} samples (idx mismatch?)")

    return out


# -------------------------
# Main sweep
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_xonly_phi_capacity")

    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--layer", type=int, default=3)

    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--log_every", type=int, default=5)

    # φ capacity sweep
    ap.add_argument("--phi_bits_list", type=int, nargs="+", default=[1024])
    ap.add_argument("--phi_regions_cap", type=int, default=256)
    ap.add_argument("--phi_seed", type=int, default=123)
    ap.add_argument("--phi_cost_mode", type=str, default="seed", choices=["seed", "explicit"])
    ap.add_argument("--phi_source", type=str, default="input", choices=["input", "preact", "postact"])

    # routing table complexity
    ap.add_argument("--routing_seed", type=int, default=999)
    ap.add_argument("--swaps_per_region", type=int, default=32)

    # recovery (routing-only)
    ap.add_argument("--recover_rounds", type=int, default=10)
    ap.add_argument("--recover_probe", type=int, default=2048)
    ap.add_argument("--recover_accepts_per_round", type=int, default=200)
    ap.add_argument("--recover_max_tries", type=int, default=50)
    ap.add_argument("--recover_temp0", type=float, default=0.05)
    ap.add_argument("--recover_temp_decay", type=float, default=0.9995)
    ap.add_argument("--recover_alpha_label", type=float, default=1.0)
    ap.add_argument("--recover_beta_feat", type=float, default=0.0)
    ap.add_argument("--recover_feat_proj_dim", type=int, default=64)
    ap.add_argument("--recover_feat_proj_seed", type=int, default=2025)

    # downstream refit
    ap.add_argument("--refit_epochs", type=int, default=120)
    ap.add_argument("--refit_lr", type=float, default=5e-4)
    ap.add_argument("--refit_weight_decay", type=float, default=1e-4)

    # metrics
    ap.add_argument("--metrics_subset", type=int, default=2000)

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ---- data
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

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    full_loader = DataLoader(full_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # ---- baseline model
    model = MLP(input_dim=input_dim, width=args.width, depth=args.depth, num_classes=num_classes).to(device)

    print("== Train baseline ==")
    train(
        model, train_loader, device,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        intervention=None, freeze_param_prefixes=None,
        log_every=args.log_every, eval_loader=test_loader
    )

    baseline_train = eval_model(model, train_loader, device, intervention=None)
    baseline_test = eval_model(model, test_loader, device, intervention=None)
    print(f"[baseline] train acc {baseline_train['acc']:.4f} | test acc {baseline_test['acc']:.4f}")

    # labels in global index space (CPU)
    y_all = torch.empty((N_total,), dtype=torch.long)
    for i in range(N_train):
        _, y, _ = train_ds[i]
        y_all[i] = int(y)
    for j in range(N_test):
        _, y, _ = test_ds[j]
        y_all[N_train + j] = int(y)

    # baseline gates at layer ℓ on full set (CPU)
    print(f"\n== Capture baseline gates at layer {args.layer} on [train;test] ==")
    G_base_all = capture_gate_matrix(
        model=model, loader=full_loader, device=device,
        layer=args.layer, N_total=N_total, width=args.width
    )

    # optional feature sketch for beta_feat
    global _FEATURE_SKETCH_ALL_CPU
    _FEATURE_SKETCH_ALL_CPU = None
    if args.recover_beta_feat != 0.0:
        print(f"\n== Precompute feature sketch (proj_dim={args.recover_feat_proj_dim}) for beta_feat ==")
        _FEATURE_SKETCH_ALL_CPU = precompute_feature_sketch_all(
            model=model, loader=full_loader, device=device,
            layer=args.layer, width=args.width, N_total=N_total,
            proj_dim=args.recover_feat_proj_dim, proj_seed=args.recover_feat_proj_seed
        )

    results = {
        "config": vars(args),
        "baseline": {"train": baseline_train, "test": baseline_test},
        "sweep": []
    }

    # ---- sweep over phi_bits
    for phi_bits in args.phi_bits_list:
        print("\n" + "="*80)
        print(f"== Sweep setting: phi_bits={phi_bits} ==")

        # Build φ
        phi = SimHashPhi(
            input_dim=input_dim if args.phi_source == "input" else args.width,
            phi_bits=int(phi_bits),
            regions_cap=int(args.phi_regions_cap),
            seed=int(args.phi_seed),
            device=device,
        )
        R = phi.regions()

        # Compute region id for ALL samples once (CPU) — only for recovery bookkeeping.
        # Inference uses phi.compute_region_id on-the-fly.
        print(f"== Compute region ids for all samples (R={R}) ==")
        region_all = compute_region_ids_all(
            phi=phi,
            loader=full_loader,
            device=device,
            phi_source=args.phi_source,
            layer_for_feat=args.layer,
            model_for_feat=model if args.phi_source != "input" else None,
            N_total=N_total
        )

        # Initialize routing table (swap-lists per region)
        rng0 = np.random.default_rng(int(args.routing_seed) + int(phi_bits) * 10000)
        swaps_by_region = np.zeros((R, int(args.swaps_per_region), 2), dtype=np.int16)
        for r in range(R):
            swaps_by_region[r] = make_swaplist(args.width, int(args.swaps_per_region), rng0)

        intervention = XOnlyRoutingIntervention(
            layer=args.layer,
            phi=phi,
            phi_source=args.phi_source,
            width=args.width,
            swaps_by_region=swaps_by_region,
            device=device,
        )

        # Routing description lengths
        bits_phi = int(phi.description_bits(args.phi_cost_mode))
        bits_table = int(routing_table_bits(args.width, R, int(args.swaps_per_region)))
        bits_total = int(bits_phi + bits_table)

        # Evaluate scrambled (no refit)
        scr_train = eval_model(model, train_loader, device, intervention=intervention)
        scr_test = eval_model(model, test_loader, device, intervention=intervention)
        print(f"[scrambled] train acc {scr_train['acc']:.4f} | test acc {scr_test['acc']:.4f}")

        # Gate metrics under scrambled routing
        scr_metrics = compute_gate_metrics_subset(
            model=model, full_ds=full_ds, device=device,
            layer=args.layer, width=args.width, num_classes=num_classes,
            subset_size=int(args.metrics_subset), seed=int(args.seed) + 17,
            intervention=intervention
        )

        # Recover (optimize routing swap-lists only)
        print("== Recover routing table (MCMC on swaps; train-label objective) ==")
        swaps_rec, rec_stats, rec_hist = recover_region_permutations_mcmc(
            G_base_all=G_base_all,
            region_all=region_all,
            y_all=y_all,
            N_train=N_train,
            width=args.width,
            swaps_by_region_init=swaps_by_region,
            rounds=int(args.recover_rounds),
            probe_size=int(args.recover_probe),
            accepts_per_round=int(args.recover_accepts_per_round),
            max_tries_per_accept=int(args.recover_max_tries),
            temp0=float(args.recover_temp0),
            temp_decay=float(args.recover_temp_decay),
            alpha_label=float(args.recover_alpha_label),
            beta_feat=float(args.recover_beta_feat),
            seed=int(args.seed) + 9000 + int(phi_bits),
            device=device,
        )

        intervention.set_swaps(swaps_rec)

        rec_train = eval_model(model, train_loader, device, intervention=intervention)
        rec_test = eval_model(model, test_loader, device, intervention=intervention)
        print(f"[recovered] train acc {rec_train['acc']:.4f} | test acc {rec_test['acc']:.4f}")

        rec_metrics = compute_gate_metrics_subset(
            model=model, full_ds=full_ds, device=device,
            layer=args.layer, width=args.width, num_classes=num_classes,
            subset_size=int(args.metrics_subset), seed=int(args.seed) + 29,
            intervention=intervention
        )

        # Downstream-only refit: freeze layers <= ℓ
        print("== Downstream refit with recovered routing (freeze layers <= layer) ==")
        refit_model = MLP(input_dim=input_dim, width=args.width, depth=args.depth, num_classes=num_classes).to(device)
        refit_model.load_state_dict(model.state_dict())

        freeze_prefixes = [f"fcs.{i}." for i in range(args.layer)]  # freeze fcs.0..fcs.(layer-1)
        train(
            refit_model, train_loader, device,
            epochs=int(args.refit_epochs), lr=float(args.refit_lr), weight_decay=float(args.refit_weight_decay),
            intervention=intervention,
            freeze_param_prefixes=freeze_prefixes,
            log_every=int(args.log_every),
            eval_loader=test_loader
        )

        refit_train = eval_model(refit_model, train_loader, device, intervention=intervention)
        refit_test = eval_model(refit_model, test_loader, device, intervention=intervention)
        print(f"[refit] train acc {refit_train['acc']:.4f} | test acc {refit_test['acc']:.4f}")

        entry = {
            "phi_bits": int(phi_bits),
            "regions_R": int(R),
            "swaps_per_region": int(args.swaps_per_region),
            "routing_bits_phi": int(bits_phi),
            "routing_bits_table": int(bits_table),
            "routing_bits_total": int(bits_total),

            "scrambled": {"train": scr_train, "test": scr_test},
            "scrambled_gate_metrics": scr_metrics,

            "recover_stats": rec_stats.__dict__,
            "recover_history": rec_hist,

            "recovered": {"train": rec_train, "test": rec_test},
            "recovered_gate_metrics": rec_metrics,

            "refit": {"train": refit_train, "test": refit_test},
        }
        results["sweep"].append(entry)

        outpath = os.path.join(args.outdir, f"summary_phiBits{phi_bits}_seed{args.seed}.json")
        with open(outpath, "w") as f:
            json.dump(entry, f, indent=2)
        print(f"Saved: {outpath}")

    # Save full sweep
    out_all = os.path.join(args.outdir, f"summary_ALL_seed{args.seed}.json")
    with open(out_all, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full sweep: {out_all}")

    # Pretty print
    print("\n" + "="*80)
    print("SUMMARY (phi_bits | routing_bits_total | scrambled test | recovered test | refit test)")
    for e in results["sweep"]:
        print(f"{e['phi_bits']:>7d} | {e['routing_bits_total']:>17d} | "
              f"{e['scrambled']['test']['acc']:.4f} | {e['recovered']['test']['acc']:.4f} | {e['refit']['test']['acc']:.4f}")


if __name__ == "__main__":
    main()

