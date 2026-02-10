#!/usr/bin/env python3
"""
ReLU MLP trainer for MNIST / SVHN / CIFAR10 with bundle-destruction regularizers 1–12.

You asked for BOTH of these presets to be available in one script:

A) Most principled:
  (1) Gate/path-kernel repulsion  +  (3) Co-valuation de-sync (gradient-signal decorrelation)

B) Most likely to crater test quickly:
  (2) Code imprinting  +  (4) Input-keyed dropout  +  (5) optional mild Exclusive Lasso

This script implements ALL 1–12 and lets you:
- sweep dataset / depth / width (edit lists in main)
- choose apply layers (e.g. [2,5]) and enable any subset of regs
- save train/test loss vs epoch to JSON (plus optional metrics + reg magnitudes)
- no argparse (all hyperparams visible in main and saved in JSON)
- designed for big GPUs (H100): AMP enabled by default; expensive terms use subbatch controls

REGULARIZERS
  1) gate_repulsion: soft gates G = sigmoid(z/tau), penalize off-diag of (G G^T)/d
  2) code_imprinting: sampled BCE pushing keyed indices "on" and others "off"
  3) grad_desync: compute delta = d(CE)/dz at chosen layers (on a small subbatch) with create_graph=True;
                 penalize off-diag of (delta delta^T)/d  (encourages per-sample update de-alignment)
  4) keyed_dropout: deterministic per-sample mask from key (training-only)
  5) exclusive_lasso: within-block competition penalty
  6) ABRO (anti-bundle routing orthogonalization): concat soft gates across layers, penalize off-diag of Gram,
     fix expected gate activity, and push gates to {0,1}
  7) grad_ortho (feature-delta orthogonalization): apply ABRO to per-sample deltas d(CE)/dz
     Optional: use per-sample grads w.r.t. one layer's weight matrix for closer-to-parameter gradients.
  8) IOR (instance-orthogonal representation): force per-sample representations to be orthonormal on a subbatch
  9) within-class repel: penalize within-class cosine similarity on a subbatch
  10) WCPKR: within-class path-kernel repulsion on concatenated gates
  11) KBR: keyed block routing (hard expert routing)
  12) class-geometry destroyer: repel within-class cosine similarity and attract between-class cosine similarity

Notes:
- CIFAR uses CIFAR10.
- MLP is on flattened inputs (no conv).
- SVHN labels are normalized via y%10.
"""

from __future__ import annotations

import json
import os
import time
import lzma
import numpy as np
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# -----------------------------
# Utils
# -----------------------------
def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def svhn_fix_labels(y: torch.Tensor) -> torch.Tensor:
    return (y % 10).long()


def linear_ramp(epoch: int, start_epoch: int, ramp_epochs: int) -> float:
    """0 before start_epoch; linear ramp to 1 over ramp_epochs; stays 1 after."""
    if epoch < start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    t = (epoch - start_epoch) / float(ramp_epochs)
    return float(max(0.0, min(1.0, t)))


# -----------------------------
# Datasets
# -----------------------------
def make_dataset(name: str, root: str) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, int, int]:
    name = name.lower()
    if name == "mnist":
        tfm = transforms.Compose([transforms.ToTensor()])
        train = datasets.MNIST(root, train=True, download=True, transform=tfm)
        test = datasets.MNIST(root, train=False, download=True, transform=tfm)
        return train, test, 28 * 28, 10

    if name == "svhn":
        tfm = transforms.Compose([transforms.ToTensor()])
        train = datasets.SVHN(root, split="train", download=True, transform=tfm)
        test = datasets.SVHN(root, split="test", download=True, transform=tfm)
        return train, test, 32 * 32 * 3, 10

    if name in ("cifar", "cifar10"):
        tfm = transforms.Compose([transforms.ToTensor()])
        train = datasets.CIFAR10(root, train=True, download=True, transform=tfm)
        test = datasets.CIFAR10(root, train=False, download=True, transform=tfm)
        return train, test, 32 * 32 * 3, 10

    raise ValueError(f"Unknown dataset: {name}")


# -----------------------------
# InputHasher (keys from inputs)
# -----------------------------
class InputHasher(nn.Module):
    """
    key(x) = packbits( (x @ R > 0) ) in [0, 2^bits-1]
    Fixed random projection R (not learned).
    """
    def __init__(self, input_dim: int, bits: int, scale: float, seed: int):
        super().__init__()
        assert 1 <= bits <= 62, "bits too large for safe int64 packing"
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        R = torch.randn(input_dim, bits, generator=g) * scale
        self.register_buffer("R", R)  # [input_dim, bits]
        bitw = (2 ** torch.arange(bits, dtype=torch.long))
        self.register_buffer("bitw", bitw)  # [bits]

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        b = (x_flat @ self.R > 0).to(torch.long)  # [B, bits]
        return (b * self.bitw).sum(dim=1)         # [B]


# -----------------------------
# Keyed dropout (deterministic mask per sample)
# -----------------------------
@torch.no_grad()
def keyed_dropout_mask(
    key: torch.Tensor,
    width: int,
    keep_prob: float,
    salt: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Vectorized deterministic pseudo-random mask per sample and unit:
      rnd = (key*A + j*B + salt) mod 2^32
      keep if rnd < keep_prob * 2^32

    Returns: mask [B, width] in {0,1} with dtype.
    """
    keep_prob = float(max(0.0, min(1.0, keep_prob)))
    Bsz = key.size(0)

    if keep_prob <= 0.0:
        return torch.zeros((Bsz, width), device=device, dtype=dtype)
    if keep_prob >= 1.0:
        return torch.ones((Bsz, width), device=device, dtype=dtype)

    j = torch.arange(width, device=device, dtype=torch.long).view(1, width)     # [1,W]
    k = key.to(device=device, dtype=torch.long).view(Bsz, 1)                    # [B,1]

    A = 1103515245
    B = 12345
    rnd = (k * A + j * B + int(salt)) & 0xFFFFFFFF                              # [B,W] int64
    thresh = int(keep_prob * (2**32 - 1))
    m = (rnd <= thresh).to(dtype)
    return m


# -----------------------------
# Keyed block routing (hard expert routing)
# -----------------------------
@torch.no_grad()
def keyed_block_mask(
    key: torch.Tensor,
    width: int,
    n_experts: int,
    salt: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Each example chooses exactly one expert block.
    Returns mask [B, width] with exactly one block active per sample.
    """
    assert width % n_experts == 0, "width must be divisible by n_experts"
    bsz = key.size(0)
    block = width // n_experts
    k = key.to(device=device, dtype=torch.long)
    idx = (k * 1103515245 + int(salt)) % n_experts  # [B]
    m = torch.zeros((bsz, width), device=device, dtype=dtype)
    ar = torch.arange(block, device=device)
    m[torch.arange(bsz, device=device).unsqueeze(1), idx.unsqueeze(1) * block + ar] = 1
    return m


# -----------------------------
# Regularizer 1: Gate/path-kernel repulsion
# -----------------------------
def reg1_gate_repulsion(z: torch.Tensor, tau: float, subbatch: int) -> torch.Tensor:
    """
    z: [B, W] pre-activations at a layer
    G = sigmoid(z/tau), K = (G G^T)/W
    penalty = mean_{i!=j} K_ij^2
    """
    B, W = z.shape
    if subbatch is not None and subbatch > 0 and subbatch < B:
        z = z[:subbatch]
        B = z.size(0)
    G = torch.sigmoid(z / max(1e-6, float(tau)))        # [B,W]
    K = (G @ G.t()) / float(W)                          # [B,B]
    off = K[~torch.eye(B, dtype=torch.bool, device=K.device)]
    return (off * off).mean()


# -----------------------------
# Regularizer 2: Code imprinting (sampled BCE on keyed indices)
# -----------------------------
def _keyed_indices(key: torch.Tensor, width: int, k: int, salt: int, prime1: int, prime2: int) -> torch.Tensor:
    """
    Deterministic indices from keys. Returns [B,k] in [0,width).
    """
    device = key.device
    B = key.size(0)
    offs = torch.arange(k, device=device, dtype=torch.long)
    return (key.view(B, 1) * prime1 + offs.view(1, k) * prime2 + int(salt)) % int(width)


def reg2_code_imprinting(
    z: torch.Tensor,
    key: torch.Tensor,
    tau: float,
    pos_s: int,
    neg_s: int,
    salt: int,
) -> torch.Tensor:
    """
    Encourage certain key-derived indices to be ON (large z),
    and certain key-derived indices to be OFF (small z).
    Uses stable sampled BCE:
      pos target=1: softplus(-logit)
      neg target=0: softplus(+logit)
    """
    B, W = z.shape
    logits = z / max(1e-6, float(tau))

    pos_idx = _keyed_indices(key, W, pos_s, salt=salt + 11, prime1=1103515245, prime2=12345)
    neg_idx = _keyed_indices(key, W, neg_s, salt=salt + 97, prime1=1664525, prime2=1013904223)

    pos_logits = logits.gather(1, pos_idx)  # [B,pos_s]
    neg_logits = logits.gather(1, neg_idx)  # [B,neg_s]

    pos_loss = F.softplus(-pos_logits).mean()
    neg_loss = F.softplus(neg_logits).mean()
    return pos_loss + neg_loss


# -----------------------------
# Regularizer 3: Co-valuation de-sync via delta decorrelation
# -----------------------------
def reg3_grad_desync(
    ce_loss: torch.Tensor,
    z: torch.Tensor,
    subbatch: int,
) -> torch.Tensor:
    """
    Compute delta = d(CE)/dz on a subbatch with create_graph=True,
    then penalize off-diagonal of (delta delta^T)/W.

    This is second-order (by design). Keep subbatch modest (e.g. 32–128).
    """
    B, W = z.shape
    sb = B if (subbatch is None or subbatch <= 0 or subbatch > B) else int(subbatch)

    # We need CE that depends on z; easiest is to use the already-computed ce_loss
    # but that mixes all samples. We'll compute a per-sample CE and average over subbatch.
    # NOTE: caller must provide ce_per_sample (or rebuild). We do it in the train loop.
    raise RuntimeError("reg3_grad_desync should be called via reg3_grad_desync_from_per_sample(...) below.")


def reg3_grad_desync_from_per_sample(
    ce_per_sample: torch.Tensor,  # [B]
    z: torch.Tensor,              # [B,W]
    subbatch: int,
    return_debug: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, float | bool | int]]:
    """
    Proper reg3 implementation: uses per-sample CE so we can restrict to subbatch.
    """
    B, W = z.shape
    sb = B if (subbatch is None or subbatch <= 0 or subbatch > B) else int(subbatch)

    # Use sum (not mean) so reg3 scale does not collapse by 1/sb.
    ce_sub = ce_per_sample[:sb].sum()

    # delta depends on weights -> create_graph=True to influence training (2nd order)
    delta = torch.autograd.grad(
        ce_sub,
        z,
        retain_graph=True,
        create_graph=True,
        allow_unused=True,
    )[0]  # [B,W]

    if delta is None:
        # If z_sub wasn't used in the graph (e.g., layer not on active path),
        # skip this reg term for this step.
        out = z.new_zeros(())
        if return_debug:
            dbg = {
                "sb": int(sb),
                "delta_none": True,
                "delta_abs_mean": 0.0,
                "delta_l2_mean": 0.0,
            }
            return out, dbg
        return out

    # Keep Gram/offdiag math out of autocast and use cosine-style normalization for stable scale.
    with torch.amp.autocast("cuda", enabled=False):
        delta_f = delta[:sb].float()
        delta_f = delta_f / (delta_f.norm(dim=1, keepdim=True) + 1e-12)
        K = delta_f @ delta_f.t()  # [sb,sb]
        off = K[~torch.eye(sb, dtype=torch.bool, device=K.device)]
        out = (off * off).mean()
    if return_debug:
        dbg = {
            "sb": int(sb),
            "delta_none": False,
            "delta_abs_mean": float(delta_f.abs().mean().detach().item()),
            "delta_l2_mean": float(delta_f.norm(dim=1).mean().detach().item()),
        }
        return out, dbg
    return out


# -----------------------------
# Regularizer 5: Exclusive lasso competition
# -----------------------------
def reg5_exclusive_lasso(h: torch.Tensor, block_size: int) -> torch.Tensor:
    """
    h: [B,W] post-ReLU (after keyed dropout if enabled)
    Partition into blocks and penalize (sum_i |h_i|)^2 per block.
    """
    B, W = h.shape
    assert W % block_size == 0, "width must be divisible by exclusive_lasso block_size"
    nb = W // block_size
    hb = h.view(B, nb, block_size)
    s = hb.abs().sum(dim=2)  # [B, nb]
    return (s * s).mean()


# -----------------------------
# Regularizer 6: ABRO (anti-bundle routing orthogonalization)
# -----------------------------
def _abro_from_tensor(
    Z: torch.Tensor,  # [B, D]
    tau: float,
    target_p: float,
    lam_offdiag: float,
    lam_norm: float,
    lam_bin: float,
) -> torch.Tensor:
    """
    Apply ABRO to a [B, D] tensor:
      - penalize off-diagonal Gram of gates
      - keep expected gate activity near target_p
      - push gates toward {0,1}
    """
    Zf = Z.float()
    Zf = torch.nan_to_num(Zf, nan=0.0, posinf=0.0, neginf=0.0)
    B, D = Zf.shape
    G = torch.sigmoid(Zf / max(1e-6, float(tau)))  # [B, D]

    K = (G @ G.t()) / float(D)
    off = K[~torch.eye(B, dtype=torch.bool, device=K.device)]
    loss_offdiag = (off * off).mean()

    target_norm = float(max(0.0, min(1.0, target_p)))
    activity = G.mean(dim=1)  # [B]
    loss_norm = ((activity - target_norm) ** 2).mean()

    loss_bin = (G * (1.0 - G)).mean()
    return lam_offdiag * loss_offdiag + lam_norm * loss_norm + lam_bin * loss_bin


def reg6_antibundle(
    z_by: Dict[int, torch.Tensor],  # layer -> [B, W]
    layers: List[int],
    tau: float = 0.2,
    subbatch: int = 256,
    target_p: float = 0.15,
    lam_offdiag: float = 1.0,
    lam_norm: float = 1.0,
    lam_bin: float = 0.1,
) -> torch.Tensor:
    """
    Build per-sample routing signature by concatenating gates across layers,
    then apply ABRO.
    """
    zs = [z_by[li] for li in layers]
    Z = torch.cat(zs, dim=1)  # [B, D]
    B, _ = Z.shape
    sb = B if (subbatch is None or subbatch <= 0 or subbatch > B) else int(subbatch)
    Z = Z[:sb]

    return _abro_from_tensor(
        Z=Z,
        tau=tau,
        target_p=target_p,
        lam_offdiag=lam_offdiag,
        lam_norm=lam_norm,
        lam_bin=lam_bin,
    )


# -----------------------------
# Regularizer 7: Feature-delta orthogonalization (ABRO on deltas)
# -----------------------------
def reg7_grad_ortho_from_per_sample(
    ce_per_sample: torch.Tensor,        # [B]
    z_by: Dict[int, torch.Tensor],       # layer -> [B, W]
    layers: List[int],
    tau: float,
    subbatch: int,
    target_p: float,
    lam_offdiag: float,
    lam_norm: float,
    lam_bin: float,
) -> torch.Tensor:
    """
    Compute deltas d(CE)/dz for a subbatch and apply ABRO to those deltas.
    This orthogonalizes feature-space deltas (an approximation to parameter-gradient orthogonalization).
    """
    if not layers:
        return ce_per_sample.new_zeros(())

    B = ce_per_sample.size(0)
    sb = B if (subbatch is None or subbatch <= 0 or subbatch > B) else int(subbatch)
    ce_sub = ce_per_sample[:sb].mean()

    z_subs = [z_by[li][:sb] for li in layers]
    deltas = torch.autograd.grad(
        ce_sub,
        z_subs,
        retain_graph=True,
        create_graph=True,
        allow_unused=True,
    )

    delta_list = []
    for z_sub, d in zip(z_subs, deltas):
        if d is None:
            continue
        delta_list.append(d)

    if not delta_list:
        return ce_per_sample.new_zeros(())

    delta_cat = torch.cat(delta_list, dim=1)  # [sb, D]
    # Normalize per-sample deltas before sigmoid to avoid scale collapse
    delta_cat = delta_cat / (delta_cat.norm(dim=1, keepdim=True) + 1e-6)
    rr = _abro_from_tensor(
        Z=delta_cat,
        tau=tau,
        target_p=target_p,
        lam_offdiag=lam_offdiag,
        lam_norm=lam_norm,
        lam_bin=lam_bin,
    )
    if not torch.isfinite(rr):
        return rr.new_zeros(())
    return rr


def reg7_param_grad_ortho_from_per_sample(
    ce_per_sample: torch.Tensor,        # [B]
    weight: torch.Tensor,               # [out, in]
    tau: float,
    subbatch: int,
    target_p: float,
    lam_offdiag: float,
    lam_norm: float,
    lam_bin: float,
) -> Optional[torch.Tensor]:
    """
    Compute per-sample grads w.r.t. a layer's weight matrix and apply ABRO.
    This is closer to true parameter-gradient orthogonalization (but expensive).
    """
    B = ce_per_sample.size(0)
    sb = B if (subbatch is None or subbatch <= 0 or subbatch > B) else int(subbatch)
    grads = []
    for i in range(sb):
        gi = torch.autograd.grad(
            ce_per_sample[i],
            weight,
            retain_graph=True,
            create_graph=True,
            allow_unused=True,
        )[0]
        if gi is None:
            continue
        gi = torch.nan_to_num(gi, nan=0.0, posinf=0.0, neginf=0.0)
        grads.append(gi.reshape(-1))

    if not grads:
        return None

    G = torch.stack(grads, dim=0)  # [sb, D]
    G = torch.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
    # Normalize per-sample grads before sigmoid to avoid scale collapse
    G = G / (G.norm(dim=1, keepdim=True) + 1e-6)
    rr = _abro_from_tensor(
        Z=G,
        tau=tau,
        target_p=target_p,
        lam_offdiag=lam_offdiag,
        lam_norm=lam_norm,
        lam_bin=lam_bin,
    )
    if not torch.isfinite(rr):
        return rr.new_zeros(())
    return rr


# -----------------------------
# Regularizer 8: Instance-orthogonal representation (IOR)
# -----------------------------
def reg8_instance_ortho(
    h: torch.Tensor,
    subbatch: int = 512,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Force per-sample representations to be orthonormal on a subbatch.
    h: [B, D] (use last hidden layer activations, pre-head)
    """
    B, D = h.shape
    sb = B if (subbatch is None or subbatch <= 0 or subbatch > B) else int(subbatch)
    X = h[:sb].float()
    X = X / (X.norm(dim=1, keepdim=True) + eps)  # [sb, D]
    K = X @ X.t()                                # [sb, sb]
    I = torch.eye(sb, device=K.device, dtype=K.dtype)
    return ((K - I) ** 2).mean()


# -----------------------------
# Regularizer 9: Within-class repel
# -----------------------------
def reg9_within_class_repel(
    h: torch.Tensor,
    y: torch.Tensor,
    subbatch: int = 256,
    margin: float = 0.2,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Batch-hard within-class repel: for each sample, penalize its most similar
    same-class neighbor above a margin.
    """
    B, D = h.shape
    sb = B if (subbatch is None or subbatch <= 0 or subbatch > B) else int(subbatch)
    X = h[:sb].float()
    ys = y[:sb]
    X = X / (X.norm(dim=1, keepdim=True) + eps)
    S = (X @ X.t()).float()  # [sb, sb]
    same = ys.view(-1, 1) == ys.view(1, -1)
    same.fill_diagonal_(False)
    S_masked = S.masked_fill(~same, -1e4)
    max_same, _ = S_masked.max(dim=1)  # [sb]
    valid = max_same > -1e8
    if valid.any():
        return F.relu(max_same[valid] - float(margin)).pow(2).mean()
    return X.new_zeros(())


# -----------------------------
# Regularizer 12: Destroy class geometry (repel within-class, attract between-class)
# -----------------------------
def reg12_destroy_class_geometry(
    h: torch.Tensor,
    y: torch.Tensor,
    *,
    subbatch: int = 256,
    margin_in: float = 0.2,
    margin_out: float = 0.2,
    lam_in: float = 1.0,
    lam_out: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Repel within-class cosine similarity and attract between-class cosine similarity.
    """
    B, D = h.shape
    sb = B if (subbatch is None or subbatch <= 0 or subbatch > B) else int(subbatch)
    X = h[:sb].float()
    ys = y[:sb]
    X = X / (X.norm(dim=1, keepdim=True) + eps)
    S = (X @ X.t()).float()  # [sb, sb]
    same = ys.view(-1, 1).eq(ys.view(1, -1))
    eye = torch.eye(sb, device=S.device, dtype=torch.bool)
    same = same & ~eye
    diff = (~same) & ~eye

    loss = X.new_zeros(())
    if same.any():
        within = S[same]
        repel = F.relu(within - float(margin_in)).pow(2).mean()
        loss = loss + float(lam_in) * repel
    if diff.any():
        between = S[diff]
        attract = F.relu(float(margin_out) - between).pow(2).mean()
        loss = loss + float(lam_out) * attract
    return loss


# -----------------------------
# Regularizer 10: Within-class path-kernel repulsion (WCPKR)
# -----------------------------
def reg10_within_class_gate_repulsion(
    z_by: Dict[int, torch.Tensor],
    y: torch.Tensor,
    layers: List[int],
    tau: float = 0.5,
    subbatch: int = 256,
) -> torch.Tensor:
    """
    Build concatenated gates across layers, then penalize within-class similarity.
    """
    Z = torch.cat([z_by[li] for li in layers], dim=1)  # [B, D]
    B = Z.size(0)
    sb = B if (subbatch is None or subbatch <= 0 or subbatch > B) else int(subbatch)
    Z = Z[:sb].float()
    ys = y[:sb]

    G = torch.sigmoid(Z / max(1e-6, float(tau)))  # [sb, D]
    G = G / (G.norm(dim=1, keepdim=True) + 1e-6)

    K = G @ G.t()  # [sb, sb]
    same = ys.view(-1, 1).eq(ys.view(1, -1))
    same.fill_diagonal_(False)
    if same.any():
        off = K[same]
        return (off * off).mean()
    return G.new_zeros(())


# -----------------------------
# MLP exposing layer activations, with keyed dropout in forward
# -----------------------------
class MLP(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, num_classes: int, hasher: InputHasher):
        super().__init__()
        assert depth >= 1
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.num_classes = int(num_classes)
        self.hasher = hasher

        self.fcs = nn.ModuleList()
        in_dim = input_dim
        for _ in range(depth):
            self.fcs.append(nn.Linear(in_dim, width))
            in_dim = width
        self.head = nn.Linear(width, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        *,
        keyed_dropout_layers: Optional[List[int]] = None,
        keyed_keep_prob: float = 1.0,
        keyed_dropout_salt: int = 0,
        keyed_dropout_scale: bool = True,
        keyed_block_layers: Optional[List[int]] = None,
        keyed_block_n_experts: int = 8,
        keyed_block_salt: int = 0,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], Dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Returns:
          logits
          z_by_layer: li -> pre-activation [B,W]
          h_by_layer: li -> post-ReLU (after keyed dropout if applied) [B,W]
          x_flat
          key
        """
        x_flat = x.view(x.size(0), -1)
        key = self.hasher(x_flat)

        keyed_set = set(keyed_dropout_layers or [])
        block_set = set(keyed_block_layers or [])
        h = x_flat
        z_by: Dict[int, torch.Tensor] = {}
        h_by: Dict[int, torch.Tensor] = {}

        for li, fc in enumerate(self.fcs, start=1):
            z = fc(h)
            h = F.relu(z)

            if li in block_set:
                m = keyed_block_mask(
                    key=key,
                    width=self.width,
                    n_experts=keyed_block_n_experts,
                    salt=keyed_block_salt + 1000 * li,
                    device=h.device,
                    dtype=h.dtype,
                )
                h = h * m

            if self.training and (li in keyed_set) and (keyed_keep_prob < 1.0):
                m = keyed_dropout_mask(
                    key=key,
                    width=self.width,
                    keep_prob=keyed_keep_prob,
                    salt=keyed_dropout_salt + 1000 * li,
                    device=h.device,
                    dtype=h.dtype,
                )
                if keyed_dropout_scale and keyed_keep_prob > 0:
                    h = (h * m) / float(keyed_keep_prob)
                else:
                    h = h * m

            z_by[li] = z
            h_by[li] = h

        logits = self.head(h)
        return logits, z_by, h_by, x_flat, key


# -----------------------------
# Config dataclasses (saved)
# -----------------------------
@dataclass
class HasherConfig:
    bits: int = 22
    scale: float = 0.9
    seed: int = 1234


@dataclass
class Reg1Config:
    enabled: bool = True
    layers: Optional[List[int]] = None
    lam: float = 0.25
    tau: float = 1.0
    subbatch: int = 256
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class Reg2Config:
    enabled: bool = True
    layers: Optional[List[int]] = None
    lam: float = 1.0
    tau: float = 1.0
    pos_s: int = 16
    neg_s: int = 16
    salt: int = 777
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class Reg3Config:
    enabled: bool = True
    layers: Optional[List[int]] = None
    lam: float = 0.10
    subbatch: int = 64
    debug: bool = False
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class Reg4Config:
    enabled: bool = True
    layers: Optional[List[int]] = None
    keep_start: float = 1.0
    keep_end: float = 0.50
    salt: int = 4242
    scale: bool = True
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class Reg5Config:
    enabled: bool = True
    layers: Optional[List[int]] = None
    lam: float = 2e-3
    block_size: int = 8
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class Reg6Config:
    enabled: bool = False
    layers: Optional[List[int]] = None
    lam: float = 1.0
    tau: float = 0.2
    subbatch: int = 256
    target_p: float = 0.15
    lam_offdiag: float = 1.0
    lam_norm: float = 1.0
    lam_bin: float = 0.1
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class Reg7Config:
    enabled: bool = False
    layers: Optional[List[int]] = None
    lam: float = 1.0
    tau: float = 0.2
    subbatch: int = 128
    target_p: float = 0.15
    lam_offdiag: float = 1.0
    lam_norm: float = 1.0
    lam_bin: float = 0.1
    use_param_grads: bool = True
    param_layer: Optional[int] = None
    debug: bool = False
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class Reg8Config:
    enabled: bool = False
    lam: float = 1.0
    subbatch: int = 512
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class Reg9Config:
    enabled: bool = False
    lam: float = 1.0
    subbatch: int = 512
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class Reg10Config:
    enabled: bool = False
    layers: Optional[List[int]] = None
    lam: float = 5.0
    tau: float = 0.5
    subbatch: int = 256
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class Reg11Config:
    enabled: bool = False
    layers: Optional[List[int]] = None
    n_experts: int = 8
    salt: int = 12345


@dataclass
class Reg12Config:
    enabled: bool = False
    lam_in: float = 1.0
    lam_out: float = 1.0
    margin_in: float = 0.2
    margin_out: float = 0.2
    subbatch: int = 512
    start_epoch: int = 25
    ramp_epochs: int = 15


@dataclass
class RunConfig:
    dataset: str = "svhn"
    root: str = "./data"
    outdir: str = "./runs_bundle_all_1to5"
    seed: int = 0

    depth: int = 6
    width: int = 2048

    epochs: int = 80
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 0.0

    num_workers: int = 6
    amp: bool = True
    save_initial: bool = True
    save_final: bool = True
    checkpoint_every: int = 0  # 0 disables periodic checkpoints
    checkpoint_epochs: List[int] = field(default_factory=list)  # explicit epochs to checkpoint

    # default apply layers if per-reg layers are None
    apply_layers: List[int] = None

    # hasher + regs
    hasher: HasherConfig = field(default_factory=HasherConfig)
    reg1: Reg1Config = field(default_factory=Reg1Config)
    reg2: Reg2Config = field(default_factory=Reg2Config)
    reg3: Reg3Config = field(default_factory=Reg3Config)
    reg4: Reg4Config = field(default_factory=Reg4Config)
    reg5: Reg5Config = field(default_factory=Reg5Config)
    reg6: Reg6Config = field(default_factory=Reg6Config)
    reg7: Reg7Config = field(default_factory=Reg7Config)
    reg8: Reg8Config = field(default_factory=Reg8Config)
    reg9: Reg9Config = field(default_factory=Reg9Config)
    reg10: Reg10Config = field(default_factory=Reg10Config)
    reg11: Reg11Config = field(default_factory=Reg11Config)
    reg12: Reg12Config = field(default_factory=Reg12Config)


# -----------------------------
# Eval
# -----------------------------
@torch.no_grad()
def eval_loss_acc(
    model: MLP,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    amp: bool,
    *,
    keyed_block_layers: Optional[List[int]] = None,
    keyed_block_n_experts: int = 8,
    keyed_block_salt: int = 0,
) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if dataset.lower() == "svhn":
            y = svhn_fix_labels(y)

        with torch.amp.autocast("cuda", enabled=amp):
            logits, *_ = model(
                x,
                keyed_dropout_layers=[],
                keyed_keep_prob=1.0,
                keyed_block_layers=keyed_block_layers or [],
                keyed_block_n_experts=keyed_block_n_experts,
                keyed_block_salt=keyed_block_salt,
            )
            loss = F.cross_entropy(logits, y, reduction="sum")

        loss_sum += float(loss.item())
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.size(0))

    return {"loss": loss_sum / max(1, total), "acc": correct / max(1, total)}


# -----------------------------
# Training
# -----------------------------
def train_one_run(cfg: RunConfig) -> str:
    assert cfg.apply_layers is not None and len(cfg.apply_layers) > 0, "Set cfg.apply_layers (e.g. [2,5])"

    os.makedirs(cfg.outdir, exist_ok=True)
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, test_ds, input_dim, num_classes = make_dataset(cfg.dataset, cfg.root)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=(cfg.num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=(cfg.num_workers > 0),
    )

    # bind per-reg layer lists (if None, use cfg.apply_layers)
    reg1_layers = cfg.reg1.layers if cfg.reg1.layers is not None else list(cfg.apply_layers)
    reg2_layers = cfg.reg2.layers if cfg.reg2.layers is not None else list(cfg.apply_layers)
    reg3_layers = cfg.reg3.layers if cfg.reg3.layers is not None else list(cfg.apply_layers)
    reg4_layers = cfg.reg4.layers if cfg.reg4.layers is not None else list(cfg.apply_layers)
    reg5_layers = cfg.reg5.layers if cfg.reg5.layers is not None else list(cfg.apply_layers)
    reg6_layers = cfg.reg6.layers if cfg.reg6.layers is not None else list(cfg.apply_layers)
    reg7_layers = cfg.reg7.layers if cfg.reg7.layers is not None else list(cfg.apply_layers)
    reg10_layers = cfg.reg10.layers if cfg.reg10.layers is not None else list(cfg.apply_layers)
    reg11_layers = cfg.reg11.layers if cfg.reg11.layers is not None else list(cfg.apply_layers)

    # validate layers
    all_layers = set(
        reg1_layers + reg2_layers + reg3_layers + reg4_layers + reg5_layers + reg6_layers + reg7_layers +
        reg10_layers + reg11_layers
    )
    for li in all_layers:
        if not (1 <= li <= cfg.depth):
            raise ValueError(f"Invalid layer index {li} for depth={cfg.depth}")

    if cfg.reg5.enabled and cfg.reg5.lam > 0:
        if cfg.width % cfg.reg5.block_size != 0:
            raise ValueError(f"width={cfg.width} must be divisible by reg5.block_size={cfg.reg5.block_size}")

    hasher = InputHasher(input_dim, cfg.hasher.bits, cfg.hasher.scale, cfg.hasher.seed).to(device)
    model = MLP(input_dim, cfg.width, cfg.depth, num_classes, hasher=hasher).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    history = []
    t0 = time.time()

    run_id = f"{cfg.dataset}_d{cfg.depth}_w{cfg.width}_seed{cfg.seed}_{int(time.time())}"
    run_dir = os.path.join(cfg.outdir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    def save_checkpoint(tag: str, epoch: int) -> str:
        ckpt_path = os.path.join(run_dir, f"{tag}.pt")
        torch.save(
            {
                "run_id": run_id,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": opt.state_dict(),
                "scaler_state": scaler.state_dict(),
                "config": asdict(cfg),
            },
            ckpt_path,
        )
        return ckpt_path

    if cfg.save_initial:
        save_checkpoint("model_init", 0)

    reg7_warned = False
    explicit_epochs = set(cfg.checkpoint_epochs)
    for epoch in range(1, cfg.epochs + 1):
        model.train()

        # ramp multipliers per reg
        r1 = linear_ramp(epoch, cfg.reg1.start_epoch, cfg.reg1.ramp_epochs) if cfg.reg1.enabled else 0.0
        r2 = linear_ramp(epoch, cfg.reg2.start_epoch, cfg.reg2.ramp_epochs) if cfg.reg2.enabled else 0.0
        r3 = linear_ramp(epoch, cfg.reg3.start_epoch, cfg.reg3.ramp_epochs) if cfg.reg3.enabled else 0.0
        r4 = linear_ramp(epoch, cfg.reg4.start_epoch, cfg.reg4.ramp_epochs) if cfg.reg4.enabled else 0.0
        r5 = linear_ramp(epoch, cfg.reg5.start_epoch, cfg.reg5.ramp_epochs) if cfg.reg5.enabled else 0.0
        r6 = linear_ramp(epoch, cfg.reg6.start_epoch, cfg.reg6.ramp_epochs) if cfg.reg6.enabled else 0.0
        r7 = linear_ramp(epoch, cfg.reg7.start_epoch, cfg.reg7.ramp_epochs) if cfg.reg7.enabled else 0.0
        r8 = linear_ramp(epoch, cfg.reg8.start_epoch, cfg.reg8.ramp_epochs) if cfg.reg8.enabled else 0.0
        r9 = linear_ramp(epoch, cfg.reg9.start_epoch, cfg.reg9.ramp_epochs) if cfg.reg9.enabled else 0.0
        r10 = linear_ramp(epoch, cfg.reg10.start_epoch, cfg.reg10.ramp_epochs) if cfg.reg10.enabled else 0.0
        r12 = linear_ramp(epoch, cfg.reg12.start_epoch, cfg.reg12.ramp_epochs) if cfg.reg12.enabled else 0.0

        # keyed dropout keep prob schedule
        if cfg.reg4.enabled and r4 > 0:
            keep_prob = float(cfg.reg4.keep_start + r4 * (cfg.reg4.keep_end - cfg.reg4.keep_start))
            keep_prob = float(max(0.0, min(1.0, keep_prob)))
        else:
            keep_prob = 1.0

        # epoch aggregates
        ce_sum = 0.0
        total_sum = 0.0
        correct = 0
        total = 0
        steps = 0

        # average reg magnitudes (debugging)
        mag1 = mag2 = mag3 = mag5 = mag6 = mag7 = mag8 = mag9 = mag10 = mag12 = 0.0
        reg3_dbg = {
            "eligible_steps": 0,
            "layer_calls": 0,
            "delta_none_calls": 0,
            "zero_rr_calls": 0,
            "nonzero_rr_calls": 0,
            "rr_sum": 0.0,
            "rr_max": 0.0,
            "delta_abs_mean_sum": 0.0,
            "delta_l2_mean_sum": 0.0,
            "sb_min": None,
            "sb_max": None,
        }

        # routing complexity (streaming LZMA preset=2 on packed gate bits)
        compressor = lzma.LZMACompressor(preset=2)
        compressed_bytes = 0
        routing_samples = 0
        routing_D = cfg.depth * cfg.width

        for x, y in train_loader:
            steps += 1
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if cfg.dataset.lower() == "svhn":
                y = svhn_fix_labels(y)

            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=cfg.amp):
                logits, z_by, h_by, x_flat, key = model(
                    x,
                    keyed_dropout_layers=reg4_layers if (cfg.reg4.enabled and keep_prob < 1.0) else [],
                    keyed_keep_prob=keep_prob,
                    keyed_dropout_salt=cfg.reg4.salt,
                    keyed_dropout_scale=cfg.reg4.scale,
                    keyed_block_layers=reg11_layers if cfg.reg11.enabled else [],
                    keyed_block_n_experts=cfg.reg11.n_experts,
                    keyed_block_salt=cfg.reg11.salt,
                )

                # per-sample CE (for reg3 subbatch)
                # Use fp32 loss for stable higher-order grads (reg3/reg7).
                ce_per_sample = F.cross_entropy(logits.float(), y, reduction="none")  # [B]
                ce = ce_per_sample.mean()

                reg_total = torch.zeros((), device=device)

                # (1) gate/path-kernel repulsion on z
                if cfg.reg1.enabled and cfg.reg1.lam > 0 and r1 > 0 and reg1_layers:
                    for li in reg1_layers:
                        rr = reg1_gate_repulsion(z_by[li], tau=cfg.reg1.tau, subbatch=cfg.reg1.subbatch)
                        reg_total = reg_total + (cfg.reg1.lam * r1) * rr
                        mag1 += float(rr.detach().item())

                # (2) code imprinting on z
                if cfg.reg2.enabled and cfg.reg2.lam > 0 and r2 > 0 and reg2_layers:
                    for li in reg2_layers:
                        rr = reg2_code_imprinting(
                            z=z_by[li],
                            key=key,
                            tau=cfg.reg2.tau,
                            pos_s=cfg.reg2.pos_s,
                            neg_s=cfg.reg2.neg_s,
                            salt=cfg.reg2.salt + 1000 * li,
                        )
                        reg_total = reg_total + (cfg.reg2.lam * r2) * rr
                        mag2 += float(rr.detach().item())

                # (3) co-valuation de-sync (delta decorrelation): 2nd order -> keep subbatch small
                if cfg.reg3.enabled and cfg.reg3.lam > 0 and r3 > 0 and reg3_layers:
                    reg3_dbg["eligible_steps"] += 1
                    for li in reg3_layers:
                        if cfg.reg3.debug:
                            rr, dbg = reg3_grad_desync_from_per_sample(
                                ce_per_sample=ce_per_sample,
                                z=z_by[li],
                                subbatch=cfg.reg3.subbatch,
                                return_debug=True,
                            )
                            reg3_dbg["layer_calls"] += 1
                            sb = int(dbg["sb"])
                            reg3_dbg["sb_min"] = sb if reg3_dbg["sb_min"] is None else min(reg3_dbg["sb_min"], sb)
                            reg3_dbg["sb_max"] = sb if reg3_dbg["sb_max"] is None else max(reg3_dbg["sb_max"], sb)
                            if bool(dbg["delta_none"]):
                                reg3_dbg["delta_none_calls"] += 1
                            reg3_dbg["delta_abs_mean_sum"] += float(dbg["delta_abs_mean"])
                            reg3_dbg["delta_l2_mean_sum"] += float(dbg["delta_l2_mean"])
                        else:
                            rr = reg3_grad_desync_from_per_sample(
                                ce_per_sample=ce_per_sample,
                                z=z_by[li],
                                subbatch=cfg.reg3.subbatch,
                            )
                        reg_total = reg_total + (cfg.reg3.lam * r3) * rr
                        rr_val = float(rr.detach().item())
                        mag3 += rr_val
                        if cfg.reg3.debug:
                            reg3_dbg["rr_sum"] += rr_val
                            reg3_dbg["rr_max"] = max(float(reg3_dbg["rr_max"]), rr_val)
                            if rr_val == 0.0:
                                reg3_dbg["zero_rr_calls"] += 1
                            else:
                                reg3_dbg["nonzero_rr_calls"] += 1

                # (5) exclusive lasso on post-activations h
                if cfg.reg5.enabled and cfg.reg5.lam > 0 and r5 > 0 and reg5_layers:
                    for li in reg5_layers:
                        rr = reg5_exclusive_lasso(h_by[li], block_size=cfg.reg5.block_size)
                        reg_total = reg_total + (cfg.reg5.lam * r5) * rr
                        mag5 += float(rr.detach().item())

                # (6) ABRO: anti-bundle routing orthogonalization (multi-layer signature)
                if cfg.reg6.enabled and cfg.reg6.lam > 0 and r6 > 0 and reg6_layers:
                    rr = reg6_antibundle(
                        z_by=z_by,
                        layers=reg6_layers,
                        tau=cfg.reg6.tau,
                        subbatch=cfg.reg6.subbatch,
                        target_p=cfg.reg6.target_p,
                        lam_offdiag=cfg.reg6.lam_offdiag,
                        lam_norm=cfg.reg6.lam_norm,
                        lam_bin=cfg.reg6.lam_bin,
                    )
                    reg_total = reg_total + (cfg.reg6.lam * r6) * rr
                    mag6 += float(rr.detach().item())

                # (7) Feature-delta orthogonalization (ABRO on deltas)
                if cfg.reg7.enabled and cfg.reg7.lam > 0 and r7 > 0 and reg7_layers:
                    if cfg.reg7.use_param_grads:
                        li = cfg.reg7.param_layer if cfg.reg7.param_layer is not None else reg7_layers[-1]
                        weight = model.fcs[li - 1].weight
                        rr = reg7_param_grad_ortho_from_per_sample(
                            ce_per_sample=ce_per_sample,
                            weight=weight,
                            tau=cfg.reg7.tau,
                            subbatch=cfg.reg7.subbatch,
                            target_p=cfg.reg7.target_p,
                            lam_offdiag=cfg.reg7.lam_offdiag,
                            lam_norm=cfg.reg7.lam_norm,
                            lam_bin=cfg.reg7.lam_bin,
                        )
                        if rr is None:
                            if cfg.reg7.debug and not reg7_warned:
                                print(f"[reg7] param grads None -> falling back to feature-delta (layer {li})")
                                reg7_warned = True
                            rr = reg7_grad_ortho_from_per_sample(
                                ce_per_sample=ce_per_sample,
                                z_by=z_by,
                                layers=reg7_layers,
                                tau=cfg.reg7.tau,
                                subbatch=cfg.reg7.subbatch,
                                target_p=cfg.reg7.target_p,
                                lam_offdiag=cfg.reg7.lam_offdiag,
                                lam_norm=cfg.reg7.lam_norm,
                                lam_bin=cfg.reg7.lam_bin,
                            )
                    else:
                        rr = reg7_grad_ortho_from_per_sample(
                            ce_per_sample=ce_per_sample,
                            z_by=z_by,
                            layers=reg7_layers,
                            tau=cfg.reg7.tau,
                            subbatch=cfg.reg7.subbatch,
                            target_p=cfg.reg7.target_p,
                            lam_offdiag=cfg.reg7.lam_offdiag,
                            lam_norm=cfg.reg7.lam_norm,
                            lam_bin=cfg.reg7.lam_bin,
                        )
                    reg_total = reg_total + (cfg.reg7.lam * r7) * rr
                    mag7 += float(rr.detach().item())

                # (8) Instance-orthogonal representation (last hidden layer)
                if cfg.reg8.enabled and cfg.reg8.lam > 0 and r8 > 0:
                    h_last = h_by[cfg.depth]
                    rr = reg8_instance_ortho(h_last, subbatch=cfg.reg8.subbatch)
                    reg_total = reg_total + (cfg.reg8.lam * r8) * rr
                    mag8 += float(rr.detach().item())

                # (9) Within-class repel (last hidden layer)
                if cfg.reg9.enabled and cfg.reg9.lam > 0 and r9 > 0:
                    h_last = h_by[cfg.depth]
                    rr = reg9_within_class_repel(h_last, y, subbatch=cfg.reg9.subbatch)
                    reg_total = reg_total + (cfg.reg9.lam * r9) * rr
                    mag9 += float(rr.detach().item())

                # (10) Within-class path-kernel repulsion (concatenated gates)
                if cfg.reg10.enabled and cfg.reg10.lam > 0 and r10 > 0 and reg10_layers:
                    rr = reg10_within_class_gate_repulsion(
                        z_by=z_by,
                        y=y,
                        layers=reg10_layers,
                        tau=cfg.reg10.tau,
                        subbatch=cfg.reg10.subbatch,
                    )
                    reg_total = reg_total + (cfg.reg10.lam * r10) * rr
                    mag10 += float(rr.detach().item())

                # (12) Destroy class geometry (repel within-class, attract between-class)
                if cfg.reg12.enabled and r12 > 0 and (cfg.reg12.lam_in > 0 or cfg.reg12.lam_out > 0):
                    h_last = h_by[cfg.depth]
                    rr = reg12_destroy_class_geometry(
                        h_last,
                        y,
                        subbatch=cfg.reg12.subbatch,
                        margin_in=cfg.reg12.margin_in,
                        margin_out=cfg.reg12.margin_out,
                        lam_in=cfg.reg12.lam_in,
                        lam_out=cfg.reg12.lam_out,
                    )
                    reg_total = reg_total + r12 * rr
                    mag12 += float(rr.detach().item())

                loss = ce + reg_total

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            bs = int(y.size(0))
            ce_sum += float(ce.detach().item()) * bs
            total_sum += float(loss.detach().item()) * bs
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += bs

            # routing complexity: gate pattern = concat over all hidden layers, threshold z>0
            with torch.no_grad():
                gates = []
                for li in range(1, cfg.depth + 1):
                    g = (z_by[li].detach() > 0).to(torch.uint8)
                    gates.append(g)
                gate_bits = torch.cat(gates, dim=1)  # [B, D]
                packed = np.packbits(gate_bits.cpu().numpy(), axis=1).tobytes()
                compressed_bytes += len(compressor.compress(packed))
                routing_samples += bs

        compressed_bytes += len(compressor.flush())
        train_ce = ce_sum / max(1, total)
        train_total = total_sum / max(1, total)
        train_acc = correct / max(1, total)

        # average reg magnitudes per (step * layer_count)
        def avg_mag(m: float, layers: List[int], *, per_layer: bool = True) -> float:
            denom = max(1, steps)
            if per_layer:
                denom *= max(1, len(layers))
            return m / denom

        reg_mags = {
            "reg1_gate_repulsion": avg_mag(mag1, reg1_layers) if (cfg.reg1.enabled and r1 > 0) else 0.0,
            "reg2_code_imprint":   avg_mag(mag2, reg2_layers) if (cfg.reg2.enabled and r2 > 0) else 0.0,
            "reg3_grad_desync":    avg_mag(mag3, reg3_layers) if (cfg.reg3.enabled and r3 > 0) else 0.0,
            "reg5_excl_lasso":     avg_mag(mag5, reg5_layers) if (cfg.reg5.enabled and r5 > 0) else 0.0,
            "reg6_abro":           avg_mag(mag6, reg6_layers, per_layer=False) if (cfg.reg6.enabled and r6 > 0) else 0.0,
            "reg7_grad_ortho":     avg_mag(mag7, reg7_layers, per_layer=False) if (cfg.reg7.enabled and r7 > 0) else 0.0,
            "reg8_ior":            avg_mag(mag8, [cfg.depth], per_layer=False) if (cfg.reg8.enabled and r8 > 0) else 0.0,
            "reg9_within_repel":   avg_mag(mag9, [cfg.depth], per_layer=False) if (cfg.reg9.enabled and r9 > 0) else 0.0,
            "reg10_wc_gate_repul": avg_mag(mag10, reg10_layers, per_layer=False) if (cfg.reg10.enabled and r10 > 0) else 0.0,
            "reg12_destroy_geom":  avg_mag(mag12, [cfg.depth], per_layer=False) if (cfg.reg12.enabled and r12 > 0) else 0.0,
        }

        test = eval_loss_acc(
            model,
            test_loader,
            device,
            cfg.dataset,
            amp=cfg.amp,
            keyed_block_layers=reg11_layers if cfg.reg11.enabled else [],
            keyed_block_n_experts=cfg.reg11.n_experts,
            keyed_block_salt=cfg.reg11.salt,
        )

        # spectral norm (max across layers, power iteration) + ReLU path norm
        def spectral_norm_power(w: torch.Tensor, n_iter: int = 10) -> float:
            w = w.detach()
            u = torch.randn((w.size(0),), device=w.device)
            u = u / (u.norm() + 1e-12)
            for _ in range(n_iter):
                v = torch.mv(w.t(), u)
                v = v / (v.norm() + 1e-12)
                u = torch.mv(w, v)
                u = u / (u.norm() + 1e-12)
            sigma = torch.dot(u, torch.mv(w, v))
            return float(sigma.abs().item())

        with torch.no_grad():
            weights = [layer.weight for layer in model.fcs] + [model.head.weight]
            spec_max = max(spectral_norm_power(w) for w in weights)

            path_mat = weights[0].abs()
            for w in weights[1:]:
                path_mat = w.abs() @ path_mat
            path_norm = float(path_mat.sum().item())

        uncompressed_bits = routing_samples * routing_D
        compressed_bits = compressed_bytes * 8
        routing_complexity = {
            "samples": routing_samples,
            "D": routing_D,
            "uncompressed_bits": uncompressed_bits,
            "compressed_bytes": compressed_bytes,
            "compressed_bits": compressed_bits,
            "ratio": (compressed_bits / uncompressed_bits) if uncompressed_bits > 0 else 0.0,
            "method": "lzma_preset2_packbits_thresh_z_gt_0_all_layers",
        }

        # Effective reg strength = ramp * lam (so when fully ramped, shows e.g. 5.0 for reg1)
        ramps_eff = {
            "r1": r1 * cfg.reg1.lam,
            "r2": r2 * cfg.reg2.lam,
            "r3": r3 * cfg.reg3.lam,
            "r4": r4,   # reg4 is keep_prob, not lam
            "r5": r5 * cfg.reg5.lam,
            "r6": r6 * cfg.reg6.lam,
            "r7": r7 * cfg.reg7.lam,
            "r8": r8 * cfg.reg8.lam,
            "r9": r9 * cfg.reg9.lam,
            "r10": r10 * cfg.reg10.lam,
            "r12": r12 * (cfg.reg12.lam_in + cfg.reg12.lam_out),
        }
        row = {
            "epoch": epoch,
            "train_loss": train_ce,            # CE only
            "train_total_loss": train_total,   # CE + regs
            "train_acc": train_acc,
            "test_loss": test["loss"],         # CE only
            "test_acc": test["acc"],
            "keyed_dropout_keep_prob": keep_prob,
            "ramps": {"r1": r1, "r2": r2, "r3": r3, "r4": r4, "r5": r5, "r6": r6, "r7": r7, "r8": r8, "r9": r9, "r10": r10, "r12": r12},
            "ramps_eff": ramps_eff,
            "reg_mags": reg_mags,
            "lr": float(opt.param_groups[0]["lr"]),
            "routing_complexity": routing_complexity,
            "spectral_norm_max": spec_max,
            "relu_path_norm": path_norm,
        }
        if cfg.reg3.debug:
            calls = int(reg3_dbg["layer_calls"])
            rr_mean = (reg3_dbg["rr_sum"] / calls) if calls > 0 else 0.0
            delta_abs_mean = (reg3_dbg["delta_abs_mean_sum"] / calls) if calls > 0 else 0.0
            delta_l2_mean = (reg3_dbg["delta_l2_mean_sum"] / calls) if calls > 0 else 0.0
            row["reg3_debug"] = {
                "enabled": bool(cfg.reg3.enabled),
                "lam": float(cfg.reg3.lam),
                "r3": float(r3),
                "r3_eff": float(r3 * cfg.reg3.lam),
                "layers": list(reg3_layers),
                "eligible_steps": int(reg3_dbg["eligible_steps"]),
                "layer_calls": calls,
                "delta_none_calls": int(reg3_dbg["delta_none_calls"]),
                "zero_rr_calls": int(reg3_dbg["zero_rr_calls"]),
                "nonzero_rr_calls": int(reg3_dbg["nonzero_rr_calls"]),
                "rr_mean": float(rr_mean),
                "rr_max": float(reg3_dbg["rr_max"]),
                "delta_abs_mean": float(delta_abs_mean),
                "delta_l2_mean": float(delta_l2_mean),
                "sb_min": reg3_dbg["sb_min"],
                "sb_max": reg3_dbg["sb_max"],
            }
        history.append(row)

        if cfg.reg3.debug:
            calls = int(reg3_dbg["layer_calls"])
            rr_mean = (reg3_dbg["rr_sum"] / calls) if calls > 0 else 0.0
            delta_abs_mean = (reg3_dbg["delta_abs_mean_sum"] / calls) if calls > 0 else 0.0
            delta_l2_mean = (reg3_dbg["delta_l2_mean_sum"] / calls) if calls > 0 else 0.0
            print(
                f"[reg3-debug ep {epoch:03d}] layers={reg3_layers} "
                f"eligible_steps={reg3_dbg['eligible_steps']} layer_calls={calls} "
                f"delta_none={reg3_dbg['delta_none_calls']} zero_rr={reg3_dbg['zero_rr_calls']} "
                f"nonzero_rr={reg3_dbg['nonzero_rr_calls']} rr_mean={rr_mean:.6g} "
                f"rr_max={reg3_dbg['rr_max']:.6g} delta_abs_mean={delta_abs_mean:.6g} "
                f"delta_l2_mean={delta_l2_mean:.6g} sb=[{reg3_dbg['sb_min']},{reg3_dbg['sb_max']}]"
            )

        print(
            f"[{cfg.dataset} d={cfg.depth} w={cfg.width} ep {epoch:03d}] "
            f"train_ce={train_ce:.4f} train_total={train_total:.4f} train_acc={train_acc:.4f} | "
            f"test_ce={test['loss']:.4f} test_acc={test['acc']:.4f} | "
            f"keep={keep_prob:.3f} ramps_eff={ramps_eff} reg_mags={reg_mags}"
        )

        do_periodic = cfg.checkpoint_every > 0 and (epoch % cfg.checkpoint_every == 0)
        do_explicit = epoch in explicit_epochs
        if do_periodic or do_explicit:
            save_checkpoint(f"model_ep{epoch:04d}", epoch)

    t1 = time.time()
    if cfg.save_final:
        save_checkpoint("model_final", cfg.epochs)

    out_path = os.path.join(run_dir, f"{run_id}.json")

    payload = {
        "run_id": run_id,
        "timestamp": int(time.time()),
        "time_sec": float(t1 - t0),
        "config": asdict(cfg),
        "history": history,  # includes train/test loss per epoch
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved JSON: {out_path}")
    return out_path


# -----------------------------
# MAIN: edit hyperparams here
# -----------------------------
def main() -> None:
    # ==========================
    # GLOBAL
    # ==========================
    OUTDIR = "./runs_bundle_072_reg_1and3_4"
    ROOT = "./data"
    SEED = 0
    AMP = True
    SAVE_INITIAL = True
    SAVE_FINAL = True
    CHECKPOINT_EVERY = 500  # set >0 to save every N epochs
    CHECKPOINT_EPOCHS = [1,5,10,100,1000]  # explicit epochs to checkpoint, e.g. [10, 50, 100]

    DATASETS = ["svhn"]
    DEPTHS = [6]
    WIDTHS = [512]

    EPOCHS =10000
    LR = 5e-4
    WEIGHT_DECAY = 0.0
    NUM_WORKERS = 6

    BATCH_BY_DATASET = {
        "mnist": 4096,
        "svhn": 4096,
        "cifar10": 4096,
    }

    # Apply regs to these hidden layers (filtered per depth automatically)
    APPLY_LAYERS_TEMPLATE = [2,3,4,5]

    # ==========================
    # CHOOSE A PRESET (or custom)
    # ==========================
    # "A" = (1)+(3) (most principled)
    # "B" = (2)+(4)+optional (5) (fastest to crater test)
    # "ALL" = enable 1–5 simultaneously (can be very strong / unstable; start later)
    PRESET = "A"  # <- EDIT: "A" or "B" or "ALL"

    # ==========================
    # HASHER
    # ==========================
    HASHER = HasherConfig(bits=22, scale=0.9, seed=1234)

    # ==========================
    # REG DEFAULTS (you can tune)
    # ==========================

    # (1) Gate/path-kernel repulsion
    REG1 = Reg1Config(
        enabled=True,
        layers=None,
        lam=100.0,
        tau=1.0,
        subbatch=512,        # BxB term uses this many samples
        start_epoch=50,
        ramp_epochs=100,
    )

    # (2) Code imprinting
    REG2 = Reg2Config(
        enabled=True,
        layers=None,
        lam=5.0,            # try 0.3..3.0
        tau=1.0,
        pos_s=32,
        neg_s=32,
        salt=777,
        start_epoch=25,
        ramp_epochs=70,
    )

    # (3) Co-valuation de-sync (2nd order)  <-- keep subbatch modest
    REG3 = Reg3Config(
        enabled=True,
        layers=None,
        lam=0.3,           # try 0.03..0.3
        subbatch=512,        # 32–128 recommended
        debug=True,
        start_epoch=25,
        ramp_epochs=100,
    )

    # (4) Input-keyed dropout
    REG4 = Reg4Config(
        enabled=True,
        layers=None,
        keep_start=1.0,
        keep_end=0.10,      # stronger: 0.35–0.5
        salt=4242,
        scale=True,
        start_epoch=25,
        ramp_epochs=50,
    )

    # (5) Optional mild exclusive lasso
    REG5 = Reg5Config(
        enabled=True,
        layers=None,
        lam=1.0,           # try 1e-4..5e-3
        block_size=16,       # must divide width
        start_epoch=50,
        ramp_epochs=80,
    )

    # (6) ABRO: anti-bundle routing orthogonalization
    REG6 = Reg6Config(
        enabled=False,
        layers=None,
        lam=5.0,
        tau=0.5,            # 0.1–0.3 -> near-hard gates
        subbatch=512,       # O(sb^2)
        target_p=0.5,      # expected fraction of "on" gates
        lam_offdiag=1.0,
        lam_norm=1.0,
        lam_bin=0.1,
        start_epoch=30,
        ramp_epochs=80,
    )

    # (7) Feature-delta orthogonalization (ABRO on deltas)
    REG7 = Reg7Config(
        enabled=True,
        layers=None,
        lam=0.1,
        tau=0.2,
        subbatch=128,       # keep modest: 32–128
        target_p=0.15,
        lam_offdiag=1.0,
        lam_norm=1.0,
        lam_bin=0.1,
        use_param_grads=True,
        param_layer=None,
        debug=True,
        start_epoch=1,
        ramp_epochs=50,
    )

    # (8) Instance-orthogonal representation (IOR)
    REG8 = Reg8Config(
        enabled=True,
        lam=2.0,
        subbatch=256,
        start_epoch=100,
        ramp_epochs=100,
    )

    # (9) Within-class repel
    REG9 = Reg9Config(
        enabled=True,
        lam=50.0,
        subbatch=512,
        start_epoch=100,
        ramp_epochs=250,
    )

    # (10) Within-class path-kernel repulsion (WCPKR)
    REG10 = Reg10Config(
        enabled=True,
        layers=None,
        lam=100.0,
        tau=0.5,
        subbatch=512,
        start_epoch=100,
        ramp_epochs=250,
    )

    # (11) Keyed block routing (KBR)
    REG11 = Reg11Config(
        enabled=True,
        layers=None,
        n_experts=8,
        salt=12345,
    )

    # (12) Destroy class geometry (within-class repel + between-class attract)
    REG12 = Reg12Config(
        enabled=True,
        lam_in=550.0,
        lam_out=550.0,
        margin_in=0.2,
        margin_out=0.2,
        subbatch=512,
        start_epoch=100,
        ramp_epochs=250,
    )

    # ==========================
    # Preset wiring
    # ==========================
    if PRESET == "A":
        # (1)+(3) only
        REG1.enabled = True
        REG2.enabled = False
        REG3.enabled = True
        REG4.enabled = False
        REG5.enabled = False
        REG6.enabled = False
        REG7.enabled = False
        REG8.enabled = False
        REG9.enabled = False
        REG10.enabled = False
        REG11.enabled = False
        REG12.enabled = False
    elif PRESET == "B":
        # (2)+(4)+optional (5)
        REG2.enabled = True
        REG4.enabled = True
        REG5.enabled = True
        REG1.enabled = False
        REG3.enabled = False
        REG6.enabled = False
        REG7.enabled = False
        REG8.enabled = False
        REG9.enabled = False
        REG10.enabled = False
        REG11.enabled = False
        REG12.enabled = False
    elif PRESET == "ALL":
        # all 1–12
        REG1.enabled = True
        REG2.enabled = True
        REG3.enabled = True
        REG4.enabled = True
        REG5.enabled = True
        REG6.enabled = True
        REG7.enabled = True
        REG8.enabled = True
        REG9.enabled = True
        REG10.enabled = True
        REG11.enabled = True
        REG12.enabled = True
    else:
        raise ValueError("PRESET must be 'A', 'B', or 'ALL'")

    # ==========================
    # Run the grid
    # ==========================
    os.makedirs(OUTDIR, exist_ok=True)

    for ds in DATASETS:
        for depth in DEPTHS:
            for width in WIDTHS:
                apply_layers = [li for li in APPLY_LAYERS_TEMPLATE if 1 <= li <= depth]
                if not apply_layers:
                    print(f"Skipping ds={ds} depth={depth}: no valid apply_layers from {APPLY_LAYERS_TEMPLATE}")
                    continue
                if REG5.enabled and (width % REG5.block_size != 0):
                    print(f"Skipping width={width}: not divisible by REG5.block_size={REG5.block_size}")
                    continue

                # Copy configs so per-run edits don't leak
                reg1 = Reg1Config(**asdict(REG1))
                reg2 = Reg2Config(**asdict(REG2))
                reg3 = Reg3Config(**asdict(REG3))
                reg4 = Reg4Config(**asdict(REG4))
                reg5 = Reg5Config(**asdict(REG5))
                reg6 = Reg6Config(**asdict(REG6))
                reg7 = Reg7Config(**asdict(REG7))
                reg8 = Reg8Config(**asdict(REG8))
                reg9 = Reg9Config(**asdict(REG9))
                reg10 = Reg10Config(**asdict(REG10))
                reg11 = Reg11Config(**asdict(REG11))
                reg12 = Reg12Config(**asdict(REG12))

                # bind layers to apply_layers if not explicitly set
                if reg1.layers is None: reg1.layers = list(apply_layers)
                if reg2.layers is None: reg2.layers = list(apply_layers)
                if reg3.layers is None: reg3.layers = list(apply_layers)
                if reg4.layers is None: reg4.layers = list(apply_layers)
                if reg5.layers is None: reg5.layers = list(apply_layers)
                if reg6.layers is None: reg6.layers = list(apply_layers)
                if reg7.layers is None: reg7.layers = list(apply_layers)
                if reg10.layers is None: reg10.layers = list(apply_layers)
                if reg11.layers is None: reg11.layers = list(apply_layers)

                cfg = RunConfig(
                    dataset=ds,
                    root=ROOT,
                    outdir=OUTDIR,
                    seed=SEED,
                    depth=depth,
                    width=width,
                    epochs=EPOCHS,
                    batch_size=BATCH_BY_DATASET[ds],
                    lr=LR,
                    weight_decay=WEIGHT_DECAY,
                    num_workers=NUM_WORKERS,
                    amp=AMP,
                    save_initial=SAVE_INITIAL,
                    save_final=SAVE_FINAL,
                    checkpoint_every=CHECKPOINT_EVERY,
                    checkpoint_epochs=list(CHECKPOINT_EPOCHS),
                    apply_layers=list(apply_layers),
                    hasher=HASHER,
                    reg1=reg1,
                    reg2=reg2,
                    reg3=reg3,
                    reg4=reg4,
                    reg5=reg5,
                    reg6=reg6,
                    reg7=reg7,
                    reg8=reg8,
                    reg9=reg9,
                    reg10=reg10,
                    reg11=reg11,
                    reg12=reg12,
                )

                print("\n==============================")
                print(f"RUN: PRESET={PRESET} dataset={ds} depth={depth} width={width} apply_layers={apply_layers}")
                print(f"  reg1(enabled={cfg.reg1.enabled}, lam={cfg.reg1.lam}, tau={cfg.reg1.tau}, subbatch={cfg.reg1.subbatch})")
                print(f"  reg2(enabled={cfg.reg2.enabled}, lam={cfg.reg2.lam}, tau={cfg.reg2.tau}, pos_s={cfg.reg2.pos_s}, neg_s={cfg.reg2.neg_s})")
                print(f"  reg3(enabled={cfg.reg3.enabled}, lam={cfg.reg3.lam}, subbatch={cfg.reg3.subbatch})")
                print(f"  reg4(enabled={cfg.reg4.enabled}, keep_end={cfg.reg4.keep_end})")
                print(f"  reg5(enabled={cfg.reg5.enabled}, lam={cfg.reg5.lam}, block={cfg.reg5.block_size})")
                print(f"  reg6(enabled={cfg.reg6.enabled}, lam={cfg.reg6.lam}, tau={cfg.reg6.tau}, subbatch={cfg.reg6.subbatch})")
                print(f"  reg7(enabled={cfg.reg7.enabled}, lam={cfg.reg7.lam}, tau={cfg.reg7.tau}, subbatch={cfg.reg7.subbatch})")
                print(f"  reg8(enabled={cfg.reg8.enabled}, lam={cfg.reg8.lam}, subbatch={cfg.reg8.subbatch})")
                print(f"  reg9(enabled={cfg.reg9.enabled}, lam={cfg.reg9.lam}, subbatch={cfg.reg9.subbatch})")
                print(f"  reg10(enabled={cfg.reg10.enabled}, lam={cfg.reg10.lam}, tau={cfg.reg10.tau}, subbatch={cfg.reg10.subbatch})")
                print(f"  reg11(enabled={cfg.reg11.enabled}, n_experts={cfg.reg11.n_experts})")
                print(f"  reg12(enabled={cfg.reg12.enabled}, lam_in={cfg.reg12.lam_in}, lam_out={cfg.reg12.lam_out}, "
                      f"margin_in={cfg.reg12.margin_in}, margin_out={cfg.reg12.margin_out}, subbatch={cfg.reg12.subbatch})")
                print("==============================")
                train_one_run(cfg)


if __name__ == "__main__":
    main()
