#!/usr/bin/env python3
"""
Keyed Tournament Routing (KTR) for bundle destruction — end-to-end training from epoch 1.

What this script does
- Trains an MLP on MNIST or SVHN.
- At user-chosen hidden layers, it applies *input-keyed tournament routing*:
    1) keyed permutation of coordinates
    2) block partition into groups of size b
    3) within each block keep top-k activations (winner-take-all; default anneals to top-1)
    4) optional inverse permutation (to keep coordinate identity consistent)

Patch notes:
- Adds --trigger_acc (default 0.99) for late activation & forking.
- Fixes introduce_late threshold (was accidentally 0.1).
- Forked subprocess runs now inherit the full parent config via checkpoint args_full.

Why this is a good "rethinking generalization" intervention
- No per-example idx, no test access, no label leakage.
- Permutation is operator norm 1; WTA/max is (piecewise) non-expansive.
- Attacks *co-activation* directly: forces competition, prevents stable bundles.
- Supports MULTIPLE layers ("crossbar" style) with non-commuting, layer-specific keyed groupings.

Typical "destroy generalization" config to try (SVHN)
  python ktr_end2end.py --dataset svhn --width 2048 --depth 6 --ktr_layers 2,5 \
    --block_size 8 --topk_start 4 --topk_end 1 --topk_anneal_epochs 120 \
    --epochs 200 --lr 1e-3 --weight_decay 0 \
    --hash_bits 22 --hash_scale 0.9 --perm_mode affine --use_inverse 1

Notes
- affine perm requires width power-of-two (512/1024/2048/4096...).
- If training struggles, increase topk_start (e.g., 4) or anneal slower.
"""

import argparse
import json
import math
import os
import random
import time
import subprocess
from typing import Dict, List, Optional


def apply_args_from_checkpoint(
    args: argparse.Namespace,
    ckpt_args: dict,
    *,
    keep: Optional[set] = None,
) -> None:
    """
    Overwrite parsed CLI args with args saved in a checkpoint so forked subprocesses
    exactly match the parent run configuration (dataset/arch/schedules/routing metrics/etc.).

    keep: set of arg names that should NOT be overwritten.
    """
    if keep is None:
        keep = set()
    for k, v in ckpt_args.items():
        if k in keep:
            continue
        if hasattr(args, k):
            try:
                setattr(args, k, v)
            except Exception:
                # best-effort; ignore non-assignable fields
                pass

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# -------------------------
# Reproducibility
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


def normalize_svhn_labels(y: torch.Tensor) -> torch.Tensor:
    # defensive: if label 10 represents 0
    return (y % 10).long()


# -------------------------
# Input → key (fixed random projection)
# -------------------------
class InputHasher(nn.Module):
    """
    key(x) = packbits( (x @ R > 0) )  in [0, 2^bits-1]
    Fixed R (not learned). No idx. No labels.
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
        self.bits = int(bits)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        b = (x_flat @ self.R > 0).to(torch.long)            # [B,bits]
        key = (b * self.bitw).sum(dim=1)                    # [B]
        return key


# -------------------------
# Permutation engines
# -------------------------
class AffinePermuter(nn.Module):
    """
    Per-sample permutation via affine map on indices mod width (width must be power-of-two):
      perm(j) = (a*j + b) mod width, where a is odd => bijection.
    Layer-specific "salt" makes different layers non-commuting in practice.

    perm depends on key ^ salt.
    """
    def __init__(self, width: int, salt: int, key_shift_a: int, key_shift_b: int):
        super().__init__()
        assert width > 0
        assert (width & (width - 1)) == 0, "Affine perm requires width power-of-two"
        self.width = int(width)
        self.mask = int(width - 1)
        self.salt = int(salt)  # python int, applied via xor
        self.key_shift_a = int(key_shift_a)
        self.key_shift_b = int(key_shift_b)
        self.register_buffer("j", torch.arange(width, dtype=torch.long))  # [width]

    @torch.no_grad()
    def forward(self, key: torch.Tensor) -> torch.Tensor:
        # key: [B] int64
        key = key.to(torch.long) ^ torch.tensor(self.salt, device=key.device, dtype=torch.long)
        a = ((key >> self.key_shift_a) | 1) & self.mask      # odd in [1..width-1]
        b = (key >> self.key_shift_b) & self.mask
        perm = (self.j.view(1, -1) * a.view(-1, 1) + b.view(-1, 1)) & self.mask  # [B,width]
        return perm


class BankPermuter(nn.Module):
    """
    Per-sample permutation from a bank. More memory, very flexible.
    Different layers can have different banks (seeded independently).
    """
    def __init__(self, width: int, bank_size: int, seed: int):
        super().__init__()
        assert bank_size >= 1
        self.width = int(width)
        self.bank_size = int(bank_size)
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        perms = []
        for _ in range(bank_size):
            perms.append(torch.randperm(width, generator=g, device="cpu"))
        self.register_buffer("perms", torch.stack(perms, dim=0))  # [M,width]

    @torch.no_grad()
    def forward(self, key: torch.Tensor) -> torch.Tensor:
        key = key.to(torch.long) % self.bank_size
        return self.perms[key]  # [B,width]


# -------------------------
# Tournament routing (blockwise top-k)
# -------------------------
def block_topk_wta(x: torch.Tensor, block_size: int, topk: int) -> torch.Tensor:
    """
    x: [B, width], width divisible by block_size
    returns: [B,width] where within each block only topk entries remain, others set to 0.
    """
    B, d = x.shape
    assert d % block_size == 0
    nb = d // block_size

    xb = x.view(B, nb, block_size)  # [B, nb, b]
    k = int(max(1, min(topk, block_size)))

    # indices of top-k within each block (mask computed without grad)
    with torch.no_grad():
        _, idx = torch.topk(xb, k=k, dim=2, largest=True, sorted=False)  # [B,nb,k]
        mask = torch.zeros_like(xb)
        mask.scatter_(2, idx, 1.0)

    # STE: mask is treated as constant, but gradients flow through winners
    out = xb * mask
    return out.view(B, d)


@torch.no_grad()
def block_topk_mask(x: torch.Tensor, block_size: int, topk: int) -> torch.Tensor:
    """
    Binary mask for blockwise top-k winners.
    x: [B, width], width divisible by block_size
    returns: [B,width] bool mask where within each block only topk entries are True.
    """
    B, d = x.shape
    assert d % block_size == 0
    nb = d // block_size

    xb = x.view(B, nb, block_size)  # [B, nb, b]
    k = int(max(1, min(topk, block_size)))

    _, idx = torch.topk(xb, k=k, dim=2, largest=True, sorted=False)  # [B,nb,k]
    mask = torch.zeros_like(xb, dtype=torch.bool)
    mask.scatter_(2, idx, True)
    return mask.view(B, d)


# -------------------------
# Keyed Tournament Routing Module
# -------------------------
VALID_MODES = {"A", "B", "AB", "D", "AD", "BD", "ABD"}


class KTRLayer(nn.Module):
    """
    Applies:
      h -> permute by perm(key)
        -> blockwise top-k (WTA tournament)
        -> (optional) inverse permute back

    Mode controls ablations (can combine A/B with D):
      Base modes:
      - 'AB': full KTR (keyed permutation + bottleneck) - default
      - 'A':  static tournament (bottleneck only, no keyed permutation - fixed blocks)
      - 'B':  keyed permutation only (topology change without bottleneck)

      With 'D' suffix (sparsity-matched):
      - 'D', 'AD', 'BD', 'ABD': same as above but topk is calibrated to match baseline ReLU sparsity
        This kills the "information bottleneck" objection by matching active unit count to baseline.
    """
    def __init__(self, width: int, block_size: int, permuter: nn.Module, use_inverse: bool, mode: str = "AB"):
        super().__init__()
        assert block_size >= 2
        assert width % block_size == 0
        assert mode in VALID_MODES, f"mode must be one of {VALID_MODES}, got {mode}"
        self.width = int(width)
        self.block_size = int(block_size)
        self.permuter = permuter
        self.use_inverse = bool(use_inverse)
        self.mode = mode
        # Extract base mode (remove 'D' suffix for routing logic)
        self.base_mode = mode.replace("D", "") or "AB"  # 'D' alone means 'AB' + sparsity-match
        self.register_buffer("j", torch.arange(width, dtype=torch.long))  # for building inverse

    def forward(self, h: torch.Tensor, key: torch.Tensor, topk: int) -> torch.Tensor:
        # h: [B,width]
        B, d = h.shape
        assert d == self.width

        # Mode A/AD: static tournament (no keyed permutation, just fixed block competition)
        if self.base_mode == "A":
            # No permutation - apply bottleneck directly on fixed blocks
            hp = block_topk_wta(h, self.block_size, topk)
            return hp

        # Mode B/BD: keyed permutation only (no bottleneck)
        if self.base_mode == "B":
            perm = self.permuter(key)  # [B,width]
            hp = h.gather(1, perm)
            # No bottleneck - skip block_topk_wta

            if not self.use_inverse:
                return hp

            # Build inverse permutation per sample
            inv = torch.empty_like(perm)
            inv.scatter_(1, perm, self.j.view(1, -1).expand(B, -1))
            out = hp.gather(1, inv)
            return out

        # Mode AB/ABD/D: full KTR (keyed permutation + bottleneck)
        perm = self.permuter(key)  # [B,width]
        hp = h.gather(1, perm)

        hp = block_topk_wta(hp, self.block_size, topk)

        if not self.use_inverse:
            return hp

        # Build inverse permutation per sample: inv_perm[b, perm[b,j]] = j
        inv = torch.empty_like(perm)
        inv.scatter_(1, perm, self.j.view(1, -1).expand(B, -1))
        out = hp.gather(1, inv)
        return out

    @torch.no_grad()
    def routing_masks(self, h: torch.Tensor, key: torch.Tensor, topk: int) -> Dict[str, torch.Tensor]:
        """
        Returns dict with:
          g: ReLU gate mask in original coords
          t: tournament survivors in original coords (after inverse)
          r: combined routing mask (g & t)
        """
        B, d = h.shape
        assert d == self.width
        g = (h > 0)

        if self.base_mode == "A":
            t = block_topk_mask(h, self.block_size, topk)
        elif self.base_mode == "B":
            t = torch.ones_like(g, dtype=torch.bool)
        else:
            perm = self.permuter(key)  # [B,width]
            hp = h.gather(1, perm)
            t_perm = block_topk_mask(hp, self.block_size, topk)
            inv = torch.empty_like(perm)
            inv.scatter_(1, perm, self.j.view(1, -1).expand(B, -1))
            t = t_perm.gather(1, inv)

        r = g & t
        return {"g": g, "t": t, "r": r}


# -------------------------
# MLP with multiple KTR layers
# -------------------------
class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        width: int,
        depth: int,
        num_classes: int,
        hasher: InputHasher,
        ktr_layers: nn.ModuleDict,     # keys are str(layer_index)
    ):
        super().__init__()
        assert depth >= 1
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.num_classes = int(num_classes)
        self.hasher = hasher
        self.ktr_layers = ktr_layers
        self.dropout_layers = {}  # layer_index(str) -> p
        self.ktr_active = True

        fcs = []
        in_dim = input_dim
        for _ in range(depth):
            fcs.append(nn.Linear(in_dim, width))
            in_dim = width
        self.fcs = nn.ModuleList(fcs)
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor, topk: int) -> torch.Tensor:
        x_flat = x.view(x.size(0), -1)
        key = self.hasher(x_flat)  # [B]

        h = x_flat
        for li, fc in enumerate(self.fcs, start=1):
            h = F.relu(fc(h))
            k = str(li)
            if self.ktr_active:
                if k in self.ktr_layers:
                    h = self.ktr_layers[k](h, key, topk=topk)
                if k in self.dropout_layers:
                    h = F.dropout(h, p=self.dropout_layers[k], training=self.training)
        return self.head(h)

    @torch.no_grad()
    def forward_with_routing(self, x: torch.Tensor, topk: int) -> Dict[str, torch.Tensor]:
        """
        Returns dict with:
          logits: [B,num_classes]
          routing: dict layer_index -> routing mask (combined g & t) [B,width]
        """
        x_flat = x.view(x.size(0), -1)
        key = self.hasher(x_flat)  # [B]

        h = x_flat
        routing = {}
        for li, fc in enumerate(self.fcs, start=1):
            h = F.relu(fc(h))
            k = str(li)
            if self.ktr_active and k in self.ktr_layers:
                masks = self.ktr_layers[k].routing_masks(h, key, topk=topk)
                routing[li] = masks["r"].to(torch.bool)
                h = self.ktr_layers[k](h, key, topk=topk)
        logits = self.head(h)
        return {"logits": logits, "routing": routing}


def load_state_dict_compatible(
    model: nn.Module,
    state_dict: dict,
    *,
    strict: bool = False,
    label: str = "checkpoint",
) -> None:
    """Load only parameters with matching shapes; report skipped keys."""
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in state_dict.items():
        if k not in model_state:
            skipped.append((k, "missing_in_model"))
            continue
        if model_state[k].shape != v.shape:
            skipped.append((k, f"shape_mismatch {tuple(v.shape)} -> {tuple(model_state[k].shape)}"))
            continue
        filtered[k] = v
    if skipped:
        print(f"[load_state_dict_compatible] Skipping {len(skipped)} keys from {label} due to incompatibility.")
        for k, reason in skipped[:20]:
            print(f"  - {k}: {reason}")
        if len(skipped) > 20:
            print(f"  ... {len(skipped) - 20} more")
    model.load_state_dict(filtered, strict=strict)


# -------------------------
# Sparsity calibration for mode D
# -------------------------
@torch.no_grad()
def measure_baseline_relu_sparsity(
    train_loader: DataLoader,
    input_dim: int,
    width: int,
    depth: int,
    ktr_layer_indices: List[int],
    device: torch.device,
    dataset: str,
    num_batches: int = 50,
) -> Dict[int, float]:
    """
    Measure baseline ReLU sparsity (expected number of active units) at each KTR layer
    by running a fresh MLP without any KTR interventions.

    Returns dict: layer_index -> E[||relu(Wx)||_0] (mean number of non-zero activations)
    """
    # Build a simple baseline MLP (no KTR)
    fcs = []
    in_dim = input_dim
    for _ in range(depth):
        fcs.append(nn.Linear(in_dim, width))
        in_dim = width
    fcs = nn.ModuleList(fcs).to(device)

    # Initialize with same distribution as main model (Xavier/Kaiming default)
    for fc in fcs:
        nn.init.kaiming_uniform_(fc.weight, a=math.sqrt(5))
        if fc.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(fc.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(fc.bias, -bound, bound)

    # Accumulate sparsity stats per layer
    layer_nnz_sum = {li: 0.0 for li in ktr_layer_indices}
    layer_count = {li: 0 for li in ktr_layer_indices}

    for batch_idx, (x, y) in enumerate(train_loader):
        if batch_idx >= num_batches:
            break
        x = x.to(device)
        h = x.view(x.size(0), -1)

        for li, fc in enumerate(fcs, start=1):
            h = F.relu(fc(h))
            if li in ktr_layer_indices:
                # Count non-zero activations per sample, then sum
                nnz = (h > 0).float().sum(dim=1)  # [B]
                layer_nnz_sum[li] += nnz.sum().item()
                layer_count[li] += h.size(0)

    # Compute mean sparsity (expected active units)
    sparsity = {}
    for li in ktr_layer_indices:
        if layer_count[li] > 0:
            sparsity[li] = layer_nnz_sum[li] / layer_count[li]
        else:
            sparsity[li] = width * 0.5  # fallback: assume ~50% active
    return sparsity


def compute_sparsity_matched_topk(
    baseline_sparsity: float,
    width: int,
    block_size: int,
) -> int:
    """
    Given baseline ReLU sparsity K_base = E[||g(x)||_0], compute topk such that
    KTR survivors ≈ K_base.

    With width W and block_size b:
      num_blocks = W / b
      survivors = num_blocks * topk
      => topk = K_base / num_blocks = K_base * b / W

    Clamp to [1, block_size].
    """
    num_blocks = width // block_size
    topk = baseline_sparsity / num_blocks
    topk = int(max(1, min(block_size, round(topk))))
    return topk


# -------------------------
# Train / eval
# -------------------------
@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: torch.device, dataset: str, topk: int) -> Dict[str, float]:
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        if dataset.lower() == "svhn":
            y = normalize_svhn_labels(y)
        logits = model(x, topk=topk)
        loss = F.cross_entropy(logits, y, reduction="sum")
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        loss_sum += loss.item()
        total += y.size(0)
    return {"acc": correct / max(1, total), "loss": loss_sum / max(1, total)}


def topk_schedule(ep: int, topk_start: int, topk_end: int, anneal_epochs: int) -> int:
    """
    Linear anneal from topk_start to topk_end over anneal_epochs.
    If anneal_epochs<=0: constant topk_end if provided else start.
    """
    if anneal_epochs <= 0 or topk_start == topk_end:
        return int(topk_end)
    t = min(1.0, max(0.0, ep / float(anneal_epochs)))
    k = (1 - t) * topk_start + t * topk_end
    return int(max(1, round(k)))


def train(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    dataset: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    log_every: int,
    topk_start: int,
    topk_end: int,
    topk_anneal_epochs: int,
    introduce_late: bool,
    cosine_lr: bool,
    min_lr: float,
    trigger_acc: float = 0.99,
    start_epoch: int = 1,
    end_epoch: Optional[int] = None,
    opt: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    history: Optional[List[Dict[str, object]]] = None,
    stop_at_acc: Optional[float] = None,
):
    if end_epoch is None:
        end_epoch = epochs
    if opt is None:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if scheduler is None and cosine_lr:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=min_lr)
    if history is None:
        history = []
    mode_on_epoch = None
    if introduce_late:
        model.ktr_active = False

    last_epoch = start_epoch - 1
    for ep in range(start_epoch, end_epoch + 1):
        ktr_active_before = bool(model.ktr_active)
        model.train()
        k_ep = topk_schedule(ep, topk_start, topk_end, topk_anneal_epochs)

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            if dataset.lower() == "svhn":
                y = normalize_svhn_labels(y)

            opt.zero_grad(set_to_none=True)
            logits = model(x, topk=k_ep)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

        tr = eval_model(model, train_loader, device, dataset, topk=k_ep)
        te = eval_model(model, test_loader, device, dataset, topk=k_ep)

        norms_ep = model_norm_proxies(model)
        lr_ep = float(opt.param_groups[0]["lr"])
        history.append(
            {
                "epoch": int(ep),
                "topk": int(k_ep),
                "ktr_active": ktr_active_before,
                "lr": lr_ep,
                "train": {"acc": tr["acc"], "loss": tr["loss"], "error": 1.0 - tr["acc"]},
                "test": {"acc": te["acc"], "loss": te["loss"], "error": 1.0 - te["acc"]},
                "norm_proxies": norms_ep,
            }
        )
        # Late activation: enable KTR only after baseline reaches trigger_acc.
        if introduce_late and (not model.ktr_active) and tr["acc"] >= float(trigger_acc):
            model.ktr_active = True
            mode_on_epoch = ep + 1 if ep < epochs else ep
            print(f"[introduce_late] Train acc hit {float(trigger_acc):.4f} at epoch {ep}; "
                  f"activating KTR from epoch {mode_on_epoch}.")
            if cosine_lr and (ep < epochs):
                for pg in opt.param_groups:
                    pg["lr"] = lr
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=epochs - ep, eta_min=min_lr
                )

        if ep % log_every == 0 or ep == 1 or ep == epochs:
            print(f"[epoch {ep:4d}] topk={k_ep} | train acc {tr['acc']:.4f} loss {tr['loss']:.4f} | "
                  f"test acc {te['acc']:.4f} loss {te['loss']:.4f} | "
                  f"spec_mean {norms_ep['spec_norms_mean']:.3f} spec_max {norms_ep['spec_norms_max']:.3f}")
        if scheduler is not None:
            scheduler.step()
        last_epoch = ep
        if stop_at_acc is not None and tr["acc"] >= stop_at_acc:
            break
    return history, mode_on_epoch, last_epoch, opt, scheduler


# -------------------------
# Norm proxies (optional)
# -------------------------
@torch.no_grad()
def power_iteration_spectral_norm(W: torch.Tensor, iters: int = 20) -> float:
    device = W.device
    v = torch.randn(W.size(1), device=device)
    v = v / (v.norm() + 1e-12)
    for _ in range(iters):
        u = W @ v
        u = u / (u.norm() + 1e-12)
        v = W.t() @ u
        v = v / (v.norm() + 1e-12)
    sigma = (u @ (W @ v)).abs().item()
    return float(sigma)


@torch.no_grad()
def model_norm_proxies(model: nn.Module) -> Dict[str, float]:
    l2 = 0.0
    for p in model.parameters():
        l2 += float((p.detach().float() ** 2).sum().item())
    l2 = math.sqrt(l2)

    specs = []
    for m in model.modules():
        if isinstance(m, nn.Linear):
            specs.append(power_iteration_spectral_norm(m.weight.detach().float(), iters=20))
    prod = 1.0
    for s in specs:
        prod *= max(1e-12, s)
    return {
        "param_l2": float(l2),
        "spec_norms_mean": float(np.mean(specs)) if specs else 0.0,
        "spec_norms_max": float(np.max(specs)) if specs else 0.0,
        "spec_norms_product": float(prod),
    }


# -------------------------
# Helpers
# -------------------------
def parse_layers(s: str) -> List[int]:
    s = s.strip()
    if not s:
        return []
    out = []
    for part in s.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


@torch.no_grad()
def collect_routing_matrices(
    model: MLP,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    max_samples: int,
    layer_indices: List[int],
):
    """
    Collect routing matrices R^(l) for each layer index in layer_indices.
    Returns: dict layer -> R [N,W] bool, labels [N]
    """
    model.eval()
    collected = {li: [] for li in layer_indices}
    labels = []
    seen = 0

    for x, y in loader:
        if seen >= max_samples:
            break
        x = x.to(device)
        y = y.to(device)
        if dataset.lower() == "svhn":
            y = normalize_svhn_labels(y)

        out = model.forward_with_routing(x, topk=topk)
        routing = out["routing"]

        batch_n = x.size(0)
        take = min(batch_n, max_samples - seen)
        for li in layer_indices:
            if li in routing:
                collected[li].append(routing[li][:take].detach().cpu())
        labels.append(y[:take].detach().cpu())
        seen += take

    labels = torch.cat(labels, dim=0) if labels else torch.empty(0, dtype=torch.long)
    R = {}
    for li in layer_indices:
        if collected[li]:
            R[li] = torch.cat(collected[li], dim=0)
        else:
            R[li] = torch.empty(0, model.width, dtype=torch.bool)
    return R, labels


@torch.no_grad()
def compute_gram_stats(R: torch.Tensor) -> Dict[str, float]:
    """
    R: [N,W] bool routing matrix.
    Returns Gram stats for K = (R R^T) / W.
    """
    N, W = R.shape
    if N == 0 or W == 0:
        return {
            "n": int(N),
            "w": int(W),
            "offdiag_mean": 0.0,
            "offdiag_var": 0.0,
            "effective_rank": 0.0,
            "spectral_gap": 0.0,
            "top_eigenvalue": 0.0,
            "top_eigen_mass": 0.0,
        }

    Rf = R.float()
    K = (Rf @ Rf.t()) / float(W)  # [N,N]

    if N > 1:
        off = K[~torch.eye(N, dtype=torch.bool, device=K.device)]
        off_mean = float(off.mean().item())
        off_var = float(off.var(unbiased=False).item())
    else:
        off_mean = 0.0
        off_var = 0.0

    evals = torch.linalg.eigvalsh(K).clamp(min=0.0)  # [N], ascending
    trace = float(evals.sum().item())
    top = float(evals[-1].item())
    if N > 1:
        gap = float((evals[-1] - evals[-2]).item())
    else:
        gap = top

    if trace > 0:
        p = (evals / trace).clamp(min=1e-12)
        erank = float(torch.exp(-(p * p.log()).sum()).item())
        top_mass = float(top / trace)
    else:
        erank = 0.0
        top_mass = 0.0

    return {
        "n": int(N),
        "w": int(W),
        "offdiag_mean": off_mean,
        "offdiag_var": off_var,
        "effective_rank": erank,
        "spectral_gap": gap,
        "top_eigenvalue": top,
        "top_eigen_mass": top_mass,
    }


@torch.no_grad()
def compute_unit_similarity_jaccard(R: torch.Tensor) -> torch.Tensor:
    """
    Jaccard similarity between columns of R. Returns [W,W] matrix.
    """
    if R.numel() == 0:
        return torch.empty(0, 0)
    Rf = R.float()
    inter = Rf.t() @ Rf  # [W,W]
    col_sum = Rf.sum(dim=0)  # [W]
    union = col_sum.view(-1, 1) + col_sum.view(1, -1) - inter
    S = torch.zeros_like(inter)
    mask = union > 0
    S[mask] = inter[mask] / union[mask]
    return S


def cluster_stats_from_similarity(S: torch.Tensor, threshold: float) -> Dict[str, float]:
    """
    Build clusters by thresholding S (excluding diagonal) and taking connected components.
    Returns cluster stats (largest cluster size, within/between similarity, blockiness).
    """
    W = S.size(0)
    if W == 0:
        return {
            "num_units": 0,
            "num_clusters": 0,
            "largest_cluster": 0,
            "within_cluster_mean": 0.0,
            "between_cluster_mean": 0.0,
            "blockiness": 0.0,
        }

    S_cpu = S.detach().cpu().numpy()
    adj = (S_cpu >= threshold).astype(np.uint8)
    np.fill_diagonal(adj, 0)

    visited = np.zeros(W, dtype=bool)
    clusters = []
    for i in range(W):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            v = stack.pop()
            comp.append(v)
            nbrs = np.where(adj[v] > 0)[0]
            for n in nbrs:
                if not visited[n]:
                    visited[n] = True
                    stack.append(n)
        clusters.append(comp)

    largest = max((len(c) for c in clusters), default=0)
    within_sum = 0.0
    within_pairs = 0
    for c in clusters:
        if len(c) < 2:
            continue
        sub = S_cpu[np.ix_(c, c)]
        off = sub[~np.eye(len(c), dtype=bool)]
        within_sum += float(off.sum())
        within_pairs += off.size
    within_mean = within_sum / within_pairs if within_pairs > 0 else 0.0

    total_off = S_cpu[~np.eye(W, dtype=bool)]
    total_sum = float(total_off.sum())
    total_pairs = total_off.size
    between_sum = total_sum - within_sum
    between_pairs = total_pairs - within_pairs
    between_mean = between_sum / between_pairs if between_pairs > 0 else 0.0

    blockiness = within_mean - between_mean
    return {
        "num_units": int(W),
        "num_clusters": int(len(clusters)),
        "largest_cluster": int(largest),
        "within_cluster_mean": float(within_mean),
        "between_cluster_mean": float(between_mean),
        "blockiness": float(blockiness),
    }


def sample_hamming_distances(
    R: torch.Tensor,
    labels: torch.Tensor,
    max_pairs: int,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Estimate within-class and between-class normalized Hamming distances between rows of R.
    """
    N, W = R.shape
    if N < 2 or W == 0:
        return {"within_class_hamming": 0.0, "between_class_hamming": 0.0}

    rng = np.random.default_rng(seed)
    labels_np = labels.detach().cpu().numpy()
    R_np = R.detach().cpu().numpy().astype(np.uint8)

    class_to_idx = {}
    for i, c in enumerate(labels_np):
        class_to_idx.setdefault(int(c), []).append(i)
    classes = [c for c in class_to_idx if len(class_to_idx[c]) >= 2]

    def hamming(i, j):
        return float(np.mean(R_np[i] != R_np[j]))

    within_vals = []
    for _ in range(max_pairs):
        if not classes:
            break
        c = rng.choice(classes)
        i, j = rng.choice(class_to_idx[c], size=2, replace=False)
        within_vals.append(hamming(i, j))

    between_vals = []
    if len(class_to_idx) >= 2:
        class_list = list(class_to_idx.keys())
        for _ in range(max_pairs):
            c1, c2 = rng.choice(class_list, size=2, replace=False)
            i = rng.choice(class_to_idx[c1])
            j = rng.choice(class_to_idx[c2])
            between_vals.append(hamming(i, j))

    within_mean = float(np.mean(within_vals)) if within_vals else 0.0
    between_mean = float(np.mean(between_vals)) if between_vals else 0.0
    return {"within_class_hamming": within_mean, "between_class_hamming": between_mean}


@torch.no_grad()
def compute_routing_stats(
    model: MLP,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    layer_indices: List[int],
    max_samples: int,
    unit_sim: str,
    sim_threshold: float,
    max_pairs: int,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    R_all, labels = collect_routing_matrices(
        model=model,
        loader=loader,
        device=device,
        dataset=dataset,
        topk=topk,
        max_samples=max_samples,
        layer_indices=layer_indices,
    )

    stats = {}
    for li in layer_indices:
        R = R_all.get(li, torch.empty(0, 0, dtype=torch.bool))
        gram = compute_gram_stats(R)

        if unit_sim.lower() == "jaccard":
            S = compute_unit_similarity_jaccard(R)
        else:
            raise ValueError(f"Unknown unit similarity metric: {unit_sim}")

        clusters = cluster_stats_from_similarity(S, sim_threshold)
        hamming = sample_hamming_distances(R, labels, max_pairs=max_pairs, seed=seed + li)

        stats[str(li)] = {
            "gram": gram,
            "unit_similarity": {
                "metric": unit_sim,
                "threshold": float(sim_threshold),
                **clusters,
            },
            "hamming": hamming,
        }
    return stats


def plot_history(history: List[Dict[str, object]], outpath: str) -> None:
    if plt is None:
        print("[plot_history] matplotlib not available; skipping plot.")
        return
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    topk = [h["topk"] for h in history]
    ktr_active = [1 if h.get("ktr_active", True) else 0 for h in history]

    tr_acc = [h["train"]["acc"] for h in history]
    te_acc = [h["test"]["acc"] for h in history]
    tr_loss = [h["train"]["loss"] for h in history]
    te_loss = [h["test"]["loss"] for h in history]
    tr_err = [h["train"]["error"] for h in history]
    te_err = [h["test"]["error"] for h in history]

    n_param = [h["norm_proxies"]["param_l2"] for h in history]
    n_mean = [h["norm_proxies"]["spec_norms_mean"] for h in history]
    n_max = [h["norm_proxies"]["spec_norms_max"] for h in history]
    n_prod = [h["norm_proxies"]["spec_norms_product"] for h in history]
    lrs = [h.get("lr", 0.0) for h in history]

    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    ax = axes[0, 0]
    ax.plot(epochs, tr_acc, label="train")
    ax.plot(epochs, te_acc, label="test")
    ax.set_title("Accuracy")
    ax.set_xlabel("epoch")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(epochs, tr_loss, label="train")
    ax.plot(epochs, te_loss, label="test")
    ax.set_title("Loss")
    ax.set_xlabel("epoch")
    ax.legend()

    ax = axes[1, 0]
    ax.plot(epochs, tr_err, label="train")
    ax.plot(epochs, te_err, label="test")
    ax.set_title("Error")
    ax.set_xlabel("epoch")
    ax.legend()

    ax = axes[1, 1]
    ax.plot(epochs, n_param, label="param_l2")
    ax.plot(epochs, n_mean, label="spec_mean")
    ax.plot(epochs, n_max, label="spec_max")
    ax.set_title("Norm Proxies")
    ax.set_xlabel("epoch")
    ax.legend()

    ax = axes[2, 0]
    ax.plot(epochs, n_prod, label="spec_product")
    ax.set_title("Spec Norm Product")
    ax.set_xlabel("epoch")
    ax.legend()

    ax = axes[2, 1]
    ax.plot(epochs, topk, label="topk")
    ax.plot(epochs, ktr_active, label="ktr_active")
    if any(lrs):
        ax.plot(epochs, lrs, label="lr")
    ax.set_title("Topk / KTR Active")
    ax.set_xlabel("epoch")
    ax.legend()

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def build_ktr_dict(args: argparse.Namespace, seed: int, layers: List[int], mode: str) -> nn.ModuleDict:
    ktr_dict = nn.ModuleDict()
    for li in layers:
        if args.perm_mode == "affine":
            salt = (seed + 10007 * li) & 0x7FFFFFFF
            permuter = AffinePermuter(
                width=args.width,
                salt=salt,
                key_shift_a=args.key_shift_a + 3 * li,
                key_shift_b=args.key_shift_b + 5 * li,
            )
        else:
            permuter = BankPermuter(width=args.width, bank_size=args.bank_size, seed=seed + 5000 + 97 * li)
        ktr_dict[str(li)] = KTRLayer(
            width=args.width,
            block_size=args.block_size,
            permuter=permuter,
            use_inverse=bool(args.use_inverse),
            mode=mode,
        )
    return ktr_dict


def matched_topk_from_baseline(
    baseline_sparsity: Dict[int, float],
    width: int,
    block_size: int,
    layers: List[int],
) -> Dict[int, int]:
    matched = {}
    for li in layers:
        sp = baseline_sparsity[li]
        matched_k = compute_sparsity_matched_topk(sp, width, block_size)
        matched[li] = matched_k
    return matched


# -------------------------
# Main
# -------------------------
def run_with_seed(args: argparse.Namespace, seed: int, seeds: List[int],
                  mode_override: Optional[str] = None,
                  control: str = "ktr") -> Dict[str, str]:
    os.makedirs(args.outdir, exist_ok=True)
    set_seed(seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    train_ds, test_ds, input_dim, num_classes = make_dataset(args.root, args.dataset)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    layers = parse_layers(args.ktr_layers)
    for L in layers:
        if not (1 <= L <= args.depth):
            raise ValueError(f"ktr layer {L} outside [1..depth]={args.depth}")

    if args.perm_mode == "affine":
        if (args.width & (args.width - 1)) != 0:
            raise ValueError("affine perm requires --width to be power-of-two (512/1024/2048/...)")
    if args.width % args.block_size != 0:
        raise ValueError("--width must be divisible by --block_size")

    # hasher
    hasher = InputHasher(input_dim=input_dim, bits=args.hash_bits, scale=args.hash_scale, seed=seed + 1234)

    mode = mode_override if mode_override is not None else args.mode

    # Sparsity calibration for mode D variants (KTR only)
    use_sparsity_match = ("D" in mode) and (control == "ktr")
    sparsity_matched_topk = {}  # layer -> topk
    baseline_sparsity = None
    if (use_sparsity_match or control == "dropout") and layers:
        print("== Calibrating baseline ReLU sparsity for mode D ==")
        baseline_sparsity = measure_baseline_relu_sparsity(
            train_loader=train_loader,
            input_dim=input_dim,
            width=args.width,
            depth=args.depth,
            ktr_layer_indices=layers,
            device=device,
            dataset=args.dataset,
            num_batches=50,
        )
        if use_sparsity_match:
            for li in layers:
                sp = baseline_sparsity[li]
                matched_k = compute_sparsity_matched_topk(sp, args.width, args.block_size)
                sparsity_matched_topk[li] = matched_k
                print(f"  Layer {li}: baseline E[||relu||_0]={sp:.1f}, matched topk={matched_k} "
                      f"(survivors={matched_k * args.width // args.block_size})")

    # Determine topk values (sparsity-matched or user-specified)
    if use_sparsity_match:
        # Use sparsity-matched topk (no annealing for D modes - constant matched value)
        # Take the minimum matched topk across layers for simplicity
        matched_topk = min(sparsity_matched_topk.values()) if sparsity_matched_topk else args.topk_end
        effective_topk_start = matched_topk
        effective_topk_end = matched_topk
        effective_anneal_epochs = 0
    else:
        effective_topk_start = args.topk_start
        effective_topk_end = args.topk_end
        effective_anneal_epochs = args.topk_anneal_epochs

    # Training/inference config to save with state dict (exact values needed for loading & eval)
    model_config = {
        "block_size": args.block_size,
        "use_inverse": bool(args.use_inverse),
        "key_shift_a": args.key_shift_a,
        "key_shift_b": args.key_shift_b,
        "seed": seed,
        "topk_end": effective_topk_end,  # inference topk
    }

    # build per-layer KTR modules (layer-specific salt/seed => non-commuting “crossbar”)
    ktr_dict = nn.ModuleDict()
    if control == "ktr":
        for li in layers:
            if args.perm_mode == "affine":
                # layer-specific salt makes permutations differ across layers
                salt = (seed + 10007 * li) & 0x7FFFFFFF
                permuter = AffinePermuter(
                    width=args.width,
                    salt=salt,
                    key_shift_a=args.key_shift_a + 3 * li,   # offsets further separate layers
                    key_shift_b=args.key_shift_b + 5 * li,
                )
            else:
                permuter = BankPermuter(width=args.width, bank_size=args.bank_size, seed=seed + 5000 + 97 * li)

            ktr_dict[str(li)] = KTRLayer(
                width=args.width,
                block_size=args.block_size,
                permuter=permuter,
                use_inverse=bool(args.use_inverse),
                mode=mode,
            )

    model = MLP(
        input_dim=input_dim,
        width=args.width,
        depth=args.depth,
        num_classes=num_classes,
        hasher=hasher,
        ktr_layers=ktr_dict,
    ).to(device)
    if control == "dropout":
        if baseline_sparsity is None:
            raise ValueError("baseline_sparsity required for dropout control but not computed")
        for li in layers:
            keep_prob = float(baseline_sparsity[li]) / float(args.width)
            keep_prob = max(0.0, min(1.0, keep_prob))
            p = 1.0 - keep_prob
            model.dropout_layers[str(li)] = p

    # Save initial model (state_dict + model_config for exact inference repro)
    mode_tag = mode
    if control == "baseline":
        mode_tag = "BASE"
    elif control == "dropout":
        mode_tag = "DROP"
    init_model_path = os.path.join(args.outdir, f"model_init_{args.dataset}_mode{mode_tag}_seed{seed}.pt")
    torch.save({"state_dict": model.state_dict(), "model_config": model_config}, init_model_path)
    print(f"Saved initial model to: {init_model_path}")

    print("== Train KTR model end-to-end (KTR active from epoch 1) ==")
    mode_desc = {
        "AB": "full KTR (perm+bottleneck)",
        "A": "static tournament (bottleneck only)",
        "B": "keyed perm only (no bottleneck)",
        "D": "full KTR sparsity-matched",
        "ABD": "full KTR sparsity-matched",
        "AD": "static tournament sparsity-matched",
        "BD": "keyed perm only sparsity-matched",
    }
    if control == "baseline":
        print("  mode=BASE (plain MLP)")
    elif control == "dropout":
        print("  mode=DROP (dropout sparsity control)")
    else:
        print(f"  mode={mode} ({mode_desc[mode]})")
    if use_sparsity_match:
        print(f"  sparsity-matched topk={effective_topk_start} (constant, no annealing)")
    print(f"  layers={layers} block_size={args.block_size} use_inverse={bool(args.use_inverse)} "
          f"topk {effective_topk_start}->{effective_topk_end} over {effective_anneal_epochs} epochs "
          f"perm_mode={args.perm_mode}")
    if args.introduce_late:
        print("  introduce_late=1 (enable KTR after 100% train acc)")
    t0 = time.time()
    history, mode_on_epoch, _, _, _ = train(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        dataset=args.dataset,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        log_every=args.log_every,
        topk_start=effective_topk_start,
        topk_end=effective_topk_end,
        topk_anneal_epochs=effective_anneal_epochs,
        introduce_late=bool(args.introduce_late),
        cosine_lr=bool(args.cosine_lr),
        min_lr=float(args.min_lr),
        trigger_acc=float(args.trigger_acc),
    )
    t1 = time.time()

    k_final = topk_schedule(args.epochs, effective_topk_start, effective_topk_end, effective_anneal_epochs)
    tr = eval_model(model, train_loader, device, args.dataset, topk=k_final)
    te = eval_model(model, test_loader, device, args.dataset, topk=k_final)
    norms = model_norm_proxies(model)

    print(f"\n[ktr final] mode={mode_tag} topk={k_final} train acc {tr['acc']:.4f} | test acc {te['acc']:.4f}")
    print(f"[ktr norms] {norms}")
    print(f"[time] {t1 - t0:.1f} sec")

    # Save final model (state_dict + model_config for exact inference repro)
    final_model_path = os.path.join(args.outdir, f"model_final_{args.dataset}_mode{mode_tag}_seed{seed}.pt")
    torch.save({"state_dict": model.state_dict(), "model_config": model_config}, final_model_path)
    print(f"Saved final model to: {final_model_path}")

    summary_config = vars(args).copy()
    summary_config["seed"] = seed
    summary_config["seeds"] = list(seeds)
    summary = {
        "config": summary_config,
        "model_config": model_config,  # exact training/inference values (block_size, use_inverse, key_shift_*, seed, topk_end)
        "ktr": {"train": tr, "test": te, "norm_proxies": norms},
        "history": history,
        "introduce_late": bool(args.introduce_late),
        "ktr_activated_epoch": mode_on_epoch,
        "control": control,
        "mode": mode_tag,
        "time_sec": float(t1 - t0),
        "effective_topk": {
            "start": effective_topk_start,
            "end": effective_topk_end,
            "anneal_epochs": effective_anneal_epochs,
        },
        "model_paths": {
            "init": init_model_path,
            "final": final_model_path,
        },
    }
    if use_sparsity_match:
        summary["sparsity_calibration"] = {
            "baseline_sparsity": {str(k): v for k, v in baseline_sparsity.items()},
            "matched_topk_per_layer": {str(k): v for k, v in sparsity_matched_topk.items()},
        }
    summary["lr_schedule"] = {
        "cosine": bool(args.cosine_lr),
        "min_lr": float(args.min_lr),
    }

    if args.routing_stats and layers and control == "ktr":
        print("\n== Routing stats (path-kernel proxy + unit clustering) ==")
        k_final = topk_schedule(args.epochs, effective_topk_start, effective_topk_end, effective_anneal_epochs)
        routing = {}
        if args.routing_splits in ("train", "both"):
            routing["train"] = compute_routing_stats(
                model=model,
                loader=train_loader,
                device=device,
                dataset=args.dataset,
                topk=k_final,
                layer_indices=layers,
                max_samples=args.routing_max_samples,
                unit_sim=args.routing_unit_sim,
                sim_threshold=args.routing_sim_threshold,
                max_pairs=args.routing_max_pairs,
                seed=seed,
            )
        if args.routing_splits in ("test", "both"):
            routing["test"] = compute_routing_stats(
                model=model,
                loader=test_loader,
                device=device,
                dataset=args.dataset,
                topk=k_final,
                layer_indices=layers,
                max_samples=args.routing_max_samples,
                unit_sim=args.routing_unit_sim,
                sim_threshold=args.routing_sim_threshold,
                max_pairs=args.routing_max_pairs,
                seed=seed + 101,
            )
        summary["routing_stats"] = routing

    if args.plot_metrics:
        plot_path = os.path.join(
            args.outdir, f"metrics_{args.dataset}_mode{mode_tag}_seed{seed}.png"
        )
        plot_history(history, plot_path)
        summary["plots"] = {"metrics": plot_path}

    # Optional baseline
    if args.run_baseline:
        print("\n== Train BASELINE (no KTR) for comparison ==")

        class BaselineMLP(nn.Module):
            def __init__(self, input_dim: int, width: int, depth: int, num_classes: int):
                super().__init__()
                fcs = []
                in_dim = input_dim
                for _ in range(depth):
                    fcs.append(nn.Linear(in_dim, width))
                    in_dim = width
                self.fcs = nn.ModuleList(fcs)
                self.head = nn.Linear(width, num_classes)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = x.view(x.size(0), -1)
                for fc in self.fcs:
                    h = F.relu(fc(h))
                return self.head(h)

        base = BaselineMLP(input_dim, args.width, args.depth, num_classes).to(device)

        def train_base():
            opt = torch.optim.Adam(base.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            for ep in range(1, args.epochs + 1):
                base.train()
                for x, y in train_loader:
                    x = x.to(device)
                    y = y.to(device)
                    if args.dataset.lower() == "svhn":
                        y = normalize_svhn_labels(y)
                    opt.zero_grad(set_to_none=True)
                    logits = base(x)
                    loss = F.cross_entropy(logits, y)
                    loss.backward()
                    opt.step()
                if ep % args.log_every == 0 or ep == 1 or ep == args.epochs:
                    base.eval()
                    trb = eval_model(lambda xx, topk=None: base(xx), train_loader, device, args.dataset, topk=1)
                    teb = eval_model(lambda xx, topk=None: base(xx), test_loader, device, args.dataset, topk=1)
                    print(f"[epoch {ep:4d}] train acc {trb['acc']:.4f} | test acc {teb['acc']:.4f}")

        t0b = time.time()
        train_base()
        t1b = time.time()

        trb = eval_model(lambda xx, topk=None: base(xx), train_loader, device, args.dataset, topk=1)
        teb = eval_model(lambda xx, topk=None: base(xx), test_loader, device, args.dataset, topk=1)

        # norms
        norms_b = model_norm_proxies(base)
        print(f"\n[baseline final] train acc {trb['acc']:.4f} | test acc {teb['acc']:.4f}")
        print(f"[baseline norms] {norms_b}")

        summary["baseline"] = {"train": trb, "test": teb, "norm_proxies": norms_b, "time_sec": float(t1b - t0b)}

    outpath = os.path.join(args.outdir, f"summary_{args.dataset}_mode{mode_tag}_seed{seed}.json")
    with open(outpath, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary JSON to: {outpath}")
    return {"summary": outpath, "model_final": final_model_path, "mode": mode_tag}


def run_suite(args: argparse.Namespace, seed: int, seeds: List[int]) -> None:
    if args.cosine_lr:
        print("== Disabling cosine LR for introduce_late suite ==")
    args.cosine_lr = 0
    args.min_lr = 0.0

    suite = [
        {"name": "BASE", "control": "baseline", "mode": None, "introduce_late": 0},
        {"name": "AD", "control": "ktr", "mode": "AD", "introduce_late": 1},
        {"name": "BD", "control": "ktr", "mode": "BD", "introduce_late": 1},
        {"name": "ABD", "control": "ktr", "mode": "ABD", "introduce_late": 1},
        {"name": "DROP", "control": "dropout", "mode": None, "introduce_late": 1},
    ]

    results = []
    for spec in suite:
        print(f"\n== Suite run: {spec['name']} ==")
        args_run = argparse.Namespace(**vars(args))
        args_run.introduce_late = spec["introduce_late"]
        out = run_with_seed(
            args_run,
            seed=seed,
            seeds=seeds,
            mode_override=spec["mode"],
            control=spec["control"],
        )
        out["name"] = spec["name"]
        results.append(out)

    suite_path = os.path.join(args.outdir, f"suite_{args.dataset}_seed{seed}.json")
    with open(suite_path, "w") as f:
        json.dump({"seed": seed, "runs": results}, f, indent=2)
    print(f"\nSaved suite JSON to: {suite_path}")


def run_late_fork_suite(args: argparse.Namespace, seed: int, seeds: List[int]) -> None:
    if args.cosine_lr:
        print("== Disabling cosine LR for introduce_late_single ==")
    args.cosine_lr = 0
    args.min_lr = 0.0

    os.makedirs(args.outdir, exist_ok=True)
    set_seed(seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    train_ds, test_ds, input_dim, num_classes = make_dataset(args.root, args.dataset)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    layers = parse_layers(args.ktr_layers)
    for L in layers:
        if not (1 <= L <= args.depth):
            raise ValueError(f"ktr layer {L} outside [1..depth]={args.depth}")

    if args.perm_mode == "affine":
        if (args.width & (args.width - 1)) != 0:
            raise ValueError("affine perm requires --width to be power-of-two (512/1024/2048/...)")
    if args.width % args.block_size != 0:
        raise ValueError("--width must be divisible by --block_size")

    hasher = InputHasher(input_dim=input_dim, bits=args.hash_bits, scale=args.hash_scale, seed=seed + 1234)
    baseline_sparsity = measure_baseline_relu_sparsity(
        train_loader=train_loader,
        input_dim=input_dim,
        width=args.width,
        depth=args.depth,
        ktr_layer_indices=layers,
        device=device,
        dataset=args.dataset,
        num_batches=50,
    )
    matched_topk = matched_topk_from_baseline(baseline_sparsity, args.width, args.block_size, layers)
    matched_topk_min = min(matched_topk.values()) if matched_topk else args.topk_end

    # BASE pretrain until threshold
    base_model = MLP(
        input_dim=input_dim,
        width=args.width,
        depth=args.depth,
        num_classes=num_classes,
        hasher=hasher,
        ktr_layers=nn.ModuleDict(),
    ).to(device)
    base_model.ktr_active = False

    base_init_path = os.path.join(args.outdir, f"model_init_{args.dataset}_modeBASE_seed{seed}.pt")
    torch.save({"state_dict": base_model.state_dict(), "model_config": {}}, base_init_path)

    print(f"== BASE pretrain until {float(args.trigger_acc):.4f} train acc ==")
    history_pre, _, last_ep, base_opt, _ = train(
        model=base_model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        dataset=args.dataset,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        log_every=args.log_every,
        topk_start=args.topk_start,
        topk_end=args.topk_end,
        topk_anneal_epochs=args.topk_anneal_epochs,
        introduce_late=False,
        cosine_lr=False,
        min_lr=0.0,
        trigger_acc=float(args.trigger_acc),
        start_epoch=1,
        end_epoch=args.epochs,
        opt=None,
        scheduler=None,
        history=[],
        stop_at_acc=float(args.trigger_acc),
    )
    reached = bool(history_pre) and history_pre[-1]["train"]["acc"] >= float(args.trigger_acc)
    fork_start = last_ep + 1

    ckpt_path = os.path.join(args.outdir, f"fork_ckpt_{args.dataset}_seed{seed}.pt")
    torch.save(
        {
            "model_state": base_model.state_dict(),
            "opt_state": base_opt.state_dict(),
            "epoch": last_ep,
            "history_pre": history_pre,
            "baseline_sparsity": baseline_sparsity,
            "matched_topk": matched_topk,
            # Critical: ensure forked subprocesses match parent args exactly
            "args_full": vars(args).copy(),
            "trigger_acc": float(args.trigger_acc),
        },
        ckpt_path,
    )

    # Prepare BASE history for continuation (continued later if forks are parallel)
    history_base = list(history_pre)

    results = []

    if not reached:
        # finish BASE to end then save summary
        if fork_start <= args.epochs:
            history_base, _, last_ep, base_opt, _ = train(
                model=base_model,
                train_loader=train_loader,
                test_loader=test_loader,
                device=device,
                dataset=args.dataset,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                log_every=args.log_every,
                topk_start=args.topk_start,
                topk_end=args.topk_end,
                topk_anneal_epochs=args.topk_anneal_epochs,
                introduce_late=False,
                cosine_lr=False,
                min_lr=0.0,
                start_epoch=fork_start,
                end_epoch=args.epochs,
                opt=base_opt,
                scheduler=None,
                history=history_base,
                stop_at_acc=None,
            )
        k_final = topk_schedule(args.epochs, args.topk_start, args.topk_end, args.topk_anneal_epochs)
        tr = eval_model(base_model, train_loader, device, args.dataset, topk=k_final)
        te = eval_model(base_model, test_loader, device, args.dataset, topk=k_final)
        norms = model_norm_proxies(base_model)
        base_final_path = os.path.join(args.outdir, f"model_final_{args.dataset}_modeBASE_seed{seed}.pt")
        torch.save({"state_dict": base_model.state_dict(), "model_config": {}}, base_final_path)
        base_summary_path = os.path.join(args.outdir, f"summary_{args.dataset}_modeBASE_seed{seed}.json")
        base_summary = {
            "config": vars(args).copy(),
            "ktr": {"train": tr, "test": te, "norm_proxies": norms},
            "history": history_base,
            "introduce_late_single": True,
            "ktr_activated_epoch": None,
            "time_sec": None,
            "effective_topk": {
                "start": args.topk_start,
                "end": args.topk_end,
                "anneal_epochs": args.topk_anneal_epochs,
            },
            "model_paths": {"init": base_init_path, "final": base_final_path},
            "mode": "BASE",
        }
        if args.plot_metrics:
            plot_path = os.path.join(args.outdir, f"metrics_{args.dataset}_modeBASE_seed{seed}.png")
            plot_history(history_base, plot_path)
            base_summary["plots"] = {"metrics": plot_path}
        with open(base_summary_path, "w") as f:
            json.dump(base_summary, f, indent=2)
        results = [{"name": "BASE", "summary": base_summary_path, "model_final": base_final_path, "mode": "BASE"}]
        suite_path = os.path.join(args.outdir, f"suite_{args.dataset}_seed{seed}.json")
        with open(suite_path, "w") as f:
            json.dump({"seed": seed, "runs": results, "forked": False}, f, indent=2)
        print(f"\nSaved suite JSON to: {suite_path}")
        print("== introduce_late_single: threshold not reached; skipping forked runs ==")
        return

    base_state = base_model.state_dict()
    base_opt_state = base_opt.state_dict()

    def fork_run(name: str, control: str, mode: Optional[str]) -> Dict[str, str]:
        if control == "ktr":
            ktr_dict = build_ktr_dict(args, seed, layers, mode)
        else:
            ktr_dict = nn.ModuleDict()
        model = MLP(
            input_dim=input_dim,
            width=args.width,
            depth=args.depth,
            num_classes=num_classes,
            hasher=InputHasher(input_dim=input_dim, bits=args.hash_bits, scale=args.hash_scale, seed=seed + 1234),
            ktr_layers=ktr_dict,
        ).to(device)
        if control == "dropout":
            for li in layers:
                keep_prob = float(baseline_sparsity[li]) / float(args.width)
                keep_prob = max(0.0, min(1.0, keep_prob))
                model.dropout_layers[str(li)] = 1.0 - keep_prob
        model.load_state_dict(base_state, strict=False)
        model.ktr_active = True

        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        opt.load_state_dict(base_opt_state)

        if mode and ("D" in mode):
            eff_topk_start = matched_topk_min
            eff_topk_end = matched_topk_min
            eff_anneal = 0
        else:
            eff_topk_start = args.topk_start
            eff_topk_end = args.topk_end
            eff_anneal = args.topk_anneal_epochs

        history = list(history_pre)
        history, _, _, _, _ = train(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            dataset=args.dataset,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            log_every=args.log_every,
            topk_start=eff_topk_start,
            topk_end=eff_topk_end,
            topk_anneal_epochs=eff_anneal,
            introduce_late=False,
            cosine_lr=False,
            min_lr=0.0,
            start_epoch=fork_start,
            end_epoch=args.epochs,
            opt=opt,
            scheduler=None,
            history=history,
            stop_at_acc=None,
        )

        k_final = topk_schedule(args.epochs, eff_topk_start, eff_topk_end, eff_anneal)
        tr = eval_model(model, train_loader, device, args.dataset, topk=k_final)
        te = eval_model(model, test_loader, device, args.dataset, topk=k_final)
        norms = model_norm_proxies(model)

        tag = name
        init_path = os.path.join(args.outdir, f"model_init_{args.dataset}_mode{tag}_seed{seed}.pt")
        torch.save({"state_dict": base_state, "model_config": {}}, init_path)
        final_path = os.path.join(args.outdir, f"model_final_{args.dataset}_mode{tag}_seed{seed}.pt")
        torch.save({"state_dict": model.state_dict(), "model_config": {}}, final_path)

        summary = {
            "config": vars(args).copy(),
            "ktr": {"train": tr, "test": te, "norm_proxies": norms},
            "history": history,
            "introduce_late_single": True,
            "ktr_activated_epoch": fork_start,
            "effective_topk": {
                "start": eff_topk_start,
                "end": eff_topk_end,
                "anneal_epochs": eff_anneal,
            },
            "model_paths": {"init": init_path, "final": final_path},
            "mode": tag,
            "control": control,
        }
        if args.plot_metrics:
            plot_path = os.path.join(args.outdir, f"metrics_{args.dataset}_mode{tag}_seed{seed}.png")
            plot_history(history, plot_path)
            summary["plots"] = {"metrics": plot_path}
        if args.routing_stats and control == "ktr":
            routing = {}
            if args.routing_splits in ("train", "both"):
                routing["train"] = compute_routing_stats(
                    model=model,
                    loader=train_loader,
                    device=device,
                    dataset=args.dataset,
                    topk=k_final,
                    layer_indices=layers,
                    max_samples=args.routing_max_samples,
                    unit_sim=args.routing_unit_sim,
                    sim_threshold=args.routing_sim_threshold,
                    max_pairs=args.routing_max_pairs,
                    seed=seed,
                )
            if args.routing_splits in ("test", "both"):
                routing["test"] = compute_routing_stats(
                    model=model,
                    loader=test_loader,
                    device=device,
                    dataset=args.dataset,
                    topk=k_final,
                    layer_indices=layers,
                    max_samples=args.routing_max_samples,
                    unit_sim=args.routing_unit_sim,
                    sim_threshold=args.routing_sim_threshold,
                    max_pairs=args.routing_max_pairs,
                    seed=seed + 101,
                )
            summary["routing_stats"] = routing

        summary_path = os.path.join(args.outdir, f"summary_{args.dataset}_mode{tag}_seed{seed}.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        return {"name": tag, "summary": summary_path, "model_final": final_path, "mode": tag}

    if args.fork_gpus:
        gpus = [g.strip() for g in args.fork_gpus.split(",") if g.strip()]
        if len(gpus) < 4:
            raise ValueError("--fork_gpus must include 4 GPUs (e.g., 0,1,2,3)")
        modes = [("AD", "ktr", "AD"), ("BD", "ktr", "BD"), ("ABD", "ktr", "ABD"), ("DROP", "dropout", None)]
        procs = []
        for gpu, (name, control, mode) in zip(gpus[:4], modes):
            cmd = [
                "python",
                __file__,
                "--fork_from_checkpoint",
                ckpt_path,
                "--fork_mode",
                name,
                "--fork_control",
                control,
                "--seed",
                str(seed),
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            procs.append(subprocess.Popen(cmd, env=env))
        # Continue BASE to end while forks run
        if fork_start <= args.epochs:
            history_base, _, last_ep, base_opt, _ = train(
                model=base_model,
                train_loader=train_loader,
                test_loader=test_loader,
                device=device,
                dataset=args.dataset,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                log_every=args.log_every,
                topk_start=args.topk_start,
                topk_end=args.topk_end,
                topk_anneal_epochs=args.topk_anneal_epochs,
                introduce_late=False,
                cosine_lr=False,
                min_lr=0.0,
                start_epoch=fork_start,
                end_epoch=args.epochs,
                opt=base_opt,
                scheduler=None,
                history=history_base,
                stop_at_acc=None,
            )
        for p in procs:
            p.wait()
        # collect summaries
        for name, _, _ in modes:
            summary_path = os.path.join(args.outdir, f"summary_{args.dataset}_mode{name}_seed{seed}.json")
            model_path = os.path.join(args.outdir, f"model_final_{args.dataset}_mode{name}_seed{seed}.pt")
            results.append({"name": name, "summary": summary_path, "model_final": model_path, "mode": name})
    else:
        results.append(fork_run("AD", "ktr", "AD"))
        results.append(fork_run("BD", "ktr", "BD"))
        results.append(fork_run("ABD", "ktr", "ABD"))
        results.append(fork_run("DROP", "dropout", None))

    # Finish BASE to end (if not already finished)
    if fork_start <= args.epochs:
        history_base, _, last_ep, base_opt, _ = train(
            model=base_model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            dataset=args.dataset,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            log_every=args.log_every,
            topk_start=args.topk_start,
            topk_end=args.topk_end,
            topk_anneal_epochs=args.topk_anneal_epochs,
            introduce_late=False,
            cosine_lr=False,
            min_lr=0.0,
            start_epoch=fork_start,
            end_epoch=args.epochs,
            opt=base_opt,
            scheduler=None,
            history=history_base,
            stop_at_acc=None,
        )

    k_final = topk_schedule(args.epochs, args.topk_start, args.topk_end, args.topk_anneal_epochs)
    tr = eval_model(base_model, train_loader, device, args.dataset, topk=k_final)
    te = eval_model(base_model, test_loader, device, args.dataset, topk=k_final)
    norms = model_norm_proxies(base_model)

    base_final_path = os.path.join(args.outdir, f"model_final_{args.dataset}_modeBASE_seed{seed}.pt")
    torch.save({"state_dict": base_model.state_dict(), "model_config": {}}, base_final_path)
    base_summary_path = os.path.join(args.outdir, f"summary_{args.dataset}_modeBASE_seed{seed}.json")

    base_summary = {
        "config": vars(args).copy(),
        "ktr": {"train": tr, "test": te, "norm_proxies": norms},
        "history": history_base,
        "introduce_late_single": True,
        "ktr_activated_epoch": None,
        "time_sec": None,
        "effective_topk": {
            "start": args.topk_start,
            "end": args.topk_end,
            "anneal_epochs": args.topk_anneal_epochs,
        },
        "model_paths": {"init": base_init_path, "final": base_final_path},
        "mode": "BASE",
    }
    if args.plot_metrics:
        plot_path = os.path.join(args.outdir, f"metrics_{args.dataset}_modeBASE_seed{seed}.png")
        plot_history(history_base, plot_path)
        base_summary["plots"] = {"metrics": plot_path}
    with open(base_summary_path, "w") as f:
        json.dump(base_summary, f, indent=2)
    results.insert(0, {"name": "BASE", "summary": base_summary_path, "model_final": base_final_path, "mode": "BASE"})

    suite_path = os.path.join(args.outdir, f"suite_{args.dataset}_seed{seed}.json")
    with open(suite_path, "w") as f:
        json.dump(
            {"seed": seed, "runs": results, "forked": True, "fork_epoch": fork_start, "checkpoint": ckpt_path},
            f,
            indent=2,
        )
    print(f"\nSaved suite JSON to: {suite_path}")


def run_fork_from_checkpoint(args: argparse.Namespace) -> None:
    ckpt = torch.load(args.fork_from_checkpoint, map_location="cpu")

    # Overwrite args with parent config saved in checkpoint so arch/data/schedules match exactly.
    if "args_full" in ckpt:
        apply_args_from_checkpoint(
            args,
            ckpt["args_full"],
            keep={
                # keep fork control flags from CLI
                "fork_from_checkpoint", "fork_mode", "fork_control",
                # keep seed + device from CLI (device is handled by CUDA_VISIBLE_DEVICES)
                "seed", "device",
            },
        )

    seed = args.seed
    set_seed(seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    train_ds, test_ds, input_dim, num_classes = make_dataset(args.root, args.dataset)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    layers = parse_layers(args.ktr_layers)
    baseline_sparsity = ckpt["baseline_sparsity"]
    matched_topk = ckpt["matched_topk"]
    matched_topk_min = min(matched_topk.values()) if matched_topk else args.topk_end

    control = args.fork_control
    mode = args.fork_mode if args.fork_control == "ktr" else None
    if control == "ktr":
        ktr_dict = build_ktr_dict(args, seed, layers, mode)
    else:
        ktr_dict = nn.ModuleDict()

    model = MLP(
        input_dim=input_dim,
        width=args.width,
        depth=args.depth,
        num_classes=num_classes,
        hasher=InputHasher(input_dim=input_dim, bits=args.hash_bits, scale=args.hash_scale, seed=seed + 1234),
        ktr_layers=ktr_dict,
    ).to(device)
    if control == "dropout":
        for li in layers:
            keep_prob = float(baseline_sparsity[li]) / float(args.width)
            keep_prob = max(0.0, min(1.0, keep_prob))
            model.dropout_layers[str(li)] = 1.0 - keep_prob
    load_state_dict_compatible(model, ckpt["model_state"], strict=False, label="fork_checkpoint")
    model.ktr_active = True

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    try:
        opt.load_state_dict(ckpt["opt_state"])
    except Exception as exc:
        print(f"[run_fork_from_checkpoint] Skipping optimizer state load: {exc}")

    if mode and ("D" in mode):
        eff_topk_start = matched_topk_min
        eff_topk_end = matched_topk_min
        eff_anneal = 0
    else:
        eff_topk_start = args.topk_start
        eff_topk_end = args.topk_end
        eff_anneal = args.topk_anneal_epochs

    history = list(ckpt["history_pre"])
    fork_start = ckpt["epoch"] + 1
    history, _, _, _, _ = train(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        dataset=args.dataset,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        log_every=args.log_every,
        topk_start=eff_topk_start,
        topk_end=eff_topk_end,
        topk_anneal_epochs=eff_anneal,
        introduce_late=False,
        cosine_lr=False,
        min_lr=0.0,
        start_epoch=fork_start,
        end_epoch=args.epochs,
        opt=opt,
        scheduler=None,
        history=history,
        stop_at_acc=None,
    )

    k_final = topk_schedule(args.epochs, eff_topk_start, eff_topk_end, eff_anneal)
    tr = eval_model(model, train_loader, device, args.dataset, topk=k_final)
    te = eval_model(model, test_loader, device, args.dataset, topk=k_final)
    norms = model_norm_proxies(model)

    tag = args.fork_mode
    init_path = os.path.join(args.outdir, f"model_init_{args.dataset}_mode{tag}_seed{seed}.pt")
    torch.save({"state_dict": ckpt["model_state"], "model_config": {}}, init_path)
    final_path = os.path.join(args.outdir, f"model_final_{args.dataset}_mode{tag}_seed{seed}.pt")
    torch.save({"state_dict": model.state_dict(), "model_config": {}}, final_path)

    summary = {
        "config": vars(args).copy(),
        "ktr": {"train": tr, "test": te, "norm_proxies": norms},
        "history": history,
        "introduce_late_single": True,
        "ktr_activated_epoch": fork_start,
        "effective_topk": {
            "start": eff_topk_start,
            "end": eff_topk_end,
            "anneal_epochs": eff_anneal,
        },
        "model_paths": {"init": init_path, "final": final_path},
        "mode": tag,
        "control": control,
    }
    if args.plot_metrics:
        plot_path = os.path.join(args.outdir, f"metrics_{args.dataset}_mode{tag}_seed{seed}.png")
        plot_history(history, plot_path)
        summary["plots"] = {"metrics": plot_path}
    if args.routing_stats and control == "ktr":
        routing = {}
        if args.routing_splits in ("train", "both"):
            routing["train"] = compute_routing_stats(
                model=model,
                loader=train_loader,
                device=device,
                dataset=args.dataset,
                topk=k_final,
                layer_indices=layers,
                max_samples=args.routing_max_samples,
                unit_sim=args.routing_unit_sim,
                sim_threshold=args.routing_sim_threshold,
                max_pairs=args.routing_max_pairs,
                seed=seed,
            )
        if args.routing_splits in ("test", "both"):
            routing["test"] = compute_routing_stats(
                model=model,
                loader=test_loader,
                device=device,
                dataset=args.dataset,
                topk=k_final,
                layer_indices=layers,
                max_samples=args.routing_max_samples,
                unit_sim=args.routing_unit_sim,
                sim_threshold=args.routing_sim_threshold,
                max_pairs=args.routing_max_pairs,
                seed=seed + 101,
            )
        summary["routing_stats"] = routing

    summary_path = os.path.join(args.outdir, f"summary_{args.dataset}_mode{tag}_seed{seed}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./0402_late_fork")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0],
                    help="one or more seeds (e.g., --seeds 0 1 2)")
    ap.add_argument("--seed", type=int, default=None,
                    help="(deprecated) single seed; overrides --seeds")

    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--cosine_lr", type=int, default=0, help="1 to use cosine LR annealing")
    ap.add_argument("--min_lr", type=float, default=0.0, help="minimum LR for cosine annealing")

    # KTR config
    ap.add_argument("--ktr_layers", type=str, default="2,5",
                    help="comma-separated hidden layers (1..depth) to apply KTR, e.g. '2,5'")
    ap.add_argument("--block_size", type=int, default=8, help="tournament block size b (width must be divisible by b)")
    ap.add_argument("--use_inverse", type=int, default=1, help="1 to unpermute back after WTA, else 0")

    # top-k schedule (anneal to top-1)
    ap.add_argument("--topk_start", type=int, default=4, help="top-k early training")
    ap.add_argument("--topk_end", type=int, default=1, help="top-k late training (1 => strict WTA)")
    ap.add_argument("--topk_anneal_epochs", type=int, default=120, help="linear anneal duration in epochs")

    # hashing
    ap.add_argument("--hash_bits", type=int, default=22)
    ap.add_argument("--hash_scale", type=float, default=0.9)

    # permutation mode
    ap.add_argument("--perm_mode", type=str, default="affine", choices=["affine", "bank"])
    ap.add_argument("--bank_size", type=int, default=4096)
    ap.add_argument("--key_shift_a", type=int, default=0)
    ap.add_argument("--key_shift_b", type=int, default=20)

    # ablation mode
    ap.add_argument("--mode", type=str, default="AB", choices=["A", "B", "AB", "D", "AD", "BD", "ABD"],
                    help="Ablation mode: "
                         "'AB' = full KTR (keyed permutation + bottleneck), "
                         "'A' = static tournament (bottleneck only, no keyed permutation - fixed blocks), "
                         "'B' = keyed permutation only (topology change without bottleneck). "
                         "Add 'D' suffix for sparsity-matched versions that calibrate topk to match baseline ReLU sparsity: "
                         "'D'/'ABD' = full KTR sparsity-matched, 'AD' = static tournament sparsity-matched, "
                         "'BD' = keyed perm only sparsity-matched")
    ap.add_argument("--trigger_acc", type=float, default=0.99,
                    help="train-acc threshold used for introduce_late / introduce_late_single forking (default 0.99)")
    ap.add_argument("--introduce_late", type=int, default=0,
                    help="1 to train baseline until --trigger_acc, then enable KTR for remaining epochs")
    ap.add_argument("--introduce_late_single", type=int, default=0,
                    help="1 to train BASE until --trigger_acc, then fork and continue AD/BD/ABD/DROP from the checkpoint")
    ap.add_argument("--fork_gpus", type=str, default="",
                    help="comma-separated GPU ids for forked runs (e.g., 0,1,2,3)")
    ap.add_argument("--fork_from_checkpoint", type=str, default="",
                    help="internal: resume forked run from a checkpoint")
    ap.add_argument("--fork_mode", type=str, default="",
                    help="internal: mode tag for forked run (AD/BD/ABD/DROP)")
    ap.add_argument("--fork_control", type=str, default="",
                    help="internal: control type for forked run (ktr/dropout)")

    # baseline
    ap.add_argument("--run_baseline", action="store_true")

    # routing stats (path-kernel proxy + unit clustering)
    ap.add_argument("--routing_stats", type=int, default=1, help="1 to compute routing stats, 0 to skip")
    ap.add_argument("--routing_splits", type=str, default="both", choices=["train", "test", "both"])
    ap.add_argument("--routing_max_samples", type=int, default=2048)
    ap.add_argument("--routing_unit_sim", type=str, default="jaccard", choices=["jaccard"])
    ap.add_argument("--routing_sim_threshold", type=float, default=0.7)
    ap.add_argument("--routing_max_pairs", type=int, default=20000)
    ap.add_argument("--plot_metrics", type=int, default=1, help="1 to save metrics vs epoch plots")

    args = ap.parse_args()

    if args.fork_gpus and not args.introduce_late_single:
        print("== fork_gpus provided: enabling introduce_late_single (forked parallel runs) ==")
        args.introduce_late_single = 1
        args.introduce_late = 0

    if args.fork_from_checkpoint:
        run_fork_from_checkpoint(args)
        return

    if args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = args.seeds

    for seed in seeds:
        print(f"\n== Running seed {seed} ==")
        if args.introduce_late_single:
            run_late_fork_suite(args, seed, seeds)
        elif args.introduce_late:
            run_suite(args, seed, seeds)
        else:
            run_with_seed(args, seed, seeds)


if __name__ == "__main__":
    main()
