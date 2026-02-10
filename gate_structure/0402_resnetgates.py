#!/usr/bin/env python3
"""
ResNet18 CIFAR-10 — Residual-stream Keyed Tournament Routing (KTR) with modes A/B/AB.

Intervention location (ResNet-native):
  BasicBlock:
    out = bn2(conv2(relu(bn1(conv1(x)))))
    identity = downsample(x) or x
    y = relu(out + identity)
    >>> APPLY KTR HERE (default: post_relu)

Modes:
  A  : tournament only (static blocks, no keyed permutation)
  B  : keyed mixing only (per-sample keyed channel permutation + optional sign flip), no tournament
  AB : keyed mixing + tournament in permuted coords (optionally unpermute back)

Keying:
  - key is computed from a fixed random projection of the input image.
  - key_from_det=1 uses a deterministic view for keying while training uses augmented view.

Permutation engines:
  - affine (fast, requires channel count power-of-two; ResNet channels 64/128/256/512 OK)
  - bank  (flexible, high entropy, more memory)

Why residual-stream:
  BN-only interventions are bypassable via skip; post-add hits the true residual stream.

Typical "destroy generalization" try:
  python ktr_resnet18_cifar10_residual.py \
    --targets layer3 layer4 \
    --mode AB --perm_mode bank --use_signflip 1 --use_inverse 0 \
    --apply_point post_relu --score_mode abs_mean \
    --block_size 32 --topk_start 2 --topk_end 1 --topk_anneal_epochs 60 \
    --key_from_det 1 \
    --epochs 200 --lr 0.1 --weight_decay 0 --batch_size 256

Notes:
  - If you want *pure "no bundles but otherwise free"*, run mode B with use_inverse=1 (orthogonal conjugation).
  - If you want maximal test damage, run mode AB with use_inverse=0 and intervene on many blocks.
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


# -------------------------
# Repro / utils
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == y).float().mean().item()


@torch.no_grad()
def set_bn_eval_all(m: nn.Module):
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eval()


# -------------------------
# CIFAR10 dual view (aug for forward, det for key)
# -------------------------
class CIFAR10DualViewWithIndex(Dataset):
    def __init__(
        self,
        root: str,
        train: bool,
        transform_aug,
        transform_key,
        download: bool = True,
        index_offset: int = 0,
    ):
        self.ds = torchvision.datasets.CIFAR10(root=root, train=train, transform=None, download=download)
        self.t_aug = transform_aug
        self.t_key = transform_key
        self.offset = int(index_offset)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, y = self.ds[idx]
        x_aug = self.t_aug(img)
        x_key = self.t_key(img)
        gidx = self.offset + idx
        return x_aug, x_key, y, gidx


# -------------------------
# ResNet18 CIFAR10
# -------------------------
def resnet18_cifar10(num_classes: int = 10) -> nn.Module:
    m = torchvision.models.resnet18(num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


# -------------------------
# Key = fixed random projection hash
# -------------------------
class InputHasher(nn.Module):
    """
    key(x) = packbits( (x @ R > 0) ) in [0, 2^bits-1]
    Fixed R (not learned). No idx. No labels. No test access.
    """
    def __init__(self, input_dim: int, bits: int, scale: float, seed: int):
        super().__init__()
        assert 1 <= bits <= 62, "bits too large for safe int64 packing"
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        R = torch.randn(input_dim, bits, generator=g) * scale
        self.register_buffer("R", R)  # [D,bits]
        self.register_buffer("bitw", (2 ** torch.arange(bits, dtype=torch.long)))
        self.bits = int(bits)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        b = (x_flat @ self.R > 0).to(torch.long)   # [B,bits]
        return (b * self.bitw).sum(dim=1)          # [B]


# -------------------------
# Permuters
# -------------------------
class AffinePermuter(nn.Module):
    """
    perm(j) = (a*j + b) mod width, width power-of-two.
    a is odd => bijection.
    """
    def __init__(self, width: int, salt: int, key_shift_a: int, key_shift_b: int):
        super().__init__()
        assert (width & (width - 1)) == 0, "Affine perm requires width power-of-two"
        self.width = int(width)
        self.mask = int(width - 1)
        self.salt = int(salt)
        self.key_shift_a = int(key_shift_a)
        self.key_shift_b = int(key_shift_b)
        self.register_buffer("j", torch.arange(width, dtype=torch.long))  # [width]

    @torch.no_grad()
    def forward(self, key: torch.Tensor) -> torch.Tensor:
        key = key.to(torch.long) ^ torch.tensor(self.salt, device=key.device, dtype=torch.long)
        a = ((key >> self.key_shift_a) | 1) & self.mask
        b = (key >> self.key_shift_b) & self.mask
        perm = (self.j.view(1, -1) * a.view(-1, 1) + b.view(-1, 1)) & self.mask
        return perm  # [B,width]


class BankPermuter(nn.Module):
    """
    Per-sample permutation from a precomputed bank.
    """
    def __init__(self, width: int, bank_size: int, seed: int):
        super().__init__()
        assert bank_size >= 1
        self.width = int(width)
        self.bank_size = int(bank_size)
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        perms = [torch.randperm(width, generator=g, device="cpu") for _ in range(bank_size)]
        self.register_buffer("perms", torch.stack(perms, dim=0))  # [M,width]

    @torch.no_grad()
    def forward(self, key: torch.Tensor) -> torch.Tensor:
        idx = (key.to(torch.long) % self.bank_size).to(device=self.perms.device)
        return self.perms[idx]  # [B,width]


# -------------------------
# Tournament utilities
# -------------------------
SCORE_MODES = {"relu_mean", "abs_mean", "l2_mean", "relu_max", "abs_max"}

@torch.no_grad()
def score_from_tensor(x: torch.Tensor, score_mode: str) -> torch.Tensor:
    """
    x: [B,C,H,W] (post-add, either pre or post relu depending on apply_point)
    returns scores: [B,C]
    """
    if score_mode == "relu_mean":
        return F.relu(x).to(torch.float32).mean(dim=(2, 3))
    if score_mode == "abs_mean":
        return x.abs().to(torch.float32).mean(dim=(2, 3))
    if score_mode == "l2_mean":
        return (x.to(torch.float32).pow(2).mean(dim=(2, 3)).clamp_min(1e-12)).sqrt()
    if score_mode == "relu_max":
        return F.relu(x).to(torch.float32).amax(dim=(2, 3))
    if score_mode == "abs_max":
        return x.abs().to(torch.float32).amax(dim=(2, 3))
    raise ValueError(f"Unknown score_mode={score_mode}")


@torch.no_grad()
def block_topk_mask_scores(scores: torch.Tensor, block_size: int, topk: int) -> torch.Tensor:
    """
    scores: [B,C] -> mask [B,C] bool, within each contiguous block keep topk.
    """
    B, C = scores.shape
    assert C % block_size == 0, f"C={C} must be divisible by block_size={block_size}"
    nb = C // block_size
    k = int(max(1, min(topk, block_size)))
    sb = scores.view(B, nb, block_size)
    _, idx = torch.topk(sb, k=k, dim=2, largest=True, sorted=False)
    mask = torch.zeros_like(sb, dtype=torch.bool)
    mask.scatter_(2, idx, True)
    return mask.view(B, C)


# -------------------------
# Keyed sign flip (orthogonal diagonal)
# -------------------------
@torch.no_grad()
def keyed_signs(key: torch.Tensor, C: int, salt: int, device: torch.device) -> torch.Tensor:
    """
    Produce per-sample Rademacher signs s in {+1,-1} shaped [B,C],
    deterministically from key and channel index.
    """
    key = key.to(torch.long)
    j = torch.arange(C, device=device, dtype=torch.long).view(1, C)
    # Mix key with channel index and salt using 64-bit arithmetic.
    # Construct constants by building from high and low 32-bit parts to avoid overflow
    # const1 = 0x9E3779B97F4A7C15
    const1_high = torch.tensor(0x9E3779B9, device=device, dtype=torch.long)
    const1_low = torch.tensor(0x7F4A7C15, device=device, dtype=torch.long)
    const1 = (const1_high << 32) | const1_low
    # const2 = 0xBF58476D1CE4E5B9
    const2_high = torch.tensor(0xBF58476D, device=device, dtype=torch.long)
    const2_low = torch.tensor(0x1CE4E5B9, device=device, dtype=torch.long)
    const2 = (const2_high << 32) | const2_low
    # const3 = 0x94D049BB133111EB
    const3_high = torch.tensor(0x94D049BB, device=device, dtype=torch.long)
    const3_low = torch.tensor(0x133111EB, device=device, dtype=torch.long)
    const3 = (const3_high << 32) | const3_low
    # Do salt * const1
    salt_tensor = torch.tensor(salt, device=device, dtype=torch.long)
    x = (key.view(-1, 1) + (salt_tensor * const1)) ^ (j * const2)
    x = (x ^ (x >> 30)) * const3
    bit = (x >> 63) & 1  # [B,C] in {0,1}
    s = 1 - 2 * bit      # {+1,-1}
    return s.to(torch.float32)


# -------------------------
# Shared key context (so blocks can read current batch key)
# -------------------------
@dataclass
class KeyContext:
    key: Optional[torch.Tensor] = None  # [B] long


# -------------------------
# KTR wrapper for a BasicBlock at residual stream
# -------------------------
VALID_MODES = {"A", "B", "AB"}
APPLY_POINTS = {"pre_relu", "post_relu"}

class KTRBasicBlock(nn.Module):
    """
    Wraps a torchvision.models.resnet.BasicBlock and applies KTR on the residual stream
    at the add (pre/post relu).
    """
    def __init__(
        self,
        block: nn.Module,
        key_ctx: KeyContext,
        mode: str,
        permuter: Optional[nn.Module],
        use_inverse: bool,
        use_signflip: bool,
        sign_salt: int,
        block_size: int,
        score_mode: str,
        apply_point: str,
    ):
        super().__init__()
        self.block = block
        self.key_ctx = key_ctx

        assert mode in VALID_MODES
        assert apply_point in APPLY_POINTS
        assert score_mode in SCORE_MODES
        self.mode = mode
        self.permuter = permuter
        self.use_inverse = bool(use_inverse)
        self.use_signflip = bool(use_signflip)
        self.sign_salt = int(sign_salt)

        self.block_size = int(block_size)
        self.score_mode = score_mode
        self.apply_point = apply_point

        # This is set each epoch by outer wrapper
        self.current_topk_block = 1
        self.ktr_active = True

        # C inferred from bn2
        self.C = int(getattr(self.block.bn2, "num_features"))

        if self.mode in ("A", "AB"):
            if self.C % self.block_size != 0:
                raise ValueError(f"KTR tournament requires C divisible by block_size: C={self.C}, block_size={self.block_size}")

        # buffer for inverse building
        self.register_buffer("_j", torch.arange(self.C, dtype=torch.long))

    def set_topk_block(self, k: int):
        self.current_topk_block = int(max(1, k))

    def set_active(self, active: bool):
        self.ktr_active = bool(active)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Replicate torchvision BasicBlock forward to insert intervention at add.
        identity = x

        out = self.block.conv1(x)
        out = self.block.bn1(out)
        out = self.block.relu(out)

        out = self.block.conv2(out)
        out = self.block.bn2(out)

        if self.block.downsample is not None:
            identity = self.block.downsample(x)

        # residual add point
        y = out + identity

        if self.apply_point == "post_relu":
            y = self.block.relu(y)

        # ---- KTR on y ----
        if self.ktr_active and (self.mode != ""):
            key = self.key_ctx.key
            assert key is not None, "KeyContext.key not set"

            B, C, H, W = y.shape
            assert C == self.C

            # Optional keyed permutation (mode B / AB)
            perm = None
            inv = None

            y_work = y
            if self.mode in ("B", "AB"):
                assert self.permuter is not None
                perm = self.permuter(key)  # [B,C] (CPU buffer -> moved via gather OK)
                perm = perm.to(device=y.device, non_blocking=True).long()
                y_work = torch.take_along_dim(y_work, perm.view(B, C, 1, 1).expand(B, C, H, W), dim=1)

                if self.use_signflip:
                    s = keyed_signs(key.to(y.device), C=C, salt=self.sign_salt, device=y.device)  # [B,C]
                    y_work = y_work * s.view(B, C, 1, 1).to(dtype=y_work.dtype)

            # Tournament bottleneck (mode A / AB)
            if self.mode in ("A", "AB"):
                scores = score_from_tensor(y_work, self.score_mode)  # [B,C]
                mask = block_topk_mask_scores(scores, self.block_size, self.current_topk_block)  # [B,C]
                y_work = y_work * mask.to(dtype=y_work.dtype).view(B, C, 1, 1)

            # Optional inverse to restore coordinate identity (conjugation)
            if (perm is not None) and self.use_inverse:
                inv = torch.empty_like(perm)
                inv.scatter_(1, perm, self._j.view(1, -1).expand(B, -1))
                y_work = torch.take_along_dim(y_work, inv.view(B, C, 1, 1).expand(B, C, H, W), dim=1)

            y = y_work

        if self.apply_point == "pre_relu":
            y = self.block.relu(y)

        return y


# -------------------------
# Top-level wrapper: computes key once, sets into KeyContext, runs base model
# -------------------------
class KTRResNet(nn.Module):
    def __init__(self, base: nn.Module, hasher: InputHasher, key_from_det: bool):
        super().__init__()
        self.base = base
        self.hasher = hasher
        self.key_from_det = bool(key_from_det)
        self.key_ctx = KeyContext(key=None)
        self._ktr_blocks: List[KTRBasicBlock] = []

    def register_ktr_block(self, b: KTRBasicBlock):
        self._ktr_blocks.append(b)

    def set_topk_block(self, k: int):
        for b in self._ktr_blocks:
            b.set_topk_block(k)

    def set_active(self, active: bool):
        for b in self._ktr_blocks:
            b.set_active(active)

    def forward(self, x_aug: torch.Tensor, x_key: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.no_grad():
            xk = x_aug if (x_key is None or not self.key_from_det) else x_key
            key = self.hasher(xk.view(xk.size(0), -1))
            self.key_ctx.key = key
        return self.base(x_aug)


# -------------------------
# Target selection + wrapping
# -------------------------
def parse_targets(targets: List[str], model: nn.Module) -> List[Tuple[str, int]]:
    """
    targets examples:
      ["layer3", "layer4"] -> all blocks in layer3 and layer4
      ["layer3.0", "layer4.1"] -> specific blocks
      ["all"] -> layer1..layer4 all blocks
    Returns list of (layer_name, block_idx)
    """
    if len(targets) == 1 and targets[0].lower() == "all":
        targets = ["layer1", "layer2", "layer3", "layer4"]

    out = []
    for t in targets:
        t = t.strip()
        if not t:
            continue
        parts = t.split(".")
        if len(parts) == 1:
            layer = parts[0]
            if not hasattr(model, layer):
                raise ValueError(f"Unknown target layer: {layer}")
            seq = getattr(model, layer)
            if not isinstance(seq, nn.Sequential):
                raise ValueError(f"Target {layer} is not a Sequential")
            for i in range(len(seq)):
                out.append((layer, i))
        elif len(parts) == 2:
            layer, bi = parts[0], int(parts[1])
            if not hasattr(model, layer):
                raise ValueError(f"Unknown target layer: {layer}")
            seq = getattr(model, layer)
            if not isinstance(seq, nn.Sequential):
                raise ValueError(f"Target {layer} is not a Sequential")
            if not (0 <= bi < len(seq)):
                raise ValueError(f"Block index out of range: {t}")
            out.append((layer, bi))
        else:
            raise ValueError(f"Bad target format: {t}")
    # dedupe preserving order
    seen = set()
    uniq = []
    for li in out:
        if li not in seen:
            seen.add(li)
            uniq.append(li)
    return uniq


def wrap_resnet_blocks_with_ktr(
    ktr_model: KTRResNet,
    targets: List[Tuple[str, int]],
    mode: str,
    perm_mode: str,
    bank_size: int,
    key_shift_a: int,
    key_shift_b: int,
    seed: int,
    use_inverse: bool,
    use_signflip: bool,
    block_size: int,
    score_mode: str,
    apply_point: str,
):
    base = ktr_model.base
    assert hasattr(base, "layer1") and hasattr(base, "layer2") and hasattr(base, "layer3") and hasattr(base, "layer4")

    # Create per-block permuters (width = C at that block)
    for idx, (layer, bi) in enumerate(targets):
        seq: nn.Sequential = getattr(base, layer)
        block = seq[bi]

        # ResNet18 uses BasicBlock
        if not isinstance(block, torchvision.models.resnet.BasicBlock):
            raise TypeError(f"Expected BasicBlock at {layer}.{bi}, found {type(block)}")

        C = int(block.bn2.num_features)

        permuter = None
        if mode in ("B", "AB"):
            if perm_mode == "affine":
                if (C & (C - 1)) != 0:
                    raise ValueError(f"Affine perm requires power-of-two C; got C={C} at {layer}.{bi}")
                salt = (seed + 10007 * (idx + 1)) & 0x7FFFFFFF
                permuter = AffinePermuter(
                    width=C,
                    salt=salt,
                    key_shift_a=key_shift_a + 3 * (idx + 1),
                    key_shift_b=key_shift_b + 5 * (idx + 1),
                )
            elif perm_mode == "bank":
                permuter = BankPermuter(width=C, bank_size=bank_size, seed=seed + 5000 + 97 * (idx + 1))
            else:
                raise ValueError("perm_mode must be 'affine' or 'bank'")

        # sign salt per block
        sign_salt = (seed + 1315423911 * (idx + 1)) & 0x7FFFFFFF

        wrapped = KTRBasicBlock(
            block=block,
            key_ctx=ktr_model.key_ctx,
            mode=mode,
            permuter=permuter,
            use_inverse=use_inverse,
            use_signflip=use_signflip,
            sign_salt=sign_salt,
            block_size=block_size,
            score_mode=score_mode,
            apply_point=apply_point,
        )

        # Register permuter as submodule so it moves with device and saves state
        # (wrapped already holds permuter reference; but ensure it's a submodule)
        if permuter is not None:
            wrapped.add_module("permuter", permuter)

        seq[bi] = wrapped
        ktr_model.register_ktr_block(wrapped)


# -------------------------
# Train / eval
# -------------------------
@torch.no_grad()
def eval_model(model: KTRResNet, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x_aug, x_key, y, _idx in loader:
        x_aug = x_aug.to(device, non_blocking=True)
        x_key = x_key.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x_aug, x_key=x_key)
        loss = F.cross_entropy(logits, y, reduction="mean")
        bs = y.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy_from_logits(logits, y) * bs
        n += bs
    return {"loss": total_loss / max(1, n), "acc": total_acc / max(1, n)}


def topk_schedule(ep: int, topk_start: int, topk_end: int, anneal_epochs: int) -> int:
    if anneal_epochs <= 0 or topk_start == topk_end:
        return int(topk_end)
    t = min(1.0, max(0.0, ep / float(anneal_epochs)))
    k = (1 - t) * topk_start + t * topk_end
    return int(max(1, round(k)))


def train(
    model: KTRResNet,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    momentum: float,
    log_every: int,
    topk_start: int,
    topk_end: int,
    topk_anneal_epochs: int,
    cosine_lr: bool,
    min_lr: float,
    bn_eval_all: bool,
) -> List[Dict[str, object]]:
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=min_lr) if cosine_lr else None

    history = []
    for ep in range(1, epochs + 1):
        model.train()
        if bn_eval_all:
            set_bn_eval_all(model.base)

        k_ep = topk_schedule(ep, topk_start, topk_end, topk_anneal_epochs)
        model.set_topk_block(k_ep)

        t0 = time.time()
        for x_aug, x_key, y, _idx in train_loader:
            x_aug = x_aug.to(device, non_blocking=True)
            x_key = x_key.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits = model(x_aug, x_key=x_key)
            loss = F.cross_entropy(logits, y, reduction="mean")
            loss.backward()
            opt.step()

        if sched is not None:
            sched.step()

        tr = eval_model(model, train_eval_loader, device)
        te = eval_model(model, test_loader, device)
        lr_ep = float(opt.param_groups[0]["lr"])
        dt = time.time() - t0

        history.append({"epoch": ep, "topk_block": int(k_ep), "lr": lr_ep, "train_det": tr, "test": te, "time_sec": dt})
        if ep % log_every == 0 or ep == 1 or ep == epochs:
            print(f"[ep {ep:03d}/{epochs}] topk_block={k_ep} lr={lr_ep:.3e} | "
                  f"train(det) acc {tr['acc']:.4f} loss {tr['loss']:.4f} | "
                  f"test acc {te['acc']:.4f} loss {te['loss']:.4f} | time {dt:.1f}s")
    return history


def plot_history(history: List[Dict[str, object]], outpath: str) -> None:
    if plt is None or not history:
        return
    epochs = [h["epoch"] for h in history]
    topk = [h["topk_block"] for h in history]
    tr_acc = [h["train_det"]["acc"] for h in history]
    te_acc = [h["test"]["acc"] for h in history]
    tr_loss = [h["train_det"]["loss"] for h in history]
    te_loss = [h["test"]["loss"] for h in history]
    lrs = [h["lr"] for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(epochs, tr_acc, label="train(det)")
    axes[0, 0].plot(epochs, te_acc, label="test")
    axes[0, 0].set_title("Accuracy"); axes[0, 0].legend()

    axes[0, 1].plot(epochs, tr_loss, label="train(det)")
    axes[0, 1].plot(epochs, te_loss, label="test")
    axes[0, 1].set_title("Loss"); axes[0, 1].legend()

    axes[1, 0].plot(epochs, topk, label="topk_block")
    axes[1, 0].set_title("Top-k per block"); axes[1, 0].legend()

    axes[1, 1].plot(epochs, lrs, label="lr")
    axes[1, 1].set_title("LR"); axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_ktr_resnet18_cifar10_residual")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    # training
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--cosine_lr", type=int, default=1)
    ap.add_argument("--min_lr", type=float, default=0.0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--bn_eval_all", type=int, default=0)

    # targets
    ap.add_argument("--targets", type=str, nargs="+", default=["layer3", "layer4"],
                    help="Which blocks to intervene on: e.g. layer3 layer4 | layer3.0 layer4.1 | all")

    # KTR core
    ap.add_argument("--mode", type=str, default="AB", choices=["A", "B", "AB"])
    ap.add_argument("--apply_point", type=str, default="post_relu", choices=["pre_relu", "post_relu"])
    ap.add_argument("--score_mode", type=str, default="abs_mean", choices=sorted(SCORE_MODES))
    ap.add_argument("--block_size", type=int, default=32, help="channel block size for tournament (A/AB)")
    ap.add_argument("--topk_start", type=int, default=2)
    ap.add_argument("--topk_end", type=int, default=1)
    ap.add_argument("--topk_anneal_epochs", type=int, default=60)

    # permutation / mixing (B / AB)
    ap.add_argument("--perm_mode", type=str, default="bank", choices=["affine", "bank"])
    ap.add_argument("--bank_size", type=int, default=4096)
    ap.add_argument("--key_shift_a", type=int, default=0)
    ap.add_argument("--key_shift_b", type=int, default=8)  # lower default avoids b=0
    ap.add_argument("--use_inverse", type=int, default=0, help="1 to unpermute back (conjugation)")
    ap.add_argument("--use_signflip", type=int, default=1, help="1 to apply keyed ±1 sign flip in permuted coords")

    # hashing / keying
    ap.add_argument("--hash_bits", type=int, default=22)
    ap.add_argument("--hash_scale", type=float, default=0.9)
    ap.add_argument("--key_from_det", type=int, default=1,
                    help="1: compute key from deterministic view while training uses augmented view")

    # outputs
    ap.add_argument("--save_models", type=int, default=1)
    ap.add_argument("--plot_metrics", type=int, default=1)

    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.outdir)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print("Device:", device)

    # Transforms
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    tf_train = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    tf_det = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    # Dual-view datasets
    train_ds = CIFAR10DualViewWithIndex(args.root, train=True, transform_aug=tf_train, transform_key=tf_det, index_offset=0)
    n_train = len(train_ds)
    test_ds  = CIFAR10DualViewWithIndex(args.root, train=False, transform_aug=tf_det, transform_key=tf_det, index_offset=n_train)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=False)

    train_eval_loader = DataLoader(
        CIFAR10DualViewWithIndex(args.root, train=True, transform_aug=tf_det, transform_key=tf_det, index_offset=0),
        batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=False
    )
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True, drop_last=False)

    # Base model + hasher + wrapper
    base = resnet18_cifar10(num_classes=10)
    hasher = InputHasher(input_dim=3 * 32 * 32, bits=args.hash_bits, scale=args.hash_scale, seed=args.seed + 1234)
    model = KTRResNet(base=base, hasher=hasher, key_from_det=bool(args.key_from_det)).to(device)

    # Wrap specified blocks
    targets = parse_targets(args.targets, model.base)
    wrap_resnet_blocks_with_ktr(
        ktr_model=model,
        targets=targets,
        mode=args.mode,
        perm_mode=args.perm_mode,
        bank_size=args.bank_size,
        key_shift_a=args.key_shift_a,
        key_shift_b=args.key_shift_b,
        seed=args.seed,
        use_inverse=bool(args.use_inverse),
        use_signflip=bool(args.use_signflip),
        block_size=args.block_size,
        score_mode=args.score_mode,
        apply_point=args.apply_point,
    )

    if args.save_models:
        init_path = os.path.join(args.outdir, f"model_init_seed{args.seed}.pt")
        torch.save({"state_dict": model.state_dict(), "config": vars(args)}, init_path)
        print("Saved initial model:", init_path)

    print("\n== Train ResNet18 CIFAR-10 with residual-stream KTR active from epoch 1 ==")
    print(f"  targets={args.targets} -> {len(targets)} blocks wrapped (e.g. {targets[:4]}{'...' if len(targets)>4 else ''})")
    print(f"  mode={args.mode} apply_point={args.apply_point} score_mode={args.score_mode}")
    print(f"  perm_mode={args.perm_mode} use_signflip={bool(args.use_signflip)} use_inverse={bool(args.use_inverse)}")
    print(f"  tournament: block_size={args.block_size} topk {args.topk_start}->{args.topk_end} over {args.topk_anneal_epochs} epochs")
    print(f"  key_from_det={bool(args.key_from_det)}")

    t0 = time.time()
    history = train(
        model=model,
        train_loader=train_loader,
        train_eval_loader=train_eval_loader,
        test_loader=test_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        log_every=args.log_every,
        topk_start=args.topk_start,
        topk_end=args.topk_end,
        topk_anneal_epochs=args.topk_anneal_epochs,
        cosine_lr=bool(args.cosine_lr),
        min_lr=float(args.min_lr),
        bn_eval_all=bool(args.bn_eval_all),
    )
    t1 = time.time()

    k_final = topk_schedule(args.epochs, args.topk_start, args.topk_end, args.topk_anneal_epochs)
    model.set_topk_block(k_final)
    tr = eval_model(model, train_eval_loader, device)
    te = eval_model(model, test_loader, device)
    print(f"\n[final] topk_block={k_final} train(det) acc {tr['acc']:.4f} | test acc {te['acc']:.4f}")
    print(f"[time] {t1 - t0:.1f} sec")

    if args.save_models:
        final_path = os.path.join(args.outdir, f"model_final_seed{args.seed}.pt")
        torch.save({"state_dict": model.state_dict(), "config": vars(args)}, final_path)
        print("Saved final model:", final_path)

    summary = {"config": vars(args), "time_sec": float(t1 - t0), "history": history, "final": {"train_det": tr, "test": te}}
    out_json = os.path.join(args.outdir, f"summary_seed{args.seed}.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved summary:", out_json)

    if args.plot_metrics and plt is not None:
        plot_path = os.path.join(args.outdir, f"metrics_seed{args.seed}.png")
        plot_history(history, plot_path)
        print("Saved plot:", plot_path)


if __name__ == "__main__":
    main()
