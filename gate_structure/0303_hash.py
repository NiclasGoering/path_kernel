#!/usr/bin/env python3
"""
Input-hash → permutation scramble layer, trained end-to-end from epoch 1.

Goal:
  - Achieve ~100% train accuracy but very low test accuracy
  - WITHOUT any per-example idx lookup, WITHOUT using test indices/labels
  - Scramble is an isometry (a permutation of coordinates), so many norm/spectral-norm bound proxies
    barely change vs. a comparable model—yet routing/topology becomes extremely complex.

Key idea:
  - Compute a per-sample key k(x) from a FIXED random projection of the INPUT x (stable; no idx).
  - At one hidden layer ℓ, apply a per-sample permutation P_k to the ReLU activations h:
        h' = P_k h
    where P_k is a bijection on coordinates (operator norm = 1).

Two scramble modes:
  1) affine (default): for width being a power of two, use perm(j) = (a*j + b) mod width with a odd.
     Many possible permutations, no big permutation bank stored.
  2) bank: precompute a bank of random permutations; key picks one. Uses more memory.

Run examples (try these first for dramatic gap):
  SVHN (often gives very low test with enough capacity/epochs):
    python scramble_end2end.py --dataset svhn --width 1024 --depth 6 --layer 3 \
      --epochs 200 --lr 1e-3 --batch_size 512 \
      --hash_bits 20 --hash_scale 0.75 --scramble_mode affine

  MNIST (may need higher capacity / more epochs to push train→1.0):
    python scramble_end2end.py --dataset mnist --width 2048 --depth 6 --layer 3 \
      --epochs 150 --lr 1e-3 --batch_size 512 \
      --hash_bits 22 --hash_scale 0.9 --scramble_mode affine

Notes:
  - If training is slow to reach 1.0, increase width/depth/epochs and/or reduce weight_decay.
  - For the strongest "train=1.0, test≈chance", keep hash_bits high (>=20) and use affine mode.
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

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
    # torchvision SVHN labels are typically 0..9 already, but be safe if 10 denotes '0'
    return (y % 10).long()


# -------------------------
# Input-hash module (fixed random)
# -------------------------
class InputHasher(nn.Module):
    """
    Fixed random projection of the INPUT (flattened) → bits → integer key.

    key(x) = packbits( (x @ R > 0) )  in [0, 2^bits - 1]

    This is stable (doesn't change during training), no idx, no test access.
    """
    def __init__(self, input_dim: int, bits: int, scale: float, seed: int):
        super().__init__()
        assert bits >= 1 and bits <= 62, "bits too large for safe int64 packing"
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)

        R = torch.randn(input_dim, bits, generator=g) * scale
        self.register_buffer("R", R)  # [input_dim, bits] float32

        bitw = (2 ** torch.arange(bits, dtype=torch.long))
        self.register_buffer("bitw", bitw)  # [bits] int64

        self.bits = bits

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        # x_flat: [B, input_dim]
        # bits: [B, bits] in {0,1}
        b = (x_flat @ self.R > 0).to(torch.long)
        key = (b * self.bitw).sum(dim=1)  # [B] int64
        return key


# -------------------------
# Scramble layers (isometries)
# -------------------------
class AffinePermuteScramble(nn.Module):
    """
    Per-sample permutation defined by an affine map on indices mod width.

    Requires width to be a power of two:
        perm(j) = (a * j + b) mod width, with a odd  => bijection on Z_{2^m}

    Derive (a,b) from the input key. No stored permutation bank.
    """
    def __init__(self, width: int, key_shift_a: int = 0, key_shift_b: int = 20):
        super().__init__()
        assert width > 0
        assert (width & (width - 1)) == 0, "AffinePermuteScramble requires width to be power of two"
        self.width = int(width)
        self.mask = int(width - 1)

        # Precompute coordinate indices j = 0..width-1
        self.register_buffer("j", torch.arange(width, dtype=torch.long))

        self.key_shift_a = int(key_shift_a)
        self.key_shift_b = int(key_shift_b)

    @torch.no_grad()
    def forward(self, h: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        # h: [B, width], key: [B] int64
        B, d = h.shape
        assert d == self.width
        key = key.to(torch.long)

        # Derive a and b from key. Ensure a is odd (invertible mod 2^m).
        a = ((key >> self.key_shift_a) | 1) & self.mask     # [B], odd in [1..width-1]
        b = (key >> self.key_shift_b) & self.mask          # [B]

        # perm[b, j] = (a[b]*j + b[b]) mod width
        perm = (self.j.view(1, -1) * a.view(-1, 1) + b.view(-1, 1)) & self.mask  # [B,width]
        out = h.gather(1, perm)
        return out


class PermBankScramble(nn.Module):
    """
    Per-sample permutation chosen from a bank (memory heavier but very flexible).
    Still a pure permutation => isometry.

    key mod bank_size selects which permutation to use.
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
        perms = torch.stack(perms, dim=0)  # [bank_size, width] int64
        self.register_buffer("perms", perms)

    @torch.no_grad()
    def forward(self, h: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        B, d = h.shape
        assert d == self.width
        key = key.to(torch.long) % self.bank_size
        perm = self.perms[key]  # [B,width]
        out = h.gather(1, perm)
        return out


# -------------------------
# Model
# -------------------------
class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        width: int,
        depth: int,
        num_classes: int,
        scramble_layer: int,
        hasher: InputHasher,
        scramble: nn.Module,
    ):
        super().__init__()
        assert depth >= 1
        assert 1 <= scramble_layer <= depth

        self.input_dim = int(input_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.num_classes = int(num_classes)
        self.scramble_layer = int(scramble_layer)

        self.hasher = hasher
        self.scramble = scramble

        fcs = []
        in_dim = input_dim
        for _ in range(depth):
            fcs.append(nn.Linear(in_dim, width))
            in_dim = width
        self.fcs = nn.ModuleList(fcs)
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,H,W] or [B, input_dim]
        x_flat = x.view(x.size(0), -1)
        key = self.hasher(x_flat)  # [B] int64, fixed function of input

        h = x_flat
        for li, fc in enumerate(self.fcs, start=1):
            z = fc(h)
            h = F.relu(z)
            if li == self.scramble_layer:
                h = self.scramble(h, key)
        logits = self.head(h)
        return logits


# -------------------------
# Train / eval
# -------------------------
@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: torch.device, dataset_name: str) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        if dataset_name.lower() == "svhn":
            y = normalize_svhn_labels(y)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction="sum")
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        loss_sum += loss.item()
        total += y.size(0)
    return {"acc": correct / max(1, total), "loss": loss_sum / max(1, total)}


def train(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    dataset_name: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    log_every: int,
):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            if dataset_name.lower() == "svhn":
                y = normalize_svhn_labels(y)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

        if ep % log_every == 0 or ep == 1 or ep == epochs:
            tr = eval_model(model, train_loader, device, dataset_name)
            te = eval_model(model, test_loader, device, dataset_name)
            print(f"[epoch {ep:4d}] train acc {tr['acc']:.4f} loss {tr['loss']:.4f} | "
                  f"test acc {te['acc']:.4f} loss {te['loss']:.4f}")


# -------------------------
# Norm / bound-ish proxies (optional)
# -------------------------
@torch.no_grad()
def power_iteration_spectral_norm(W: torch.Tensor, iters: int = 20) -> float:
    # W: [out,in]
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
    # L2 param norm + product of spectral norms of linear layers (rough proxy)
    l2 = 0.0
    for p in model.parameters():
        l2 += float((p.detach().float() ** 2).sum().item())
    l2 = math.sqrt(l2)

    spec_list = []
    for m in model.modules():
        if isinstance(m, nn.Linear):
            spec_list.append(power_iteration_spectral_norm(m.weight.detach().float(), iters=20))
    prod_spec = 1.0
    for s in spec_list:
        prod_spec *= max(1e-12, s)

    return {
        "param_l2": float(l2),
        "spec_norms_mean": float(np.mean(spec_list)) if spec_list else 0.0,
        "spec_norms_max": float(np.max(spec_list)) if spec_list else 0.0,
        "spec_norms_product": float(prod_spec),
    }


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_scramble_end2end")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--layer", type=int, default=3, help="which hidden layer to scramble (1..depth)")

    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--log_every", type=int, default=5)

    # Input hash
    ap.add_argument("--hash_bits", type=int, default=20, help="number of hash bits (routes ~ 2^bits)")
    ap.add_argument("--hash_scale", type=float, default=0.75, help="scale of random projection")

    # Scramble
    ap.add_argument("--scramble_mode", type=str, default="affine", choices=["affine", "bank"])
    ap.add_argument("--bank_size", type=int, default=4096, help="used only for scramble_mode=bank")
    ap.add_argument("--key_shift_a", type=int, default=0, help="affine mode: shift used to derive 'a' from key")
    ap.add_argument("--key_shift_b", type=int, default=20, help="affine mode: shift used to derive 'b' from key")

    # Baseline comparison
    ap.add_argument("--run_baseline", action="store_true", help="also train a baseline MLP without scramble")

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    # Data
    train_ds, test_ds, input_dim, num_classes = make_dataset(args.root, args.dataset)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Scrambled model
    hasher = InputHasher(input_dim=input_dim, bits=args.hash_bits, scale=args.hash_scale, seed=args.seed + 1234)

    if args.scramble_mode == "affine":
        if (args.width & (args.width - 1)) != 0:
            raise ValueError("affine scramble requires --width to be a power of two (e.g., 512, 1024, 2048)")
        scramble = AffinePermuteScramble(
            width=args.width,
            key_shift_a=args.key_shift_a,
            key_shift_b=args.key_shift_b,
        )
    else:
        scramble = PermBankScramble(width=args.width, bank_size=args.bank_size, seed=args.seed + 4321)

    model = MLP(
        input_dim=input_dim,
        width=args.width,
        depth=args.depth,
        num_classes=num_classes,
        scramble_layer=args.layer,
        hasher=hasher,
        scramble=scramble,
    ).to(device)

    print("== Train SCRAMBLED model end-to-end (scramble active from epoch 1) ==")
    t0 = time.time()
    train(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        dataset_name=args.dataset,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        log_every=args.log_every,
    )
    t1 = time.time()

    scr_train = eval_model(model, train_loader, device, args.dataset)
    scr_test = eval_model(model, test_loader, device, args.dataset)
    scr_norms = model_norm_proxies(model)

    print(f"\n[scrambled final] train acc {scr_train['acc']:.4f} | test acc {scr_test['acc']:.4f}")
    print(f"[scrambled norms] {scr_norms}")
    print(f"[time] {t1 - t0:.1f} sec")

    summary = {
        "config": vars(args),
        "scrambled": {
            "train": scr_train,
            "test": scr_test,
            "norm_proxies": scr_norms,
        },
        "time_sec": float(t1 - t0),
    }

    # Optional baseline
    if args.run_baseline:
        print("\n== Train BASELINE (no scramble) for comparison ==")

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
        t0b = time.time()
        train(
            model=base,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            dataset_name=args.dataset,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            log_every=args.log_every,
        )
        t1b = time.time()

        base_train = eval_model(base, train_loader, device, args.dataset)
        base_test = eval_model(base, test_loader, device, args.dataset)
        base_norms = model_norm_proxies(base)

        print(f"\n[baseline final] train acc {base_train['acc']:.4f} | test acc {base_test['acc']:.4f}")
        print(f"[baseline norms] {base_norms}")
        print(f"[baseline time] {t1b - t0b:.1f} sec")

        summary["baseline"] = {
            "train": base_train,
            "test": base_test,
            "norm_proxies": base_norms,
            "time_sec": float(t1b - t0b),
        }

    outpath = os.path.join(args.outdir, f"summary_{args.dataset}_mode{args.scramble_mode}_seed{args.seed}.json")
    with open(outpath, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary JSON to: {outpath}")


if __name__ == "__main__":
    main()
