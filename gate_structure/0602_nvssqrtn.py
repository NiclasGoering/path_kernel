#!/usr/bin/env python3
"""
SVHN MLP experiment with 3 modes:

1) baseline
   - standard training

2) scale_to_N
   - "equalize" support so low-support (singleton-ish) units get *upweighted*
     and high-support (shared) units get *downweighted*.
   - Implemented by scaling each hidden unit's (row) gradient by ~ (B / k_j),
     where k_j = #active samples in batch for that unit's ReLU gate.
   - This *removes* the natural "support advantage" that would otherwise favor
     shared/coherent features.

3) boost_gap
   - "increase the sqrt(N) vs N gap" by *favoring high-support units*:
     scale row gradients by ~ (k_j / mean_k)^alpha (alpha >= 1).
   - This amplifies shared/coherent features relative to rare/idiosyncratic ones.

Usage examples:
  python train_svhn_mlp.py --mode baseline
  python train_svhn_mlp.py --mode scale_to_N
  python train_svhn_mlp.py --mode boost_gap --alpha 2.0

Notes:
- This is an MLP on raw pixels (3072-dim). It won't match CNN accuracy; that's fine
  for a controlled "gradient scaling" study.
- If you want the boost to be *purely* bigger effective N, increase --batch_size
  and/or use --accum_steps > 1 (gradient accumulation).
"""

import argparse
import math
import os
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T


# ----------------------------
# Reproducibility
# ----------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------
# Model: MLP with stored ReLU gates
# ----------------------------
class MLPWithGates(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: List[int],
        num_classes: int = 10,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_fcs = nn.ModuleList()
        prev = in_dim
        for h in hidden_dims:
            self.hidden_fcs.append(nn.Linear(prev, h))
            prev = h
        self.out_fc = nn.Linear(prev, num_classes)
        self.dropout_p = dropout

        # Will be filled each forward:
        # List of masks (B x hidden_dim) for each hidden layer
        self.gate_masks: List[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.gate_masks = []
        x = x.view(x.size(0), -1)  # flatten
        for fc in self.hidden_fcs:
            z = fc(x)
            mask = (z > 0).to(z.dtype)  # hard ReLU gate (B x H)
            self.gate_masks.append(mask)
            x = F.relu(z)
            if self.dropout_p > 0:
                x = F.dropout(x, p=self.dropout_p, training=self.training)
        logits = self.out_fc(x)
        return logits


# ----------------------------
# Gradient scaling utilities
# ----------------------------
@torch.no_grad()
def apply_gate_gradient_scaling(
    model: MLPWithGates,
    mode: str,
    alpha: float,
    eps: float = 1e-8,
) -> None:
    """
    Scales gradients of each hidden layer's Linear weights/biases row-wise based on gate support.

    mode:
      - "baseline": do nothing
      - "scale_to_N": scale ~ (B / k_j), normalized to mean 1 (removes support advantage)
      - "boost_gap": scale ~ (k_j / mean_k)^alpha, normalized to mean 1 (amplifies support advantage)
    """
    if mode == "baseline":
        return

    assert hasattr(model, "gate_masks") and len(model.gate_masks) == len(model.hidden_fcs)

    for layer_idx, (fc, mask) in enumerate(zip(model.hidden_fcs, model.gate_masks)):
        if fc.weight.grad is None:
            continue

        # mask: (B, H_out) where H_out == fc.out_features
        B = mask.size(0)
        k = mask.sum(dim=0)  # (H_out,) active counts per neuron in this batch
        k = torch.clamp(k, min=1.0)  # avoid divide-by-zero / dead units

        if mode == "scale_to_N":
            # Equalize support: low-support -> larger factor; high-support -> smaller factor
            factors_raw = (B / k)  # (H_out,)
        elif mode == "boost_gap":
            mean_k = k.mean().clamp(min=1.0)
            factors_raw = (k / mean_k).pow(alpha)  # (H_out,)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Normalize so mean factor ~ 1 to avoid trivial LR/step-size changes
        factors = factors_raw / (factors_raw.mean() + eps)  # (H_out,)

        # Apply row-wise scaling: weight.grad shape (H_out, H_in)
        fc.weight.grad.mul_(factors.view(-1, 1))
        if fc.bias is not None and fc.bias.grad is not None:
            fc.bias.grad.mul_(factors)


# ----------------------------
# Data
# ----------------------------
def get_svhn_loaders(batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader, int]:
    # Common SVHN normalization (approx):
    mean = (0.4377, 0.4438, 0.4728)
    std = (0.1980, 0.2010, 0.1970)

    train_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.SVHN(root="./data", split="train", download=True, transform=train_tf)
    test_set = torchvision.datasets.SVHN(root="./data", split="test", download=True, transform=test_tf)

    # SVHN labels: 10 means digit '0'
    # We'll fix labels in the training loop via y = y % 10.

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return train_loader, test_loader, len(train_set)


# ----------------------------
# Train / Eval
# ----------------------------
def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = (y % 10).long().to(device, non_blocking=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction="sum")
        total_loss += loss.item()
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_n += y.numel()
    return total_loss / total_n, total_correct / total_n


def train_one_epoch(
    model: MLPWithGates,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    mode: str,
    alpha: float,
    accum_steps: int,
    grad_clip: float,
) -> Tuple[float, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_correct = 0
    total_n = 0

    for step, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = (y % 10).long().to(device, non_blocking=True)

        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction="mean")
        loss = loss / accum_steps  # for gradient accumulation

        loss.backward()

        # Apply the gate-support-based scaling AFTER backward on this microbatch
        apply_gate_gradient_scaling(model, mode=mode, alpha=alpha)

        if (step + 1) % accum_steps == 0:
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        # stats (use unscaled loss for reporting)
        total_loss += (loss.item() * accum_steps) * x.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_n += y.numel()

    # In case loader length not divisible by accum_steps:
    # (we used drop_last=True for train, so usually fine)
    return total_loss / total_n, total_correct / total_n


# ----------------------------
# Main
# ----------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, default="baseline", choices=["baseline", "scale_to_N", "boost_gap"])
    p.add_argument("--alpha", type=float, default=2.0, help="Only used for boost_gap; higher => stronger support boosting")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--accum_steps", type=int, default=1, help="Gradient accumulation steps (effective batch = batch_size*accum_steps)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adamw"])
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--hidden", type=str, default="1024,512,256", help="Comma-separated hidden dims")
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Mode: {args.mode} | alpha={args.alpha} | batch={args.batch_size} | accum={args.accum_steps}")

    train_loader, test_loader, n_train = get_svhn_loaders(args.batch_size, args.num_workers)
    in_dim = 32 * 32 * 3
    hidden_dims = [int(x.strip()) for x in args.hidden.split(",") if x.strip()]
    model = MLPWithGates(in_dim=in_dim, hidden_dims=hidden_dims, dropout=args.dropout).to(device)

    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            nesterov=True,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    best_test_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            mode=args.mode,
            alpha=args.alpha,
            accum_steps=args.accum_steps,
            grad_clip=args.grad_clip,
        )
        te_loss, te_acc = evaluate(model, test_loader, device)

        best_test_acc = max(best_test_acc, te_acc)
        print(
            f"Epoch {epoch:03d} | "
            f"train loss {tr_loss:.4f} acc {tr_acc*100:.2f}% | "
            f"test loss {te_loss:.4f} acc {te_acc*100:.2f}% | "
            f"best {best_test_acc*100:.2f}%"
        )

    print(f"Done. Best test acc: {best_test_acc*100:.2f}%")


if __name__ == "__main__":
    main()
