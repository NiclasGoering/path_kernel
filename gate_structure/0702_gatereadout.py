#!/usr/bin/env python3
"""
gate_vs_weight_probes.py

Trains a standard ReLU FFNN (MLP) and, whenever train accuracy crosses
10%, 20%, ..., 100% (first time), it fits fast *ridge probes* on:

  1) Gates-only features: g(x) = concat_{layers} 1[z_l(x) > 0]
  2) Penultimate activations: h_L(x) (post-ReLU at last hidden layer)
  3) "Weights-only (no gates)" control: penultimate features of the SAME weights
     but with ReLUs removed (pure linear network), i.e. h_l = W_l h_{l-1} + b_l.
     This is a strong control: it uses weights but destroys gating/partitioning.

All probes are trained by streaming accumulation of X^T X and X^T Y on GPU,
then solving a (D x D) linear system (Cholesky). No feature matrices stored.

Outputs a single JSON with baseline + probe accuracies per threshold.

Designed to be fast on an H100:
  - large batches + pinned memory
  - optional bf16 autocast
  - streaming ridge accumulation on GPU

Example:
  python gate_vs_weight_probes.py --dataset svhn --device cuda --width 1024 --depth 5 \
    --epochs 600 --batch_size 1024 --lr 0.01 --wd 5e-4 --amp_dtype bf16 \
    --outdir runs/gate_weight_probes_svhn --probe_train_max 20000 --probe_test_max 20000
"""

import os
import json
import time
import math
import random
import argparse
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import torchvision
import torchvision.transforms as T


# -----------------------------
# Utils
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(obj: dict, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


@torch.no_grad()
def confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int) -> torch.Tensor:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for t, p in zip(y_true.view(-1), y_pred.view(-1)):
        cm[int(t), int(p)] += 1
    return cm


def one_hot(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(y.long(), num_classes=num_classes).float()


# -----------------------------
# Dataset
# -----------------------------
class IndexedDataset(Dataset):
    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        return x, int(y), idx


def get_dataset(name: str, root: str, train: bool, download: bool = True):
    name = name.lower()
    if name == "mnist":
        tfm = T.Compose([T.ToTensor()])
        ds = torchvision.datasets.MNIST(root=root, train=train, transform=tfm, download=download)
        in_dim = 28 * 28
        num_classes = 10
    elif name == "fashionmnist":
        tfm = T.Compose([T.ToTensor()])
        ds = torchvision.datasets.FashionMNIST(root=root, train=train, transform=tfm, download=download)
        in_dim = 28 * 28
        num_classes = 10
    elif name == "cifar10":
        tfm = T.Compose([T.ToTensor()])
        ds = torchvision.datasets.CIFAR10(root=root, train=train, transform=tfm, download=download)
        in_dim = 32 * 32 * 3
        num_classes = 10
    elif name == "svhn":
        tfm = T.Compose([T.ToTensor()])
        split = "train" if train else "test"
        ds = torchvision.datasets.SVHN(root=root, split=split, transform=tfm, download=download)
        # torchvision SVHN returns labels 0..9 in recent versions; keep safe:
        num_classes = 10
        in_dim = 32 * 32 * 3
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return ds, in_dim, num_classes


# -----------------------------
# Model
# -----------------------------
class MLP(nn.Module):
    """
    depth = number of hidden layers (>=1)
    widths are constant across hidden layers
    """
    def __init__(self, in_dim: int, width: int, depth: int, num_classes: int):
        super().__init__()
        assert depth >= 1
        dims = [in_dim] + [width] * depth + [num_classes]
        self.depth = depth
        self.width = width
        self.num_classes = num_classes
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i+1]) for i in range(len(dims)-1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = x
        for li in range(self.depth):
            h = F.relu(self.layers[li](h))
        logits = self.layers[self.depth](h)
        return logits

    def forward_with_preacts(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """
        Returns:
          logits: [B,C]
          preacts: list length depth, each [B,width] (z_l)
          penult: [B,width] last hidden activation (post-ReLU)
        """
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        preacts = []
        h = x
        for li in range(self.depth):
            z = self.layers[li](h)
            preacts.append(z)
            h = F.relu(z)
        penult = h
        logits = self.layers[self.depth](penult)
        return logits, preacts, penult

    def forward_linear_no_relu_penult(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pure linear network using same weights: h_l = W_l h_{l-1}+b_l (no ReLU).
        Returns penultimate feature [B,width] at depth-th hidden layer.
        """
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = x
        for li in range(self.depth):
            h = self.layers[li](h)  # no ReLU
        return h  # [B,width]


# -----------------------------
# Eval baseline model
# -----------------------------
@torch.no_grad()
def eval_model_acc(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_items: int = 0,
    amp_dtype: str = "bf16",
) -> float:
    model.eval()
    correct = 0
    total = 0

    use_amp = (device.type == "cuda") and (amp_dtype in ("bf16", "fp16"))
    amp_torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = torch.tensor(y, device=device, dtype=torch.long)

        with torch.autocast(device_type="cuda", dtype=amp_torch_dtype, enabled=use_amp):
            logits = model(x)

        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()

        if max_items > 0 and total >= max_items:
            break

    return correct / max(1, total)

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# -------------------------
# Result container (adapt to your existing one if you already have it)
# -------------------------
@dataclass
class RidgeProbeResult:
    feature_mode: str
    ridge_lambda: float
    W_shape: Tuple[int, int]
    train_acc: float
    test_acc: float
    cm_train: Optional[torch.Tensor] = None
    cm_test: Optional[torch.Tensor] = None


# -------------------------
# AMP dtype helper
# -------------------------
def _parse_amp_dtype(amp_dtype: str) -> Optional[torch.dtype]:
    s = (amp_dtype or "").lower()
    if s in ["bf16", "bfloat16"]:
        return torch.bfloat16
    if s in ["fp16", "float16"]:
        return torch.float16
    if s in ["fp32", "float32", "none", "off", "no"]:
        return None
    raise ValueError(f"Unknown amp_dtype={amp_dtype}. Use bf16/fp16/fp32.")


# -------------------------
# Feature extraction
# Uses MLP.forward_with_preacts and derives gates from preactivations.
# -------------------------
@torch.no_grad()
def _extract_features(model, x: torch.Tensor, feature_mode: str) -> torch.Tensor:
    mode = feature_mode.lower()
    if not hasattr(model, "forward_with_preacts"):
        raise RuntimeError("Model must implement forward_with_preacts(x) -> (logits, preacts, penult).")

    _, preacts, _ = model.forward_with_preacts(x)
    gates = [z > 0 for z in preacts]

    if mode == "gates":
        # concat binary masks across all hidden layers: [B, depth*width]
        g = torch.cat([g.float() for g in gates], dim=1)
        return g

    # penultimate layer features
    zL = preacts[-1]           # [B,width] pre-activation at last hidden layer
    hL = F.relu(zL)            # [B,width] post-activation (standard penult)

    if mode == "penult":
        return hL

    if mode == "linear_penult":
        return zL

    raise ValueError(f"Unknown feature_mode={feature_mode}. Use gates/penult/linear_penult.")


# -------------------------
# Confusion matrix
# -------------------------
@torch.no_grad()
def _confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int) -> torch.Tensor:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for t, p in zip(y_true.view(-1), y_pred.view(-1)):
        cm[int(t), int(p)] += 1
    return cm


# -------------------------
# Robust streaming ridge solve that returns (W, b)
# -------------------------
@torch.no_grad()
def fit_ridge_probe_streaming(
    model,
    train_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    ridge_lambda: float,
    train_max_items: int,
    amp_dtype: str = "bf16",
    # Stability knobs:
    ridge_lambda_bias: Optional[float] = None,
    accum_dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Solves ridge regression to one-hot targets:
        min_{W,b} ||XW + b - Y||^2 + λ||W||^2 + λ_b ||b||^2

    Returns:
        W: [D, C], b: [C]
    """
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    use_autocast = (amp is not None) and (device.type == "cuda")

    # Choose a small but nonzero bias ridge to keep SPD
    if ridge_lambda_bias is None:
        ridge_lambda_bias = max(float(ridge_lambda) * 1e-3, 1e-6)

    # 1) Determine feature dimension D using one batch
    first_batch = next(iter(train_loader))
    if len(first_batch) == 3:
        x0, y0, _ = first_batch
    else:
        x0, y0 = first_batch
    x0 = x0.to(device, non_blocking=True)

    with torch.autocast(device_type="cuda", dtype=amp) if use_autocast else torch.no_grad():
        X0 = _extract_features(model, x0, feature_mode)
    if X0.dim() > 2:
        X0 = X0.view(X0.size(0), -1)
    D = int(X0.size(1))
    C = int(num_classes)

    # 2) Accumulate normal equations for augmented X (bias)
    # X_aug = [X, 1]
    Daug = D + 1
    A = torch.zeros((Daug, Daug), device=device, dtype=accum_dtype)
    B = torch.zeros((Daug, C), device=device, dtype=accum_dtype)

    # Add ridge to diagonal (weights + bias)
    A.diagonal().add_(torch.tensor([ridge_lambda] * D + [ridge_lambda_bias], device=device, dtype=accum_dtype))

    seen = 0
    for batch in train_loader:
        if len(batch) == 3:
            x, y, _ = batch
        else:
            x, y = batch

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long()  # avoids torch.tensor(tensor) warning

        with torch.autocast(device_type="cuda", dtype=amp) if use_autocast else torch.no_grad():
            X = _extract_features(model, x, feature_mode)

        if X.dim() > 2:
            X = X.view(X.size(0), -1)

        # truncate if we exceed train_max_items
        if train_max_items is not None and train_max_items > 0:
            if seen >= train_max_items:
                break
            take = min(X.size(0), train_max_items - seen)
            X = X[:take]
            y = y[:take]

        X = X.to(accum_dtype)
        ones = torch.ones((X.size(0), 1), device=device, dtype=accum_dtype)
        Xaug = torch.cat([X, ones], dim=1)  # [B, D+1]

        Y = F.one_hot(y, num_classes=C).to(accum_dtype)  # [B, C]

        A.add_(Xaug.transpose(0, 1) @ Xaug)
        B.add_(Xaug.transpose(0, 1) @ Y)

        seen += X.size(0)
        if train_max_items is not None and train_max_items > 0 and seen >= train_max_items:
            break

    # Symmetrize A to remove numerical asymmetry
    A = 0.5 * (A + A.transpose(0, 1))

    # 3) Solve A Waug = B with Cholesky + jitter fallback
    I = torch.eye(Daug, device=device, dtype=accum_dtype)
    jitters = [0.0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]

    Waug = None
    last_err = None
    for j in jitters:
        try:
            L = torch.linalg.cholesky(A + j * I)
            Waug = torch.cholesky_solve(B, L)  # [D+1, C]
            break
        except RuntimeError as e:
            last_err = e

    if Waug is None:
        # robust fallback (slower)
        Waug = torch.linalg.lstsq(A, B).solution
        if Waug is None:
            raise RuntimeError(f"Ridge solve failed; last Cholesky error: {last_err}")

    W = Waug[:D, :].to(torch.float32).contiguous()
    b = Waug[D, :].to(torch.float32).contiguous()
    return W, b


# -------------------------
# Probe evaluation (reuses the learned W,b)
# -------------------------
@torch.no_grad()
def eval_ridge_probe(
    model,
    loader: DataLoader,
    W: torch.Tensor,
    b: torch.Tensor,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    max_items: int,
    amp_dtype: str = "bf16",
    save_confusion: bool = False,
):
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    use_autocast = (amp is not None) and (device.type == "cuda")

    W = W.to(device)
    b = b.to(device)

    correct = 0
    total = 0
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64) if save_confusion else None

    for batch in loader:
        if len(batch) == 3:
            x, y, _ = batch
        else:
            x, y = batch

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long()

        with torch.autocast(device_type="cuda", dtype=amp) if use_autocast else torch.no_grad():
            X = _extract_features(model, x, feature_mode)

        if X.dim() > 2:
            X = X.view(X.size(0), -1)

        if max_items is not None and max_items > 0:
            if total >= max_items:
                break
            take = min(X.size(0), max_items - total)
            X = X[:take]
            y = y[:take]

        # Keep probe inference math in a single dtype (W is fp32 from ridge solve).
        X = X.to(dtype=W.dtype)
        logits = X @ W + b
        pred = logits.argmax(dim=1)

        correct += (pred == y).sum().item()
        total += y.numel()

        if save_confusion:
            for t, p in zip(y.detach().cpu(), pred.detach().cpu()):
                cm[int(t), int(p)] += 1

        if max_items is not None and max_items > 0 and total >= max_items:
            break

    acc = correct / max(1, total)
    return acc, cm


# -------------------------
# Your run_probe adapted exactly to your signature/call
# -------------------------
def run_probe(
    model,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    ridge_lambda: float,
    probe_train_max: int,
    probe_test_max: int,
    amp_dtype: str,
    save_confusion: bool,
) -> RidgeProbeResult:
    W, b = fit_ridge_probe_streaming(
        model=model,
        train_loader=train_loader,
        num_classes=num_classes,
        device=device,
        feature_mode=feature_mode,
        ridge_lambda=ridge_lambda,
        train_max_items=probe_train_max,
        amp_dtype=amp_dtype,
        # critical: keep bias regularized so Cholesky is stable
        ridge_lambda_bias=max(ridge_lambda * 1e-3, 1e-6),
    )

    train_acc, cm_train = eval_ridge_probe(
        model=model,
        loader=train_loader,
        W=W,
        b=b,
        num_classes=num_classes,
        device=device,
        feature_mode=feature_mode,
        max_items=probe_train_max,
        amp_dtype=amp_dtype,
        save_confusion=save_confusion,
    )

    test_acc, cm_test = eval_ridge_probe(
        model=model,
        loader=test_loader,
        W=W,
        b=b,
        num_classes=num_classes,
        device=device,
        feature_mode=feature_mode,
        max_items=probe_test_max,
        amp_dtype=amp_dtype,
        save_confusion=save_confusion,
    )

    return RidgeProbeResult(
        feature_mode=feature_mode,
        ridge_lambda=ridge_lambda,
        W_shape=tuple(W.shape),
        train_acc=float(train_acc),
        test_acc=float(test_acc),
        cm_train=cm_train,
        cm_test=cm_test,
    )


# -----------------------------
# Training loop with threshold triggers
# -----------------------------
def train_and_probe(args):
    ensure_dir(args.outdir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    # Data
    train_base, in_dim, num_classes = get_dataset(args.dataset, args.root, train=True, download=True)
    test_base, _, _ = get_dataset(args.dataset, args.root, train=False, download=True)

    train_ds = IndexedDataset(train_base)
    test_ds = IndexedDataset(test_base)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )

    # Model
    model = MLP(in_dim=in_dim, width=args.width, depth=args.depth, num_classes=num_classes).to(device)

    # Optim
    if args.opt.lower() == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    elif args.opt.lower() == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    else:
        raise ValueError("--opt must be sgd or adam")

    # AMP
    use_amp = (device.type == "cuda") and (args.amp_dtype in ("bf16", "fp16"))
    amp_torch_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and args.amp_dtype == "fp16"))

    # Thresholds
    thresholds = list(range(10, 101, 10))
    next_thr_i = 0

    results = {
        "config": vars(args),
        "dataset": args.dataset,
        "num_classes": num_classes,
        "in_dim": in_dim,
        "checkpoints": {},
    }
    out_json = os.path.join(args.outdir, "results.json")
    save_json(results, out_json)

    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = torch.tensor(y, device=device, dtype=torch.long)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_torch_dtype, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            global_step += 1

        # Evaluate train/test acc for trigger
        train_acc = eval_model_acc(model, train_eval_loader, device, max_items=args.trigger_eval_max, amp_dtype=args.amp_dtype)
        test_acc = eval_model_acc(model, test_loader, device, max_items=args.trigger_eval_max, amp_dtype=args.amp_dtype)
        dt = time.time() - t0
        print(f"[ep {epoch:04d}] train_acc={train_acc*100:.2f}% test_acc={test_acc*100:.2f}%  (dt={dt:.2f}s)")

        # Check thresholds crossed
        while next_thr_i < len(thresholds) and train_acc * 100.0 >= thresholds[next_thr_i]:
            thr = thresholds[next_thr_i]
            print(f"  -> crossed {thr}% train_acc at epoch {epoch}, running probes...")

            # Baseline full-ish eval (optionally capped)
            base_train = eval_model_acc(model, train_eval_loader, device, max_items=args.base_eval_max, amp_dtype=args.amp_dtype)
            base_test = eval_model_acc(model, test_loader, device, max_items=args.base_eval_max, amp_dtype=args.amp_dtype)

            ckpt_key = f"trainacc_{thr:03d}"
            ckpt_info = {
                "epoch": epoch,
                "global_step": global_step,
                "train_acc_trigger": float(train_acc),
                "baseline": {
                    "train_acc": float(base_train),
                    "test_acc": float(base_test),
                },
                "probes": {}
            }

            # Probes (gate-only + two weight-ish controls)
            for mode in ["gates", "penult", "linear_penult"]:
                pr = run_probe(
                    model=model,
                    train_loader=train_eval_loader,
                    test_loader=test_loader,
                    num_classes=num_classes,
                    device=device,
                    feature_mode=mode,
                    ridge_lambda=args.ridge_lambda,
                    probe_train_max=args.probe_train_max,
                    probe_test_max=args.probe_test_max,
                    amp_dtype=args.amp_dtype,
                    save_confusion=args.save_confusion,
                )
                ckpt_info["probes"][mode] = {
                    "train_acc": float(pr.train_acc),
                    "test_acc": float(pr.test_acc),
                    "W_shape": list(pr.W_shape),
                }
                if args.save_confusion and pr.cm_test is not None:
                    ckpt_info["probes"][mode]["cm_test"] = pr.cm_test.tolist()

                print(f"     probe[{mode:12s}] train={pr.train_acc*100:.2f}% test={pr.test_acc*100:.2f}%  W={pr.W_shape}")

            # Save model checkpoint too (optional)
            if args.save_model_ckpts:
                ckpt_path = os.path.join(args.outdir, f"model_{ckpt_key}.pt")
                torch.save({
                    "epoch": epoch,
                    "global_step": global_step,
                    "threshold": thr,
                    "state_dict": model.state_dict(),
                    "baseline_train_acc": base_train,
                    "baseline_test_acc": base_test,
                }, ckpt_path)
                ckpt_info["model_path"] = ckpt_path

            results["checkpoints"][ckpt_key] = ckpt_info
            save_json(results, out_json)
            print(f"  -> saved: {out_json}")

            next_thr_i += 1

        # Early stop if finished all thresholds
        if next_thr_i >= len(thresholds) and args.stop_after_100:
            break

    print(f"\nDone. Results written to: {out_json}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./runs/gate_vs_weight_probes0702")
    ap.add_argument("--dataset", type=str, default="cifar10", choices=["svhn", "mnist", "fashionmnist", "cifar10"])

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=6)

    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--eval_batch_size", type=int, default=1024)
    ap.add_argument("--num_workers", type=int, default=8)

    ap.add_argument("--opt", type=str, default="sgd", choices=["sgd", "adam"])
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=0.0002)

    ap.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16", "none"],
                    help="Use bf16/fp16 autocast on CUDA for speed. bf16 recommended on H100.")

    # Trigger eval cap: speed control for the *threshold detection* eval
    ap.add_argument("--trigger_eval_max", type=int, default=0,
                    help="Max items for train/test eval used ONLY to detect threshold crossings (0=all).")

    # Baseline eval stored at each checkpoint
    ap.add_argument("--base_eval_max", type=int, default=0,
                    help="Max items for baseline train/test accuracy stored at checkpoint (0=all).")

    # Ridge probe settings
    ap.add_argument("--ridge_lambda", type=float, default=1e-2)
    ap.add_argument("--probe_train_max", type=int, default=50000,
                    help="Max train items used to fit/eval probes (0=all).")
    ap.add_argument("--probe_test_max", type=int, default=50000,
                    help="Max test items used to eval probes (0=all).")
    ap.add_argument("--save_confusion", action="store_true",
                    help="Save test confusion matrix for each probe (can make JSON large).")

    ap.add_argument("--save_model_ckpts", action="store_true",
                    help="Also save model .pt files at each threshold.")
    ap.add_argument("--stop_after_100", action="store_true", default=True,
                    help="Stop once 100%% threshold has been logged (default: True).")

    args = ap.parse_args()
    if args.amp_dtype == "none":
        args.amp_dtype = "none"
    train_and_probe(args)


if __name__ == "__main__":
    main()
