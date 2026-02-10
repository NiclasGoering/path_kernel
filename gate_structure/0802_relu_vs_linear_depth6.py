#!/usr/bin/env python3
"""
Depth-6 width-1024 MLP benchmark on CIFAR10 / MNIST / SVHN.

Runs sequentially over:
  - model_type: relu, linear_only
  - augmentation: off, on
  - dataset: cifar10, mnist, svhn

Training recipe:
  - AdamW (default) or SGD+momentum, both with weight decay
  - cosine LR schedule
  - optional AMP

Outputs one JSON containing best test accuracy and train accuracy for every setting.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ------------------------------
# Repro / utils
# ------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def maybe_enable_speed(device: torch.device, tf32: bool = True) -> None:
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda" and tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def parse_amp_dtype(s: str):
    s = s.lower().strip()
    if s in ["none", "off", "fp32", "float32"]:
        return None
    if s in ["bf16", "bfloat16"]:
        return torch.bfloat16
    if s in ["fp16", "float16"]:
        return torch.float16
    raise ValueError(f"Unknown amp_dtype={s}")


# ------------------------------
# Dataset
# ------------------------------
DATASET_STATS = {
    "cifar10": {
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
        "input_dim": 3 * 32 * 32,
        "num_classes": 10,
    },
    "svhn": {
        "mean": (0.4377, 0.4438, 0.4728),
        "std": (0.1980, 0.2010, 0.1970),
        "input_dim": 3 * 32 * 32,
        "num_classes": 10,
    },
    "mnist": {
        "mean": (0.1307,),
        "std": (0.3081,),
        "input_dim": 1 * 28 * 28,
        "num_classes": 10,
    },
}


def svhn_fix_targets(y: torch.Tensor) -> torch.Tensor:
    # SVHN sometimes encodes digit zero as 10.
    return (y % 10).long()


def make_transforms(dataset: str, augment: bool):
    stats = DATASET_STATS[dataset]
    mean, std = stats["mean"], stats["std"]

    if dataset == "cifar10":
        train_ops: List = []
        if augment:
            train_ops += [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        train_ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
        test_ops = [transforms.ToTensor(), transforms.Normalize(mean, std)]
        return transforms.Compose(train_ops), transforms.Compose(test_ops)

    if dataset == "svhn":
        train_ops = []
        if augment:
            # Avoid horizontal flips for digits.
            train_ops += [transforms.RandomCrop(32, padding=4)]
        train_ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
        test_ops = [transforms.ToTensor(), transforms.Normalize(mean, std)]
        return transforms.Compose(train_ops), transforms.Compose(test_ops)

    if dataset == "mnist":
        train_ops = []
        if augment:
            train_ops += [transforms.RandomAffine(degrees=10, translate=(0.1, 0.1))]
        train_ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
        test_ops = [transforms.ToTensor(), transforms.Normalize(mean, std)]
        return transforms.Compose(train_ops), transforms.Compose(test_ops)

    raise ValueError(f"Unknown dataset={dataset}")


def make_datasets(dataset: str, root: str, augment: bool):
    train_tfm, test_tfm = make_transforms(dataset, augment)

    if dataset == "cifar10":
        train = datasets.CIFAR10(root=root, train=True, download=True, transform=train_tfm)
        test = datasets.CIFAR10(root=root, train=False, download=True, transform=test_tfm)
        return train, test

    if dataset == "svhn":
        train = datasets.SVHN(root=root, split="train", download=True, transform=train_tfm)
        test = datasets.SVHN(root=root, split="test", download=True, transform=test_tfm)
        return train, test

    if dataset == "mnist":
        train = datasets.MNIST(root=root, train=True, download=True, transform=train_tfm)
        test = datasets.MNIST(root=root, train=False, download=True, transform=test_tfm)
        return train, test

    raise ValueError(f"Unknown dataset={dataset}")


# ------------------------------
# Model
# ------------------------------
class DeepMLP(nn.Module):
    """
    Depth-6 hidden MLP, width=1024 by default.

    Hidden stack length = depth.
    Output head is an extra linear layer.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        width: int = 1024,
        depth: int = 6,
        use_relu: bool = True,
    ):
        super().__init__()
        self.use_relu = use_relu

        layers = []
        in_dim = input_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, width, bias=True))
            in_dim = width
        self.hidden = nn.ModuleList(layers)
        self.out = nn.Linear(in_dim, num_classes, bias=True)

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.hidden:
            if self.use_relu:
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            else:
                nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

        if self.use_relu:
            nn.init.kaiming_normal_(self.out.weight, nonlinearity="linear")
        else:
            nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, 1)
        for layer in self.hidden:
            x = layer(x)
            if self.use_relu:
                x = F.relu(x, inplace=True)
        return self.out(x)


# ------------------------------
# Hyperparameter presets
# ------------------------------
# Safer/stable defaults for this exact architecture (d=6, w=1024).
# Keys are optimizer-specific because deep plain MLPs are sensitive to LR.
PRESET_BY_OPTIM = {
    "adamw": {
        "cifar10": {
            "batch_size": 256,
            "num_workers": 8,
            "relu": {
                False: {"epochs": 140, "lr": 3e-4, "wd": 1e-2},
                True:  {"epochs": 180, "lr": 3e-4, "wd": 1e-2},
            },
            "linear_only": {
                False: {"epochs": 120, "lr": 5e-4, "wd": 1e-2},
                True:  {"epochs": 140, "lr": 5e-4, "wd": 1e-2},
            },
        },
        "mnist": {
            "batch_size": 512,
            "num_workers": 4,
            "relu": {
                False: {"epochs": 35, "lr": 1e-3, "wd": 1e-2},
                True:  {"epochs": 45, "lr": 1e-3, "wd": 1e-2},
            },
            "linear_only": {
                False: {"epochs": 30, "lr": 1e-3, "wd": 5e-3},
                True:  {"epochs": 40, "lr": 1e-3, "wd": 5e-3},
            },
        },
        "svhn": {
            "batch_size": 256,
            "num_workers": 8,
            "relu": {
                False: {"epochs": 80, "lr": 6e-4, "wd": 1e-2},
                True:  {"epochs": 110, "lr": 6e-4, "wd": 1e-2},
            },
            "linear_only": {
                False: {"epochs": 70, "lr": 7e-4, "wd": 7e-3},
                True:  {"epochs": 90, "lr": 7e-4, "wd": 7e-3},
            },
        },
    },
    "sgd": {
    "cifar10": {
        "batch_size": 256,
        "num_workers": 8,
        "relu": {
            False: {"epochs": 160, "lr": 0.02, "wd": 5e-4},
            True:  {"epochs": 220, "lr": 0.02, "wd": 5e-4},
        },
        "linear_only": {
            False: {"epochs": 120, "lr": 0.01, "wd": 1e-4},
            True:  {"epochs": 140, "lr": 0.01, "wd": 1e-4},
        },
    },
    "mnist": {
        "batch_size": 512,
        "num_workers": 4,
        "relu": {
            False: {"epochs": 40, "lr": 0.03, "wd": 1e-4},
            True:  {"epochs": 55, "lr": 0.03, "wd": 1e-4},
        },
        "linear_only": {
            False: {"epochs": 35, "lr": 0.03, "wd": 5e-5},
            True:  {"epochs": 45, "lr": 0.03, "wd": 5e-5},
        },
    },
    "svhn": {
        "batch_size": 256,
        "num_workers": 8,
        "relu": {
            False: {"epochs": 80, "lr": 0.02, "wd": 3e-4},
            True:  {"epochs": 120, "lr": 0.02, "wd": 5e-4},
        },
        "linear_only": {
            False: {"epochs": 60, "lr": 0.01, "wd": 1e-4},
            True:  {"epochs": 80, "lr": 0.01, "wd": 1e-4},
        },
    },
    },
}


@dataclass
class RunResult:
    dataset: str
    model_type: str
    augment: bool
    depth: int
    width: int
    epochs: int
    lr: float
    wd: float
    best_epoch: int
    best_test_acc: float
    train_acc_at_best_test: float
    best_train_acc_any_epoch: float
    final_train_acc: float
    final_test_acc: float
    seconds: float


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype) -> float:
    model.eval()
    use_amp = (amp_dtype is not None) and (device.type == "cuda")

    total = 0
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if y.dtype != torch.long:
                y = y.long()
            y = svhn_fix_targets(y)

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()

    return correct / max(1, total)


def train_one(
    dataset: str,
    model_type: str,
    augment: bool,
    depth: int,
    width: int,
    root: str,
    device: torch.device,
    amp_dtype,
    tf32: bool,
    seed: int,
    optimizer_name: str,
    grad_clip: float,
) -> RunResult:
    cfg = PRESET_BY_OPTIM[optimizer_name][dataset]
    hp = cfg[model_type][augment]
    epochs = int(hp["epochs"])
    lr = float(hp["lr"])
    wd = float(hp["wd"])
    batch_size = int(cfg["batch_size"])
    num_workers = int(cfg["num_workers"])

    set_seed(seed)
    maybe_enable_speed(device, tf32=tf32)

    train_ds, test_ds = make_datasets(dataset, root, augment)

    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kwargs)
    train_eval_loader = DataLoader(train_ds, batch_size=max(batch_size, 1024), shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=max(batch_size, 1024), shuffle=False, **loader_kwargs)

    stats = DATASET_STATS[dataset]
    use_relu = (model_type == "relu")

    model = DeepMLP(
        input_dim=stats["input_dim"],
        num_classes=stats["num_classes"],
        width=width,
        depth=depth,
        use_relu=use_relu,
    ).to(device)

    if optimizer_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.999))
    elif optimizer_name == "sgd":
        opt = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=wd,
            nesterov=True,
        )
    else:
        raise ValueError(f"Unknown optimizer={optimizer_name}")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    use_amp = (amp_dtype is not None) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    best_test = -1.0
    best_epoch = -1
    train_at_best_test = -1.0
    best_train_any = -1.0

    t0 = time.time()

    print(
        f"\n[run] dataset={dataset:7s} model={model_type:11s} augment={str(augment):5s} "
        f"optim={optimizer_name:5s} epochs={epochs:3d} lr={lr:.3g} wd={wd:.2g}"
    )

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        nb = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if y.dtype != torch.long:
                y = y.long()
            y = svhn_fix_targets(y)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss encountered: dataset={dataset} model={model_type} "
                    f"augment={augment} ep={ep} loss={float(loss.detach().cpu())}"
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
            loss_sum += float(loss.detach().cpu())
            nb += 1

        sched.step()

        train_acc = accuracy(model, train_eval_loader, device, amp_dtype)
        test_acc = accuracy(model, test_loader, device, amp_dtype)
        best_train_any = max(best_train_any, train_acc)

        if test_acc > best_test:
            best_test = test_acc
            best_epoch = ep
            train_at_best_test = train_acc

        print(
            f"  ep {ep:03d}/{epochs} "
            f"loss={loss_sum/max(1, nb):.4f} "
            f"train={train_acc*100:6.2f}% test={test_acc*100:6.2f}% "
            f"best_test={best_test*100:6.2f}% @ep{best_epoch:03d}"
        )

    final_train = accuracy(model, train_eval_loader, device, amp_dtype)
    final_test = accuracy(model, test_loader, device, amp_dtype)
    dt = time.time() - t0

    run_result = RunResult(
        dataset=dataset,
        model_type=model_type,
        augment=augment,
        depth=depth,
        width=width,
        epochs=epochs,
        lr=lr,
        wd=wd,
        best_epoch=best_epoch,
        best_test_acc=float(best_test),
        train_acc_at_best_test=float(train_at_best_test),
        best_train_acc_any_epoch=float(best_train_any),
        final_train_acc=float(final_train),
        final_test_acc=float(final_test),
        seconds=float(dt),
    )

    return run_result


def build_summary(run_dicts: List[dict]) -> Dict[str, dict]:
    """
    summary[dataset][augment][model_type] = {best_test_acc, train_acc_at_best_test, ...}
    """
    summary: Dict[str, dict] = {}
    for r in run_dicts:
        ds = r["dataset"]
        aug_key = "aug" if r["augment"] else "no_aug"
        mt = r["model_type"]

        if ds not in summary:
            summary[ds] = {}
        if aug_key not in summary[ds]:
            summary[ds][aug_key] = {}

        summary[ds][aug_key][mt] = {
            "best_test_acc": r["best_test_acc"],
            "train_acc_at_best_test": r["train_acc_at_best_test"],
            "best_epoch": r["best_epoch"],
            "epochs": r["epochs"],
            "lr": r["lr"],
            "wd": r["wd"],
        }

    # Add ReLU - linear gap for quick comparison.
    for ds in summary:
        for aug_key in summary[ds]:
            block = summary[ds][aug_key]
            if "relu" in block and "linear_only" in block:
                block["relu_minus_linear_test_gap"] = (
                    block["relu"]["best_test_acc"] - block["linear_only"]["best_test_acc"]
                )

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./runs/relu_vs_linear_depth6")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--tf32", action="store_true", default=True)
    ap.add_argument("--no_tf32", action="store_false", dest="tf32")
    args = ap.parse_args()

    ensure_dir(args.outdir)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")

    amp_dtype = parse_amp_dtype(args.amp_dtype)

    print(f"device={device}")
    if device.type == "cuda":
        try:
            print(f"cuda={torch.cuda.get_device_name(device)}")
        except Exception:
            pass

    all_run_results: List[RunResult] = []

    datasets_order = ["cifar10", "mnist", "svhn"]
    aug_order = [False, True]
    model_order = ["relu", "linear_only"]

    out_json = os.path.join(args.outdir, "results_relu_vs_linear_depth6.json")

    run_idx = 0
    for ds in datasets_order:
        for aug in aug_order:
            for mt in model_order:
                run_seed = args.seed + run_idx
                run_idx += 1

                res = train_one(
                    dataset=ds,
                    model_type=mt,
                    augment=aug,
                    depth=args.depth,
                    width=args.width,
                    root=args.root,
                    device=device,
                    amp_dtype=amp_dtype,
                    tf32=args.tf32,
                    seed=run_seed,
                    optimizer_name=args.optimizer,
                    grad_clip=args.grad_clip,
                )
                all_run_results.append(res)

                # Save partial progress after each run for crash safety.
                partial_payload = {
                    "config": {
                        "depth": args.depth,
                        "width": args.width,
                        "seed": args.seed,
                        "device": str(device),
                        "amp_dtype": args.amp_dtype,
                        "tf32": args.tf32,
                        "optimizer": args.optimizer,
                        "grad_clip": args.grad_clip,
                        "datasets_order": datasets_order,
                        "model_order": model_order,
                        "augmentation_order": ["no_aug", "aug"],
                        "preset_by_optimizer": copy.deepcopy(PRESET_BY_OPTIM),
                    },
                    "runs": [asdict(x) for x in all_run_results],
                }
                partial_payload["summary"] = build_summary(partial_payload["runs"])
                save_json(partial_payload, out_json)

    payload = {
        "config": {
            "depth": args.depth,
            "width": args.width,
            "seed": args.seed,
            "device": str(device),
            "amp_dtype": args.amp_dtype,
            "tf32": args.tf32,
            "optimizer": args.optimizer,
            "grad_clip": args.grad_clip,
            "datasets_order": datasets_order,
            "model_order": model_order,
            "augmentation_order": ["no_aug", "aug"],
            "preset_by_optimizer": copy.deepcopy(PRESET_BY_OPTIM),
        },
        "runs": [asdict(x) for x in all_run_results],
    }
    payload["summary"] = build_summary(payload["runs"])
    save_json(payload, out_json)

    print(f"\nSaved results: {out_json}")


if __name__ == "__main__":
    main()
