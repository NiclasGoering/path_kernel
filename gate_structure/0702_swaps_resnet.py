#!/usr/bin/env python3
"""
gate_synergy_matrix_resnet18.py

ResNet-18 (CIFAR-style stem) version of gate_synergy_matrix.py, with **true-gate definition**
matching gatereadout:

For a chosen true gate site, use pre-ReLU input z[i,c,h,w]:
    pos_frac[i,c] = mean_{h,w} 1[z > 0]

Gate definition:
    gate_mode=tau :  g[i,c] = 1[pos_frac > tau]
    gate_mode=topk:  g[i,c] = 1[c in topk(pos_frac)]

This script runs a *gate/value decomposition* experiment analogous to your MLP version:

1) Train baseline ResNet18 normally -> W* (this defines g_good from the trained net)
2) Build a random-init ResNet -> defines g_init
3) Capture per-sample gate matrices on concatenated [train; test] with global indices.
4) Build g_bad by degree-preserving scramble of g_good (EXACT row+col degrees) for EVERY site.
   (IMPORTANT: "scramble all the gates" -> we scramble all selected sites.)
5) Define gate interventions that operate at true gate sites (pre-ReLU; relu0 and each block relu2)
   using per-sample channel reassignment:
   We apply:
       z_perm = take_along_dim(z, pi, dim=channel)
       z_out  = z_perm * mask_target
   where pi maps ON->ON and OFF->OFF (deterministic sorted matching), and mask_target is the
   target gate matrix (so OFF channels are zeroed). This makes the gate choice actually matter
   (like the MLP scatter-into-support behavior).

Gate interventions:
    g_good : (src=good, tgt=good)  -> identity pi, mask=G_good
    g_bad  : (src=good, tgt=bad )  -> pi(good->bad), mask=G_bad
    g_init : (src=init, tgt=init)  -> identity pi, mask=G_init

Value nets:
    V_star : W* (baseline weights)
    V_good : initialized from W*, trained under g_good
    V_bad  : initialized from W*, trained under g_bad
    V_init : random-init weights (no training)

Evaluations:
    - "trueW under gates": V_star with each gate {good,bad,init}
    - 2x2: gates {good,bad} x values {V_good,V_bad}
    - 3x3: gates {good,bad,init} x values {V_good,V_bad,V_init}

Designed to run well on H100:
  - bf16 autocast (recommended)
  - TF32 enabled for matmul/cudnn (speed)
  - channels_last option
  - pinned memory + persistent workers
  - degree-preserving scramble is CPU-bound (as in your original)

Example:
  python gate_synergy_matrix_resnet18.py \
    --dataset cifar10 --device cuda --epochs 200 --batch_size 512 --lr 0.1 --wd 5e-4 \
    --amp_dtype bf16 --sites layer3.0.relu2 layer4.0.relu2 \
    --gate_mode tau --tau 0.2 \
    --scramble_swaps_per_row 64 \
    --v_epochs 50 --v_lr 0.01 --v_wd 5e-4 \
    --outdir runs/synergy_resnet18_cifar10

Notes:
  - Gate capture + interventions assume the same deterministic (non-augmented) inputs per index.
    If you train baseline with augmentation, that's fine; but V_* training and evaluation use
    deterministic loaders.
"""

import os
import json
import time
import math
import random
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision
import torchvision.transforms as T


# -------------------------
# Repro / speed
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def enable_speed_flags(device: torch.device, tf32: bool = True):
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda" and tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(obj: dict, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _parse_amp_dtype(amp_dtype: str) -> Optional[torch.dtype]:
    s = (amp_dtype or "").lower()
    if s in ["bf16", "bfloat16"]:
        return torch.bfloat16
    if s in ["fp16", "float16"]:
        return torch.float16
    if s in ["none", "off", "no", "fp32", "float32"]:
        return None
    raise ValueError(f"Unknown amp_dtype={amp_dtype}. Use bf16/fp16/none.")


def _as_long(y, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(y):
        return y.to(device=device, dtype=torch.long, non_blocking=True)
    return torch.tensor(y, device=device, dtype=torch.long)


# -------------------------
# Confusion matrix + eval
# -------------------------
@torch.no_grad()
def confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int) -> np.ndarray:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for t, p in zip(y_true.view(-1), y_pred.view(-1)):
        cm[int(t), int(p)] += 1
    return cm.numpy()


@torch.no_grad()
def eval_with_confusion(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    amp_dtype: str = "bf16",
    channels_last: bool = True,
) -> Tuple[float, np.ndarray]:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    use_autocast = (amp is not None) and (device.type == "cuda")

    ys, ps = [], []
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        if channels_last and x.dim() == 4 and device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        y = _as_long(y, device)
        idx = _as_long(idx, device)  # wrapper uses idx

        with torch.autocast(device_type="cuda", dtype=amp, enabled=use_autocast):
            if isinstance(model, IntervenedResNet18):
                logits = model(x, idx=idx)
            else:
                logits = model(x)

        pred = logits.argmax(dim=1)
        ys.append(y.detach().cpu())
        ps.append(pred.detach().cpu())

    y_true = torch.cat(ys, dim=0).long()
    y_pred = torch.cat(ps, dim=0).long()
    acc = (y_true == y_pred).float().mean().item()
    cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    return acc, cm


@torch.no_grad()
def eval_simple_acc(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: str = "bf16",
    channels_last: bool = True,
) -> float:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    use_autocast = (amp is not None) and (device.type == "cuda")

    correct, total = 0, 0
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        if channels_last and x.dim() == 4 and device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        y = _as_long(y, device)
        idx = _as_long(idx, device)

        with torch.autocast(device_type="cuda", dtype=amp, enabled=use_autocast):
            if isinstance(model, IntervenedResNet18):
                logits = model(x, idx=idx)
            else:
                logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(1, total)


def set_all_bn_eval(m: nn.Module):
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eval()


# -------------------------
# Indexed datasets (global indices: train 0..Ntrain-1, test offset Ntrain..)
# -------------------------
class IndexedDataset(Dataset):
    def __init__(self, base: Dataset, offset: int = 0):
        self.base = base
        self.offset = int(offset)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        # SVHN safety: some versions use label 10 for digit 0
        y = int(y)
        if y == 10:
            y = 0
        return x, y, idx + self.offset


class ConcatIndexDataset(Dataset):
    """Concat [train_ds, test_ds] but return global idx in [0..N_total-1]."""
    def __init__(self, train_ds: IndexedDataset, test_ds: IndexedDataset):
        self.train_ds = train_ds
        self.test_ds = test_ds
        self.Nt = len(train_ds)

    def __len__(self):
        return self.Nt + len(self.test_ds)

    def __getitem__(self, idx):
        if idx < self.Nt:
            x, y, _ = self.train_ds[idx]
            return x, y, idx
        j = idx - self.Nt
        x, y, _ = self.test_ds[j]
        return x, y, idx


def get_dataset(name: str, root: str, normalize: bool = True):
    name = name.lower()

    if name in ["cifar10", "cifar100"]:
        num_classes = 10 if name == "cifar10" else 100
        base = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
        mean = (0.4914, 0.4822, 0.4465)
        std  = (0.2470, 0.2435, 0.2616)
        tfm = [T.ToTensor()]
        if normalize:
            tfm.append(T.Normalize(mean, std))
        tfm = T.Compose(tfm)

        train = base(root=root, train=True, download=True, transform=tfm)
        test  = base(root=root, train=False, download=True, transform=tfm)
        return train, test, num_classes

    if name == "svhn":
        num_classes = 10
        mean = (0.4377, 0.4438, 0.4728)
        std  = (0.1980, 0.2010, 0.1970)
        tfm = [T.ToTensor()]
        if normalize:
            tfm.append(T.Normalize(mean, std))
        tfm = T.Compose(tfm)

        train = torchvision.datasets.SVHN(root=root, split="train", download=True, transform=tfm)
        test  = torchvision.datasets.SVHN(root=root, split="test", download=True, transform=tfm)
        return train, test, num_classes

    if name in ["mnist", "fashionmnist"]:
        num_classes = 10
        base = torchvision.datasets.MNIST if name == "mnist" else torchvision.datasets.FashionMNIST
        mean = (0.1307,) if name == "mnist" else (0.2860,)
        std  = (0.3081,) if name == "mnist" else (0.3530,)

        tfm = [
            T.Resize(32),
            T.ToTensor(),
        ]
        if normalize:
            tfm.append(T.Normalize(mean, std))
        tfm = T.Compose(tfm)

        train_raw = base(root=root, train=True, download=True, transform=tfm)
        test_raw  = base(root=root, train=False, download=True, transform=tfm)

        class To3Ch(Dataset):
            def __init__(self, inner):
                self.inner = inner
            def __len__(self):
                return len(self.inner)
            def __getitem__(self, idx):
                x, y = self.inner[idx]
                x = x.repeat(3, 1, 1)  # [1,32,32] -> [3,32,32]
                return x, y

        return To3Ch(train_raw), To3Ch(test_raw), num_classes

    raise ValueError(f"Unknown dataset: {name}")


# -------------------------
# ResNet18 (CIFAR-style stem) with explicit true gate sites:
# relu0 and block relu2 pre-activations (after residual add).
# -------------------------
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlockTrueGates(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = conv3x3(planes, planes, stride=1)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = downsample
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        out = self.relu2(out)
        return out


class ResNetTrueGates(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu0 = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()

        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, stride=1, downsample=None))
        return nn.Sequential(*layers)

    def forward_features(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu0(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        return self.fc(self.forward_features(x))


def resnet18_truegates(num_classes: int) -> nn.Module:
    return ResNetTrueGates(BasicBlockTrueGates, [2, 2, 2, 2], num_classes=num_classes)


def default_gate_sites_all() -> List[str]:
    sites = ["relu0"]
    for li in range(1, 5):
        for bi in range(2):
            sites.append(f"layer{li}.{bi}.relu2")
    return sites


# Supported true gate sites (same as gatereadout script)
SITE_TO_CHANNELS = {
    "relu0": 64,
    "layer1.0.relu2": 64,
    "layer1.1.relu2": 64,
    "layer2.0.relu2": 128,
    "layer2.1.relu2": 128,
    "layer3.0.relu2": 256,
    "layer3.1.relu2": 256,
    "layer4.0.relu2": 512,
    "layer4.1.relu2": 512,
}


def get_module_by_name(model: nn.Module, dotted: str) -> nn.Module:
    obj = model
    for part in dotted.split("."):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


# -------------------------
# Gate capture (pre-ReLU pos-fraction gates, multi-site)
# -------------------------
class MultiSitePosFracGateRecorder:
    def __init__(self, num_samples: int, sites: List[str], gate_mode: str, tau: float, topk: int):
        self.num_samples = int(num_samples)
        self.sites = list(sites)
        self.gate_mode = gate_mode
        self.tau = float(tau)
        self.topk = int(topk)

        self.current_idx: Optional[torch.Tensor] = None  # CPU long [B]
        self.G: Dict[str, torch.Tensor] = {}
        for s in self.sites:
            C = SITE_TO_CHANNELS[s]
            self.G[s] = torch.empty((self.num_samples, C), dtype=torch.bool, device="cpu")

    def set_batch_indices(self, idx_cpu: torch.Tensor):
        self.current_idx = idx_cpu.long().cpu()

    def make_hook(self, site_name: str):
        def pre_hook(module, inputs):
            assert self.current_idx is not None, "Batch indices not set"
            z = inputs[0]  # [B,C,H,W], pre-ReLU tensor
            pos_frac = (z > 0).to(torch.float32).mean(dim=(2, 3))  # [B,C]

            if self.gate_mode == "tau":
                gates = (pos_frac > self.tau)
            elif self.gate_mode == "topk":
                k = min(self.topk, pos_frac.size(1))
                _, idxs = torch.topk(pos_frac, k=k, dim=1, largest=True, sorted=False)
                gates = torch.zeros_like(pos_frac, dtype=torch.bool)
                gates.scatter_(1, idxs, True)
            else:
                raise ValueError("gate_mode must be tau or topk")

            self.G[site_name][self.current_idx] = gates.detach().to("cpu", dtype=torch.bool)
            return None
        return pre_hook


@torch.no_grad()
def capture_gates_multi_site(
    model: nn.Module,
    sites: List[str],
    full_loader_det: DataLoader,
    device: torch.device,
    num_samples_total: int,
    gate_mode: str,
    tau: float,
    topk: int,
    amp_dtype: str = "bf16",
    channels_last: bool = True,
) -> Dict[str, torch.Tensor]:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    use_autocast = (amp is not None) and (device.type == "cuda")

    rec = MultiSitePosFracGateRecorder(num_samples_total, sites, gate_mode, tau, topk)
    handles = []
    for s in sites:
        relu = get_module_by_name(model, s)
        h = relu.register_forward_pre_hook(rec.make_hook(s))
        handles.append(h)

    try:
        for x, y, idx in full_loader_det:
            x = x.to(device, non_blocking=True)
            if channels_last and x.dim() == 4 and device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            rec.set_batch_indices(idx)

            with torch.autocast(device_type="cuda", dtype=amp, enabled=use_autocast):
                _ = model(x)
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass

    return rec.G


# -------------------------
# Degree-preserving scramble (EXACT row+col degrees) via double-edge swaps
# Optimized with bitset membership (CPU).
# -------------------------
def _build_csr_from_bool(G: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = np.where(G)
    rows = rows.astype(np.int32, copy=False)
    cols = cols.astype(np.int32, copy=False)
    N = G.shape[0]
    deg = np.bincount(rows, minlength=N).astype(np.int32)
    indptr = np.zeros(N + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(deg, dtype=np.int64)
    indices = cols.astype(np.int32, copy=False)
    return indptr, indices, rows


def _build_bitset_from_edges(rows: np.ndarray, cols: np.ndarray, N: int, C: int, chunk: int = 5_000_000) -> np.ndarray:
    words = (C + 63) // 64
    B = np.zeros((N, words), dtype=np.uint64)
    M1 = np.uint64(1)
    for s in range(0, len(cols), chunk):
        r = rows[s:s+chunk]
        c = cols[s:s+chunk].astype(np.int32, copy=False)
        w = (c >> 6).astype(np.int32, copy=False)
        b = (c & 63).astype(np.uint64, copy=False)
        m = M1 << b
        np.bitwise_or.at(B, (r, w), m)
    return B


def _bit_has(B: np.ndarray, r: int, c: int) -> bool:
    w = c >> 6
    b = c & 63
    return ((B[r, w] >> b) & np.uint64(1)) != 0


def _bit_set(B: np.ndarray, r: int, c: int):
    w = c >> 6
    b = c & 63
    B[r, w] |= (np.uint64(1) << np.uint64(b))


def _bit_clear(B: np.ndarray, r: int, c: int):
    w = c >> 6
    b = c & 63
    B[r, w] &= ~(np.uint64(1) << np.uint64(b))


@dataclass
class RewireStats:
    swaps_attempted: int
    swaps_accepted: int
    acceptance_rate: float
    edge_overlap_with_original: float
    row_sum_maxdiff: int
    col_sum_maxdiff: int
    time_sec: float


def degree_preserving_scramble_double(
    G_torch: torch.Tensor,        # CPU bool [N,C]
    swaps_target: int,            # accepted swaps
    seed: int,
    max_tries_per_accept: int = 50,
    max_attempts_total: int = 0,  # 0 => auto
    progress_every: int = 200_000,
    bias_medium_rows: bool = True,
) -> Tuple[torch.Tensor, RewireStats]:
    assert G_torch.device.type == "cpu" and G_torch.dtype == torch.bool
    t0 = time.time()
    rng = np.random.default_rng(seed)

    G = G_torch.numpy().astype(np.bool_, copy=False)
    N, C = G.shape

    # Build CSR from original (we keep row edge slots fixed, just mutate columns)
    indptr, indices_orig, rows_edges = _build_csr_from_bool(G)
    indices = indices_orig.copy()
    cols_edges = indices_orig.astype(np.int32, copy=False)
    num_edges = len(cols_edges)

    # Bitsets for membership
    B0 = _build_bitset_from_edges(rows_edges, cols_edges, N=N, C=C)
    B = B0.copy()

    # Eligible rows
    row_deg = (indptr[1:] - indptr[:-1]).astype(np.int32)
    # Swaps require rows with both ON and OFF entries.
    eligible = np.where((row_deg > 0) & (row_deg < C))[0].astype(np.int32)
    if eligible.size == 0:
        dt = time.time() - t0
        st = RewireStats(
            swaps_attempted=0,
            swaps_accepted=0,
            acceptance_rate=0.0,
            edge_overlap_with_original=1.0,
            row_sum_maxdiff=0,
            col_sum_maxdiff=0,
            time_sec=float(dt),
        )
        print("    [scramble] no eligible rows (all rows are all-0 or all-1); returning unchanged.")
        return G_torch.clone(), st

    accepted = 0
    attempted = 0
    if max_attempts_total <= 0:
        # Guard against effectively-infinite loops when the state space is tiny or frozen.
        max_attempts_total = int(max(1_000_000, 100 * max(1, swaps_target)))

    while accepted < swaps_target:
        if attempted >= max_attempts_total:
            print(f"    [scramble] reached max_attempts_total={max_attempts_total}; stopping early at accepted={accepted}/{swaps_target}.")
            break
        got = False
        for _ in range(max_tries_per_accept):
            attempted += 1

            r1 = int(eligible[int(rng.integers(0, eligible.size))])
            r2 = int(eligible[int(rng.integers(0, eligible.size))])
            if r1 == r2:
                continue

            s1, e1 = int(indptr[r1]), int(indptr[r1 + 1])
            s2, e2 = int(indptr[r2]), int(indptr[r2 + 1])
            if s1 >= e1 or s2 >= e2:
                continue

            p1 = int(rng.integers(s1, e1))
            p2 = int(rng.integers(s2, e2))
            a = int(indices[p1])
            b = int(indices[p2])
            if a == b:
                continue

            # avoid duplicates
            if _bit_has(B, r1, b):
                continue
            if _bit_has(B, r2, a):
                continue

            # apply swap
            indices[p1] = b
            indices[p2] = a
            _bit_clear(B, r1, a); _bit_set(B, r1, b)
            _bit_clear(B, r2, b); _bit_set(B, r2, a)

            accepted += 1
            got = True
            break

        if not got:
            continue

        # Progress: always at 5k for quick feedback, then every progress_every
        if progress_every > 0 and (
            accepted == swaps_target
            or accepted % progress_every == 0
            or (accepted <= 10000 and accepted % 5000 == 0)
        ):
            acc_rate = accepted / max(1, attempted)
            dt = time.time() - t0
            print(f"    [scramble] {accepted}/{swaps_target} accepted, attempted={attempted}, acc_rate={acc_rate:.4f}, dt={dt:.1f}s")

    # reconstruct boolean matrix
    G_rw = torch.zeros_like(G_torch, dtype=torch.bool, device="cpu")
    for r in range(N):
        s, e = int(indptr[r]), int(indptr[r + 1])
        cols = indices[s:e]
        if len(cols) > 0:
            G_rw[r, torch.from_numpy(cols.astype(np.int64))] = True

    # stats
    row_sum_maxdiff = int((G_rw.sum(dim=1) - G_torch.sum(dim=1)).abs().max().item())
    col_sum_maxdiff = int((G_rw.sum(dim=0) - G_torch.sum(dim=0)).abs().max().item())
    overlap = float((G_rw & G_torch).sum().item() / max(1, G_torch.sum().item()))
    dt = time.time() - t0
    st = RewireStats(
        swaps_attempted=int(attempted),
        swaps_accepted=int(accepted),
        acceptance_rate=float(accepted / max(1, attempted)),
        edge_overlap_with_original=float(overlap),
        row_sum_maxdiff=int(row_sum_maxdiff),
        col_sum_maxdiff=int(col_sum_maxdiff),
        time_sec=float(dt),
    )
    return G_rw, st


# -------------------------
# Compute per-sample channel reassignment pi (target channel -> source channel)
# Deterministic ON/OFF matching by sorted indices (same as your earlier ResNet script).
# -------------------------
def compute_pi_from_G(G_src: torch.Tensor, G_tgt: torch.Tensor) -> torch.Tensor:
    """
    G_src, G_tgt: CPU bool [N,C]
    Returns pi: CPU int16/int32 [N,C] where z_out[:,c] takes from z[:, pi[c]].
    Requires per-row ON counts match between src and tgt (true for good->bad scramble).
    """
    assert G_src.device.type == "cpu" and G_src.dtype == torch.bool
    assert G_tgt.device.type == "cpu" and G_tgt.dtype == torch.bool
    A = G_src.numpy()
    B = G_tgt.numpy()
    N, C = A.shape
    pi_dtype = np.int32 if C >= 32768 else np.int16
    pi = np.empty((N, C), dtype=pi_dtype)

    for i in range(N):
        src_on = np.flatnonzero(A[i]).astype(pi_dtype, copy=False)
        tgt_on = np.flatnonzero(B[i]).astype(pi_dtype, copy=False)
        if src_on.shape[0] != tgt_on.shape[0]:
            raise RuntimeError(f"Row degree mismatch at i={i}: src={len(src_on)} tgt={len(tgt_on)}")

        src_off = np.flatnonzero(~A[i]).astype(pi_dtype, copy=False)
        tgt_off = np.flatnonzero(~B[i]).astype(pi_dtype, copy=False)

        pi_i = np.empty(C, dtype=pi_dtype)
        pi_i[tgt_on] = src_on
        pi_i[tgt_off] = src_off
        pi[i] = pi_i

    return torch.from_numpy(pi)


def identity_pi(N: int, C: int) -> torch.Tensor:
    # CPU int16 if possible
    dt = torch.int16 if C < 32768 else torch.int32
    base = torch.arange(C, dtype=dt).unsqueeze(0).repeat(N, 1)
    return base


# -------------------------
# Intervention wrapper: apply (permute + mask) at multiple pre-ReLU sites using precomputed pi/mask per sample.
# -------------------------
class IntervenedResNet18(nn.Module):
    """
    Wraps a ResNet18 and applies a fixed gate intervention at selected pre-ReLU sites:
        z_perm = take_along_dim(z, pi, dim=1)
        z_out  = z_perm * mask_tgt
    where pi and mask_tgt are indexed by global sample idx (per batch).
    """
    def __init__(
        self,
        base: nn.Module,
        sites: List[str],
        site_to_pi_all: Dict[str, torch.Tensor],     # CPU [N,C]
        site_to_mask_all: Dict[str, torch.Tensor],   # CPU bool [N,C]
        intervention_mode: str = "combined",         # combined | permute_only | mask_only
    ):
        super().__init__()
        self.base = base
        self.sites = list(sites)
        self.site_to_pi_all = site_to_pi_all
        self.site_to_mask_all = site_to_mask_all
        self.intervention_mode = str(intervention_mode)
        if self.intervention_mode not in ["combined", "permute_only", "mask_only"]:
            raise ValueError(f"Unknown intervention_mode={self.intervention_mode}")
        self.current_idx: Optional[torch.Tensor] = None  # CPU long [B]
        self._handles = []

        for site in self.sites:
            relu = get_module_by_name(self.base, site)
            pi_all = self.site_to_pi_all[site]
            mask_all = self.site_to_mask_all[site]

            def make_hook(pi_all_local: torch.Tensor, mask_all_local: torch.Tensor):
                def pre_hook(module, inputs):
                    assert self.current_idx is not None, "current_idx not set"
                    z = inputs[0]  # [B,C,H,W], pre-ReLU tensor
                    idx = self.current_idx
                    pi = pi_all_local[idx].to(z.device, non_blocking=True).long()   # [B,C]
                    m  = mask_all_local[idx].to(z.device, non_blocking=True)        # [B,C] bool

                    B, C, H, W = z.shape
                    m_exp = m.view(B, C, 1, 1).to(dtype=z.dtype)
                    if self.intervention_mode == "mask_only":
                        z_out = z * m_exp
                    else:
                        pi_exp = pi.view(B, C, 1, 1).expand(B, C, H, W)
                        z_perm = torch.take_along_dim(z, pi_exp, dim=1)
                        if self.intervention_mode == "permute_only":
                            z_out = z_perm
                        else:
                            z_out = z_perm * m_exp
                    return (z_out,) + tuple(inputs[1:])
                return pre_hook

            h = relu.register_forward_pre_hook(make_hook(pi_all, mask_all))
            self._handles.append(h)

    def set_batch_indices(self, idx_cpu: torch.Tensor):
        self.current_idx = idx_cpu.long().cpu()

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    def forward(self, x: torch.Tensor, idx: torch.Tensor):
        # idx may be on GPU; we keep CPU copy for indexing CPU tables
        self.set_batch_indices(idx.detach().cpu())
        return self.base(x)


@torch.no_grad()
def recalibrate_bn_stats_under_gates(
    value_model: nn.Module,
    sites: List[str],
    site_to_pi_all: Dict[str, torch.Tensor],
    site_to_mask_all: Dict[str, torch.Tensor],
    train_loader_det: DataLoader,
    device: torch.device,
    intervention_mode: str,
    amp_dtype: str = "bf16",
    channels_last: bool = True,
    recalib_epochs: int = 1,
    recalib_max_batches: int = 0,
):
    if recalib_epochs <= 0:
        return

    base = value_model.to(device)
    if channels_last and device.type == "cuda":
        base = base.to(memory_format=torch.channels_last)

    wrapper = IntervenedResNet18(
        base=base,
        sites=sites,
        site_to_pi_all=site_to_pi_all,
        site_to_mask_all=site_to_mask_all,
        intervention_mode=intervention_mode,
    ).to(device)

    amp = _parse_amp_dtype(amp_dtype)
    use_autocast = (amp is not None) and (device.type == "cuda")

    req_grad_prev = [p.requires_grad for p in wrapper.parameters()]
    bn_prev_momentum: List[Tuple[nn.BatchNorm2d, Optional[float]]] = []
    try:
        for p in wrapper.parameters():
            p.requires_grad_(False)

        wrapper.train()
        for mod in wrapper.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.reset_running_stats()
                bn_prev_momentum.append((mod, mod.momentum))
                # Use cumulative moving average for one-pass recalibration.
                mod.momentum = None
                mod.train()

        for _ in range(recalib_epochs):
            seen_batches = 0
            for x, y, idx in train_loader_det:
                x = x.to(device, non_blocking=True)
                if channels_last and x.dim() == 4 and device.type == "cuda":
                    x = x.contiguous(memory_format=torch.channels_last)
                idx = _as_long(idx, device)

                with torch.autocast(device_type="cuda", dtype=amp, enabled=use_autocast):
                    _ = wrapper(x, idx=idx)

                seen_batches += 1
                if recalib_max_batches > 0 and seen_batches >= recalib_max_batches:
                    break
    finally:
        for mod, mom in bn_prev_momentum:
            mod.momentum = mom
        for p, rg in zip(wrapper.parameters(), req_grad_prev):
            p.requires_grad_(rg)
        wrapper.close()


# -------------------------
# Baseline training + value training under fixed gates
# -------------------------
def train_baseline_resnet(
    model: nn.Module,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    wd: float,
    amp_dtype: str = "bf16",
    channels_last: bool = True,
    log_every: int = 1,
):
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    amp = _parse_amp_dtype(amp_dtype)
    use_amp = (amp is not None) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp == torch.float16))

    for ep in range(1, epochs + 1):
        model.train()
        for x, y, idx in train_loader:
            x = x.to(device, non_blocking=True)
            if channels_last and x.dim() == 4 and device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            y = _as_long(y, device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

        sched.step()

        if (ep % log_every) == 0:
            tr = eval_simple_acc(model, train_eval_loader, device, amp_dtype=amp_dtype, channels_last=channels_last)
            te = eval_simple_acc(model, test_loader, device, amp_dtype=amp_dtype, channels_last=channels_last)
            print(f"[baseline ep {ep:03d}/{epochs}] train_acc={tr*100:.2f}% test_acc={te*100:.2f}% lr={sched.get_last_lr()[0]:.3e}")

    return model


def train_value_under_gates_resnet(
    value_model_init: nn.Module,
    sites: List[str],
    site_to_pi_all: Dict[str, torch.Tensor],
    site_to_mask_all: Dict[str, torch.Tensor],
    intervention_mode: str,
    train_loader_det: DataLoader,   # IMPORTANT: deterministic inputs so idx->gate is meaningful
    train_eval_loader_det: DataLoader,
    test_loader_det: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    wd: float,
    amp_dtype: str = "bf16",
    channels_last: bool = True,
    freeze_fc_only: bool = False,
    bn_eval: bool = True,
    log_every: int = 1,
) -> nn.Module:
    base = value_model_init.to(device)
    if channels_last and device.type == "cuda":
        base = base.to(memory_format=torch.channels_last)

    # Wrap
    wrapper = IntervenedResNet18(
        base=base,
        sites=sites,
        site_to_pi_all=site_to_pi_all,
        site_to_mask_all=site_to_mask_all,
        intervention_mode=intervention_mode,
    ).to(device)

    # Optionally freeze all but fc
    if freeze_fc_only:
        for n, p in wrapper.named_parameters():
            p.requires_grad_(n.endswith(".fc.weight") or n.endswith(".fc.bias") or n == "base.fc.weight" or n == "base.fc.bias")

    params = [p for p in wrapper.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    amp = _parse_amp_dtype(amp_dtype)
    use_amp = (amp is not None) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp == torch.float16))

    try:
        for ep in range(1, epochs + 1):
            wrapper.train()
            if bn_eval:
                set_all_bn_eval(wrapper)

            for x, y, idx in train_loader_det:
                x = x.to(device, non_blocking=True)
                if channels_last and x.dim() == 4 and device.type == "cuda":
                    x = x.contiguous(memory_format=torch.channels_last)
                y = _as_long(y, device)
                idx = _as_long(idx, device)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=amp, enabled=use_amp):
                    logits = wrapper(x, idx=idx)
                    loss = F.cross_entropy(logits, y)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()

            sched.step()

            if (ep % log_every) == 0:
                tr = eval_simple_acc(wrapper, train_eval_loader_det, device, amp_dtype=amp_dtype, channels_last=channels_last)
                te = eval_simple_acc(wrapper, test_loader_det, device, amp_dtype=amp_dtype, channels_last=channels_last)
                print(f"    [V-train ep {ep:03d}/{epochs}] train_acc={tr*100:.2f}% test_acc={te*100:.2f}% lr={sched.get_last_lr()[0]:.3e}")

        return wrapper.base  # return trained base weights

    finally:
        wrapper.close()


# -------------------------
# Combo evaluation (gate x value)
# -------------------------
@torch.no_grad()
def eval_combo(
    gate_name: str,
    val_name: str,
    sites: List[str],
    site_to_pi_all: Dict[str, torch.Tensor],
    site_to_mask_all: Dict[str, torch.Tensor],
    intervention_mode: str,
    value_model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    amp_dtype: str,
    channels_last: bool,
) -> Dict[str, object]:
    # Wrap the provided value model with the provided gate intervention
    base = value_model.to(device)
    if channels_last and device.type == "cuda":
        base = base.to(memory_format=torch.channels_last)

    wrapper = IntervenedResNet18(
        base=base,
        sites=sites,
        site_to_pi_all=site_to_pi_all,
        site_to_mask_all=site_to_mask_all,
        intervention_mode=intervention_mode,
    ).to(device)

    try:
        tr_acc, cm_tr = eval_with_confusion(wrapper, train_loader, device, num_classes, amp_dtype=amp_dtype, channels_last=channels_last)
        te_acc, cm_te = eval_with_confusion(wrapper, test_loader, device, num_classes, amp_dtype=amp_dtype, channels_last=channels_last)
        return {
            "gate": gate_name,
            "intervention_mode": intervention_mode,
            "value": val_name,
            "train_acc": float(tr_acc),
            "test_acc": float(te_acc),
            "cm_train": cm_tr.tolist(),
            "cm_test": cm_te.tolist(),
        }
    finally:
        wrapper.close()


def print_matrix(title: str, rows: List[str], cols: List[str], values: Dict[Tuple[str, str], float]):
    print("\n" + title)
    header = " " * 16 + "".join([f"{c:>16s}" for c in cols])
    print(header)
    for r in rows:
        line = f"{r:>16s}"
        for c in cols:
            v = values[(r, c)]
            line += f"{(100.0*v):16.2f}"
        print(line)


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./runs/gate_synergy_matrix_resnet18")
    ap.add_argument("--dataset", type=str, default="cifar10",
                    choices=["svhn", "mnist", "fashionmnist", "cifar10", "cifar100"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    # Baseline training
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--eval_batch_size", type=int, default=1024)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--prefetch_factor", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--log_every", type=int, default=1)

    # Optional augmentation for baseline ONLY (value training uses deterministic loader)
    ap.add_argument("--augment", action="store_true", default=False)

    # Gates
    ap.add_argument("--sites", type=str, nargs="+", default=default_gate_sites_all(),
                    help=f"True gate sites for gates/interventions. Supported: {list(SITE_TO_CHANNELS.keys())}")
    ap.add_argument("--gate_mode", type=str, default="tau", choices=["tau", "topk"])
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--good_gate_noop", action="store_true", default=True,
                    help="If set, g_good applies identity permute + all-ones mask (true no-op intervention).")
    ap.add_argument("--no_good_gate_noop", action="store_false", dest="good_gate_noop",
                    help="Use legacy g_good behavior (identity permute + mask=G_good).")
    ap.add_argument("--add_bad_controls", action="store_true", default=True,
                    help="Add bad_perm (permute-only) and bad_mask (mask-only) control gate conditions.")
    ap.add_argument("--no_add_bad_controls", action="store_false", dest="add_bad_controls",
                    help="Disable bad_perm/bad_mask controls.")

    # Scramble (IMPORTANT: we scramble ALL selected sites)
    ap.add_argument("--scramble_swaps_per_row", type=float, default=32.0,
                    help="accepted swaps per row (total accepted swaps = swaps_per_row * N_total) PER SITE")
    ap.add_argument("--max_tries_per_accept", type=int, default=25)
    ap.add_argument("--scramble_max_attempts_total", type=int, default=0,
                    help="hard cap on total swap attempts per site; 0 = auto")
    ap.add_argument("--scramble_progress_every", type=int, default=50000,
                    help="print progress every N accepted swaps (CPU scramble is slow; smaller = more frequent updates)")
    ap.add_argument("--bias_medium_rows", action="store_true", default=True)

    # Value training under fixed gates (Option C endpoints)
    ap.add_argument("--v_epochs", type=int, default=50)
    ap.add_argument("--v_lr", type=float, default=0.01)
    ap.add_argument("--v_wd", type=float, default=5e-4)
    ap.add_argument("--v_freeze_fc_only", action="store_true", help="train only fc under fixed gates")
    ap.add_argument("--v_bn_eval", action="store_true", default=True,
                    help="force all BN layers to eval() during value training (prevents BN stat mismatch)")
    ap.add_argument("--v_bn_recalibrate", action="store_true", default=True,
                    help="Recompute BN running stats under each training gate condition after value training.")
    ap.add_argument("--v_bn_recalib_epochs", type=int, default=1,
                    help="Number of forward-only epochs for BN recalibration.")
    ap.add_argument("--v_bn_recalib_max_batches", type=int, default=0,
                    help="Cap BN recalibration batches per epoch; 0 = full loader.")
    ap.add_argument("--v_log_every", type=int, default=1)

    # Matrix toggles
    ap.add_argument("--do_2x2", action="store_true")
    ap.add_argument("--do_3x3", action="store_true")

    # Perf flags
    ap.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--tf32", action="store_true", default=True)
    ap.add_argument("--channels_last", action="store_true", default=True)
    ap.add_argument("--no_normalize", action="store_true", default=False)

    # Save model checkpoints
    ap.add_argument("--save_models", action="store_true", default=False)

    args = ap.parse_args()

    if not args.do_2x2 and not args.do_3x3:
        args.do_2x2 = True
        args.do_3x3 = True

    for s in args.sites:
        if s not in SITE_TO_CHANNELS:
            raise ValueError(f"Unsupported site: {s}. Supported: {list(SITE_TO_CHANNELS.keys())}")

    ensure_dir(args.outdir)
    set_seed(args.seed)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")
    enable_speed_flags(device, tf32=args.tf32)

    print(f"Runtime device: {device}")
    if device.type == "cuda":
        try:
            print(f"CUDA device: {torch.cuda.get_device_name(device)}")
        except Exception:
            pass

    # -------------------------
    # Data
    # -------------------------
    train_base, test_base, num_classes = get_dataset(args.dataset, args.root, normalize=(not args.no_normalize))
    N_train, N_test = len(train_base), len(test_base)
    N_total = N_train + N_test

    # Deterministic datasets with global indices
    train_ds_det = IndexedDataset(train_base, offset=0)
    test_ds_det  = IndexedDataset(test_base, offset=N_train)
    full_ds_det  = ConcatIndexDataset(train_ds_det, test_ds_det)

    # Optional augmentation for baseline training only (but keep global indices)
    if args.augment and args.dataset in ["cifar10", "cifar100"]:
        mean = (0.4914, 0.4822, 0.4465)
        std  = (0.2470, 0.2435, 0.2616)
        tf_aug = [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
        ]
        if not args.no_normalize:
            tf_aug.append(T.Normalize(mean, std))
        tf_aug = T.Compose(tf_aug)

        base_cls = torchvision.datasets.CIFAR10 if args.dataset == "cifar10" else torchvision.datasets.CIFAR100
        train_aug = base_cls(root=args.root, train=True, download=True, transform=tf_aug)
        train_ds_aug = IndexedDataset(train_aug, offset=0)
    else:
        train_ds_aug = train_ds_det  # deterministic

    loader_kwargs = dict(
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )

    train_loader_aug = DataLoader(train_ds_aug, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    train_loader_det = DataLoader(train_ds_det, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    train_eval_det   = DataLoader(train_ds_det, batch_size=args.eval_batch_size, shuffle=False, **loader_kwargs)
    test_loader_det  = DataLoader(test_ds_det,  batch_size=args.eval_batch_size, shuffle=False, **loader_kwargs)
    full_loader_det  = DataLoader(full_ds_det,  batch_size=args.eval_batch_size, shuffle=False, **loader_kwargs)

    # -------------------------
    # 1) Train baseline -> W*
    # -------------------------
    print("\n== Train baseline ResNet18 (W*) ==")
    gate_good_model = resnet18_truegates(num_classes=num_classes).to(device)
    if args.channels_last and device.type == "cuda":
        gate_good_model = gate_good_model.to(memory_format=torch.channels_last)

    gate_good_model = train_baseline_resnet(
        model=gate_good_model,
        train_loader=train_loader_aug,
        train_eval_loader=train_eval_det,
        test_loader=test_loader_det,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        wd=args.wd,
        amp_dtype=args.amp_dtype,
        channels_last=args.channels_last,
        log_every=args.log_every,
    )

    base_train = eval_simple_acc(gate_good_model, train_eval_det, device, amp_dtype=args.amp_dtype, channels_last=args.channels_last)
    base_test  = eval_simple_acc(gate_good_model, test_loader_det,  device, amp_dtype=args.amp_dtype, channels_last=args.channels_last)
    print(f"[baseline final] train_acc={base_train*100:.2f}% test_acc={base_test*100:.2f}%")

    # W* copy (V_star)
    V_star = resnet18_truegates(num_classes=num_classes).to(device)
    V_star.load_state_dict(gate_good_model.state_dict(), strict=True)

    # -------------------------
    # 2) Random-init net (W0) for init gates + V_init
    # -------------------------
    print("\n== Build random-init ResNet18 (W0) ==")
    set_seed(args.seed + 12345)
    init_model = resnet18_truegates(num_classes=num_classes).to(device)
    if args.channels_last and device.type == "cuda":
        init_model = init_model.to(memory_format=torch.channels_last)
    set_seed(args.seed)

    # -------------------------
    # 3) Capture gates on [train;test] for trained net (g_good) and random-init (g_init)
    # -------------------------
    print("\n== Capture gates on [train;test] for trained net (g_good) ==")
    G_good_by_site = capture_gates_multi_site(
        model=gate_good_model,
        sites=args.sites,
        full_loader_det=full_loader_det,
        device=device,
        num_samples_total=N_total,
        gate_mode=args.gate_mode,
        tau=args.tau,
        topk=args.topk,
        amp_dtype=args.amp_dtype,
        channels_last=args.channels_last,
    )

    print("\n== Capture gates on [train;test] for random-init net (g_init) ==")
    G_init_by_site = capture_gates_multi_site(
        model=init_model,
        sites=args.sites,
        full_loader_det=full_loader_det,
        device=device,
        num_samples_total=N_total,
        gate_mode=args.gate_mode,
        tau=args.tau,
        topk=args.topk,
        amp_dtype=args.amp_dtype,
        channels_last=args.channels_last,
    )

    # -------------------------
    # 4) Build g_bad by degree-preserving scramble of g_good for EVERY site (scramble all gates)
    # -------------------------
    print("\n== Build g_bad by degree-preserving scramble of g_good (ALL sites) ==")
    swaps_target = int(round(args.scramble_swaps_per_row * N_total))
    print(f"  N_total={N_total}  swaps_target_per_site={swaps_target}  (swaps_per_row={args.scramble_swaps_per_row})")
    scramble_stats: Dict[str, dict] = {}
    G_bad_by_site: Dict[str, torch.Tensor] = {}

    for si, site in enumerate(args.sites):
        print(f"  Scrambling site {site} (C={SITE_TO_CHANNELS[site]}) ...")
        G0 = G_good_by_site[site]  # CPU bool [N,C]
        G_bad, st = degree_preserving_scramble_double(
            G_torch=G0,
            swaps_target=swaps_target,
            seed=args.seed + 10007 + 97 * si,
            max_tries_per_accept=args.max_tries_per_accept,
            max_attempts_total=args.scramble_max_attempts_total,
            progress_every=args.scramble_progress_every,
            bias_medium_rows=args.bias_medium_rows,
        )
        # sanity: exact degrees
        if st.row_sum_maxdiff != 0 or st.col_sum_maxdiff != 0:
            raise RuntimeError(f"Degree preservation violated at site {site}: rowdiff={st.row_sum_maxdiff} coldiff={st.col_sum_maxdiff}")
        G_bad_by_site[site] = G_bad
        scramble_stats[site] = {
            "swaps_attempted": st.swaps_attempted,
            "swaps_accepted": st.swaps_accepted,
            "acceptance_rate": st.acceptance_rate,
            "edge_overlap_with_original": st.edge_overlap_with_original,
            "row_sum_maxdiff": st.row_sum_maxdiff,
            "col_sum_maxdiff": st.col_sum_maxdiff,
            "time_sec": st.time_sec,
        }
        print(f"    overlap={st.edge_overlap_with_original:.4f} acc_rate={st.acceptance_rate:.4f} time={st.time_sec:.1f}s")

    # -------------------------
    # 5) Build interventions for g_good, g_bad, g_init
    #    We precompute per-site:
    #      pi_all: [N,C] target->source
    #      mask_all: [N,C] bool target gate
    # -------------------------
    print("\n== Build interventions (pi + mask + mode) ==")

    gate_conditions = ["good", "bad", "init"]
    if args.add_bad_controls:
        gate_conditions += ["bad_perm", "bad_mask"]
    cond_site_to_pi: Dict[str, Dict[str, torch.Tensor]] = {c: {} for c in gate_conditions}
    cond_site_to_mask: Dict[str, Dict[str, torch.Tensor]] = {c: {} for c in gate_conditions}
    cond_intervention_mode: Dict[str, str] = {c: "combined" for c in gate_conditions}
    cond_intervention_mode["bad"] = "combined"
    cond_intervention_mode["init"] = "combined"
    if args.add_bad_controls:
        cond_intervention_mode["bad_perm"] = "permute_only"
        cond_intervention_mode["bad_mask"] = "mask_only"

    for site in args.sites:
        C = SITE_TO_CHANNELS[site]
        ones_mask = torch.ones((N_total, C), dtype=torch.bool, device="cpu")

        # g_good: identity pi; optionally true no-op mask=all ones
        cond_site_to_pi["good"][site] = identity_pi(N_total, C)
        cond_site_to_mask["good"][site] = ones_mask if args.good_gate_noop else G_good_by_site[site]

        # g_bad: pi(good->bad), mask=G_bad
        print(f"  computing pi for g_bad at {site} ...")
        cond_site_to_pi["bad"][site] = compute_pi_from_G(G_good_by_site[site], G_bad_by_site[site])
        cond_site_to_mask["bad"][site] = G_bad_by_site[site]
        if args.add_bad_controls:
            # permute-only control: use bad pi but no mask effect
            cond_site_to_pi["bad_perm"][site] = cond_site_to_pi["bad"][site]
            cond_site_to_mask["bad_perm"][site] = ones_mask
            # mask-only control: use bad mask but no channel reassignment
            cond_site_to_pi["bad_mask"][site] = identity_pi(N_total, C)
            cond_site_to_mask["bad_mask"][site] = G_bad_by_site[site]

        # g_init: identity pi, mask=G_init  (gate function differs)
        cond_site_to_pi["init"][site] = identity_pi(N_total, C)
        cond_site_to_mask["init"][site] = G_init_by_site[site]

    # -------------------------
    # 6) Evaluate V = W* under each gate (trueW diagnostic)
    # -------------------------
    print("\n== Evaluate V = W* under each gate (trueW) ==")
    trueW_under_gates = {}
    for gname in gate_conditions:
        out = eval_combo(
            gate_name=gname,
            val_name="W_star",
            sites=args.sites,
            site_to_pi_all=cond_site_to_pi[gname],
            site_to_mask_all=cond_site_to_mask[gname],
            intervention_mode=cond_intervention_mode[gname],
            value_model=V_star,
            train_loader=train_eval_det,
            test_loader=test_loader_det,
            device=device,
            num_classes=num_classes,
            amp_dtype=args.amp_dtype,
            channels_last=args.channels_last,
        )
        trueW_under_gates[gname] = out
        print(f"  trueW under g_{gname}: train={out['train_acc']*100:.2f}% test={out['test_acc']*100:.2f}%")

    # -------------------------
    # 7) Train value nets under fixed gates (Option C endpoints)
    #     Initialize from W* for V_good and V_bad.
    # -------------------------
    print("\n== Train value nets under fixed gates (Option C endpoints) ==")

    # V_good
    print("  Training V_good under g_good ...")
    V_good = resnet18_truegates(num_classes=num_classes).to(device)
    V_good.load_state_dict(V_star.state_dict(), strict=True)
    V_good = train_value_under_gates_resnet(
        value_model_init=V_good,
        sites=args.sites,
        site_to_pi_all=cond_site_to_pi["good"],
        site_to_mask_all=cond_site_to_mask["good"],
        intervention_mode=cond_intervention_mode["good"],
        train_loader_det=train_loader_det,
        train_eval_loader_det=train_eval_det,
        test_loader_det=test_loader_det,
        device=device,
        epochs=args.v_epochs,
        lr=args.v_lr,
        wd=args.v_wd,
        amp_dtype=args.amp_dtype,
        channels_last=args.channels_last,
        freeze_fc_only=args.v_freeze_fc_only,
        bn_eval=args.v_bn_eval,
        log_every=args.v_log_every,
    )
    if args.v_bn_recalibrate:
        print("  Recalibrating BN stats for V_good under g_good ...")
        recalibrate_bn_stats_under_gates(
            value_model=V_good,
            sites=args.sites,
            site_to_pi_all=cond_site_to_pi["good"],
            site_to_mask_all=cond_site_to_mask["good"],
            train_loader_det=train_eval_det,
            device=device,
            intervention_mode=cond_intervention_mode["good"],
            amp_dtype=args.amp_dtype,
            channels_last=args.channels_last,
            recalib_epochs=args.v_bn_recalib_epochs,
            recalib_max_batches=args.v_bn_recalib_max_batches,
        )

    # V_bad
    print("  Training V_bad under g_bad ...")
    V_bad = resnet18_truegates(num_classes=num_classes).to(device)
    V_bad.load_state_dict(V_star.state_dict(), strict=True)
    V_bad = train_value_under_gates_resnet(
        value_model_init=V_bad,
        sites=args.sites,
        site_to_pi_all=cond_site_to_pi["bad"],
        site_to_mask_all=cond_site_to_mask["bad"],
        intervention_mode=cond_intervention_mode["bad"],
        train_loader_det=train_loader_det,
        train_eval_loader_det=train_eval_det,
        test_loader_det=test_loader_det,
        device=device,
        epochs=args.v_epochs,
        lr=args.v_lr,
        wd=args.v_wd,
        amp_dtype=args.amp_dtype,
        channels_last=args.channels_last,
        freeze_fc_only=args.v_freeze_fc_only,
        bn_eval=args.v_bn_eval,
        log_every=args.v_log_every,
    )
    if args.v_bn_recalibrate:
        print("  Recalibrating BN stats for V_bad under g_bad ...")
        recalibrate_bn_stats_under_gates(
            value_model=V_bad,
            sites=args.sites,
            site_to_pi_all=cond_site_to_pi["bad"],
            site_to_mask_all=cond_site_to_mask["bad"],
            train_loader_det=train_eval_det,
            device=device,
            intervention_mode=cond_intervention_mode["bad"],
            amp_dtype=args.amp_dtype,
            channels_last=args.channels_last,
            recalib_epochs=args.v_bn_recalib_epochs,
            recalib_max_batches=args.v_bn_recalib_max_batches,
        )

    # V_init (no training)
    V_init = init_model

    value_nets = {
        "V_good": V_good,
        "V_bad": V_bad,
        "V_init": V_init,
    }

    # -------------------------
    # 8) Evaluate 2x2 and 3x3 matrices
    # -------------------------
    results = {
        "config": vars(args),
        "baseline": {"train_acc": float(base_train), "test_acc": float(base_test)},
        "gate_condition_modes": cond_intervention_mode,
        "good_gate_noop": bool(args.good_gate_noop),
        "scramble_stats_by_site": scramble_stats,
        "trueW_under_gates": trueW_under_gates,
        "matrices": {},
    }

    if args.do_2x2:
        print("\n== 2x2 matrix: gates {good,bad} x values {V_good,V_bad} ==")
        gates_2 = ["good", "bad"]
        vals_2 = ["V_good", "V_bad"]
        mat2 = {}
        mat2_cells = {}

        for g in gates_2:
            for v in vals_2:
                out = eval_combo(
                    gate_name=g,
                    val_name=v,
                    sites=args.sites,
                    site_to_pi_all=cond_site_to_pi[g],
                    site_to_mask_all=cond_site_to_mask[g],
                    intervention_mode=cond_intervention_mode[g],
                    value_model=value_nets[v],
                    train_loader=train_eval_det,
                    test_loader=test_loader_det,
                    device=device,
                    num_classes=num_classes,
                    amp_dtype=args.amp_dtype,
                    channels_last=args.channels_last,
                )
                mat2_cells[(g, v)] = out["test_acc"]
                mat2[f"{g}__{v}"] = out
                print(f"  (g_{g}, {v}): train={out['train_acc']*100:.2f}% test={out['test_acc']*100:.2f}%")

        print_matrix("2x2 TEST accuracy (%)", rows=gates_2, cols=vals_2, values=mat2_cells)
        results["matrices"]["2x2"] = mat2

    if args.do_3x3:
        print("\n== 3x3 matrix: gates {good,bad,init} x values {V_good,V_bad,V_init} ==")
        gates_3 = ["good", "bad", "init"]
        vals_3 = ["V_good", "V_bad", "V_init"]
        mat3 = {}
        mat3_cells = {}

        for g in gates_3:
            for v in vals_3:
                out = eval_combo(
                    gate_name=g,
                    val_name=v,
                    sites=args.sites,
                    site_to_pi_all=cond_site_to_pi[g],
                    site_to_mask_all=cond_site_to_mask[g],
                    intervention_mode=cond_intervention_mode[g],
                    value_model=value_nets[v],
                    train_loader=train_eval_det,
                    test_loader=test_loader_det,
                    device=device,
                    num_classes=num_classes,
                    amp_dtype=args.amp_dtype,
                    channels_last=args.channels_last,
                )
                mat3_cells[(g, v)] = out["test_acc"]
                mat3[f"{g}__{v}"] = out
                print(f"  (g_{g}, {v}): train={out['train_acc']*100:.2f}% test={out['test_acc']*100:.2f}%")

        print_matrix("3x3 TEST accuracy (%)", rows=gates_3, cols=vals_3, values=mat3_cells)
        results["matrices"]["3x3"] = mat3

    if args.add_bad_controls:
        print("\n== Control evals: gates {bad_perm,bad_mask} x values {V_good,V_bad,V_init} ==")
        gates_c = ["bad_perm", "bad_mask"]
        vals_c = ["V_good", "V_bad", "V_init"]
        ctrl = {}
        for g in gates_c:
            for v in vals_c:
                out = eval_combo(
                    gate_name=g,
                    val_name=v,
                    sites=args.sites,
                    site_to_pi_all=cond_site_to_pi[g],
                    site_to_mask_all=cond_site_to_mask[g],
                    intervention_mode=cond_intervention_mode[g],
                    value_model=value_nets[v],
                    train_loader=train_eval_det,
                    test_loader=test_loader_det,
                    device=device,
                    num_classes=num_classes,
                    amp_dtype=args.amp_dtype,
                    channels_last=args.channels_last,
                )
                ctrl[f"{g}__{v}"] = out
                print(f"  (g_{g}, {v}): train={out['train_acc']*100:.2f}% test={out['test_acc']*100:.2f}%")
        results["matrices"]["controls"] = ctrl

    # Optionally save models
    if args.save_models:
        torch.save(V_star.state_dict(), os.path.join(args.outdir, "V_star_Wstar.pt"))
        torch.save(V_good.state_dict(), os.path.join(args.outdir, "V_good.pt"))
        torch.save(V_bad.state_dict(), os.path.join(args.outdir, "V_bad.pt"))
        torch.save(V_init.state_dict(), os.path.join(args.outdir, "V_init_W0.pt"))

    outpath = os.path.join(args.outdir, "results_synergy_matrix_resnet18.json")
    save_json(results, outpath)
    print(f"\nSaved results: {outpath}")


if __name__ == "__main__":
    main()
