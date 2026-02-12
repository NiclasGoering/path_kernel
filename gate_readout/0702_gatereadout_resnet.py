#!/usr/bin/env python3
"""
gate_vs_weight_probes_resnet18_gatesonly.py

ResNet-18 (CIFAR-style) with *correct* ReLU gating capture:
  - Custom BasicBlock with relu1 and relu2 modules
  - We hook *pre-activation* to relu2 (i.e., AFTER residual add) => the true gate location

At TRAIN-accuracy thresholds 10,20,...,100 (first crossing), we fit fast streaming ridge probes on:

  1) Gates-only features from true-gate sites (stem relu0 + all block relu2):
       For each site s with pre-ReLU tensor z_s [B,C,H,W]:
         pos_frac_s [B,C] = mean_{h,w} 1[z_s > 0]
       Gate features:
         - continuous: concat(pos_frac_s)  (float)
         - binary topk-per-site: for each site, keep topk channels by pos_frac_s
         - binary tau-per-site: pos_frac_s > tau (less recommended)

     Additionally, we evaluate gates in:
         - full dimension (D_total)
         - random-projected to 512 dims (fixed random matrix; same for train/test)

  2) Penultimate features: flatten(avgpool(layer4_out)) => [B,C4]

  3) "Weights-only / no-gates" control: SAME weights but ALL nn.ReLU replaced by Identity
     during feature extraction (model.eval so BN uses running stats). This destroys gating.

Outputs:
  outdir/results.json

Recommended for your use-case:
  --gate_mode topk
  --topk 16   (or 32)
  --use_all_sites
  --do_gate_cont
  --do_gate_bin
  --do_gate_rp512

Example:
  python gate_vs_weight_probes_resnet18_gatesonly.py \
    --dataset cifar10 --device cuda --epochs 300 --batch_size 512 --lr 0.1 --wd 5e-4 \
    --amp_dtype bf16 --outdir runs/resnet18_truegates_cifar10 \
    --gate_mode topk --topk 16 \
    --do_gate_cont --do_gate_bin --do_gate_rp512 \
    --probe_train_max 50000 --probe_test_max 10000
"""

import os, json, time, math, random, argparse
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T


# -----------------------------
# Repro / speed
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def enable_speed_flags(device: torch.device, tf32: bool = True):
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda":
        if tf32:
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


def _autocast_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if amp_dtype is not None and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()

def _as_long(y, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(y):
        return y.to(device=device, dtype=torch.long, non_blocking=True)
    return torch.tensor(y, device=device, dtype=torch.long)


def _str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got: {v}")


def _parse_threshold_list(s: str) -> List[float]:
    """
    Parse comma-separated thresholds into fractions in [0,1].
    Accepts either fractions (e.g. 0.25) or percentages (e.g. 25).
    """
    if s is None:
        return [0.1, 0.25, 0.5, 0.75, 1.0]
    vals: List[float] = []
    for tok in str(s).split(","):
        t = tok.strip()
        if not t:
            continue
        v = float(t)
        if v > 1.0:
            v = v / 100.0
        if v < 0.0 or v > 1.0:
            raise ValueError(f"Threshold out of range [0,1]: {t}")
        vals.append(v)
    if not vals:
        raise ValueError("No valid thresholds parsed")
    vals = sorted(set(vals))
    return vals


# -----------------------------
# Dataset
# -----------------------------
class IndexedDataset(Dataset):
    def __init__(self, base: Dataset, offset: int = 0):
        self.base = base
        self.offset = int(offset)
    def __len__(self):
        return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]
        return x, int(y), idx + self.offset

def get_dataset(name: str, root: str, train: bool, download: bool = True, normalize: bool = True):
    name = name.lower()

    if name in ["cifar10", "cifar100"]:
        mean = (0.4914, 0.4822, 0.4465)
        std  = (0.2470, 0.2435, 0.2616)
        num_classes = 10 if name == "cifar10" else 100
        base = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
        tfm = [T.ToTensor()]
        if normalize:
            tfm.append(T.Normalize(mean, std))
        ds = base(root=root, train=train, transform=T.Compose(tfm), download=download)
        return ds, num_classes

    if name == "svhn":
        mean = (0.4377, 0.4438, 0.4728)
        std  = (0.1980, 0.2010, 0.1970)
        tfm = [T.ToTensor()]
        if normalize:
            tfm.append(T.Normalize(mean, std))
        split = "train" if train else "test"
        ds = torchvision.datasets.SVHN(root=root, split=split, transform=T.Compose(tfm), download=download)
        return ds, 10

    if name in ["mnist", "fashionmnist"]:
        mean = (0.1307,) if name == "mnist" else (0.2860,)
        std  = (0.3081,) if name == "mnist" else (0.3530,)
        base = torchvision.datasets.MNIST if name == "mnist" else torchvision.datasets.FashionMNIST
        tfm = [T.Resize(32), T.ToTensor()]
        if normalize:
            tfm.append(T.Normalize(mean, std))
        ds1 = base(root=root, train=train, transform=T.Compose(tfm), download=download)
        class To3Ch(Dataset):
            def __init__(self, inner): self.inner = inner
            def __len__(self): return len(self.inner)
            def __getitem__(self, idx):
                x, y = self.inner[idx]
                return x.repeat(3,1,1), y
        return To3Ch(ds1), 10

    raise ValueError(f"Unknown dataset: {name}")


# -----------------------------
# Custom ResNet18 (CIFAR-style) with explicit relu1/relu2
# -----------------------------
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
        self.relu2 = nn.ReLU(inplace=True)  # <-- true gate after residual add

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
    def __init__(self, block, layers, num_classes=10, width_mult: float = 1.0):
        super().__init__()
        if float(width_mult) <= 0.0:
            raise ValueError(f"width_mult must be > 0, got {width_mult}")
        self.width_mult = float(width_mult)

        def W(c: int) -> int:
            return max(1, int(round(float(c) * self.width_mult)))

        c1, c2, c3, c4 = W(64), W(128), W(256), W(512)

        self.inplanes = c1
        # CIFAR stem
        self.conv1 = nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.relu0 = nn.ReLU(inplace=True)  # <-- gate site after stem BN
        self.maxpool = nn.Identity()

        self.layer1 = self._make_layer(block, c1, layers[0], stride=1)
        self.layer2 = self._make_layer(block, c2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, c3, layers[2], stride=2)
        self.layer4 = self._make_layer(block, c4, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(c4 * block.expansion, num_classes)

        # init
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

        layers = []
        layers.append(block(self.inplanes, planes, stride=stride, downsample=downsample))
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
        feats = self.forward_features(x)
        return self.fc(feats)

def resnet18_truegates(num_classes: int, width_mult: float = 1.0) -> nn.Module:
    return ResNetTrueGates(BasicBlockTrueGates, [2,2,2,2], num_classes=num_classes, width_mult=width_mult)


# -----------------------------
# Module getter
# -----------------------------
def get_module_by_name(model: nn.Module, dotted: str) -> nn.Module:
    obj = model
    for part in dotted.split("."):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


# -----------------------------
# Degree-preserving gate scrambling toolkit
# -----------------------------
def gate_from_bn_preact(
    z: torch.Tensor,
    mode: str = "topk",
    tau: float = 0.5,
    topk: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build binary gates from a pre-ReLU tensor.

    Args:
        z: torch.Tensor [N,C,H,W] on any device.
        mode: "tau" or "topk".
        tau: threshold for tau mode.
        topk: per-sample active channels for topk mode.
    Returns:
        G: CPU torch.bool [N,C]
        S: CPU torch.float16 [N,C] (teacher scores = pos_frac)
    """
    if z.dim() != 4:
        raise ValueError(f"Expected z with shape [N,C,H,W], got {tuple(z.shape)}")
    pos_frac = (z > 0).to(torch.float32).mean(dim=(2, 3))  # [N,C]
    S = pos_frac.detach().to(device="cpu", dtype=torch.float16)
    mode = str(mode).lower()
    if mode == "tau":
        G = (pos_frac > float(tau))
    elif mode == "topk":
        G = _stable_topk_mask(pos_frac, k=int(topk))
    else:
        raise ValueError(f"Unknown gate mode: {mode}")
    return G.detach().to(device="cpu", dtype=torch.bool), S


def _build_csr_from_bool_np(G_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    G_np = np.ascontiguousarray(G_np)
    rows, cols = np.nonzero(G_np)
    if rows.size > 1:
        order = np.lexsort((cols, rows))
        rows = rows[order]
        cols = cols[order]
    rows = rows.astype(np.int32, copy=False)
    cols = cols.astype(np.int32, copy=False)
    N = int(G_np.shape[0])
    deg = np.bincount(rows, minlength=N).astype(np.int32, copy=False)
    indptr = np.zeros(N + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(deg, dtype=np.int64)
    return indptr, cols.astype(np.int32, copy=False), rows


def _build_bitset_from_edges(rows: np.ndarray, cols: np.ndarray, N: int, C: int, chunk: int = 5_000_000) -> np.ndarray:
    words = (C + 63) // 64
    B = np.zeros((N, words), dtype=np.uint64)
    one = np.uint64(1)
    for s in range(0, len(cols), chunk):
        r = rows[s:s + chunk]
        c = cols[s:s + chunk].astype(np.int32, copy=False)
        w = (c >> 6).astype(np.int32, copy=False)
        b = (c & 63).astype(np.uint64, copy=False)
        m = one << b
        np.bitwise_or.at(B, (r, w), m)
    return B


def _stable_topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    """
    Deterministic top-k mask with tie-break by channel index.
    """
    if scores.dim() != 2:
        raise ValueError(f"Expected scores [B,C], got {tuple(scores.shape)}")
    B, C = scores.shape
    k = int(min(max(0, int(k)), C))
    out = torch.zeros((B, C), dtype=torch.bool, device=scores.device)
    if k == 0:
        return out
    eps = 1e-12
    ch = torch.arange(C, device=scores.device, dtype=torch.float32)[None, :]
    adj = scores.to(torch.float32) + eps * ch
    _, idx = torch.topk(adj, k=k, dim=1, largest=True, sorted=True)
    out.scatter_(1, idx, True)
    return out


def _bit_has(B: np.ndarray, r: int, c: int) -> bool:
    w = c >> 6
    b = c & 63
    return ((B[r, w] >> np.uint64(b)) & np.uint64(1)) != 0


def _bit_set(B: np.ndarray, r: int, c: int):
    w = c >> 6
    b = c & 63
    B[r, w] |= (np.uint64(1) << np.uint64(b))


def _bit_clear(B: np.ndarray, r: int, c: int):
    w = c >> 6
    b = c & 63
    B[r, w] &= ~(np.uint64(1) << np.uint64(b))


def expected_overlap_floor_config_model(G_bool_cpu: torch.Tensor) -> float:
    """
    Configuration-model expected overlap approximation:
      E[overlap] ~= (1/E^2) * sum_{(i,c) in E0} k_i * l_c
    """
    if not (torch.is_tensor(G_bool_cpu) and G_bool_cpu.device.type == "cpu" and G_bool_cpu.dtype == torch.bool):
        raise ValueError("G_bool_cpu must be a CPU torch.bool tensor with shape [N,C]")
    if G_bool_cpu.dim() != 2:
        raise ValueError(f"Expected [N,C], got shape {tuple(G_bool_cpu.shape)}")

    G_np = G_bool_cpu.numpy()
    N, _ = G_np.shape
    row_deg = G_np.sum(axis=1, dtype=np.int64)
    col_deg = G_np.sum(axis=0, dtype=np.int64)
    E = int(row_deg.sum())
    if E == 0:
        return 0.0

    indptr, indices, _ = _build_csr_from_bool_np(G_np)
    acc = 0.0
    for r in range(N):
        s, e = int(indptr[r]), int(indptr[r + 1])
        if s == e:
            continue
        acc += float(row_deg[r]) * float(col_deg[indices[s:e]].sum(dtype=np.int64))
    return float(acc / (float(E) * float(E)))


def degree_preserving_rewire(
    G_torch: torch.Tensor,
    swaps_target: int,
    seed: int,
    max_tries_per_accept: int = 50,
    curve_points: int = 10,
    move: str = "double",
    cycle_L: int = 8,
    objective: str = "uniform",
    temp0: float = 0.2,
    temp_decay: float = 0.999999,
    scores_S: Optional[torch.Tensor] = None,
    bias_medium_rows: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Degree-preserving rewiring by double-edge swaps or L-cycles.
    Temperature decays after each accepted move.
    """
    if not (torch.is_tensor(G_torch) and G_torch.device.type == "cpu" and G_torch.dtype == torch.bool and G_torch.dim() == 2):
        raise ValueError("G_torch must be CPU torch.bool [N,C]")
    if swaps_target < 0:
        raise ValueError("swaps_target must be >= 0")
    move = str(move).lower()
    objective = str(objective).lower()
    if move not in {"double", "cycle"}:
        raise ValueError("move must be 'double' or 'cycle'")
    if objective not in {"uniform", "min_overlap", "max_score"}:
        raise ValueError("objective must be 'uniform' | 'min_overlap' | 'max_score'")
    if move == "cycle" and cycle_L < 3:
        raise ValueError("cycle_L must be >= 3 for cycle move")
    if objective == "max_score":
        if scores_S is None:
            raise ValueError("scores_S is required for objective='max_score'")
        if not (scores_S.device.type == "cpu" and scores_S.shape == G_torch.shape):
            raise ValueError("scores_S must be CPU tensor with shape [N,C]")

    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    G_np = G_torch.numpy().astype(np.bool_, copy=False)
    N, C = G_np.shape
    indptr, indices_init, rows_edges = _build_csr_from_bool_np(G_np)
    indices = indices_init.copy()
    E = int(indices.size)
    row_deg = (indptr[1:] - indptr[:-1]).astype(np.int32, copy=False)

    if bias_medium_rows:
        eligible = np.where((row_deg > 0) & (row_deg < C))[0].astype(np.int32, copy=False)
    else:
        eligible = np.where(row_deg > 0)[0].astype(np.int32, copy=False)
    min_rows = 2 if move == "double" else int(cycle_L)
    if eligible.size < min_rows or E == 0 or swaps_target == 0:
        out = G_torch.clone()
        stats = {
            "swaps_attempted": 0,
            "swaps_accepted": 0,
            "acceptance_rate": 0.0,
            "edge_overlap_with_original": 1.0 if E > 0 else 0.0,
            "row_sum_maxdiff": 0,
            "col_sum_maxdiff": 0,
            "time_sec": float(time.time() - t0),
            "rewire_curve_est_overlap": [[0, 1.0 if E > 0 else 0.0, float(temp0)]],
            "config": {
                "swaps_target": int(swaps_target), "seed": int(seed), "max_tries_per_accept": int(max_tries_per_accept),
                "curve_points": int(curve_points), "move": move, "cycle_L": int(cycle_L), "objective": objective,
                "temp0": float(temp0), "temp_decay": float(temp_decay), "bias_medium_rows": bool(bias_medium_rows),
            },
        }
        return out, stats

    cols_edges = indices_init.astype(np.int32, copy=False)
    B0 = _build_bitset_from_edges(rows_edges, cols_edges, N=N, C=C)
    B = B0.copy()
    S_np = scores_S.to(dtype=torch.float32).numpy() if objective == "max_score" else None

    sample_m = min(E, 200_000)
    samp_idx = rng.choice(E, size=sample_m, replace=False) if sample_m < E else np.arange(E, dtype=np.int64)
    samp_rows = rows_edges[samp_idx].astype(np.int32, copy=False)
    samp_cols = cols_edges[samp_idx].astype(np.int32, copy=False)

    def est_overlap() -> float:
        hit = 0
        for rr, cc in zip(samp_rows, samp_cols):
            if _bit_has(B, int(rr), int(cc)):
                hit += 1
        return float(hit / max(1, sample_m))

    curve_n = max(1, int(curve_points))
    curve_targets = np.unique(np.linspace(0, int(swaps_target), num=curve_n, dtype=np.int64))
    curve_ptr = 0
    T = float(temp0)
    curve: List[List[float]] = []
    curve.append([0, est_overlap(), T])
    while curve_ptr < len(curve_targets) and curve_targets[curve_ptr] <= 0:
        curve_ptr += 1

    accepted = 0
    attempted = 0
    hard_attempt_cap = int(max(1_000_000, max(1, swaps_target) * max(100, max_tries_per_accept * 2)))

    while accepted < swaps_target and attempted < hard_attempt_cap:
        got_accept = False
        for _ in range(max(1, int(max_tries_per_accept))):
            attempted += 1
            if move == "double":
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
                if _bit_has(B, r1, b) or _bit_has(B, r2, a):
                    continue

                if objective == "uniform":
                    deltaE = 0.0
                elif objective == "min_overlap":
                    deltaE = float(
                        int(_bit_has(B0, r1, b)) + int(_bit_has(B0, r2, a))
                        - int(_bit_has(B0, r1, a)) - int(_bit_has(B0, r2, b))
                    )
                else:
                    assert S_np is not None
                    delta_score = float(S_np[r1, b] + S_np[r2, a] - S_np[r1, a] - S_np[r2, b])
                    deltaE = -delta_score

                accept = False
                if deltaE <= 0.0:
                    accept = True
                elif objective != "uniform" and T > 0.0:
                    p = math.exp(-deltaE / max(T, 1e-12))
                    accept = (float(rng.random()) < p)

                if not accept:
                    continue

                indices[p1] = b
                indices[p2] = a
                _bit_clear(B, r1, a); _bit_set(B, r1, b)
                _bit_clear(B, r2, b); _bit_set(B, r2, a)
                got_accept = True

            else:
                rows = rng.choice(eligible, size=int(cycle_L), replace=False).astype(np.int32, copy=False)
                pos = np.empty((cycle_L,), dtype=np.int64)
                old = np.empty((cycle_L,), dtype=np.int32)
                for j in range(cycle_L):
                    rj = int(rows[j])
                    sj, ej = int(indptr[rj]), int(indptr[rj + 1])
                    if sj >= ej:
                        old = old[:0]
                        break
                    pj = int(rng.integers(sj, ej))
                    pos[j] = pj
                    old[j] = int(indices[pj])
                if old.size != cycle_L:
                    continue
                new = np.empty_like(old)
                new[:-1] = old[1:]
                new[-1] = old[0]

                valid = True
                for j in range(cycle_L):
                    if int(new[j]) == int(old[j]) or _bit_has(B, int(rows[j]), int(new[j])):
                        valid = False
                        break
                if not valid:
                    continue

                if objective == "uniform":
                    deltaE = 0.0
                elif objective == "min_overlap":
                    d = 0
                    for j in range(cycle_L):
                        rj = int(rows[j]); oj = int(old[j]); nj = int(new[j])
                        d += int(_bit_has(B0, rj, nj)) - int(_bit_has(B0, rj, oj))
                    deltaE = float(d)
                else:
                    assert S_np is not None
                    ds = 0.0
                    for j in range(cycle_L):
                        rj = int(rows[j]); oj = int(old[j]); nj = int(new[j])
                        ds += float(S_np[rj, nj] - S_np[rj, oj])
                    deltaE = -ds

                accept = False
                if deltaE <= 0.0:
                    accept = True
                elif objective != "uniform" and T > 0.0:
                    p = math.exp(-deltaE / max(T, 1e-12))
                    accept = (float(rng.random()) < p)
                if not accept:
                    continue

                for j in range(cycle_L):
                    rj = int(rows[j]); oj = int(old[j]); nj = int(new[j]); pj = int(pos[j])
                    indices[pj] = nj
                    _bit_clear(B, rj, oj); _bit_set(B, rj, nj)
                got_accept = True

            if got_accept:
                accepted += 1
                if objective != "uniform":
                    T *= float(temp_decay)
                while curve_ptr < len(curve_targets) and accepted >= int(curve_targets[curve_ptr]):
                    curve.append([int(accepted), est_overlap(), T])
                    curve_ptr += 1
                break

        if accepted and (accepted % max(1, swaps_target // 10) == 0):
            print(f"[rewire] accepted={accepted}/{swaps_target}, attempted={attempted}, T={T:.6g}")

    if accepted < swaps_target:
        raise RuntimeError(
            f"Rewiring stopped early: accepted={accepted} < swaps_target={swaps_target} "
            f"(attempted={attempted}, hard_attempt_cap={hard_attempt_cap})."
        )

    G_rw = torch.zeros_like(G_torch, dtype=torch.bool, device="cpu")
    for r in range(N):
        s, e = int(indptr[r]), int(indptr[r + 1])
        if s < e:
            cols_r = torch.from_numpy(indices[s:e].astype(np.int64, copy=False))
            G_rw[r, cols_r] = True

    row_maxdiff = int((G_rw.sum(dim=1) - G_torch.sum(dim=1)).abs().max().item())
    col_maxdiff = int((G_rw.sum(dim=0) - G_torch.sum(dim=0)).abs().max().item())
    if row_maxdiff != 0 or col_maxdiff != 0:
        raise AssertionError(f"Degree preservation failed: row_maxdiff={row_maxdiff}, col_maxdiff={col_maxdiff}")

    overlap_frac = float((G_rw & G_torch).sum().item() / max(1, int(G_torch.sum().item())))
    stats = {
        "swaps_attempted": int(attempted),
        "swaps_accepted": int(accepted),
        "acceptance_rate": float(accepted / max(1, attempted)),
        "edge_overlap_with_original": overlap_frac,
        "row_sum_maxdiff": row_maxdiff,
        "col_sum_maxdiff": col_maxdiff,
        "time_sec": float(time.time() - t0),
        "rewire_curve_est_overlap": curve,
        "config": {
            "swaps_target": int(swaps_target), "seed": int(seed), "max_tries_per_accept": int(max_tries_per_accept),
            "curve_points": int(curve_points), "move": move, "cycle_L": int(cycle_L), "objective": objective,
            "temp0": float(temp0), "temp_decay": float(temp_decay), "bias_medium_rows": bool(bias_medium_rows),
        },
    }
    return G_rw, stats


def compute_pi_from_G(G_src: torch.Tensor, G_tgt: torch.Tensor) -> torch.Tensor:
    """
    Deterministic mapping pi_i such that:
      pi_i[tgt_on[j]] = src_on[j], pi_i[tgt_off[j]] = src_off[j]
    """
    if not (G_src.device.type == "cpu" and G_src.dtype == torch.bool and G_src.dim() == 2):
        raise ValueError("G_src must be CPU torch.bool [N,C]")
    if not (G_tgt.device.type == "cpu" and G_tgt.dtype == torch.bool and G_tgt.shape == G_src.shape):
        raise ValueError("G_tgt must be CPU torch.bool [N,C] with same shape as G_src")
    A = G_src.numpy()
    B = G_tgt.numpy()
    N, C = A.shape
    pi_dtype = np.int16 if C < 32768 else np.int32
    pi = np.empty((N, C), dtype=pi_dtype)
    for i in range(N):
        src_on = np.flatnonzero(A[i]).astype(pi_dtype, copy=False)
        tgt_on = np.flatnonzero(B[i]).astype(pi_dtype, copy=False)
        src_off = np.flatnonzero(~A[i]).astype(pi_dtype, copy=False)
        tgt_off = np.flatnonzero(~B[i]).astype(pi_dtype, copy=False)
        if src_on.shape[0] != tgt_on.shape[0]:
            raise AssertionError(f"ON-count mismatch at row {i}: src={src_on.shape[0]} tgt={tgt_on.shape[0]}")
        pi_i = np.empty((C,), dtype=pi_dtype)
        pi_i[tgt_on] = src_on
        pi_i[tgt_off] = src_off
        pi[i] = pi_i
    return torch.from_numpy(pi)


class GatePermutationHooks:
    """Applies per-sample channel permutation at selected pre-ReLU sites."""
    def __init__(self, model: nn.Module, site_to_pi: Dict[str, torch.Tensor]):
        self.model = model
        self.site_to_pi = site_to_pi
        self.enabled = False
        self.batch_indices_cpu: Optional[torch.Tensor] = None
        self._handles = []
        for site, pi in self.site_to_pi.items():
            if pi.device.type != "cpu" or pi.dim() != 2:
                raise ValueError(f"pi for site={site} must be CPU [N,C]")
            relu = get_module_by_name(self.model, site)
            try:
                self._handles.append(relu.register_forward_pre_hook(self._make_hook(site), prepend=True))
            except TypeError:
                # Fallback for older PyTorch versions without `prepend`.
                self._handles.append(relu.register_forward_pre_hook(self._make_hook(site)))

    def _make_hook(self, site_name: str):
        def pre_hook(module, inputs):
            if not self.enabled:
                return None
            if self.batch_indices_cpu is None:
                raise RuntimeError("GatePermutationHooks enabled but batch indices were not set")
            z = inputs[0]  # [B,C,H,W]
            idx = self.batch_indices_cpu
            pi_cpu = self.site_to_pi[site_name][idx]  # [B,C]
            pi = pi_cpu.to(device=z.device, dtype=torch.long, non_blocking=True)
            pi4 = pi[:, :, None, None].expand(-1, -1, z.size(2), z.size(3))
            z_perm = torch.gather(z, dim=1, index=pi4)
            return (z_perm,) + tuple(inputs[1:])
        return pre_hook

    def set_runtime(self, enabled: bool, batch_indices_cpu: Optional[torch.Tensor]):
        self.enabled = bool(enabled)
        self.batch_indices_cpu = None if batch_indices_cpu is None else batch_indices_cpu.detach().cpu().long()

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []


class _SiteGateCapture:
    def __init__(self, num_samples: int, sites: List[str], gate_mode: str, tau: float, topk: int):
        self.num_samples = int(num_samples)
        self.sites = list(sites)
        self.gate_mode = str(gate_mode)
        self.tau = float(tau)
        self.topk = int(topk)
        self.current_idx: Optional[torch.Tensor] = None
        self.G: Dict[str, torch.Tensor] = {}
        self.S: Dict[str, torch.Tensor] = {}
        for s in self.sites:
            self.G[s] = None  # type: ignore
            self.S[s] = None  # type: ignore

    def set_batch_indices(self, idx_cpu: torch.Tensor):
        self.current_idx = idx_cpu.long().cpu()

    def make_hook(self, site_name: str):
        def pre_hook(module, inputs):
            if self.current_idx is None:
                raise RuntimeError("Batch indices not set for gate capture")
            z = inputs[0]
            G_b, S_b = gate_from_bn_preact(z, mode=self.gate_mode, tau=self.tau, topk=self.topk)
            if self.G[site_name] is None:
                C = int(G_b.size(1))
                self.G[site_name] = torch.empty((self.num_samples, C), dtype=torch.bool, device="cpu")
                self.S[site_name] = torch.empty((self.num_samples, C), dtype=torch.float16, device="cpu")
            self.G[site_name][self.current_idx] = G_b
            self.S[site_name][self.current_idx] = S_b
            return None
        return pre_hook


@torch.no_grad()
def capture_gates_and_scores_multi_site(
    model: nn.Module,
    sites: List[str],
    loaders: List[DataLoader],
    num_samples_total: int,
    device: torch.device,
    gate_mode: str,
    tau: float,
    topk: int,
    amp_dtype: str = "bf16",
    channels_last: bool = True,
    prior_site_to_pi: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    if not isinstance(model, ResNetTrueGates):
        raise ValueError(f"Expected ResNetTrueGates for isolated capture, got {type(model)}")
    num_classes = int(model.fc.out_features)
    model_cap: ResNetTrueGates = resnet18_truegates(
        num_classes=num_classes, width_mult=float(model.width_mult)
    ).to(device)
    if channels_last and device.type == "cuda":
        model_cap = model_cap.to(memory_format=torch.channels_last)
    model_cap.load_state_dict(model.state_dict(), strict=True)
    model_cap.eval()

    amp = _parse_amp_dtype(amp_dtype)
    use_autocast = (amp is not None) and (device.type == "cuda")
    rec = _SiteGateCapture(num_samples=num_samples_total, sites=sites, gate_mode=gate_mode, tau=tau, topk=topk)
    gate_perm_hooks = GatePermutationHooks(model=model_cap, site_to_pi=prior_site_to_pi) if prior_site_to_pi else None
    hs = []
    for s in sites:
        relu = get_module_by_name(model_cap, s)
        hs.append(relu.register_forward_pre_hook(rec.make_hook(s)))
    try:
        for loader in loaders:
            for x, y, idx in loader:
                if gate_perm_hooks is not None:
                    gate_perm_hooks.set_runtime(enabled=True, batch_indices_cpu=idx)
                rec.set_batch_indices(idx)
                x = x.to(device, non_blocking=True)
                if channels_last and x.dim() == 4 and device.type == "cuda":
                    x = x.contiguous(memory_format=torch.channels_last)
                with _autocast_ctx(device, amp):
                    _ = model_cap(x)
    finally:
        if gate_perm_hooks is not None:
            gate_perm_hooks.set_runtime(enabled=False, batch_indices_cpu=None)
            gate_perm_hooks.close()
        for h in hs:
            try:
                h.remove()
            except Exception:
                pass
    return rec.G, rec.S


@torch.no_grad()
def build_sequential_site_to_pi(
    model: ResNetTrueGates,
    ordered_sites: List[str],
    loaders: List[DataLoader],
    num_samples_total: int,
    device: torch.device,
    gate_mode: str,
    tau: float,
    topk: int,
    amp_dtype: str,
    channels_last: bool,
    swaps_target: int,
    gate_perm_seed: int,
    gate_perm_max_tries_per_accept: int,
    gate_perm_curve_points: int,
    gate_perm_move: str,
    gate_perm_cycle_L: int,
    gate_perm_objective: str,
    gate_perm_temp0: float,
    gate_perm_temp_decay: float,
    gate_perm_bias_medium_rows: bool,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, Any]]]:
    site_to_pi: Dict[str, torch.Tensor] = {}
    gate_perm_site_stats: Dict[str, Dict[str, Any]] = {}
    for site_i, s in enumerate(ordered_sites):
        print(f"     [gate-perm:{s}] sequential capture+rewire, target swaps={swaps_target}")
        G_by_site, S_by_site = capture_gates_and_scores_multi_site(
            model=model,
            sites=[s],
            loaders=loaders,
            num_samples_total=num_samples_total,
            device=device,
            gate_mode=gate_mode,
            tau=tau,
            topk=topk,
            amp_dtype=amp_dtype,
            channels_last=channels_last,
            prior_site_to_pi=site_to_pi,
        )
        G_src = G_by_site[s]
        S_src = S_by_site[s]
        G_tgt, rw_stats = degree_preserving_rewire(
            G_torch=G_src,
            swaps_target=swaps_target,
            seed=int(gate_perm_seed + 1009 * site_i),
            max_tries_per_accept=gate_perm_max_tries_per_accept,
            curve_points=gate_perm_curve_points,
            move=gate_perm_move,
            cycle_L=gate_perm_cycle_L,
            objective=gate_perm_objective,
            temp0=gate_perm_temp0,
            temp_decay=gate_perm_temp_decay,
            scores_S=S_src if gate_perm_objective == "max_score" else None,
            bias_medium_rows=gate_perm_bias_medium_rows,
        )
        floor = expected_overlap_floor_config_model(G_src)
        site_to_pi[s] = compute_pi_from_G(G_src, G_tgt)
        gate_perm_site_stats[s] = {
            "expected_overlap_floor": float(floor),
            "achieved_overlap": float(rw_stats["edge_overlap_with_original"]),
            "rewire_stats": rw_stats,
        }
    return site_to_pi, gate_perm_site_stats


def _score_sum_on_edges(G: torch.Tensor, S: torch.Tensor) -> float:
    return float(S.to(torch.float32)[G].sum().item())


def run_gate_scrambler_self_tests() -> Dict[str, Any]:
    """Small correctness tests for rewiring/permutation/objective sanity."""
    print("[gate-scrambler-tests] starting")
    rng = np.random.default_rng(123)
    N, C = 256, 64
    G_np = (rng.random((N, C)) < 0.20)
    G = torch.from_numpy(G_np).to(torch.bool).cpu()
    S = torch.from_numpy(rng.normal(size=(N, C)).astype(np.float32)).to(torch.float16).cpu()

    out_uniform_d, st_ud = degree_preserving_rewire(G, swaps_target=2000, seed=1, move="double", objective="uniform")
    out_uniform_c, st_uc = degree_preserving_rewire(G, swaps_target=1200, seed=2, move="cycle", cycle_L=6, objective="uniform")
    out_minov, st_mo = degree_preserving_rewire(G, swaps_target=2000, seed=3, move="double", objective="min_overlap", temp0=0.2)
    out_maxs, st_ms = degree_preserving_rewire(
        G, swaps_target=2000, seed=4, move="double", objective="max_score", scores_S=S, temp0=0.2
    )

    for name, GX in [("uniform_double", out_uniform_d), ("uniform_cycle", out_uniform_c), ("min_overlap", out_minov), ("max_score", out_maxs)]:
        rd = int((GX.sum(1) - G.sum(1)).abs().max().item())
        cd = int((GX.sum(0) - G.sum(0)).abs().max().item())
        if rd != 0 or cd != 0:
            raise AssertionError(f"{name}: degree mismatch row={rd} col={cd}")

    out_d1, _ = degree_preserving_rewire(G, swaps_target=700, seed=42, move="double", objective="uniform")
    out_d2, _ = degree_preserving_rewire(G, swaps_target=700, seed=42, move="double", objective="uniform")
    if not torch.equal(out_d1, out_d2):
        raise AssertionError("Determinism failed: same seed did not reproduce identical rewiring")

    G_src = G[:20]
    G_tgt, _ = degree_preserving_rewire(G_src, swaps_target=150, seed=77, move="double", objective="uniform")
    pi = compute_pi_from_G(G_src, G_tgt).to(torch.long)
    v = torch.arange(C, dtype=torch.float32)[None, :].repeat(G_src.size(0), 1)
    v_perm = torch.gather(v, dim=1, index=pi)
    for i in range(G_src.size(0)):
        src_on = set(torch.where(G_src[i])[0].tolist())
        tgt_on = torch.where(G_tgt[i])[0].tolist()
        mapped_src = set(v_perm[i, tgt_on].to(torch.int64).tolist())
        if mapped_src != src_on:
            raise AssertionError("pi ON/OFF mapping check failed")

    ov_u = float(st_ud["edge_overlap_with_original"])
    ov_m = float(st_mo["edge_overlap_with_original"])
    if ov_m > ov_u + 0.03:
        raise AssertionError(f"min_overlap sanity failed: overlap(min_overlap)={ov_m:.4f} > overlap(uniform)={ov_u:.4f}")

    score_u = _score_sum_on_edges(out_uniform_d, S)
    score_m = _score_sum_on_edges(out_maxs, S)
    if score_m < score_u:
        raise AssertionError("max_score sanity failed: score did not improve over uniform baseline")

    floor = expected_overlap_floor_config_model(G)
    print(
        "[gate-scrambler-tests] passed "
        f"(floor={floor:.4f}, ov_uniform={ov_u:.4f}, ov_min_overlap={ov_m:.4f}, "
        f"score_uniform={score_u:.3f}, score_max={score_m:.3f})"
    )
    return {
        "expected_overlap_floor": float(floor),
        "uniform_overlap": ov_u,
        "min_overlap_overlap": ov_m,
        "uniform_score": float(score_u),
        "max_score": float(score_m),
        "uniform_double_stats": st_ud,
        "uniform_cycle_stats": st_uc,
        "min_overlap_stats": st_mo,
        "max_score_stats": st_ms,
    }


# Example usage:
#   floor = expected_overlap_floor_config_model(G_base)
#   G_scr, stats = degree_preserving_rewire(
#       G_base, swaps_target=200_000, seed=0, move="double", objective="min_overlap"
#   )
#   pi = compute_pi_from_G(G_base, G_scr)
#   print("floor=", floor, "achieved_overlap=", stats["edge_overlap_with_original"])


# -----------------------------
# ReLU patcher for "linear/no-gates" control
# -----------------------------
class ReLUPatcher:
    def __init__(self, model: nn.Module):
        self.model = model
        self._patched = []
    def __enter__(self):
        for m in self.model.modules():
            if isinstance(m, nn.ReLU):
                orig = m.forward
                def _id(x, _orig=orig):
                    return x
                m.forward = _id  # type: ignore
                self._patched.append((m, orig))
        return self
    def __exit__(self, exc_type, exc, tb):
        for m, orig in self._patched:
            m.forward = orig  # type: ignore
        self._patched = []
        return False


# -----------------------------
# Gate extractor: PRE-HOOK on relu modules, store pos_frac of their INPUT
# -----------------------------
def default_gate_sites_all() -> List[str]:
    # stem + all relu2 in all 8 BasicBlocks
    sites = ["relu0"]
    for li in range(1, 5):
        for bi in range(2):
            sites.append(f"layer{li}.{bi}.relu2")
    return sites

class TrueGateHookExtractor:
    """
    Captures pos_frac per site from pre-ReLU input z: [B,C,H,W] -> pos_frac [B,C]
    This corresponds to the *actual* gating threshold that ReLU applies.
    """
    def __init__(
        self,
        model: nn.Module,
        sites: List[str],
        mag_scramble_mode: str = "off",
        mag_scramble_draw_mode: str = "permute_batch_pool",
        mag_scramble_seed: int = 0,
        mag_stat: str = "mean",
        debug_check: bool = False,
        scramble_sites: Optional[List[str]] = None,
    ):
        self.model = model
        self.sites = list(sites)
        self._handles = []
        self._posfrac: Dict[str, torch.Tensor] = {}
        self._magfeat: Dict[str, torch.Tensor] = {}
        self._site_to_idx = {s: i for i, s in enumerate(self.sites)}

        self.mag_scramble_mode = str(mag_scramble_mode)
        self.mag_scramble_draw_mode = str(mag_scramble_draw_mode)
        self.mag_scramble_seed = int(mag_scramble_seed)
        self.mag_stat = str(mag_stat)
        self.debug_check = bool(debug_check)
        self.scramble_sites = set(self.sites if scramble_sites is None else scramble_sites)

        self.scramble_enabled = False
        self.scramble_epoch = 0
        self.scramble_step = 0
        self.scramble_batch = 0
        self.scramble_tag = "default"

        for site in self.sites:
            relu = get_module_by_name(self.model, site)

            def make_hook(site_name: str):
                def pre_hook(module, inputs):
                    z = inputs[0]  # [B,C,H,W]
                    do_scramble = (
                        self.scramble_enabled
                        and self.mag_scramble_mode != "off"
                        and site_name in self.scramble_sites
                    )
                    if do_scramble:
                        z_before = z
                        z = self._apply_magnitude_scramble(z, site_name)
                        if self.debug_check:
                            self._check_scramble_correctness(z_before, z, site_name)

                    # Keep hook feature extraction off autograd graph.
                    z_feat = z.detach()
                    pos_frac = (z_feat > 0).to(torch.float32).mean(dim=(2, 3))
                    self._posfrac[site_name] = pos_frac

                    z_pos = torch.relu(z_feat).to(torch.float32)
                    if self.mag_stat == "mean":
                        mag_feat = z_pos.mean(dim=(2, 3))
                    elif self.mag_stat == "l2":
                        mag_feat = torch.sqrt((z_pos.square()).mean(dim=(2, 3)) + 1e-12)
                    else:
                        raise ValueError(f"Unknown mag_stat={self.mag_stat}")
                    self._magfeat[site_name] = mag_feat

                    if z is not inputs[0]:
                        return (z,) + tuple(inputs[1:])
                    return None
                return pre_hook

            h = relu.register_forward_pre_hook(make_hook(site))
            self._handles.append(h)

    def reset(self):
        self._posfrac = {}
        self._magfeat = {}

    def set_scramble_runtime(self, enabled: bool, epoch: int, global_step: int, batch_idx: int, tag: str = "default"):
        self.scramble_enabled = bool(enabled)
        self.scramble_epoch = int(epoch)
        self.scramble_step = int(global_step)
        self.scramble_batch = int(batch_idx)
        self.scramble_tag = str(tag)

    def concat_posfrac(self) -> torch.Tensor:
        xs = []
        for s in self.sites:
            if s not in self._posfrac:
                raise RuntimeError(f"Missing pos_frac for site={s}. Did forward run?")
            xs.append(self._posfrac[s])
        return torch.cat(xs, dim=1)  # [B, D_total]

    def concat_magfeat(self) -> torch.Tensor:
        xs = []
        for s in self.sites:
            if s not in self._magfeat:
                raise RuntimeError(f"Missing mag_feat for site={s}. Did forward run?")
            xs.append(self._magfeat[s])
        return torch.cat(xs, dim=1)  # [B, D_total]

    def _make_generator(self, z: torch.Tensor, site_name: str) -> torch.Generator:
        site_idx = int(self._site_to_idx[site_name])
        seed = (
            int(self.mag_scramble_seed)
            + 1000003 * int(self.scramble_epoch)
            + 10007 * int(self.scramble_step)
            + 257 * int(self.scramble_batch)
            + 17 * site_idx
        )
        g = torch.Generator(device=z.device)
        g.manual_seed(int(seed))
        return g

    def _shuffle_positive_per_sample(self, z: torch.Tensor, site_name: str) -> torch.Tensor:
        # Fast approximation: per-(sample,channel) spatial shuffle over positive entries.
        # This keeps the positive mask fixed and permutes positive magnitudes within each channel.
        B, C, H, W = z.shape
        L = H * W
        zf = z.reshape(B, C, L)
        mask = zf > 0
        g = self._make_generator(z, site_name)

        # Source order of positives (first k are positive, permuted by random keys)
        src_keys = torch.where(mask, torch.rand((B, C, L), device=zf.device, generator=g), torch.full((B, C, L), 2.0, device=zf.device))
        src_idx = torch.argsort(src_keys, dim=2)
        src_vals = torch.gather(zf, dim=2, index=src_idx)

        # Target order restricted to original positive locations
        tgt_keys = torch.where(mask, torch.rand((B, C, L), device=zf.device, generator=g), torch.full((B, C, L), 2.0, device=zf.device))
        tgt_idx = torch.argsort(tgt_keys, dim=2)

        pos_cnt = mask.sum(dim=2)  # [B,C]
        rank = torch.arange(L, device=zf.device).view(1, 1, L)
        valid = rank < pos_cnt.unsqueeze(-1)  # first k positions in sorted orders

        assigned = torch.zeros_like(mask)
        assigned.scatter_(2, tgt_idx, valid)

        vals_at_target = torch.zeros_like(zf)
        vals_at_target.scatter_(2, tgt_idx, src_vals)

        out = torch.where(assigned, vals_at_target, zf)
        return out.reshape_as(z)

    def _draw_positive(self, z: torch.Tensor, site_name: str) -> torch.Tensor:
        zf = z.reshape(z.size(0), -1)
        mask = zf > 0
        out = zf.clone()
        g = self._make_generator(z, site_name)

        if self.mag_scramble_draw_mode == "permute_batch_pool":
            pool = zf[mask]
            if pool.numel() == 0:
                return z
            draws = torch.randint(0, pool.numel(), size=(int(mask.sum().item()),), device=zf.device, generator=g)
            out[mask] = pool[draws]
            return out.reshape_as(z)

        if self.mag_scramble_draw_mode == "normal_match_meanvar":
            mask_f = mask.to(torch.float32)
            cnt = mask_f.sum(dim=1).clamp(min=1.0)
            sum1 = (zf.to(torch.float32) * mask_f).sum(dim=1)
            sum2 = ((zf.to(torch.float32).square()) * mask_f).sum(dim=1)
            mu = sum1 / cnt
            var = (sum2 / cnt) - mu.square()
            std = torch.sqrt(torch.clamp(var, min=1e-12))

            eps = torch.randn(zf.shape, device=zf.device, generator=g, dtype=torch.float32)
            draws = mu[:, None] + std[:, None] * eps
            draws = torch.relu(draws) + 1e-6
            out[mask] = draws.to(dtype=out.dtype)[mask]
            return out.reshape_as(z)

        raise ValueError(f"Unknown mag_scramble_draw_mode={self.mag_scramble_draw_mode}")

    def _apply_magnitude_scramble(self, z: torch.Tensor, site_name: str) -> torch.Tensor:
        if self.mag_scramble_mode == "shuffle_pos":
            return self._shuffle_positive_per_sample(z, site_name)
        if self.mag_scramble_mode == "draw_pos":
            return self._draw_positive(z, site_name)
        if self.mag_scramble_mode == "off":
            return z
        raise ValueError(f"Unknown mag_scramble_mode={self.mag_scramble_mode}")

    def _check_scramble_correctness(self, z_before: torch.Tensor, z_after: torch.Tensor, site_name: str):
        m_before = z_before > 0
        m_after = z_after > 0
        if not torch.equal(m_before, m_after):
            raise AssertionError(f"[{site_name}] Positive mask changed under scramble")

        if self.mag_scramble_mode == "shuffle_pos":
            zb = z_before.reshape(z_before.size(0), -1).to(torch.float32)
            za = z_after.reshape(z_after.size(0), -1).to(torch.float32)
            mb = m_before.reshape(m_before.size(0), -1)
            sum_b = (zb * mb).sum(dim=1)
            sum_a = (za * mb).sum(dim=1)
            sq_b = (zb.square() * mb).sum(dim=1)
            sq_a = (za.square() * mb).sum(dim=1)
            if not torch.allclose(sum_b, sum_a, rtol=1e-4, atol=1e-4):
                raise AssertionError(f"[{site_name}] shuffle_pos violated positive-value sum conservation")
            if not torch.allclose(sq_b, sq_a, rtol=1e-4, atol=1e-4):
                raise AssertionError(f"[{site_name}] shuffle_pos violated positive-value sumsq conservation")

        if not torch.equal(z_before[~m_before], z_after[~m_before]):
            raise AssertionError(f"[{site_name}] Non-positive entries changed under scramble")

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []


class CausalScrambleHooks:
    """
    Two-pass causal scrambling at selected ReLU sites.
      Pass A (record): cache M=(z>0) from pre-ReLU input.
      Pass B (apply): force sign pattern to M and scramble only positive magnitudes.
    """
    def __init__(
        self,
        model: nn.Module,
        sites: List[str],
        mag_scramble_mode: str,
        mag_scramble_draw_mode: str,
        mag_scramble_seed: int,
    ):
        self.model = model
        self.sites = list(sites)
        self.mag_scramble_mode = str(mag_scramble_mode)
        self.mag_scramble_draw_mode = str(mag_scramble_draw_mode)
        self.mag_scramble_seed = int(mag_scramble_seed)

        self.site_to_idx = {s: i for i, s in enumerate(self.sites)}
        self.mask_cache: Dict[str, torch.Tensor] = {}
        self.enabled = False
        self.mode = "off"  # off / record / apply
        self.epoch = 0
        self.global_step = 0
        self.batch_idx = 0
        self._handles = []

        named = dict(model.named_modules())
        for s in self.sites:
            if s not in named:
                raise ValueError(f"Causal site not found: {s}")
            if not isinstance(named[s], nn.ReLU):
                raise ValueError(f"Causal site must be nn.ReLU: {s} ({type(named[s])})")

            def make_hook(site_name: str):
                def pre_hook(module, inputs):
                    z = inputs[0]
                    if not self.enabled or self.mode == "off" or self.mag_scramble_mode == "off":
                        return None

                    if self.mode == "record":
                        self.mask_cache[site_name] = (z > 0).detach()
                        return None

                    if self.mode != "apply":
                        return None

                    if site_name not in self.mask_cache:
                        raise RuntimeError(f"Missing cached mask for site={site_name} in causal apply pass")
                    M = self.mask_cache[site_name]
                    if M.shape != z.shape:
                        raise AssertionError(f"Causal mask shape mismatch at {site_name}: {M.shape} vs {z.shape}")
                    M = M.to(device=z.device)

                    z_new = z.clone()
                    pos_idx = M
                    neg_idx = ~M

                    pos_vals = z[pos_idx]
                    if pos_vals.numel() > 1:
                        g = self._make_generator(z.device, site_name)
                        pos_vals_scr = self._scramble_pos_values(pos_vals, g)
                        z_new[pos_idx] = pos_vals_scr.to(z_new.dtype)
                    elif pos_vals.numel() == 1:
                        z_new[pos_idx] = pos_vals

                    z_new[pos_idx] = torch.abs(z_new[pos_idx]) + 1e-6
                    z_new[neg_idx] = -torch.abs(z_new[neg_idx]) - 1e-6
                    return (z_new,) + tuple(inputs[1:])
                return pre_hook

            self._handles.append(named[s].register_forward_pre_hook(make_hook(s)))

    def _make_generator(self, device: torch.device, site_name: str) -> torch.Generator:
        site_idx = int(self.site_to_idx[site_name])
        seed = (
            int(self.mag_scramble_seed)
            + 1000003 * int(self.epoch)
            + 10007 * int(self.global_step)
            + 257 * int(self.batch_idx)
            + 17 * site_idx
            + 8081
        )
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))
        return g

    def _scramble_pos_values(self, pos_vals: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        if self.mag_scramble_mode == "draw_pos":
            if self.mag_scramble_draw_mode == "permute_batch_pool":
                perm = torch.randperm(pos_vals.numel(), device=pos_vals.device, generator=g)
                return pos_vals[perm]
            if self.mag_scramble_draw_mode == "normal_match_meanvar":
                mu = pos_vals.to(torch.float32).mean()
                std = pos_vals.to(torch.float32).std(unbiased=False).clamp_min(1e-6)
                out = mu + std * torch.randn_like(pos_vals.to(torch.float32), generator=g)
                out = torch.abs(out) + 1e-6
                return out.to(pos_vals.dtype)
            raise ValueError(f"Unsupported mag_scramble_draw_mode for causal mode: {self.mag_scramble_draw_mode}")

        if self.mag_scramble_mode == "shuffle_pos":
            perm = torch.randperm(pos_vals.numel(), device=pos_vals.device, generator=g)
            return pos_vals[perm]

        return pos_vals

    def set_runtime(self, enabled: bool, epoch: int, global_step: int, batch_idx: int):
        self.enabled = bool(enabled)
        self.epoch = int(epoch)
        self.global_step = int(global_step)
        self.batch_idx = int(batch_idx)

    def set_mode(self, mode: str):
        mode = str(mode)
        if mode not in {"off", "record", "apply"}:
            raise ValueError(f"Unknown causal hook mode: {mode}")
        self.mode = mode

    def clear_cache(self):
        self.mask_cache = {}

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []


# -----------------------------
# Random projection helper
# -----------------------------
class RandomProjector:
    """
    Fixed random projection from D -> d_proj.
    Uses Rademacher (+/-1) scaled by 1/sqrt(d_proj), which is fast/stable.
    """
    def __init__(self, D: int, d_proj: int, device: torch.device, seed: int = 0, dtype=torch.float32):
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
        # create on CPU for deterministic seed, then move
        R = torch.randint(low=0, high=2, size=(D, d_proj), generator=g, dtype=torch.int8)
        R = (R * 2 - 1).to(torch.float32) / math.sqrt(d_proj)
        self.R = R.to(device=device, dtype=dtype)

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        return X @ self.R


# -----------------------------
# Penult features
# -----------------------------
@torch.no_grad()
def penult_features(model: ResNetTrueGates, x: torch.Tensor) -> torch.Tensor:
    return model.forward_features(x)  # [B,C4]


# -----------------------------
# Baseline eval
# -----------------------------
@torch.no_grad()
def eval_model_acc(model: nn.Module, loader: DataLoader, device: torch.device,
                   max_items: int = 0, amp_dtype: str = "bf16", channels_last: bool = True,
                   gate_extractor: Optional[TrueGateHookExtractor] = None,
                   scramble_enabled: bool = False, scramble_epoch: int = 0, scramble_global_step: int = 0,
                   scramble_tag: str = "eval",
                   causal_scramble: bool = False,
                   causal_hooks: Optional[CausalScrambleHooks] = None,
                   gate_perm_hooks: Optional[GatePermutationHooks] = None,
                   gate_perm_enabled: bool = False) -> float:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    use_autocast = (amp is not None) and (device.type == "cuda")

    correct = 0
    total = 0
    try:
        for batch_idx, (x, y, idx) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            if channels_last and x.dim() == 4 and device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            y = _as_long(y, device)
            if gate_perm_hooks is not None:
                gate_perm_hooks.set_runtime(enabled=gate_perm_enabled, batch_indices_cpu=idx)
            if gate_extractor is not None:
                gate_extractor.set_scramble_runtime(
                    enabled=scramble_enabled,
                    epoch=scramble_epoch,
                    global_step=scramble_global_step,
                    batch_idx=batch_idx,
                    tag=scramble_tag,
                )
            if causal_hooks is not None:
                causal_hooks.set_runtime(
                    enabled=(scramble_enabled and causal_scramble),
                    epoch=scramble_epoch,
                    global_step=scramble_global_step,
                    batch_idx=batch_idx,
                )

            with _autocast_ctx(device, amp):
                if scramble_enabled and causal_scramble and causal_hooks is not None:
                    if gate_extractor is not None:
                        gate_extractor.set_scramble_runtime(
                            enabled=False,
                            epoch=scramble_epoch,
                            global_step=scramble_global_step,
                            batch_idx=batch_idx,
                            tag=scramble_tag,
                        )
                    causal_hooks.clear_cache()
                    causal_hooks.set_mode("record")
                    _ = model(x)
                    causal_hooks.set_mode("apply")
                    logits = model(x)
                    causal_hooks.set_mode("off")
                    if gate_extractor is not None:
                        gate_extractor.set_scramble_runtime(
                            enabled=True,
                            epoch=scramble_epoch,
                            global_step=scramble_global_step,
                            batch_idx=batch_idx,
                            tag=scramble_tag,
                        )
                else:
                    logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
            if max_items and max_items > 0 and total >= max_items:
                break
    finally:
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(enabled=False, epoch=0, global_step=0, batch_idx=0, tag="off")
        if gate_perm_hooks is not None:
            gate_perm_hooks.set_runtime(enabled=False, batch_indices_cpu=None)
        if causal_hooks is not None:
            causal_hooks.set_mode("off")
            causal_hooks.set_runtime(enabled=False, epoch=0, global_step=0, batch_idx=0)
    return correct / max(1, total)


# -------------------------
# Ridge probe
# -------------------------
@dataclass
class RidgeProbeResult:
    name: str
    ridge_lambda: float
    W_shape: Tuple[int, int]
    train_acc: float
    test_acc: float
    cm_test: Optional[torch.Tensor] = None

@torch.no_grad()
def extract_features(
    model: ResNetTrueGates,
    x: torch.Tensor,
    feature_mode: str,
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    use_no_relu: bool,
    gate_selected_sites: Optional[List[str]] = None,
    causal_scramble: bool = False,
    causal_hooks: Optional[CausalScrambleHooks] = None,
) -> torch.Tensor:
    mode = feature_mode.lower()
    proj = projectors or {}
    do_causal = (
        bool(causal_scramble)
        and (causal_hooks is not None)
        and (gate_extractor is not None)
        and bool(gate_extractor.scramble_enabled)
    )

    def run_forward_features_maybe_causal() -> torch.Tensor:
        if not do_causal:
            return model.forward_features(x)

        ep = int(gate_extractor.scramble_epoch)
        st = int(gate_extractor.scramble_step)
        bi = int(gate_extractor.scramble_batch)
        tag = str(gate_extractor.scramble_tag)
        was_enabled = bool(gate_extractor.scramble_enabled)

        gate_extractor.set_scramble_runtime(False, ep, st, bi, tag)
        causal_hooks.set_runtime(enabled=True, epoch=ep, global_step=st, batch_idx=bi)
        causal_hooks.clear_cache()
        causal_hooks.set_mode("record")
        _ = model.forward_features(x)
        gate_extractor.reset()
        causal_hooks.set_mode("apply")
        feats = model.forward_features(x)
        causal_hooks.set_mode("off")
        gate_extractor.set_scramble_runtime(was_enabled, ep, st, bi, tag)
        return feats

    if mode.startswith("gates_") or mode.startswith("mag_"):
        if gate_extractor is None:
            raise RuntimeError("gate_extractor required for gates_* / mag_* modes")
        gate_extractor.reset()
        _ = run_forward_features_maybe_causal()  # triggers relu pre-hooks
        active_sites = gate_extractor.sites if gate_selected_sites is None else [s for s in gate_selected_sites if s in gate_extractor.sites]
        if len(active_sites) == 0:
            raise ValueError(f"No valid gate sites selected from gate_selected_sites={gate_selected_sites}")
        pos = torch.cat([gate_extractor._posfrac[s] for s in active_sites], dim=1)  # [B,D]
        mag = torch.cat([gate_extractor._magfeat[s] for s in active_sites], dim=1)  # [B,D]

        if mode == "gates_cont_full" or mode == "gates_cont_rp512":
            X = pos
        elif mode == "mag_posfrac_full" or mode == "mag_posfrac_rp512":
            X = mag
        elif mode == "gates_bin_full" or mode == "gates_bin_rp512":
            # binary per-site using pos_frac, not raw z
            # We reconstruct per-site splits to apply topk/tau per site.
            # Easiest: re-get site tensors and split according to channel counts at each site.
            # Since extractor stored per-site pos_frac, use that directly:
            bins = []
            for s in active_sites:
                ps = gate_extractor._posfrac[s]  # [B,C_site]
                if gate_mode == "topk":
                    g = _stable_topk_mask(ps, k=int(topk))
                elif gate_mode == "tau":
                    g = (ps > float(tau))
                else:
                    raise ValueError("gate_mode must be topk or tau")
                bins.append(g.to(torch.float32))
            X = torch.cat(bins, dim=1)
        elif mode == "gates_plus_mag_full":
            X = torch.cat([pos, mag], dim=1)
        elif mode == "gates_plus_mag_rp512":
            g_rp = proj["gates_cont_rp512"](pos)
            m_rp = proj["mag_posfrac_rp512"](mag)
            X = torch.cat([g_rp, m_rp], dim=1)
        elif mode == "gates_plus_mag_joint_rp512":
            full = torch.cat([pos, mag], dim=1)
            X = proj["gates_plus_mag_joint_rp512"](full)
        else:
            raise ValueError(f"Unknown gates/mag mode: {feature_mode}")

        if mode == "gates_cont_rp512":
            X = proj["gates_cont_rp512"](X)
        elif mode == "gates_bin_rp512":
            X = proj["gates_bin_rp512"](X)
        elif mode == "mag_posfrac_rp512":
            X = proj["mag_posfrac_rp512"](X)
        return X

    if mode == "penult":
        return run_forward_features_maybe_causal()

    if mode == "linear_penult":
        # disabling ReLUs is handled by caller via patcher
        return run_forward_features_maybe_causal()

    raise ValueError("feature_mode must be penult/linear_penult/gates_*/mag_*")


@torch.no_grad()
def fit_ridge_probe_streaming(
    model: ResNetTrueGates,
    train_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    ridge_lambda: float,
    train_max_items: int,
    amp_dtype: str,
    accum_dtype: str,
    ridge_lambda_bias: Optional[float],
    channels_last: bool,
    # gate params
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    gate_selected_sites: Optional[List[str]],
    # scramble runtime
    scramble_enabled: bool,
    scramble_epoch: int,
    scramble_global_step: int,
    scramble_tag: str,
    causal_scramble: bool,
    causal_hooks: Optional[CausalScrambleHooks],
    gate_perm_hooks: Optional[GatePermutationHooks],
    gate_perm_enabled: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    use_autocast = (amp is not None) and (device.type == "cuda")

    if ridge_lambda_bias is None:
        ridge_lambda_bias = max(float(ridge_lambda) * 1e-3, 1e-6)

    A_dtype = torch.float64 if accum_dtype.lower() == "fp64" else torch.float32

    # Determine D from one batch
    x0, y0, idx0 = next(iter(train_loader))
    x0 = x0.to(device, non_blocking=True)
    if channels_last and x0.dim() == 4 and device.type == "cuda":
        x0 = x0.contiguous(memory_format=torch.channels_last)

    use_no_relu = (feature_mode.lower() == "linear_penult")
    patch_ctx = ReLUPatcher(model) if use_no_relu else None
    if patch_ctx is not None:
        patch_ctx.__enter__()

    try:
        with _autocast_ctx(device, amp):
            if gate_perm_hooks is not None:
                gate_perm_hooks.set_runtime(enabled=gate_perm_enabled, batch_indices_cpu=idx0)
            if gate_extractor is not None:
                gate_extractor.set_scramble_runtime(
                    enabled=scramble_enabled,
                    epoch=scramble_epoch,
                    global_step=scramble_global_step,
                    batch_idx=0,
                    tag=scramble_tag,
                )
                X0 = extract_features(
                    model, x0, feature_mode, gate_extractor, gate_mode, tau, topk, projectors, use_no_relu,
                    gate_selected_sites=gate_selected_sites,
                    causal_scramble=causal_scramble, causal_hooks=causal_hooks,
                )
        if X0.dim() > 2:
            X0 = X0.view(X0.size(0), -1)
        D = int(X0.size(1))
        C = int(num_classes)

        Daug = D + 1
        A = torch.zeros((Daug, Daug), device=device, dtype=A_dtype)
        B = torch.zeros((Daug, C), device=device, dtype=A_dtype)

        # Add ridge to diagonal up-front so A stays SPD
        diag = torch.full((Daug,), float(ridge_lambda), device=device, dtype=A_dtype)
        diag[-1] = float(ridge_lambda_bias)
        A.diagonal().add_(diag)

        seen = 0
        for batch_idx, (x, y, idx) in enumerate(train_loader):
            if train_max_items and train_max_items > 0 and seen >= train_max_items:
                break

            x = x.to(device, non_blocking=True)
            if channels_last and x.dim() == 4 and device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            y = _as_long(y, device)

            with _autocast_ctx(device, amp):
                if gate_perm_hooks is not None:
                    gate_perm_hooks.set_runtime(enabled=gate_perm_enabled, batch_indices_cpu=idx)
                if gate_extractor is not None:
                    gate_extractor.set_scramble_runtime(
                        enabled=scramble_enabled,
                        epoch=scramble_epoch,
                        global_step=scramble_global_step,
                        batch_idx=batch_idx,
                        tag=scramble_tag,
                    )
                X = extract_features(
                    model, x, feature_mode, gate_extractor, gate_mode, tau, topk, projectors, use_no_relu,
                    gate_selected_sites=gate_selected_sites,
                    causal_scramble=causal_scramble, causal_hooks=causal_hooks,
                )
            if X.dim() > 2:
                X = X.view(X.size(0), -1)

            if train_max_items and train_max_items > 0:
                take = min(X.size(0), train_max_items - seen)
                X = X[:take]
                y = y[:take]

            X = X.to(A_dtype)
            ones = torch.ones((X.size(0), 1), device=device, dtype=A_dtype)
            Xaug = torch.cat([X, ones], dim=1)
            Y = F.one_hot(y, num_classes=C).to(A_dtype)

            A.add_(Xaug.transpose(0, 1) @ Xaug)
            B.add_(Xaug.transpose(0, 1) @ Y)
            seen += X.size(0)

        A = 0.5 * (A + A.transpose(0, 1))

        # Cholesky + jitter ladder
        I = torch.eye(Daug, device=device, dtype=A_dtype)
        jitters = [0.0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
        Waug = None
        last_err = None
        for j in jitters:
            try:
                L = torch.linalg.cholesky(A + j * I)
                Waug = torch.cholesky_solve(B, L)
                break
            except RuntimeError as e:
                last_err = e

        if Waug is None:
            # Robust fallback
            Waug = torch.linalg.lstsq(A, B).solution
            if Waug is None:
                raise RuntimeError(f"Ridge solve failed; last Cholesky error: {last_err}")

        W = Waug[:D, :].to(torch.float32).contiguous()
        b = Waug[D, :].to(torch.float32).contiguous()
        return W, b

    finally:
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(enabled=False, epoch=0, global_step=0, batch_idx=0, tag="off")
        if gate_perm_hooks is not None:
            gate_perm_hooks.set_runtime(enabled=False, batch_indices_cpu=None)
        if causal_hooks is not None:
            causal_hooks.set_mode("off")
            causal_hooks.set_runtime(enabled=False, epoch=0, global_step=0, batch_idx=0)
        if patch_ctx is not None:
            patch_ctx.__exit__(None, None, None)


@torch.no_grad()
def eval_ridge_probe(
    model: ResNetTrueGates,
    loader: DataLoader,
    W: torch.Tensor,
    b: torch.Tensor,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    max_items: int,
    amp_dtype: str,
    save_confusion: bool,
    channels_last: bool,
    # gate params
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    gate_selected_sites: Optional[List[str]],
    # scramble runtime
    scramble_enabled: bool,
    scramble_epoch: int,
    scramble_global_step: int,
    scramble_tag: str,
    causal_scramble: bool,
    causal_hooks: Optional[CausalScrambleHooks],
    gate_perm_hooks: Optional[GatePermutationHooks],
    gate_perm_enabled: bool,
) -> Tuple[float, Optional[torch.Tensor]]:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    use_autocast = (amp is not None) and (device.type == "cuda")

    W = W.to(device)
    b = b.to(device)

    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64) if save_confusion else None

    use_no_relu = (feature_mode.lower() == "linear_penult")
    patch_ctx = ReLUPatcher(model) if use_no_relu else None
    if patch_ctx is not None:
        patch_ctx.__enter__()

    correct = 0
    total = 0
    try:
        for batch_idx, (x, y, idx) in enumerate(loader):
            if max_items and max_items > 0 and total >= max_items:
                break
            x = x.to(device, non_blocking=True)
            if channels_last and x.dim() == 4 and device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            y = _as_long(y, device)

            with _autocast_ctx(device, amp):
                if gate_perm_hooks is not None:
                    gate_perm_hooks.set_runtime(enabled=gate_perm_enabled, batch_indices_cpu=idx)
                if gate_extractor is not None:
                    gate_extractor.set_scramble_runtime(
                        enabled=scramble_enabled,
                        epoch=scramble_epoch,
                        global_step=scramble_global_step,
                        batch_idx=batch_idx,
                        tag=scramble_tag,
                    )
                X = extract_features(
                    model, x, feature_mode, gate_extractor, gate_mode, tau, topk, projectors, use_no_relu,
                    gate_selected_sites=gate_selected_sites,
                    causal_scramble=causal_scramble, causal_hooks=causal_hooks,
                )
            if X.dim() > 2:
                X = X.view(X.size(0), -1)

            if max_items and max_items > 0:
                take = min(X.size(0), max_items - total)
                X = X[:take]
                y = y[:take]

            logits = X.to(W.dtype) @ W + b
            pred = logits.argmax(dim=1)

            correct += (pred == y).sum().item()
            total += y.numel()

            if save_confusion:
                yt = y.detach().cpu()
                yp = pred.detach().cpu()
                for t, p in zip(yt.view(-1), yp.view(-1)):
                    cm[int(t), int(p)] += 1

        acc = correct / max(1, total)
        return acc, cm
    finally:
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(enabled=False, epoch=0, global_step=0, batch_idx=0, tag="off")
        if gate_perm_hooks is not None:
            gate_perm_hooks.set_runtime(enabled=False, batch_indices_cpu=None)
        if causal_hooks is not None:
            causal_hooks.set_mode("off")
            causal_hooks.set_runtime(enabled=False, epoch=0, global_step=0, batch_idx=0)
        if patch_ctx is not None:
            patch_ctx.__exit__(None, None, None)


def run_probe(
    model: ResNetTrueGates,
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
    accum_dtype: str,
    channels_last: bool,
    # gate params
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    gate_selected_sites: Optional[List[str]],
    # scramble runtime
    scramble_enabled: bool,
    scramble_epoch: int,
    scramble_global_step: int,
    scramble_tag: str,
    causal_scramble: bool,
    causal_hooks: Optional[CausalScrambleHooks],
    gate_perm_hooks: Optional[GatePermutationHooks],
    gate_perm_enabled: bool,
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
        accum_dtype=accum_dtype,
        ridge_lambda_bias=max(ridge_lambda * 1e-3, 1e-6),
        channels_last=channels_last,
        gate_extractor=gate_extractor,
        gate_mode=gate_mode,
        tau=tau,
        topk=topk,
        projectors=projectors,
        gate_selected_sites=gate_selected_sites,
        scramble_enabled=scramble_enabled,
        scramble_epoch=scramble_epoch,
        scramble_global_step=scramble_global_step,
        scramble_tag=scramble_tag,
        causal_scramble=causal_scramble,
        causal_hooks=causal_hooks,
        gate_perm_hooks=gate_perm_hooks,
        gate_perm_enabled=gate_perm_enabled,
    )

    train_acc, _ = eval_ridge_probe(
        model=model, loader=train_loader, W=W, b=b, num_classes=num_classes,
        device=device, feature_mode=feature_mode, max_items=probe_train_max,
        amp_dtype=amp_dtype, save_confusion=False, channels_last=channels_last,
        gate_extractor=gate_extractor, gate_mode=gate_mode, tau=tau, topk=topk, projectors=projectors,
        gate_selected_sites=gate_selected_sites,
        scramble_enabled=scramble_enabled,
        scramble_epoch=scramble_epoch,
        scramble_global_step=scramble_global_step,
        scramble_tag=scramble_tag + "_train_eval",
        causal_scramble=causal_scramble,
        causal_hooks=causal_hooks,
        gate_perm_hooks=gate_perm_hooks,
        gate_perm_enabled=gate_perm_enabled,
    )

    test_acc, cm_test = eval_ridge_probe(
        model=model, loader=test_loader, W=W, b=b, num_classes=num_classes,
        device=device, feature_mode=feature_mode, max_items=probe_test_max,
        amp_dtype=amp_dtype, save_confusion=save_confusion, channels_last=channels_last,
        gate_extractor=gate_extractor, gate_mode=gate_mode, tau=tau, topk=topk, projectors=projectors,
        gate_selected_sites=gate_selected_sites,
        scramble_enabled=scramble_enabled,
        scramble_epoch=scramble_epoch,
        scramble_global_step=scramble_global_step,
        scramble_tag=scramble_tag + "_test_eval",
        causal_scramble=causal_scramble,
        causal_hooks=causal_hooks,
        gate_perm_hooks=gate_perm_hooks,
        gate_perm_enabled=gate_perm_enabled,
    )

    return RidgeProbeResult(
        name=feature_mode,
        ridge_lambda=ridge_lambda,
        W_shape=tuple(W.shape),
        train_acc=float(train_acc),
        test_acc=float(test_acc),
        cm_test=cm_test,
    )


def resolve_mag_scramble_sites(mode: str, sites_used: List[str], custom_list: Optional[List[str]]) -> List[str]:
    mode = str(mode).lower()
    if mode == "all":
        out = list(sites_used)
    elif mode == "layer4":
        out = [s for s in sites_used if s in {"layer4.0.relu2", "layer4.1.relu2"}]
    elif mode == "layer4_last":
        out = [s for s in sites_used if s == "layer4.1.relu2"]
    elif mode == "custom":
        out = [] if custom_list is None else [s for s in custom_list if s in sites_used]
    else:
        raise ValueError(f"Unknown mag_scramble_sites={mode}")

    if mode in {"layer4", "layer4_last", "custom"} and len(out) == 0:
        raise ValueError(f"No valid scramble sites resolved for mode={mode} from sites_used={sites_used}")
    return out


def _layer_block_label_from_site(site: str) -> str:
    if site == "relu0":
        return "stem"
    p = site.split(".")
    if len(p) == 3 and p[0].startswith("layer") and p[2] == "relu2":
        try:
            li = int(p[0][5:])
            bi = int(p[1]) + 1
            return f"{li}.{bi}"
        except Exception:
            pass
    return site


def build_gate_site_probe_sets(sites: List[str], include_stem: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ordered_sites = [s for s in sites if (include_stem or s != "relu0")]
    if len(ordered_sites) == 0:
        return [], []

    single: List[Dict[str, Any]] = []
    cumulative: List[Dict[str, Any]] = []

    labels = [_layer_block_label_from_site(s) for s in ordered_sites]
    for i, s in enumerate(ordered_sites):
        single.append({"key": labels[i], "sites": [s]})
        cumulative.append({"key": "+".join(labels[: i + 1]), "sites": ordered_sites[: i + 1]})

    return single, cumulative


def compute_conditional_predictability_block(probes_dict: Dict[str, dict]) -> Dict[str, dict]:
    out = {}
    if all(k in probes_dict for k in ["gates_cont_full", "mag_posfrac_full", "gates_plus_mag_full"]):
        g = float(probes_dict["gates_cont_full"]["test_acc"])
        m = float(probes_dict["mag_posfrac_full"]["test_acc"])
        b = float(probes_dict["gates_plus_mag_full"]["test_acc"])
        best = max(g, m)
        out["full"] = {"delta": float(b - best), "best_single": float(best), "gates": g, "mag": m, "both": b}

    if all(k in probes_dict for k in ["gates_cont_rp512", "mag_posfrac_rp512", "gates_plus_mag_rp512"]):
        g = float(probes_dict["gates_cont_rp512"]["test_acc"])
        m = float(probes_dict["mag_posfrac_rp512"]["test_acc"])
        b = float(probes_dict["gates_plus_mag_rp512"]["test_acc"])
        best = max(g, m)
        out["rp512"] = {"delta": float(b - best), "best_single": float(best), "gates": g, "mag": m, "both": b}
    return out


@torch.no_grad()
def debug_scramble_seed_check(
    model: ResNetTrueGates,
    loader: DataLoader,
    gate_extractor: TrueGateHookExtractor,
    device: torch.device,
    channels_last: bool,
):
    if gate_extractor.mag_scramble_mode == "off":
        print("[debug_scramble_seed] skipped (mag_scramble_mode=off)")
        return

    model.eval()
    x, _, _ = next(iter(loader))
    x = x.to(device, non_blocking=True)
    if channels_last and x.dim() == 4 and device.type == "cuda":
        x = x.contiguous(memory_format=torch.channels_last)

    gate_extractor.reset()
    gate_extractor.set_scramble_runtime(enabled=True, epoch=0, global_step=0, batch_idx=0, tag="tag_A")
    _ = model.forward_features(x)
    pos_a = {s: gate_extractor._posfrac[s].detach().cpu().clone() for s in gate_extractor.sites}
    mag_a = {s: gate_extractor._magfeat[s].detach().cpu().clone() for s in gate_extractor.sites}

    gate_extractor.reset()
    gate_extractor.set_scramble_runtime(enabled=True, epoch=0, global_step=0, batch_idx=0, tag="tag_B")
    _ = model.forward_features(x)
    pos_b = {s: gate_extractor._posfrac[s].detach().cpu().clone() for s in gate_extractor.sites}
    mag_b = {s: gate_extractor._magfeat[s].detach().cpu().clone() for s in gate_extractor.sites}

    for s in gate_extractor.sites:
        if not torch.equal(pos_a[s], pos_b[s]):
            raise AssertionError(f"[debug_scramble_seed] pos_frac mismatch across tags at site={s}")
        if not torch.equal(mag_a[s], mag_b[s]):
            raise AssertionError(f"[debug_scramble_seed] mag_feat mismatch across tags at site={s}")
    print("[debug_scramble_seed] passed: scramble outputs are tag-invariant for fixed runtime seed inputs")


# -----------------------------
# Training loop with threshold triggers
# -----------------------------
def train_and_probe(args):
    ensure_dir(args.outdir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    enable_speed_flags(device, tf32=args.tf32)

    # Data
    train_base, num_classes = get_dataset(args.dataset, args.root, train=True, download=True, normalize=(not args.no_normalize))
    test_base, _ = get_dataset(args.dataset, args.root, train=False, download=True, normalize=(not args.no_normalize))
    train_ds = IndexedDataset(train_base, offset=0)
    test_ds = IndexedDataset(test_base, offset=len(train_ds))
    num_total_samples = len(train_ds) + len(test_ds)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )
    train_eval_loader = DataLoader(
        train_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )

    # Model
    model: ResNetTrueGates = resnet18_truegates(
        num_classes=num_classes, width_mult=args.width_mult
    ).to(device)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    # Optim
    if args.opt.lower() == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    elif args.opt.lower() == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    else:
        raise ValueError("--opt must be sgd or adamw")
    if args.lr_schedule.lower() == "none":
        sched = None
    elif args.lr_schedule.lower() == "cosine":
        t_max = int(args.cosine_t_max) if int(args.cosine_t_max) > 0 else int(args.epochs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=max(1, t_max),
            eta_min=float(args.cosine_eta_min),
        )
    else:
        raise ValueError("--lr_schedule must be none or cosine")

    # AMP
    amp = _parse_amp_dtype(args.amp_dtype)
    use_amp = (amp is not None) and (device.type == "cuda")
    scaler_enabled = bool(use_amp and amp == torch.float16)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    # Gates: sites + extractor
    sites = default_gate_sites_all() if args.use_all_sites else args.sites
    scramble_sites = resolve_mag_scramble_sites(args.mag_scramble_sites, sites, args.mag_scramble_sites_list)
    causal_hooks = CausalScrambleHooks(
        model=model,
        sites=scramble_sites,
        mag_scramble_mode=args.mag_scramble_mode,
        mag_scramble_draw_mode=args.mag_scramble_draw_mode,
        mag_scramble_seed=args.mag_scramble_seed,
    ) if args.causal_scramble else None
    gate_extractor = TrueGateHookExtractor(
        model,
        sites=sites,
        mag_scramble_mode=args.mag_scramble_mode,
        mag_scramble_draw_mode=args.mag_scramble_draw_mode,
        mag_scramble_seed=args.mag_scramble_seed,
        mag_stat=args.mag_stat,
        debug_check=args.mag_scramble_debug_check,
        scramble_sites=scramble_sites,
    )
    print(f"Scramble sites ({args.mag_scramble_sites}): {scramble_sites}")

    scramble_probe_enabled = (args.mag_scramble_mode != "off") and (args.mag_scramble_apply_to in ["probe_only", "both"])
    scramble_eval_enabled = (args.mag_scramble_mode != "off") and (args.mag_scramble_apply_to in ["eval_only", "both"])
    gate_perm_sites = resolve_mag_scramble_sites(args.gate_perm_sites, sites, args.gate_perm_sites_list)
    gate_perm_probe_enabled = bool(args.gate_perm_enable and args.gate_perm_apply_to in ["probe_only", "both"])
    gate_perm_eval_enabled = bool(args.gate_perm_enable and args.gate_perm_apply_to in ["eval_only", "both"])
    if args.gate_perm_enable:
        print(f"Gate-perm sites ({args.gate_perm_sites}): {gate_perm_sites}")

    if args.debug_scramble_seed:
        debug_scramble_seed_check(
            model=model,
            loader=train_eval_loader,
            gate_extractor=gate_extractor,
            device=device,
            channels_last=args.channels_last,
        )

    # Thresholds
    thresholds = _parse_threshold_list(args.trigger_thresholds)
    trigger_metric = str(args.trigger_metric).lower()
    if trigger_metric not in {"train", "test"}:
        raise ValueError(f"trigger_metric must be one of ['train','test'], got {args.trigger_metric}")
    next_thr_i = 0

    results = {
        "config": vars(args),
        "dataset": args.dataset,
        "num_classes": num_classes,
        "sites_used": sites,
        "notes": {
            "true_gate_definition": "Gates are computed from the *pre-ReLU input* to relu2 (after residual add). pos_frac=mean_{h,w} 1[z>0].",
            "gate_bin": "Per-site topk or tau on pos_frac. Concatenated across all sites.",
            "gate_rp512": "Fixed Rademacher random projection to 512 dims (same for train/test).",
            "mag_posfrac": "Per-site positive magnitude stat from pre-ReLU input. mean: mean(ReLU(z)); l2: sqrt(mean(ReLU(z)^2)).",
            "penult": "flatten(avgpool(layer4_out))",
            "linear_penult": "same weights, but all nn.ReLU replaced by identity during extraction (model.eval => BN affine).",
            "mag_scramble": "Magnitude-only intervention on pre-ReLU tensors: mask (z>0) fixed, positive values shuffled or redrawn.",
            "mag_scramble_sites": f"Scramble is only applied at: {scramble_sites}",
            "gate_perm_scramble": "Degree-preserving gate rewiring + deterministic ON/OFF channel permutation at pre-ReLU sites.",
            "gate_perm_sites": f"Gate permutation intervention sites: {gate_perm_sites}",
            "gate_perm_forward": "If true, build per-site pi sequentially in forward/topological order under upstream interventions.",
            "gate_layerwise_cumulative": "If enabled, fit additional gate-only probes per site and cumulative site prefixes; report test_error=1-test_acc.",
        },
        "checkpoints": {},
        "trigger_metric": trigger_metric,
        "trigger_thresholds": thresholds,
    }
    out_json = os.path.join(args.outdir, "results.json")
    save_json(results, out_json)

    global_step = 0

    # Training
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()

        for batch_idx, (x, y, _) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            if args.channels_last and x.dim() == 4 and device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            y = _as_long(y, device)
            gate_extractor.set_scramble_runtime(
                enabled=False,
                epoch=epoch,
                global_step=global_step,
                batch_idx=batch_idx,
                tag="train",
            )

            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(device, amp):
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

        train_acc = eval_model_acc(model, train_eval_loader, device, max_items=args.trigger_eval_max,
                                   amp_dtype=args.amp_dtype, channels_last=args.channels_last,
                                   gate_extractor=gate_extractor, scramble_enabled=False,
                                   scramble_epoch=epoch, scramble_global_step=global_step, scramble_tag="trigger_train",
                                   causal_scramble=args.causal_scramble, causal_hooks=causal_hooks,
                                   gate_perm_hooks=None, gate_perm_enabled=False)
        test_acc = eval_model_acc(model, test_loader, device, max_items=args.trigger_eval_max,
                                  amp_dtype=args.amp_dtype, channels_last=args.channels_last,
                                  gate_extractor=gate_extractor, scramble_enabled=False,
                                  scramble_epoch=epoch, scramble_global_step=global_step, scramble_tag="trigger_test",
                                  causal_scramble=args.causal_scramble, causal_hooks=causal_hooks,
                                  gate_perm_hooks=None, gate_perm_enabled=False)
        if sched is not None:
            sched.step()
        cur_lr = float(opt.param_groups[0]["lr"])
        dt = time.time() - t0
        print(f"[ep {epoch:04d}] lr={cur_lr:.6g} train_acc={train_acc*100:.2f}% test_acc={test_acc*100:.2f}% (dt={dt:.2f}s)")

        trigger_acc = train_acc if trigger_metric == "train" else test_acc
        while next_thr_i < len(thresholds) and trigger_acc >= thresholds[next_thr_i]:
            thr = float(thresholds[next_thr_i])
            thr_pct = int(round(thr * 100.0))
            thr_tag = f"{thr_pct:03d}"
            print(f"  -> crossed {thr:.3f} ({thr_pct}%) {trigger_metric}_acc at epoch {epoch}, running probes...")

            base_train = eval_model_acc(model, train_eval_loader, device, max_items=args.base_eval_max,
                                        amp_dtype=args.amp_dtype, channels_last=args.channels_last,
                                        gate_extractor=gate_extractor, scramble_enabled=False,
                                        scramble_epoch=epoch, scramble_global_step=global_step, scramble_tag=f"base_train_thr{thr_tag}",
                                        causal_scramble=args.causal_scramble, causal_hooks=causal_hooks,
                                        gate_perm_hooks=None, gate_perm_enabled=False)
            base_test = eval_model_acc(model, test_loader, device, max_items=args.base_eval_max,
                                       amp_dtype=args.amp_dtype, channels_last=args.channels_last,
                                       gate_extractor=gate_extractor, scramble_enabled=False,
                                       scramble_epoch=epoch, scramble_global_step=global_step, scramble_tag=f"base_test_thr{thr_tag}",
                                       causal_scramble=args.causal_scramble, causal_hooks=causal_hooks,
                                       gate_perm_hooks=None, gate_perm_enabled=False)

            scramble_eval_train = None
            scramble_eval_test = None
            if scramble_eval_enabled:
                scramble_eval_train = eval_model_acc(
                    model, train_eval_loader, device, max_items=args.base_eval_max,
                    amp_dtype=args.amp_dtype, channels_last=args.channels_last,
                    gate_extractor=gate_extractor,
                    scramble_enabled=True,
                    scramble_epoch=epoch,
                    scramble_global_step=global_step,
                    scramble_tag=f"eval_train_thr{thr_tag}",
                    causal_scramble=args.causal_scramble,
                    causal_hooks=causal_hooks,
                    gate_perm_hooks=None,
                    gate_perm_enabled=False,
                )
                scramble_eval_test = eval_model_acc(
                    model, test_loader, device, max_items=args.base_eval_max,
                    amp_dtype=args.amp_dtype, channels_last=args.channels_last,
                    gate_extractor=gate_extractor,
                    scramble_enabled=True,
                    scramble_epoch=epoch,
                    scramble_global_step=global_step,
                    scramble_tag=f"eval_test_thr{thr_tag}",
                    causal_scramble=args.causal_scramble,
                    causal_hooks=causal_hooks,
                    gate_perm_hooks=None,
                    gate_perm_enabled=False,
                )

            gate_perm_hooks = None
            gate_perm_eval_train = None
            gate_perm_eval_test = None
            gate_perm_site_stats = {}
            if gate_perm_eval_enabled or gate_perm_probe_enabled:
                print(f"  -> building gate-permutation intervention at threshold {thr:.3f} ({thr_pct}%)")
                swaps_target = int(round(float(args.gate_perm_swaps_per_row) * float(num_total_samples)))
                if args.gate_perm_forward:
                    print("     [gate-perm] using sequential forward-conditioned pi construction")
                    site_to_pi, gate_perm_site_stats = build_sequential_site_to_pi(
                        model=model,
                        ordered_sites=gate_perm_sites,
                        loaders=[train_eval_loader, test_loader],
                        num_samples_total=num_total_samples,
                        device=device,
                        gate_mode=args.gate_mode,
                        tau=args.tau,
                        topk=args.topk,
                        amp_dtype=args.amp_dtype,
                        channels_last=args.channels_last,
                        swaps_target=swaps_target,
                        gate_perm_seed=args.gate_perm_seed,
                        gate_perm_max_tries_per_accept=args.gate_perm_max_tries_per_accept,
                        gate_perm_curve_points=args.gate_perm_curve_points,
                        gate_perm_move=args.gate_perm_move,
                        gate_perm_cycle_L=args.gate_perm_cycle_L,
                        gate_perm_objective=args.gate_perm_objective,
                        gate_perm_temp0=args.gate_perm_temp0,
                        gate_perm_temp_decay=args.gate_perm_temp_decay,
                        gate_perm_bias_medium_rows=args.gate_perm_bias_medium_rows,
                    )
                else:
                    G_base_by_site, S_by_site = capture_gates_and_scores_multi_site(
                        model=model,
                        sites=gate_perm_sites,
                        loaders=[train_eval_loader, test_loader],
                        num_samples_total=num_total_samples,
                        device=device,
                        gate_mode=args.gate_mode,
                        tau=args.tau,
                        topk=args.topk,
                        amp_dtype=args.amp_dtype,
                        channels_last=args.channels_last,
                    )
                    site_to_pi: Dict[str, torch.Tensor] = {}
                    for site_i, s in enumerate(gate_perm_sites):
                        print(f"     [gate-perm:{s}] rewire target swaps={swaps_target}")
                        rw, rw_stats = degree_preserving_rewire(
                            G_torch=G_base_by_site[s],
                            swaps_target=swaps_target,
                            seed=int(args.gate_perm_seed + 1009 * site_i),
                            max_tries_per_accept=args.gate_perm_max_tries_per_accept,
                            curve_points=args.gate_perm_curve_points,
                            move=args.gate_perm_move,
                            cycle_L=args.gate_perm_cycle_L,
                            objective=args.gate_perm_objective,
                            temp0=args.gate_perm_temp0,
                            temp_decay=args.gate_perm_temp_decay,
                            scores_S=S_by_site[s] if args.gate_perm_objective == "max_score" else None,
                            bias_medium_rows=args.gate_perm_bias_medium_rows,
                        )
                        floor = expected_overlap_floor_config_model(G_base_by_site[s])
                        site_to_pi[s] = compute_pi_from_G(G_base_by_site[s], rw)
                        gate_perm_site_stats[s] = {
                            "expected_overlap_floor": float(floor),
                            "achieved_overlap": float(rw_stats["edge_overlap_with_original"]),
                            "rewire_stats": rw_stats,
                        }
                gate_perm_hooks = GatePermutationHooks(model=model, site_to_pi=site_to_pi)

                if gate_perm_eval_enabled:
                    gate_perm_eval_train = eval_model_acc(
                        model, train_eval_loader, device, max_items=args.base_eval_max,
                        amp_dtype=args.amp_dtype, channels_last=args.channels_last,
                        gate_extractor=gate_extractor,
                        scramble_enabled=False,
                        scramble_epoch=epoch,
                        scramble_global_step=global_step,
                        scramble_tag=f"gateperm_train_thr{thr_tag}",
                        causal_scramble=args.causal_scramble,
                        causal_hooks=causal_hooks,
                        gate_perm_hooks=gate_perm_hooks,
                        gate_perm_enabled=True,
                    )
                    gate_perm_eval_test = eval_model_acc(
                        model, test_loader, device, max_items=args.base_eval_max,
                        amp_dtype=args.amp_dtype, channels_last=args.channels_last,
                        gate_extractor=gate_extractor,
                        scramble_enabled=False,
                        scramble_epoch=epoch,
                        scramble_global_step=global_step,
                        scramble_tag=f"gateperm_test_thr{thr_tag}",
                        causal_scramble=args.causal_scramble,
                        causal_hooks=causal_hooks,
                        gate_perm_hooks=gate_perm_hooks,
                        gate_perm_enabled=True,
                    )

            ckpt_key = f"{trigger_metric}acc_{thr_tag}"
            ckpt_info = {
                "epoch": epoch,
                "global_step": global_step,
                "train_acc_trigger": float(train_acc),
                "test_acc_trigger": float(test_acc),
                "trigger_metric": trigger_metric,
                "trigger_threshold": float(thr),
                "baseline": {"train_acc": float(base_train), "test_acc": float(base_test)},
                "mag_scrambled_eval": None if scramble_eval_train is None else {
                    "mode": args.mag_scramble_mode,
                    "draw_mode": args.mag_scramble_draw_mode,
                    "train_acc": float(scramble_eval_train),
                    "test_acc": float(scramble_eval_test),
                },
                "gate_scrambled_eval": None if gate_perm_eval_train is None else {
                    "train_acc": float(gate_perm_eval_train),
                    "test_acc": float(gate_perm_eval_test),
                    "sites": gate_perm_sites,
                    "site_stats": gate_perm_site_stats,
                },
                "probes": {},
                "probes_scrambled": {},
                "probes_gate_scrambled": {},
                "probes_gate_layerwise": {},
                "probes_gate_cumulative": {},
                "conditional_predictability": {},
            }

            # Build projectors lazily (need D)
            # We infer D by running one batch of gate pos_frac.
            projectors = {}
            if args.do_gate_rp512:
                model.eval()
                x0, y0, _ = next(iter(train_eval_loader))
                x0 = x0.to(device, non_blocking=True)
                if args.channels_last and x0.dim() == 4 and device.type == "cuda":
                    x0 = x0.contiguous(memory_format=torch.channels_last)
                with torch.no_grad():
                    gate_extractor.reset()
                    gate_extractor.set_scramble_runtime(
                        enabled=False, epoch=epoch, global_step=global_step, batch_idx=0, tag="proj_shape"
                    )
                    _ = model.forward_features(x0)
                    D_total = int(gate_extractor.concat_posfrac().size(1))
                projectors["gates_cont_rp512"] = RandomProjector(D_total, 512, device=device, seed=args.rp_seed, dtype=torch.float32)
                projectors["gates_bin_rp512"] = projectors["gates_cont_rp512"]
                projectors["mag_posfrac_rp512"] = RandomProjector(D_total, 512, device=device, seed=args.rp_seed + 1, dtype=torch.float32)
                projectors["gates_plus_mag_joint_rp512"] = RandomProjector(2 * D_total, 512, device=device, seed=args.rp_seed + 2, dtype=torch.float32)

            # Choose probe modes to run
            modes = ["penult", "linear_penult"]
            if args.do_gate_cont:
                modes += ["gates_cont_full"]
                if args.do_gate_rp512:
                    modes += ["gates_cont_rp512"]
            if args.do_gate_bin:
                modes += ["gates_bin_full"]
                if args.do_gate_rp512:
                    modes += ["gates_bin_rp512"]
            if args.do_mag:
                modes += ["mag_posfrac_full"]
                if args.do_gate_rp512:
                    modes += ["mag_posfrac_rp512"]
            if args.do_gates_plus_mag:
                modes += ["gates_plus_mag_full"]
                if args.do_gate_rp512:
                    modes += ["gates_plus_mag_rp512"]
                    if args.do_gates_plus_mag_joint_rp512:
                        modes += ["gates_plus_mag_joint_rp512"]

            for mode in modes:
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
                    accum_dtype=args.accum_dtype,
                    channels_last=args.channels_last,
                    gate_extractor=gate_extractor,
                    gate_mode=args.gate_mode,
                    tau=args.tau,
                    topk=args.topk,
                    projectors=projectors,
                    gate_selected_sites=None,
                    scramble_enabled=False,
                    scramble_epoch=epoch,
                    scramble_global_step=global_step,
                    scramble_tag=f"probe_clean_{mode}_thr{thr_tag}",
                    causal_scramble=args.causal_scramble,
                    causal_hooks=causal_hooks,
                    gate_perm_hooks=None,
                    gate_perm_enabled=False,
                )

                ckpt_info["probes"][mode] = {
                    "train_acc": float(pr.train_acc),
                    "test_acc": float(pr.test_acc),
                    "W_shape": list(pr.W_shape),
                }
                if args.save_confusion and pr.cm_test is not None:
                    ckpt_info["probes"][mode]["cm_test"] = pr.cm_test.tolist()

                print(f"     probe[{mode:16s}] train={pr.train_acc*100:.2f}% test={pr.test_acc*100:.2f}% W={pr.W_shape}")

                if scramble_probe_enabled:
                    pr_s = run_probe(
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
                        accum_dtype=args.accum_dtype,
                        channels_last=args.channels_last,
                        gate_extractor=gate_extractor,
                        gate_mode=args.gate_mode,
                        tau=args.tau,
                        topk=args.topk,
                        projectors=projectors,
                        gate_selected_sites=None,
                        scramble_enabled=True,
                        scramble_epoch=epoch,
                        scramble_global_step=global_step,
                        scramble_tag=f"probe_scrambled_{mode}_thr{thr_tag}",
                        causal_scramble=args.causal_scramble,
                        causal_hooks=causal_hooks,
                        gate_perm_hooks=None,
                        gate_perm_enabled=False,
                    )
                    ckpt_info["probes_scrambled"][mode] = {
                        "train_acc": float(pr_s.train_acc),
                        "test_acc": float(pr_s.test_acc),
                        "W_shape": list(pr_s.W_shape),
                    }
                    if args.save_confusion and pr_s.cm_test is not None:
                        ckpt_info["probes_scrambled"][mode]["cm_test"] = pr_s.cm_test.tolist()
                    print(f"     probe_scr[{mode:12s}] train={pr_s.train_acc*100:.2f}% test={pr_s.test_acc*100:.2f}% W={pr_s.W_shape}")

                if gate_perm_probe_enabled and gate_perm_hooks is not None:
                    pr_g = run_probe(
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
                        accum_dtype=args.accum_dtype,
                        channels_last=args.channels_last,
                        gate_extractor=gate_extractor,
                        gate_mode=args.gate_mode,
                        tau=args.tau,
                        topk=args.topk,
                        projectors=projectors,
                        gate_selected_sites=None,
                        scramble_enabled=False,
                        scramble_epoch=epoch,
                        scramble_global_step=global_step,
                        scramble_tag=f"probe_gateperm_{mode}_thr{thr_tag}",
                        causal_scramble=args.causal_scramble,
                        causal_hooks=causal_hooks,
                        gate_perm_hooks=gate_perm_hooks,
                        gate_perm_enabled=True,
                    )
                    ckpt_info["probes_gate_scrambled"][mode] = {
                        "train_acc": float(pr_g.train_acc),
                        "test_acc": float(pr_g.test_acc),
                        "W_shape": list(pr_g.W_shape),
                    }
                    if args.save_confusion and pr_g.cm_test is not None:
                        ckpt_info["probes_gate_scrambled"][mode]["cm_test"] = pr_g.cm_test.tolist()
                    print(f"     probe_gate[{mode:10s}] train={pr_g.train_acc*100:.2f}% test={pr_g.test_acc*100:.2f}% W={pr_g.W_shape}")

            if args.do_gate_layerwise_cumulative:
                gate_modes = [m for m in modes if m in {"gates_cont_full", "gates_bin_full"}]
                single_sets, cumulative_sets = build_gate_site_probe_sets(
                    sites=sites,
                    include_stem=args.gate_layerwise_include_stem,
                )
                if len(gate_modes) > 0 and len(single_sets) > 0:
                    for mode in gate_modes:
                        ckpt_info["probes_gate_layerwise"][mode] = {}
                        ckpt_info["probes_gate_cumulative"][mode] = {}

                        for item in single_sets:
                            pr_l = run_probe(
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
                                save_confusion=False,
                                accum_dtype=args.accum_dtype,
                                channels_last=args.channels_last,
                                gate_extractor=gate_extractor,
                                gate_mode=args.gate_mode,
                                tau=args.tau,
                                topk=args.topk,
                                projectors=projectors,
                                gate_selected_sites=item["sites"],
                                scramble_enabled=False,
                                scramble_epoch=epoch,
                                scramble_global_step=global_step,
                                scramble_tag=f"probe_layerwise_{mode}_{item['key']}_thr{thr_tag}",
                                causal_scramble=args.causal_scramble,
                                causal_hooks=causal_hooks,
                                gate_perm_hooks=None,
                                gate_perm_enabled=False,
                            )
                            ckpt_info["probes_gate_layerwise"][mode][item["key"]] = {
                                "sites": list(item["sites"]),
                                "train_acc": float(pr_l.train_acc),
                                "test_acc": float(pr_l.test_acc),
                                "test_error": float(1.0 - pr_l.test_acc),
                                "W_shape": list(pr_l.W_shape),
                            }
                            print(
                                f"     probe_layer[{mode:14s} {item['key']:15s}] "
                                f"test={pr_l.test_acc*100:.2f}% err={(1.0-pr_l.test_acc)*100:.2f}%"
                            )

                        for item in cumulative_sets:
                            pr_c = run_probe(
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
                                save_confusion=False,
                                accum_dtype=args.accum_dtype,
                                channels_last=args.channels_last,
                                gate_extractor=gate_extractor,
                                gate_mode=args.gate_mode,
                                tau=args.tau,
                                topk=args.topk,
                                projectors=projectors,
                                gate_selected_sites=item["sites"],
                                scramble_enabled=False,
                                scramble_epoch=epoch,
                                scramble_global_step=global_step,
                                scramble_tag=f"probe_cumulative_{mode}_{item['key']}_thr{thr_tag}",
                                causal_scramble=args.causal_scramble,
                                causal_hooks=causal_hooks,
                                gate_perm_hooks=None,
                                gate_perm_enabled=False,
                            )
                            ckpt_info["probes_gate_cumulative"][mode][item["key"]] = {
                                "sites": list(item["sites"]),
                                "train_acc": float(pr_c.train_acc),
                                "test_acc": float(pr_c.test_acc),
                                "test_error": float(1.0 - pr_c.test_acc),
                                "W_shape": list(pr_c.W_shape),
                            }
                            print(
                                f"     probe_cumu[{mode:15s} {item['key']:15s}] "
                                f"test={pr_c.test_acc*100:.2f}% err={(1.0-pr_c.test_acc)*100:.2f}%"
                            )

            ckpt_info["conditional_predictability"] = compute_conditional_predictability_block(ckpt_info["probes"])
            if scramble_probe_enabled:
                ckpt_info["conditional_predictability_scrambled"] = compute_conditional_predictability_block(
                    ckpt_info["probes_scrambled"]
                )
            if gate_perm_probe_enabled:
                ckpt_info["conditional_predictability_gate_scrambled"] = compute_conditional_predictability_block(
                    ckpt_info["probes_gate_scrambled"]
                )

            results["checkpoints"][ckpt_key] = ckpt_info
            save_json(results, out_json)
            print(f"  -> saved: {out_json}")
            if gate_perm_hooks is not None:
                gate_perm_hooks.close()

            next_thr_i += 1

        if next_thr_i >= len(thresholds) and args.stop_after_100:
            break

    if args.causal_scramble:
        ckpt_path = os.path.join(args.outdir, "model_last.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"[causal] saved checkpoint: {ckpt_path}")

        gate_extractor.close()
        if causal_hooks is not None:
            causal_hooks.close()

        reloaded: ResNetTrueGates = resnet18_truegates(
            num_classes=num_classes, width_mult=args.width_mult
        ).to(device)
        if args.channels_last and device.type == "cuda":
            reloaded = reloaded.to(memory_format=torch.channels_last)
        state = torch.load(ckpt_path, map_location=device)
        reloaded.load_state_dict(state, strict=True)
        reloaded.eval()

        causal_hooks = CausalScrambleHooks(
            model=reloaded,
            sites=scramble_sites,
            mag_scramble_mode=args.mag_scramble_mode,
            mag_scramble_draw_mode=args.mag_scramble_draw_mode,
            mag_scramble_seed=args.mag_scramble_seed,
        )
        gate_extractor = TrueGateHookExtractor(
            reloaded,
            sites=sites,
            mag_scramble_mode=args.mag_scramble_mode,
            mag_scramble_draw_mode=args.mag_scramble_draw_mode,
            mag_scramble_seed=args.mag_scramble_seed,
            mag_stat=args.mag_stat,
            debug_check=args.mag_scramble_debug_check,
            scramble_sites=scramble_sites,
        )

        base_train_reload = eval_model_acc(
            reloaded, train_eval_loader, device, max_items=args.base_eval_max,
            amp_dtype=args.amp_dtype, channels_last=args.channels_last,
            gate_extractor=gate_extractor, scramble_enabled=False,
            scramble_epoch=args.epochs, scramble_global_step=global_step, scramble_tag="reload_base_train",
            causal_scramble=args.causal_scramble, causal_hooks=causal_hooks,
            gate_perm_hooks=None, gate_perm_enabled=False,
        )
        base_test_reload = eval_model_acc(
            reloaded, test_loader, device, max_items=args.base_eval_max,
            amp_dtype=args.amp_dtype, channels_last=args.channels_last,
            gate_extractor=gate_extractor, scramble_enabled=False,
            scramble_epoch=args.epochs, scramble_global_step=global_step, scramble_tag="reload_base_test",
            causal_scramble=args.causal_scramble, causal_hooks=causal_hooks,
            gate_perm_hooks=None, gate_perm_enabled=False,
        )
        causal_train_reload = eval_model_acc(
            reloaded, train_eval_loader, device, max_items=args.base_eval_max,
            amp_dtype=args.amp_dtype, channels_last=args.channels_last,
            gate_extractor=gate_extractor, scramble_enabled=True,
            scramble_epoch=args.epochs, scramble_global_step=global_step, scramble_tag="reload_causal_train",
            causal_scramble=args.causal_scramble, causal_hooks=causal_hooks,
            gate_perm_hooks=None, gate_perm_enabled=False,
        )
        causal_test_reload = eval_model_acc(
            reloaded, test_loader, device, max_items=args.base_eval_max,
            amp_dtype=args.amp_dtype, channels_last=args.channels_last,
            gate_extractor=gate_extractor, scramble_enabled=True,
            scramble_epoch=args.epochs, scramble_global_step=global_step, scramble_tag="reload_causal_test",
            causal_scramble=args.causal_scramble, causal_hooks=causal_hooks,
            gate_perm_hooks=None, gate_perm_enabled=False,
        )
        results["causal_reload_eval"] = {
            "checkpoint": ckpt_path,
            "baseline": {"train_acc": float(base_train_reload), "test_acc": float(base_test_reload)},
            "causal_scrambled": {"train_acc": float(causal_train_reload), "test_acc": float(causal_test_reload)},
        }
        save_json(results, out_json)
        model = reloaded

    if causal_hooks is not None:
        causal_hooks.close()
    gate_extractor.close()
    print(f"\nDone. Results written to: {out_json}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./runs/resnet18_truegates_probes_cifar100_0902_em5")
    ap.add_argument("--dataset", type=str, default="cifar10",
                    choices=["svhn", "mnist", "fashionmnist", "cifar10", "cifar100"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    # Train
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--eval_batch_size", type=int, default=4096)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--prefetch_factor", type=int, default=4)
    ap.add_argument("--opt", type=str, default="sgd", choices=["sgd", "adamw"])
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--width_mult", type=float, default=1.0,
                    help="Global channel-width multiplier for stem/layers/fc.")
    ap.add_argument("--lr_schedule", type=str, default="none", choices=["none", "cosine"])
    ap.add_argument("--cosine_t_max", type=int, default=0,
                    help="CosineAnnealingLR period in epochs. <=0 uses --epochs.")
    ap.add_argument("--cosine_eta_min", type=float, default=0.0,
                    help="Minimum LR for CosineAnnealingLR.")

    ap.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--tf32", type=_str2bool, default=True)
    ap.add_argument("--channels_last", type=_str2bool, default=True)
    ap.add_argument("--no_normalize", action="store_true", default=False)

    # Gate extraction sites
    ap.add_argument("--use_all_sites", type=_str2bool, default=True,
                    help="Use stem relu0 + every block relu2 (recommended).")
    ap.add_argument("--sites", type=str, nargs="+", default=["layer3.0.relu2", "layer4.0.relu2"],
                    help="Only used if --use_all_sites is False.")

    # Gate binarization
    ap.add_argument("--gate_mode", type=str, default="topk", choices=["topk", "tau"])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--topk", type=int, default=16, help="Per-site topk channels on pos_frac.")

    # Which gate probes
    ap.add_argument("--do_gate_cont", type=_str2bool, default=True,
                    help="Run continuous pos_frac gates (recommended sanity check).")
    ap.add_argument("--do_gate_bin", type=_str2bool, default=True,
                    help="Run binary gates (topk/tau).")
    ap.add_argument("--do_gate_rp512", type=_str2bool, default=True,
                    help="Also run random-projected (512d) versions of gate probes.")
    ap.add_argument("--do_mag", type=_str2bool, default=True,
                    help="Run magnitude-only probes from positive activations.")
    ap.add_argument("--do_gates_plus_mag", type=_str2bool, default=True,
                    help="Run concatenated [gates, magnitudes] probes.")
    ap.add_argument("--do_gates_plus_mag_joint_rp512", action="store_true", default=False,
                    help="Also project full [gates, magnitudes] to 512 with a dedicated projector.")
    ap.add_argument("--mag_stat", type=str, default="mean", choices=["mean", "l2"])
    ap.add_argument("--rp_seed", type=int, default=123, help="Random projection seed.")
    ap.add_argument("--do_gate_layerwise_cumulative", type=_str2bool, default=True,
                    help="Run extra gate-only probes per-site and cumulative site prefixes.")
    ap.add_argument("--gate_layerwise_include_stem", type=_str2bool, default=False,
                    help="Include stem relu0 in layerwise/cumulative gate probe sets.")

    # Magnitude scrambling at true gate sites (pre-ReLU relu0/relu2 input)
    ap.add_argument("--mag_scramble_mode", type=str, default="draw_pos", choices=["off", "shuffle_pos", "draw_pos"])
    ap.add_argument("--mag_scramble_draw_mode", type=str, default="permute_batch_pool",
                    choices=["permute_batch_pool", "normal_match_meanvar"])
    ap.add_argument("--mag_scramble_apply_to", type=str, default="both",
                    choices=["probe_only", "eval_only", "both"])
    ap.add_argument("--mag_scramble_sites", type=str, default="all",
                    choices=["all", "layer4", "layer4_last", "custom"])
    ap.add_argument("--mag_scramble_sites_list", type=str, nargs="+", default=None,
                    help="Only used when --mag_scramble_sites=custom.")
    ap.add_argument("--mag_scramble_seed", type=int, default=777)
    ap.add_argument("--mag_scramble_debug_check", action="store_true",
                    help="Assert mask invariance and value constraints under scrambling.")
    ap.add_argument("--debug_scramble_seed", action="store_true",
                    help="Sanity check that scramble outputs do not depend on scramble_tag.")
    ap.add_argument("--causal_scramble", type=_str2bool, default=True,
                    help="If true, use two-pass forced-mask causal scramble for scrambled eval/probes.")

    # Degree-preserving gate permutation intervention
    ap.add_argument("--gate_perm_enable", type=_str2bool, default=False,
                    help="Enable degree-preserving gate rewiring + per-sample channel permutation intervention.")
    ap.add_argument("--gate_perm_apply_to", type=str, default="both",
                    choices=["probe_only", "eval_only", "both"])
    ap.add_argument("--gate_perm_sites", type=str, default="all",
                    choices=["all", "layer4", "layer4_last", "custom"])
    ap.add_argument("--gate_perm_sites_list", type=str, nargs="+", default=None,
                    help="Only used when --gate_perm_sites=custom.")
    ap.add_argument("--gate_perm_forward", type=_str2bool, default=True,
                    help="If true, build site permutations sequentially in forward order under upstream interventions.")
    ap.add_argument("--gate_perm_seed", type=int, default=12345)
    ap.add_argument("--gate_perm_swaps_per_row", type=float, default=32.0,
                    help="Accepted rewiring swaps per sample row (per site).")
    ap.add_argument("--gate_perm_max_tries_per_accept", type=int, default=50)
    ap.add_argument("--gate_perm_curve_points", type=int, default=20)
    ap.add_argument("--gate_perm_move", type=str, default="double", choices=["double", "cycle"])
    ap.add_argument("--gate_perm_cycle_L", type=int, default=8)
    ap.add_argument("--gate_perm_objective", type=str, default="uniform",
                    choices=["uniform", "min_overlap", "max_score"])
    ap.add_argument("--gate_perm_temp0", type=float, default=0.2)
    ap.add_argument("--gate_perm_temp_decay", type=float, default=0.999999)
    ap.add_argument("--gate_perm_bias_medium_rows", type=_str2bool, default=True)
    ap.add_argument("--gate_perm_run_tests", type=_str2bool, default=False,
                    help="Run synthetic correctness tests for degree-preserving rewiring and exit.")

    # Trigger eval caps
    ap.add_argument("--trigger_metric", type=str, default="train", choices=["train", "test"],
                    help="Which accuracy stream triggers probe checkpoints.")
    ap.add_argument("--trigger_thresholds", type=str, default="0.1,0.99,1.0",
                    help="Comma-separated trigger accuracies as fractions (or percentages), e.g. 0.99,1.0")
    ap.add_argument("--trigger_eval_max", type=int, default=0)
    ap.add_argument("--base_eval_max", type=int, default=0)

    # Ridge
    ap.add_argument("--ridge_lambda", type=float, default=1e-2)
    ap.add_argument("--probe_train_max", type=int, default=50000)
    ap.add_argument("--probe_test_max", type=int, default=10000)
    ap.add_argument("--save_confusion", action="store_true")
    ap.add_argument("--accum_dtype", type=str, default="fp32", choices=["fp32", "fp64"])

    ap.add_argument("--stop_after_100", type=_str2bool, default=True)

    args = ap.parse_args()
    if args.gate_perm_run_tests:
        stats = run_gate_scrambler_self_tests()
        print(json.dumps(stats, indent=2))
        return
    train_and_probe(args)

if __name__ == "__main__":
    main()
