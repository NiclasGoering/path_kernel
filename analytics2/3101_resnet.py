#!/usr/bin/env python3
"""
ResNet18 (CIFAR-10) degree-preserving gate rewiring + sign-consistent channel permutation intervention
WITH:
  - Better scrambling controls to push overlap lower (when possible):
      (A) estimate expected overlap floor (configuration-model approx)
      (B) optional sparser gate definitions (tau or top-k)
      (C) larger L-cycle swaps (faster mixing)
      (D) optional annealed objective to explicitly MINIMIZE overlap with original
      (E) bias proposals toward "swappable" rows (medium degrees)
      (F) run longer (more accepted swaps) + log mixing curve

  - Sufficiency options (selectable):
      S1) oracle_restore: after training under SCRAMBLED intervention, evaluate/optionally refit under ORACLE gates (baseline)
      S2) teacher_recover: construct a "bundle-like" gate matrix by optimizing a teacher score s_{i,c}
          under EXACT row+col degrees via degree-preserving swap optimization (no labels).

Core intervention:
  For a BN site output z[i, c, h, w], we apply a deterministic per-sample channel permutation π_i:
      z_perm[i, c, :, :] = z[i, π_i[c], :, :]
  where π_i maps ON->ON and OFF->OFF using sorted index matching.
  This preserves the multiset of values per sample and keeps ON/OFF counts fixed exactly.

Gate definition (default "pos-fraction"):
  pos_frac[i,c] = mean_{h,w} 1[z>0]
  gates g[i,c] = 1[pos_frac > tau]        (mode=tau)
  or
  gates g[i,c] = 1[c in topk(pos_frac)]   (mode=topk)

Run (example):
  python resnet18_cifar10_bundle_multi_recover.py \
    --tau 0.2 --gate_mode tau \
    --scramble_objective min_overlap --scramble_move cycle --cycle_L 8 \
    --swaps_per_row 80 \
    --recovery_mode teacher --teacher_steps 3000000 --teacher_move cycle --teacher_L 8 \
    --refit_epochs_downstream 80

Notes:
  - If overlap won't go below ~0.8, it might be near the degree-sequence floor.
    This script estimates the floor per-site.
"""

import os, json, time, math, random, argparse
from typing import Dict, Tuple, List, Optional

import numpy as np
import torch
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import zlib  # For LZ complexity estimation


# -----------------------------
# Repro / utils
# -----------------------------
def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True  # speed (not strict deterministic)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


# -----------------------------
# LZ Complexity for gate matrices
# -----------------------------
def lz_complexity_exact(binary_str: str) -> int:
    """
    Compute exact Lempel-Ziv complexity (LZ76).
    Counts the number of unique substrings encountered during left-to-right scan.
    """
    n = len(binary_str)
    if n == 0:
        return 0
    
    complexity = 1
    i = 0
    prefix_len = 1
    
    while prefix_len + i < n:
        # Check if S[i:i+prefix_len] appears in S[0:i+prefix_len]
        substring = binary_str[i:i + prefix_len]
        prefix = binary_str[0:i + prefix_len]
        
        if substring in prefix[:-len(substring) if len(substring) > 0 else None]:
            prefix_len += 1
        else:
            complexity += 1
            i += prefix_len
            prefix_len = 1
    
    return complexity


def lz_complexity_compression_ratio(binary_str: str) -> float:
    """
    Estimate LZ complexity using compression ratio.
    Returns: compressed_size / original_size
    Lower ratio = more compressible = lower complexity
    """
    if len(binary_str) == 0:
        return 0.0
    
    # Convert binary string to bytes
    byte_data = int(binary_str, 2).to_bytes((len(binary_str) + 7) // 8, byteorder='big')
    compressed = zlib.compress(byte_data, level=9)
    
    return len(compressed) / len(byte_data)


def compute_gate_lz_complexity(G: torch.Tensor) -> Dict[str, float]:
    """
    Compute LZ complexity metrics for a gate matrix.
    
    G: CPU bool tensor [N, C]
    
    Returns dict with:
        - lz_flat: LZ complexity of flattened gate matrix
        - lz_compression_ratio: Compression ratio (lower = more structured)
        - density: Fraction of 1s (gate activations)
    """
    assert G.device.type == "cpu" and G.dtype == torch.bool
    N, C = G.shape
    
    # Flatten to binary string
    flat_binary = ''.join(['1' if x else '0' for x in G.flatten().tolist()])
    
    # Exact LZ complexity (can be slow for large matrices)
    # For large matrices, we sample or use compression ratio
    if len(flat_binary) <= 100000:  # Only compute exact for small matrices
        lz_exact = lz_complexity_exact(flat_binary)
        lz_normalized = lz_exact / len(flat_binary) if len(flat_binary) > 0 else 0.0
    else:
        lz_exact = -1  # Too large, skip exact computation
        lz_normalized = -1.0
    
    # Compression ratio (works for any size)
    compression_ratio = lz_complexity_compression_ratio(flat_binary)
    
    # Gate density
    density = float(G.float().mean().item())
    
    return {
        "lz_exact": int(lz_exact) if lz_exact >= 0 else None,
        "lz_normalized": float(lz_normalized) if lz_normalized >= 0 else None,
        "lz_compression_ratio": float(compression_ratio),
        "gate_density": float(density),
        "total_gates": int(G.sum().item()),
        "matrix_size": int(N * C),
    }


# -----------------------------
# CIFAR10 datasets returning indices
# -----------------------------
class CIFAR10WithIndex(Dataset):
    def __init__(self, root: str, train: bool, transform, download: bool = True, index_offset: int = 0):
        self.ds = torchvision.datasets.CIFAR10(root=root, train=train, transform=transform, download=download)
        self.offset = index_offset

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        x, y = self.ds[idx]
        gidx = self.offset + idx
        return x, y, gidx


# -----------------------------
# ResNet18 for CIFAR-10
# -----------------------------
def resnet18_cifar10(num_classes: int = 10) -> nn.Module:
    m = torchvision.models.resnet18(num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


# -----------------------------
# Hook targets (choose intervention site)
# -----------------------------
# ResNet18 CIFAR-10: First BN in each residual block (after first conv)
# These are the most informative intervention points
SITE_TO_CHANNELS = {
    "bn1": 64,           # Initial BN (before residual blocks)
    "layer1.0.bn1": 64,  # Layer 1, block 0, first BN
    "layer1.1.bn1": 64,  # Layer 1, block 1, first BN
    "layer2.0.bn1": 128, # Layer 2, block 0, first BN
    "layer2.1.bn1": 128, # Layer 2, block 1, first BN
    "layer3.0.bn1": 256, # Layer 3, block 0, first BN
    "layer3.1.bn1": 256, # Layer 3, block 1, first BN
    "layer4.0.bn1": 512, # Layer 4, block 0, first BN
    "layer4.1.bn1": 512, # Layer 4, block 1, first BN
}


def get_intervention_bn(model: nn.Module, site: str) -> nn.Module:
    """
    Dynamically get BN module from model by site name.
    Examples: "bn1", "layer3.0.bn1", "layer4.1.bn2"
    """
    if site not in SITE_TO_CHANNELS:
        raise ValueError(f"Unknown site: {site}. Supported: {list(SITE_TO_CHANNELS.keys())}")
    
    # Navigate through the module hierarchy
    obj = model
    for part in site.split('.'):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def infer_C_from_site(site: str) -> int:
    """Get number of channels for a given site."""
    if site in SITE_TO_CHANNELS:
        return SITE_TO_CHANNELS[site]
    raise ValueError(f"Unknown site: {site}. Supported: {list(SITE_TO_CHANNELS.keys())}")


# -----------------------------
# Training / eval loops
# -----------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str, set_batch_indices_fn=None) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for xb, yb, idx in tqdm(loader, desc="Evaluating", leave=False, disable=True):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        if set_batch_indices_fn is not None:
            set_batch_indices_fn(idx)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb, reduction="mean")
        bs = xb.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy_from_logits(logits, yb) * bs
        n += bs
    return {"loss": total_loss / n, "acc": total_acc / n}


@torch.no_grad()
def bn_recalibrate(model: nn.Module, loader: DataLoader, device: str, max_batches: int = None, set_batch_indices_fn=None):
    """
    BN recalibration: run forward passes in TRAIN mode with no gradients
    to refresh BN running stats. Useful to distinguish BN mismatch from true insufficiency.
    """
    model.train()
    # only BN needs train() to update running stats; no grads needed
    n = 0
    for xb, yb, idx in tqdm(loader, desc="BN recalibration", leave=False):
        xb = xb.to(device, non_blocking=True)
        if set_batch_indices_fn is not None:
            set_batch_indices_fn(idx)
        _ = model(xb)
        n += 1
        if max_batches is not None and n >= max_batches:
            break
    model.eval()


def train_epochs(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    momentum: float = 0.9,
    log_every: int = 1,
    set_batch_indices_fn=None,
    bn_eval_prefixes: Optional[List[str]] = None,
):
    """
    bn_eval_prefixes:
      If provided, set BN modules whose name starts with any prefix to eval() each epoch.
      Special case: if bn_eval_prefixes == [""] then ALL BatchNorm2d modules are forced eval().
    """
    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                          lr=lr, momentum=momentum, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    for ep in range(1, epochs + 1):
        model.train()
        if bn_eval_prefixes is not None:
            for name, m in model.named_modules():
                if isinstance(m, nn.BatchNorm2d) and any(name.startswith(pref) for pref in bn_eval_prefixes):
                    m.eval()

        t0 = time.time()
        total_loss = 0.0
        total_acc = 0.0
        n = 0

        for xb, yb, idx in tqdm(loader, desc=f"Epoch {ep}/{epochs}", leave=False, disable=(ep % log_every != 0)):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if set_batch_indices_fn is not None:
                set_batch_indices_fn(idx)

            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, reduction="mean")
            loss.backward()
            opt.step()

            bs = xb.size(0)
            total_loss += loss.item() * bs
            total_acc += accuracy_from_logits(logits, yb) * bs
            n += bs

        sched.step()
        if ep % log_every == 0:
            dt = time.time() - t0
            print(f"[train] ep={ep:03d}/{epochs} loss={total_loss/n:.4f} acc={total_acc/n:.4f} "
                  f"lr={sched.get_last_lr()[0]:.3e} time={dt:.1f}s")


# -----------------------------
# Gate + score capture at BN site
#   pos_frac[i,c] = mean_{h,w} 1[z>0]
#   gates:
#     mode=tau: 1[pos_frac > tau]
#     mode=topk: 1[c in topk(pos_frac)]
# -----------------------------
class PosFracGateRecorder:
    def __init__(self, num_samples: int, C: int, gate_mode: str, tau: float, topk: int):
        self.C = int(C)
        self.num_samples = int(num_samples)
        self.gate_mode = gate_mode
        self.tau = float(tau)
        self.topk = int(topk)

        self.current_idx: Optional[torch.Tensor] = None  # CPU long [B]
        self.G = torch.empty((num_samples, C), dtype=torch.bool, device="cpu")
        self.S = torch.empty((num_samples, C), dtype=torch.float16, device="cpu")  # teacher scores

    def set_batch_indices(self, idx_cpu: torch.Tensor):
        self.current_idx = idx_cpu.long().cpu()

    def hook(self, module, inp, out):
        assert self.current_idx is not None, "Batch indices not set!"
        z = out  # [B,C,H,W]
        pos_frac = (z > 0).to(torch.float32).mean(dim=(2, 3))  # [B,C]

        # store teacher score
        self.S[self.current_idx] = pos_frac.detach().to("cpu", dtype=torch.float16)

        if self.gate_mode == "tau":
            gates = (pos_frac > self.tau)
        elif self.gate_mode == "topk":
            k = min(self.topk, pos_frac.shape[1])
            # deterministic topk: torch.topk is deterministic given fixed tensor
            _, idxs = torch.topk(pos_frac, k=k, dim=1, largest=True, sorted=True)
            gates = torch.zeros_like(pos_frac, dtype=torch.bool)
            gates.scatter_(1, idxs, True)
        else:
            raise ValueError(f"Unknown gate_mode={self.gate_mode}. Choose 'tau' or 'topk'.")

        self.G[self.current_idx] = gates.detach().to("cpu", dtype=torch.bool)
        return None


@torch.no_grad()
def capture_gates_and_scores_at_site(
    model: nn.Module,
    site: str,
    loader_train: DataLoader,
    loader_test: DataLoader,
    device: str,
    num_samples_total: int,
    gate_mode: str,
    tau: float,
    topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      G_all: CPU bool [N,C]
      S_all: CPU float16 [N,C]  (teacher score pos_frac)
    """
    C = infer_C_from_site(site)
    bn_site = get_intervention_bn(model, site)

    rec = PosFracGateRecorder(num_samples=num_samples_total, C=C, gate_mode=gate_mode, tau=tau, topk=topk)
    h = bn_site.register_forward_hook(rec.hook)

    model.eval()
    for xb, yb, idx in tqdm(loader_train, desc="Capturing train gates", leave=False):
        xb = xb.to(device, non_blocking=True)
        rec.set_batch_indices(idx)
        _ = model(xb)

    for xb, yb, idx in tqdm(loader_test, desc="Capturing test gates", leave=False):
        xb = xb.to(device, non_blocking=True)
        rec.set_batch_indices(idx)
        _ = model(xb)

    h.remove()
    return rec.G, rec.S


# -----------------------------
# Degree-preserving rewiring with bitset membership
# Supports:
#   - double-edge swaps
#   - L-cycle swaps
# Objectives:
#   - uniform (accept all valid)
#   - min_overlap (anneal to reduce overlap with original)
#   - max_score (anneal to increase sum of teacher scores on edges)
# -----------------------------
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


def expected_overlap_floor_config_model(G_bool_cpu: torch.Tensor) -> float:
    """
    Configuration-model approximation of expected overlap between original E_orig and a
    fully mixed random graph with the SAME row/col degrees.

    E[overlap] ≈ (1/E^2) * sum_{(i,c) in E_orig} k_i * l_c
    """
    assert G_bool_cpu.device.type == "cpu" and G_bool_cpu.dtype == torch.bool
    G = G_bool_cpu.numpy().astype(np.bool_, copy=False)
    N, C = G.shape
    row_deg = G.sum(axis=1).astype(np.float64)
    col_deg = G.sum(axis=0).astype(np.float64)
    E = float(row_deg.sum())
    if E <= 0:
        return 0.0

    # CSR for fast per-row neighbor iteration
    indptr, indices, _rows = _build_csr_from_bool(G)
    s = 0.0
    for r in range(N):
        k = row_deg[r]
        if k == 0:
            continue
        cols = indices[indptr[r]:indptr[r+1]]
        # sum_{c in N(r)} l_c
        s_r = float(col_deg[cols].sum())
        s += k * s_r
    return float(s / (E * E))


def degree_preserving_rewire(
    G_torch: torch.Tensor,
    swaps_target: int,
    seed: int,
    max_tries_per_accept: int = 50,
    curve_points: int = 10,
    move: str = "double",          # "double" or "cycle"
    cycle_L: int = 8,
    objective: str = "uniform",    # "uniform", "min_overlap", "max_score"
    temp0: float = 0.2,
    temp_decay: float = 0.999999,
    scores_S: Optional[torch.Tensor] = None,   # CPU float16 [N,C], required for max_score
    bias_medium_rows: bool = True,
) -> Tuple[torch.Tensor, Dict]:
    """
    Rewire G with EXACT row+col degrees.

    objective:
      - uniform: accept all valid swaps
      - min_overlap: Metropolis on delta overlap with original graph
      - max_score: Metropolis on delta sum of scores on edges (maximize)

    move:
      - double: standard 2x2 swap
      - cycle: L-cycle rotation of columns among L distinct rows
    """
    assert G_torch.device.type == "cpu" and G_torch.dtype == torch.bool
    if objective == "max_score":
        assert scores_S is not None, "scores_S required for objective=max_score"
        assert scores_S.device.type == "cpu", "scores_S must be on CPU"
    if move == "cycle":
        assert cycle_L >= 3, "cycle_L must be >= 3"

    G = G_torch.numpy().astype(np.bool_, copy=False)
    N, C = G.shape

    t0 = time.time()

    # Build CSR edge structure from original
    indptr, indices_orig, rows_edges = _build_csr_from_bool(G)
    cols_edges = indices_orig.astype(np.int32, copy=False)
    num_edges = len(cols_edges)

    # Mutable indices for current graph, bitset for O(1) membership
    indices = indices_orig.copy()
    B0 = _build_bitset_from_edges(rows_edges, cols_edges, N=N, C=C)  # original
    B = B0.copy()  # current (initialized = original)

    rng = np.random.default_rng(seed)

    # Eligible rows for better proposals (skip empty/full rows)
    row_deg = (indptr[1:] - indptr[:-1]).astype(np.int32)
    if bias_medium_rows:
        eligible = np.where((row_deg > 0) & (row_deg < C))[0].astype(np.int32)
        if eligible.size == 0:
            eligible = np.arange(N, dtype=np.int32)
    else:
        eligible = np.arange(N, dtype=np.int32)

    # Small sample edges to estimate overlap curve cheaply
    sample_k = min(200_000, num_edges) if num_edges > 0 else 0
    if sample_k > 0:
        samp_pos = rng.choice(num_edges, size=sample_k, replace=False)
        samp_rows = rows_edges[samp_pos]
        samp_cols = cols_edges[samp_pos]
    else:
        samp_rows = np.zeros((0,), dtype=np.int32)
        samp_cols = np.zeros((0,), dtype=np.int32)

    def est_overlap():
        if samp_rows.size == 0:
            return 0.0
        hits = 0
        for rr, cc in zip(samp_rows, samp_cols):
            if _bit_has(B, int(rr), int(cc)):
                hits += 1
        return hits / len(samp_rows)

    curve = []
    accepted = 0
    attempted = 0
    next_curve_at = max(1, swaps_target // max(1, curve_points))

    T = float(temp0)

    def score_at(r: int, c: int) -> float:
        # scores_S is float16
        return float(scores_S[r, c].item())

    # -----------------
    # helpers: accept rule
    # -----------------
    def accept_metropolis(delta: float) -> bool:
        # for objectives:
        #   min_overlap: delta = new_overlap_count - old_overlap_count  (want negative)
        #   max_score:   delta = new_score_sum - old_score_sum          (want positive)
        # We'll unify by converting to "energy" where lower is better:
        #   min_overlap: energy = overlap_count, deltaE = +delta
        #   max_score:   energy = -score_sum,   deltaE = -(deltaScore) = -delta
        nonlocal T
        if objective == "uniform":
            return True
        if objective == "min_overlap":
            deltaE = delta
        elif objective == "max_score":
            deltaE = -delta
        else:
            raise ValueError(f"Unknown objective={objective}")

        if deltaE <= 0:
            return True
        # Metropolis
        # accept_prob = exp(-deltaE / T)
        if T <= 0:
            return False
        ap = math.exp(-float(deltaE) / float(T))
        return (rng.random() < ap)

    # -----------------
    # main loop
    # -----------------
    pbar = tqdm(total=swaps_target, desc="Rewiring", unit="swap")
    last_print = 0
    print_interval = max(1, swaps_target // 20)  # Print ~20 updates
    
    while accepted < swaps_target:
        got = False
        for _ in range(max_tries_per_accept):
            attempted += 1

            if move == "double":
                # pick two distinct rows
                r1 = int(eligible[int(rng.integers(0, eligible.size))])
                r2 = int(eligible[int(rng.integers(0, eligible.size))])
                if r2 == r1:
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

                # check duplicates
                if _bit_has(B, r1, b):
                    continue
                if _bit_has(B, r2, a):
                    continue

                # objective delta
                if objective == "min_overlap":
                    # deltaOverlapCount = -I0(r1,a)-I0(r2,b)+I0(r1,b)+I0(r2,a)
                    delta = (
                        (1 if _bit_has(B0, r1, b) else 0) +
                        (1 if _bit_has(B0, r2, a) else 0) -
                        (1 if _bit_has(B0, r1, a) else 0) -
                        (1 if _bit_has(B0, r2, b) else 0)
                    )
                elif objective == "max_score":
                    delta = (score_at(r1, b) + score_at(r2, a) - score_at(r1, a) - score_at(r2, b))
                else:
                    delta = 0.0

                if not accept_metropolis(delta):
                    continue

                # apply swap
                indices[p1] = b
                indices[p2] = a
                _bit_clear(B, r1, a); _bit_set(B, r1, b)
                _bit_clear(B, r2, b); _bit_set(B, r2, a)

                accepted += 1
                got = True
                break

            elif move == "cycle":
                L = int(cycle_L)

                # sample L distinct rows from eligible
                if eligible.size < L:
                    continue
                rows = rng.choice(eligible, size=L, replace=False).astype(np.int32)
                # pick one existing edge position per row
                pos = np.empty((L,), dtype=np.int64)
                cols_old = np.empty((L,), dtype=np.int32)

                ok = True
                for j in range(L):
                    r = int(rows[j])
                    s, e = int(indptr[r]), int(indptr[r + 1])
                    if s >= e:
                        ok = False
                        break
                    p = int(rng.integers(s, e))
                    pos[j] = p
                    cols_old[j] = int(indices[p])
                if not ok:
                    continue

                # rotate columns
                cols_new = np.roll(cols_old, -1)  # row_j gets col_{j+1}

                # reject if any new edge already exists (apart from the one being removed)
                for j in range(L):
                    r = int(rows[j])
                    cold = int(cols_old[j])
                    cnew = int(cols_new[j])
                    if cnew == cold:
                        ok = False
                        break
                    # if cnew already present in row, reject
                    if _bit_has(B, r, cnew):
                        ok = False
                        break
                if not ok:
                    continue

                # objective delta
                if objective == "min_overlap":
                    delta = 0
                    for j in range(L):
                        r = int(rows[j])
                        cold = int(cols_old[j])
                        cnew = int(cols_new[j])
                        delta += (1 if _bit_has(B0, r, cnew) else 0) - (1 if _bit_has(B0, r, cold) else 0)
                elif objective == "max_score":
                    delta = 0.0
                    for j in range(L):
                        r = int(rows[j])
                        cold = int(cols_old[j])
                        cnew = int(cols_new[j])
                        delta += score_at(r, cnew) - score_at(r, cold)
                else:
                    delta = 0.0

                if not accept_metropolis(delta):
                    continue

                # apply cycle move
                for j in range(L):
                    r = int(rows[j])
                    cold = int(cols_old[j])
                    cnew = int(cols_new[j])
                    p = int(pos[j])
                    indices[p] = cnew
                    _bit_clear(B, r, cold)
                    _bit_set(B, r, cnew)

                accepted += 1
                got = True
                break

            else:
                raise ValueError(f"Unknown move={move}. Choose 'double' or 'cycle'.")

        # cooling and curve
        if objective != "uniform":
            T *= float(temp_decay)

        if not got:
            continue
        
        # Update progress bar
        pbar.update(1)
        
        # Periodic status print
        if accepted - last_print >= print_interval or accepted == swaps_target:
            accept_rate = accepted / max(1, attempted)
            pbar.set_postfix({
                'accept_rate': f'{accept_rate:.3f}',
                'temp': f'{T:.2e}' if objective != "uniform" else 'N/A'
            })
            last_print = accepted

        if accepted % next_curve_at == 0 or accepted == swaps_target:
            curve.append([accepted, est_overlap(), float(T)])

    pbar.close()
    print(f"Rewiring complete: {accepted}/{swaps_target} swaps accepted in {attempted} attempts ({100*accepted/max(1,attempted):.2f}% accept rate)")
    
    # reconstruct boolean matrix from CSR indices
    G_rw = torch.zeros_like(G_torch, dtype=torch.bool, device="cpu")
    for r in range(N):
        s, e = int(indptr[r]), int(indptr[r + 1])
        cols = indices[s:e]
        if len(cols) > 0:
            G_rw[r, torch.from_numpy(cols.astype(np.int64))] = True

    row_sum_maxdiff = int((G_rw.sum(dim=1) - G_torch.sum(dim=1)).abs().max().item())
    col_sum_maxdiff = int((G_rw.sum(dim=0) - G_torch.sum(dim=0)).abs().max().item())
    overlap = float((G_rw & G_torch).sum().item() / max(1, G_torch.sum().item()))
    dt = time.time() - t0

    stats = {
        "swaps_attempted": int(attempted),
        "swaps_accepted": int(accepted),
        "acceptance_rate": float(accepted / max(1, attempted)),
        "edge_overlap_with_original": float(overlap),
        "row_sum_maxdiff": int(row_sum_maxdiff),
        "col_sum_maxdiff": int(col_sum_maxdiff),
        "time_sec": float(dt),
        "rewire_curve_est_overlap": curve,
        "num_edges": int(G_torch.sum().item()),
        "objective": objective,
        "move": move,
        "cycle_L": int(cycle_L) if move == "cycle" else None,
        "temp0": float(temp0) if objective != "uniform" else None,
        "temp_decay": float(temp_decay) if objective != "uniform" else None,
        "bias_medium_rows": bool(bias_medium_rows),
    }
    return G_rw, stats


# -----------------------------
# Build deterministic per-sample π_i mapping (target channel -> source channel)
# -----------------------------
def compute_pi_from_G(G_src: torch.Tensor, G_tgt: torch.Tensor) -> torch.Tensor:
    """
    G_src, G_tgt: CPU bool [N,C]
    Returns pi: CPU int16/int32 [N,C] where z_perm[:,c,:,:] = z[:, pi[c],:,:]

    Deterministic ON/OFF matching:
      tgt_on_sorted <- src_on_sorted
      tgt_off_sorted <- src_off_sorted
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

    return torch.from_numpy(pi)  # CPU


# -----------------------------
# Counterfactual model wrapper: permute BN output channels using precomputed π
# Supports multiple intervention sites simultaneously.
# -----------------------------
class PermutedAtBNMulti(nn.Module):
    def __init__(self, base: nn.Module, site_to_bn: Dict[str, nn.Module], site_to_pi_all: Dict[str, torch.Tensor]):
        super().__init__()
        self.base = base
        self.site_to_pi_all = site_to_pi_all  # each is CPU [N,C_site]
        self.current_idx: Optional[torch.Tensor] = None  # CPU long [B]
        self._handles = []

        for site, bn_mod in site_to_bn.items():
            assert site in site_to_pi_all, f"Missing pi for site={site}"
            pi_all = site_to_pi_all[site]

            def make_hook(pi_all_local: torch.Tensor):
                def hook(module, inp, out):
                    assert self.current_idx is not None, "current_idx not set"
                    z = out  # [B,C,H,W]
                    idx = self.current_idx
                    pi = pi_all_local[idx].to(z.device, non_blocking=True).long()  # [B,C]
                    B, C, H, W = z.shape
                    pi_exp = pi.view(B, C, 1, 1).expand(B, C, H, W)
                    z_perm = torch.take_along_dim(z, pi_exp, dim=1)
                    return z_perm
                return hook

            handle = bn_mod.register_forward_hook(make_hook(pi_all))
            self._handles.append(handle)

    def set_batch_indices(self, idx_cpu: torch.Tensor):
        self.current_idx = idx_cpu.long().cpu()

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    def forward(self, x):
        return self.base(x)


# -----------------------------
# Metrics on gate-kernel
# -----------------------------
def centered_cka(K: torch.Tensor, L: torch.Tensor, eps: float = 1e-12) -> float:
    n = K.size(0)
    device = K.device
    H = torch.eye(n, device=device) - (1.0 / n) * torch.ones((n, n), device=device)
    Kc = H @ K @ H
    Lc = H @ L @ H
    num = (Kc * Lc).sum()
    den = torch.sqrt((Kc * Kc).sum() * (Lc * Lc).sum() + eps)
    return (num / den).item()


def effective_rank_from_eigs(eigs: torch.Tensor, eps: float = 1e-12) -> float:
    lam = torch.clamp(eigs, min=0.0)
    s1 = lam.sum()
    s2 = (lam * lam).sum()
    return ((s1 * s1) / (s2 + eps)).item()


@torch.no_grad()
def gate_metrics(
    G: torch.Tensor,             # CPU bool [N,C]
    y: torch.Tensor,             # CPU long [N]
    subset: int = 2000,
    pairs_per_class: int = 200,
    device: str = "cuda"
) -> Dict[str, float]:
    assert G.device.type == "cpu" and y.device.type == "cpu"
    N, C = G.shape
    n = min(subset, N)

    idx = torch.randperm(N)[:n]
    Gs = G[idx].to(device).float()
    ys = y[idx].to(device)

    K = (Gs @ Gs.t()) / float(C)
    num_classes = int(ys.max().item()) + 1
    Y = F.one_hot(ys, num_classes=num_classes).float()
    L = Y @ Y.t()

    cka = centered_cka(K, L)

    nn_ = K.size(0)
    H = torch.eye(nn_, device=device) - (1.0 / nn_) * torch.ones((nn_, nn_), device=device)
    Kc = H @ K @ H
    eigs = torch.linalg.eigvalsh(Kc)
    effrank = effective_rank_from_eigs(eigs)

    # class subspace energy fraction
    Ucols = []
    for c in range(num_classes):
        mask = (ys == c)
        nc = int(mask.sum().item())
        if nc == 0:
            continue
        u = torch.zeros((nn_,), device=device)
        u[mask] = 1.0 / math.sqrt(nc)
        Ucols.append(u)

    if len(Ucols) == 0:
        eigenmass = 0.0
    else:
        U = torch.stack(Ucols, dim=1)
        num = torch.trace(U.t() @ K @ U)
        den = torch.trace(K)
        eigenmass = (num / (den + 1e-12)).item()

    same = (ys[:, None] == ys[None, :])
    offdiag = ~torch.eye(nn_, device=device, dtype=torch.bool)
    within = K[(same & offdiag)].mean().item() if (same & offdiag).any() else 0.0
    between = K[((~same) & offdiag)].mean().item() if ((~same) & offdiag).any() else 1e-6
    block = within / (between + 1e-12)

    # within-class hamming
    Gs_cpu = G[idx.cpu()]
    ys_cpu = y[idx.cpu()]
    hd_vals = []
    rng = np.random.default_rng(0)
    for c in range(int(ys_cpu.max().item()) + 1):
        pos = torch.where(ys_cpu == c)[0]
        if pos.numel() < 2:
            continue
        m = min(pairs_per_class, pos.numel() * (pos.numel() - 1) // 2)
        for _ in range(m):
            i1, i2 = rng.choice(pos.numpy(), size=2, replace=False)
            a = Gs_cpu[i1]
            b = Gs_cpu[i2]
            hd = (a ^ b).float().mean().item()
            hd_vals.append(hd)
    hamming = float(np.mean(hd_vals)) if len(hd_vals) > 0 else 0.0

    return {
        "effrank": float(effrank),
        "cka": float(cka),
        "eigenmass": float(eigenmass),
        "block": float(block),
        "hamming": float(hamming),
        "subset_n": int(n),
    }


# -----------------------------
# Freezing policies for refit ladder
# -----------------------------
def set_requires_grad_by_name(model: nn.Module, train_prefixes: List[str], exclude_prefixes: Optional[List[str]] = None):
    if exclude_prefixes is None:
        exclude_prefixes = []
    for name, p in model.named_parameters():
        allow = any(name.startswith(tp) for tp in train_prefixes) and (not any(name.startswith(ep) for ep in exclude_prefixes))
        p.requires_grad = allow


def bn_eval_prefixes_for_sites(sites: List[str], root: str = "") -> List[str]:
    """
    root: "" for plain model, "base." for wrapper.
    """
    sites_set = set(sites)
    if "layer3.0.bn1" in sites_set:
        prefs = [f"{root}bn1", f"{root}layer1", f"{root}layer2", f"{root}layer3"]
        if "layer4.0.bn1" in sites_set:
            prefs.append(f"{root}layer4.0.bn1")
        return prefs
    if "layer4.0.bn1" in sites_set:
        return [f"{root}bn1", f"{root}layer1", f"{root}layer2", f"{root}layer3", f"{root}layer4.0.bn1"]
    return [f"{root}bn1", f"{root}layer1", f"{root}layer2", f"{root}layer3"]


def exclude_for_sites(sites: List[str], root: str = "") -> List[str]:
    ex = []
    if "layer4.0.bn1" in sites:
        ex += [f"{root}layer4.0.conv1", f"{root}layer4.0.bn1"]
    return ex


# -----------------------------
# Plotting
# -----------------------------
def plot_summary(outdir: str, results: Dict):
    ensure_dir(outdir)

    conds = results.get("conditions_order", [])
    if not conds:
        print("Warning: No conditions found in results, skipping main plot")
        return
    
    stages = ["no_refit", "refit_fc", "refit_downstream", "oracle_restore", "oracle_restore_bn_recal", "teacher_restore"]

    plt.figure(figsize=(14, 4))
    x = np.arange(len(conds))
    width = 0.14

    for si, stage in enumerate(stages):
        vals = []
        for c in conds:
            cond_data = results.get("conditions", {}).get(c)
            if cond_data is None:
                vals.append(np.nan)
            else:
                stage_data = cond_data.get(stage, {})
                if isinstance(stage_data, dict):
                    vals.append(stage_data.get("test", {}).get("acc", np.nan))
                else:
                    vals.append(np.nan)
        # Only plot if stage has any non-nan values
        if not all(np.isnan(vals)):
            plt.bar(x + (si - (len(stages)//2)) * width, vals, width=width, label=stage.replace("_", " "))

    plt.xticks(x, conds, rotation=15, ha="right")
    plt.ylabel("Test accuracy (deterministic)")
    config = results.get("config", {})
    gate_mode = config.get("gate_mode", "unknown")
    tau = config.get("tau", "N/A")
    topk = config.get("topk", "N/A")
    plt.title(f"ResNet18 CIFAR-10 interventions (gate_mode={gate_mode}, tau={tau}, topk={topk})")
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "acc_conditions_stages.png"), dpi=160)
    plt.close()

    # Rewire curves per site
    for site, st in results.get("per_site", {}).items():
        if st is None or not isinstance(st, dict):
            continue
            
        scramble_stats = st.get("scramble_stats", {})
        if scramble_stats is not None and isinstance(scramble_stats, dict):
            curve = scramble_stats.get("rewire_curve_est_overlap", [])
            if curve and isinstance(curve, list) and len(curve) > 0:
                try:
                    xs = [c[0] for c in curve]
                    ys = [c[1] for c in curve]
                    plt.figure()
                    plt.plot(xs, ys, marker="o")
                    plt.xlabel("Accepted swaps")
                    plt.ylabel("Estimated edge overlap with original")
                    plt.title(f"Scramble mixing curve @ {site}")
                    plt.tight_layout()
                    safe = site.replace(".", "_")
                    plt.savefig(os.path.join(outdir, f"scramble_curve_{safe}.png"), dpi=160)
                    plt.close()
                except Exception as e:
                    print(f"Warning: Failed to plot scramble curve for {site}: {e}")

        teacher_stats = st.get("teacher_stats")
        tcurve = None
        if teacher_stats is not None and isinstance(teacher_stats, dict):
            tcurve = teacher_stats.get("rewire_curve_est_overlap", [])
        if tcurve and isinstance(tcurve, list) and len(tcurve) > 0:
            try:
                xs = [c[0] for c in tcurve]
                ys = [c[1] for c in tcurve]
                plt.figure()
                plt.plot(xs, ys, marker="o")
                plt.xlabel("Accepted swaps")
                plt.ylabel("Estimated edge overlap with original (vs baseline)")
                plt.title(f"Teacher recovery curve @ {site}")
                plt.tight_layout()
                safe = site.replace(".", "_")
                plt.savefig(os.path.join(outdir, f"teacher_curve_{safe}.png"), dpi=160)
                plt.close()
            except Exception as e:
                print(f"Warning: Failed to plot teacher curve for {site}: {e}")
    
    # Plot LZ complexity comparison
    sites_with_lz = []
    lz_baseline_vals = []
    lz_scrambled_vals = []
    lz_teacher_vals = []
    
    for site, st in results.get("per_site", {}).items():
        if st is None or not isinstance(st, dict):
            continue
        
        lz_base = st.get("lz_baseline")
        lz_scr = st.get("lz_scrambled")
        lz_teach = st.get("lz_teacher")
        
        if lz_base and lz_scr:
            sites_with_lz.append(site)
            lz_baseline_vals.append(lz_base.get("lz_compression_ratio", np.nan))
            lz_scrambled_vals.append(lz_scr.get("lz_compression_ratio", np.nan))
            if lz_teach:
                lz_teacher_vals.append(lz_teach.get("lz_compression_ratio", np.nan))
            else:
                lz_teacher_vals.append(np.nan)
    
    if len(sites_with_lz) > 0:
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # Plot 1: Compression ratio comparison
            x = np.arange(len(sites_with_lz))
            width = 0.25
            
            ax1.bar(x - width, lz_baseline_vals, width, label='Baseline', alpha=0.8)
            ax1.bar(x, lz_scrambled_vals, width, label='Scrambled', alpha=0.8)
            if not all(np.isnan(lz_teacher_vals)):
                ax1.bar(x + width, lz_teacher_vals, width, label='Teacher', alpha=0.8)
            
            ax1.set_xlabel('Site')
            ax1.set_ylabel('LZ Compression Ratio')
            ax1.set_title('LZ Complexity: Compression Ratio\n(lower = more structure/patterns)')
            ax1.set_xticks(x)
            ax1.set_xticklabels([s.replace(".", "\n") for s in sites_with_lz], fontsize=9)
            ax1.legend()
            ax1.grid(axis='y', alpha=0.3)
            
            # Plot 2: Change from baseline
            changes_scr = [s - b for s, b in zip(lz_scrambled_vals, lz_baseline_vals)]
            changes_teach = [t - b for t, b in zip(lz_teacher_vals, lz_baseline_vals) if not np.isnan(t)]
            
            ax2.bar(x - width/2, changes_scr, width, label='Scrambled - Baseline', alpha=0.8)
            if len(changes_teach) == len(sites_with_lz):
                ax2.bar(x + width/2, changes_teach, width, label='Teacher - Baseline', alpha=0.8)
            
            ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
            ax2.set_xlabel('Site')
            ax2.set_ylabel('Δ Compression Ratio')
            ax2.set_title('Change in LZ Complexity\n(positive = less structure)')
            ax2.set_xticks(x)
            ax2.set_xticklabels([s.replace(".", "\n") for s in sites_with_lz], fontsize=9)
            ax2.legend()
            ax2.grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, "lz_complexity_comparison.png"), dpi=160)
            plt.close()
        except Exception as e:
            print(f"Warning: Failed to plot LZ complexity comparison: {e}")


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_resnet18_cifar10_bundle_multi_recover_longcycle")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    # baseline training
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--save_ckpt", action="store_true")

    # gate definition
    ap.add_argument("--gate_mode", type=str, default="tau", choices=["tau", "topk"])
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--topk", type=int, default=64)

    # sites
    ap.add_argument("--sites", type=str, nargs="+", default=["layer3.0.bn1", "layer4.0.bn1"],
                    help=f"BN sites to intervene on (first BN in each block). "
                         f"Supported: {list(SITE_TO_CHANNELS.keys())}. "
                         f"Examples: --sites layer3.0.bn1 layer4.0.bn1 (default, late layers) | "
                         f"--sites layer1.0.bn1 layer2.0.bn1 layer3.0.bn1 layer4.0.bn1 (one per layer) | "
                         f"--sites layer3.0.bn1 layer3.1.bn1 layer4.0.bn1 layer4.1.bn1 (all late blocks)")
    ap.add_argument("--include_pairs", action="store_true",
                    help="Also generate all pairwise combinations of sites (in addition to individual sites). "
                         "Warning: N sites -> N+(N choose 2) patterns")
    ap.add_argument("--pattern_filter", type=str, default=None,
                    help="Comma-separated list of pattern names to run (for distributed execution). "
                         "If not specified, runs all patterns.")

    # scramble
    ap.add_argument("--swaps_per_row", type=float, default=32.0)  # accepted swaps = swaps_per_row * N_total
    ap.add_argument("--max_tries_per_accept", type=int, default=50)
    ap.add_argument("--scramble_move", type=str, default="double", choices=["double", "cycle"])
    ap.add_argument("--cycle_L", type=int, default=8)
    ap.add_argument("--scramble_objective", type=str, default="uniform", choices=["uniform", "min_overlap"])
    ap.add_argument("--scramble_temp0", type=float, default=0.2)
    ap.add_argument("--scramble_temp_decay", type=float, default=0.999999)
    ap.add_argument("--bias_medium_rows", action="store_true")

    # metrics
    ap.add_argument("--metrics_subset", type=int, default=2000)
    ap.add_argument("--pairs_per_class", type=int, default=200)

    # refit
    ap.add_argument("--refit_epochs_fc", type=int, default=30)
    ap.add_argument("--refit_epochs_downstream", type=int, default=80)
    ap.add_argument("--refit_lr", type=float, default=1e-3)
    ap.add_argument("--refit_weight_decay", type=float, default=1e-4)

    # recovery modes
    ap.add_argument("--recovery_mode", type=str, default="none", choices=["none", "oracle", "teacher"])
    ap.add_argument("--teacher_steps", type=int, default=0, help="accepted swaps for teacher recovery (0 disables)")
    ap.add_argument("--teacher_move", type=str, default="double", choices=["double", "cycle"])
    ap.add_argument("--teacher_L", type=int, default=8)
    ap.add_argument("--teacher_temp0", type=float, default=0.2)
    ap.add_argument("--teacher_temp_decay", type=float, default=0.999999)
    ap.add_argument("--teacher_max_tries", type=int, default=50)

    args = ap.parse_args()

    for s in args.sites:
        if s not in SITE_TO_CHANNELS:
            raise ValueError(f"Unsupported site: {s}. Supported: {list(SITE_TO_CHANNELS.keys())}")

    set_seed(args.seed)
    ensure_dir(args.outdir)
    device = args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    print("Device:", device)

    # Transforms
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    tf_train_aug = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    tf_det = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    # Datasets with global indices
    train_ds_aug = CIFAR10WithIndex(args.root, train=True, transform=tf_train_aug, index_offset=0)
    train_ds_det = CIFAR10WithIndex(args.root, train=True, transform=tf_det, index_offset=0)

    n_train = len(train_ds_det)
    test_ds_det = CIFAR10WithIndex(args.root, train=False, transform=tf_det, index_offset=n_train)
    n_test = len(test_ds_det)
    n_total = n_train + n_test

    # Loaders
    train_loader_aug = DataLoader(train_ds_aug, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=False)
    train_loader_det = DataLoader(train_ds_det, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=False)
    train_eval_det = DataLoader(train_ds_det, batch_size=args.eval_batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True, drop_last=False)
    test_loader_det = DataLoader(test_ds_det, batch_size=args.eval_batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True, drop_last=False)

    # Gate capture loaders (deterministic, no shuffle)
    cap_train_loader = DataLoader(train_ds_det, batch_size=args.eval_batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=False)
    cap_test_loader  = DataLoader(test_ds_det, batch_size=args.eval_batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=False)

    # Labels vector (CPU) in global order
    y_train = torch.tensor([train_ds_det.ds[i][1] for i in range(n_train)], dtype=torch.long)
    y_test  = torch.tensor([test_ds_det.ds[i][1] for i in range(n_test)], dtype=torch.long)
    y_all = torch.cat([y_train, y_test], dim=0)

    # Baseline model
    model = resnet18_cifar10(num_classes=10).to(device)

    print("\n=== Train baseline (with augmentation) ===")
    train_epochs(model, train_loader_aug, device=device, epochs=args.epochs, lr=args.lr,
                 weight_decay=args.weight_decay, momentum=args.momentum, log_every=args.log_every)

    if args.save_ckpt:
        torch.save(model.state_dict(), os.path.join(args.outdir, "baseline_resnet18_cifar10.pt"))

    print("\n=== Evaluate baseline (deterministic pipeline) ===")
    base_train_det = evaluate(model, train_eval_det, device=device)
    base_test_det  = evaluate(model, test_loader_det, device=device)
    print("baseline train(det):", base_train_det)
    print("baseline test(det): ", base_test_det)

    base_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    # ------------------------------------------------------------------
    # 1) Capture gates+scores, scramble, and build pi per site
    # ------------------------------------------------------------------
    swaps_target = int(args.swaps_per_row * n_total)

    per_site: Dict[str, Dict] = {}
    site_to_pi_scramble: Dict[str, torch.Tensor] = {}
    site_to_pi_teacher: Dict[str, torch.Tensor] = {}
    site_to_G_base: Dict[str, torch.Tensor] = {}
    site_to_G_scr: Dict[str, torch.Tensor] = {}
    site_to_G_teacher: Dict[str, torch.Tensor] = {}

    print(f"\n{'='*80}")
    print(f"SCRAMBLE CONFIGURATION")
    print(f"{'='*80}")
    print(f"Total samples: {n_total}")
    print(f"Swaps target: {swaps_target:,} (swaps_per_row={args.swaps_per_row})")
    print(f"Move type: {args.scramble_move} (cycle_L={args.cycle_L if args.scramble_move == 'cycle' else 'N/A'})")
    print(f"Objective: {args.scramble_objective}")
    print(f"Max tries per accept: {args.max_tries_per_accept}")
    print(f"Gate mode: {args.gate_mode}, tau={args.tau}, topk={args.topk}")
    print(f"Recovery mode: {args.recovery_mode}")
    if args.recovery_mode == "teacher":
        print(f"  Teacher steps: {args.teacher_steps:,}, move={args.teacher_move}")
    print(f"{'='*80}\n")

    print(f"\n=== Gate capture + scramble per site (gate_mode={args.gate_mode}, tau={args.tau}, topk={args.topk}) ===")
    for site in args.sites:
        C = infer_C_from_site(site)
        print(f"\n--- Site {site} (C={C}) ---")

        print("Capture gates+scores ...")
        G_base, S_score = capture_gates_and_scores_at_site(
            model=model,
            site=site,
            loader_train=cap_train_loader,
            loader_test=cap_test_loader,
            device=device,
            num_samples_total=n_total,
            gate_mode=args.gate_mode,
            tau=args.tau,
            topk=args.topk,
        )
        site_to_G_base[site] = G_base

        floor = expected_overlap_floor_config_model(G_base)
        print(f"Estimated configuration-model overlap floor ≈ {floor:.4f}")

        print(f"Computing baseline metrics (subset={args.metrics_subset}) ...")
        metrics_before = gate_metrics(G_base, y_all, subset=args.metrics_subset,
                                      pairs_per_class=args.pairs_per_class, device=device)
        print("metrics_before:", metrics_before)
        
        print("Computing LZ complexity (baseline) ...")
        lz_baseline = compute_gate_lz_complexity(G_base)
        print(f"lz_baseline: compression_ratio={lz_baseline['lz_compression_ratio']:.4f}, density={lz_baseline['gate_density']:.4f}")

        print(f"Scramble degrees (accepted swaps={swaps_target}, move={args.scramble_move}, objective={args.scramble_objective}) ...")
        G_scr, scramble_stats = degree_preserving_rewire(
            G_torch=G_base,
            swaps_target=swaps_target,
            seed=args.seed + 123 + (0 if site == "layer3.0.bn1" else 999),
            max_tries_per_accept=args.max_tries_per_accept,
            curve_points=10,
            move=args.scramble_move,
            cycle_L=args.cycle_L,
            objective=("min_overlap" if args.scramble_objective == "min_overlap" else "uniform"),
            temp0=args.scramble_temp0,
            temp_decay=args.scramble_temp_decay,
            scores_S=None,
            bias_medium_rows=args.bias_medium_rows,
        )
        site_to_G_scr[site] = G_scr

        print("Computing scrambled metrics ...")
        metrics_after = gate_metrics(G_scr, y_all, subset=args.metrics_subset,
                                     pairs_per_class=args.pairs_per_class, device=device)
        print("metrics_scrambled:", metrics_after)
        
        print("Computing LZ complexity (scrambled) ...")
        lz_scrambled = compute_gate_lz_complexity(G_scr)
        print(f"lz_scrambled: compression_ratio={lz_scrambled['lz_compression_ratio']:.4f}, density={lz_scrambled['gate_density']:.4f}")
        lz_change = lz_scrambled['lz_compression_ratio'] - lz_baseline['lz_compression_ratio']
        print(f"  → LZ compression ratio change: {lz_change:+.4f} (positive = more random/less compressible)")

        print("Compute scramble π ...")
        pi_scr = compute_pi_from_G(G_base, G_scr)
        site_to_pi_scramble[site] = pi_scr

        # Teacher-guided recovery target (S2)
        teacher_stats = None
        metrics_teacher = None
        lz_teacher = None
        if args.recovery_mode == "teacher" and args.teacher_steps > 0:
            print(f"Teacher recovery (accepted swaps={args.teacher_steps}, move={args.teacher_move}, objective=max_score) ...")
            G_teacher, teacher_stats = degree_preserving_rewire(
                G_torch=G_scr,  # start from scrambled, keep same degrees
                swaps_target=int(args.teacher_steps),
                seed=args.seed + 555 + (0 if site == "layer3.0.bn1" else 777),
                max_tries_per_accept=args.teacher_max_tries,
                curve_points=10,
                move=args.teacher_move,
                cycle_L=args.teacher_L,
                objective="max_score",
                temp0=args.teacher_temp0,
                temp_decay=args.teacher_temp_decay,
                scores_S=S_score,  # teacher score from baseline forward
                bias_medium_rows=True,
            )
            site_to_G_teacher[site] = G_teacher
            print("Computing teacher metrics ...")
            metrics_teacher = gate_metrics(G_teacher, y_all, subset=args.metrics_subset,
                                           pairs_per_class=args.pairs_per_class, device=device)
            print("metrics_teacher_recovered:", metrics_teacher)
            
            print("Computing LZ complexity (teacher) ...")
            lz_teacher = compute_gate_lz_complexity(G_teacher)
            print(f"lz_teacher: compression_ratio={lz_teacher['lz_compression_ratio']:.4f}, density={lz_teacher['gate_density']:.4f}")

            print("Compute teacher π ...")
            pi_teacher = compute_pi_from_G(G_base, G_teacher)  # apply teacher target directly
            site_to_pi_teacher[site] = pi_teacher

        per_site[site] = {
            "C": C,
            "gate_mode": args.gate_mode,
            "tau": float(args.tau),
            "topk": int(args.topk),
            "expected_overlap_floor": float(floor),
            "metrics_before": metrics_before,
            "metrics_scrambled": metrics_after,
            "scramble_stats": scramble_stats,
            "teacher_stats": teacher_stats,
            "metrics_teacher": metrics_teacher,
            "lz_baseline": lz_baseline,
            "lz_scrambled": lz_scrambled,
            "lz_teacher": lz_teacher if teacher_stats is not None else None,
        }

    # ------------------------------------------------------------------
    # 2) Define intervention patterns over sites
    # ------------------------------------------------------------------
    # Auto-generate patterns: baseline + each site individually + optionally pairs + all sites together
    patterns = [("baseline", [])]
    
    # Add individual site patterns
    for site in args.sites:
        # Create short name from site (e.g., "layer3.0.bn1" -> "L3_0_bn1")
        short_name = site.replace("layer", "L").replace(".", "_")
        patterns.append((f"perm_{short_name}", [site]))
    
    # Add pairwise combinations if requested
    if args.include_pairs and len(args.sites) > 1:
        from itertools import combinations
        for site1, site2 in combinations(args.sites, 2):
            name1 = site1.replace("layer", "L").replace(".", "_")
            name2 = site2.replace("layer", "L").replace(".", "_")
            patterns.append((f"perm_{name1}_{name2}", [site1, site2]))
    
    # Add all-sites-combined pattern if multiple sites
    if len(args.sites) > 1:
        all_sites_name = "_".join([s.replace("layer", "L").replace(".", "_") for s in args.sites])
        if len(all_sites_name) > 40:  # Truncate if too long
            all_sites_name = f"all_{len(args.sites)}sites"
        patterns.append((f"perm_{all_sites_name}", args.sites))
    
    print(f"\nGenerated {len(patterns)} intervention patterns:")
    for name, sites in patterns:
        print(f"  - {name}: {sites if sites else '[no intervention]'}")
    
    # Apply pattern filter if specified (for distributed execution)
    if args.pattern_filter is not None:
        allowed_patterns = set(args.pattern_filter.split(","))
        patterns_before = len(patterns)
        patterns = [(name, sites) for name, sites in patterns if name in allowed_patterns]
        print(f"\nPattern filter applied: running {len(patterns)}/{patterns_before} patterns")
        print(f"  Filtered patterns: {[name for name, _ in patterns]}")

    # ------------------------------------------------------------------
    # 3) Run each pattern:
    #    - no refit
    #    - refit FC only
    #    - refit downstream (layer4 + fc)
    #    - S1 oracle_restore (optional): evaluate/optionally downstream-refit under ORACLE gates
    #    - S2 teacher_restore (optional): evaluate/optionally downstream-refit under TEACHER gates
    # ------------------------------------------------------------------
    conditions: Dict[str, Dict] = {}

    def build_wrapped_model(selected_sites: List[str], pi_map: Dict[str, torch.Tensor]) -> Tuple[nn.Module, Optional[PermutedAtBNMulti]]:
        """
        pi_map supplies π for each selected site.
        If selected_sites empty -> plain base model.
        """
        m = resnet18_cifar10(num_classes=10).to(device)
        m.load_state_dict(base_sd, strict=True)

        if len(selected_sites) == 0:
            return m, None

        site_to_bn = {s: get_intervention_bn(m, s) for s in selected_sites}
        site_to_pi_all = {s: pi_map[s] for s in selected_sites}

        wrapper = PermutedAtBNMulti(base=m, site_to_bn=site_to_bn, site_to_pi_all=site_to_pi_all).to(device)
        return wrapper, wrapper

    def extract_base_state_dict(model_run: nn.Module) -> Dict[str, torch.Tensor]:
        # model_run may be wrapper or plain
        if isinstance(model_run, PermutedAtBNMulti):
            sd = model_run.base.state_dict()
        else:
            sd = model_run.state_dict()
        return {k: v.detach().cpu() for k, v in sd.items()}

    def load_into_new_base(sd_cpu: Dict[str, torch.Tensor]) -> nn.Module:
        m = resnet18_cifar10(num_classes=10).to(device)
        m.load_state_dict(sd_cpu, strict=True)
        return m

    print("\n=== Run intervention patterns ===")
    for name, selected_sites in patterns:
        print(f"\n>>> Condition: {name}  sites={selected_sites}")
        conditions[name] = {"sites": selected_sites}

        # -------------------
        # baseline condition
        # -------------------
        if name == "baseline":
            conditions[name]["no_refit"] = {"train": base_train_det, "test": base_test_det}
            conditions[name]["refit_fc"] = {"train": base_train_det, "test": base_test_det, "note": "skipped (baseline)"}
            conditions[name]["refit_downstream"] = {"train": base_train_det, "test": base_test_det, "note": "skipped (baseline)"}
            continue

        # -------------------
        # SCRAMBLED: no-refit eval
        # -------------------
        print(f"\n=== Evaluate scrambled (no refit) ===")
        model_run, wrapper = build_wrapped_model(selected_sites, site_to_pi_scramble)
        try:
            no_refit_train = evaluate(model_run, train_eval_det, device=device,
                                      set_batch_indices_fn=(wrapper.set_batch_indices if wrapper else None))
            no_refit_test = evaluate(model_run, test_loader_det, device=device,
                                     set_batch_indices_fn=(wrapper.set_batch_indices if wrapper else None))
            conditions[name]["no_refit"] = {"train": no_refit_train, "test": no_refit_test}
            print("scramble no_refit train:", no_refit_train)
            print("scramble no_refit test: ", no_refit_test)
        finally:
            if wrapper is not None:
                wrapper.close()

        # -------------------
        # SCRAMBLED: refit FC only
        # -------------------
        print(f"\n=== Refit FC only (scrambled π, {args.refit_epochs_fc} epochs) ===")
        model_run, wrapper = build_wrapped_model(selected_sites, site_to_pi_scramble)
        try:
            set_requires_grad_by_name(model_run, train_prefixes=["base.fc"], exclude_prefixes=None)
            bn_eval_pref = [""]  # all BNs eval
            train_epochs(
                model=model_run,
                loader=train_loader_det,
                device=device,
                epochs=args.refit_epochs_fc,
                lr=args.refit_lr,
                weight_decay=args.refit_weight_decay,
                momentum=args.momentum,
                log_every=args.log_every,
                set_batch_indices_fn=(wrapper.set_batch_indices if wrapper else None),
                bn_eval_prefixes=bn_eval_pref,
            )
            fc_train = evaluate(model_run, train_eval_det, device=device,
                                set_batch_indices_fn=(wrapper.set_batch_indices if wrapper else None))
            fc_test = evaluate(model_run, test_loader_det, device=device,
                               set_batch_indices_fn=(wrapper.set_batch_indices if wrapper else None))
            conditions[name]["refit_fc"] = {"train": fc_train, "test": fc_test}
            print("scramble refit_fc train:", fc_train)
            print("scramble refit_fc test: ", fc_test)
        finally:
            if wrapper is not None:
                wrapper.close()

        # -------------------
        # SCRAMBLED: refit downstream (layer4 + fc)
        # Save weights after this (used for oracle/teacher sufficiency probes)
        # -------------------
        print(f"\n=== Refit downstream (layer4+fc, scrambled π, {args.refit_epochs_downstream} epochs) ===")
        model_run, wrapper = build_wrapped_model(selected_sites, site_to_pi_scramble)
        sd_after_scram_refit = None
        try:
            train_prefixes = ["base.layer4", "base.fc"]
            exclude_prefixes = exclude_for_sites(selected_sites, root="base.")
            set_requires_grad_by_name(model_run, train_prefixes=train_prefixes, exclude_prefixes=exclude_prefixes)

            bn_eval_pref = bn_eval_prefixes_for_sites(selected_sites, root="base.")
            train_epochs(
                model=model_run,
                loader=train_loader_det,
                device=device,
                epochs=args.refit_epochs_downstream,
                lr=args.refit_lr,
                weight_decay=args.refit_weight_decay,
                momentum=args.momentum,
                log_every=args.log_every,
                set_batch_indices_fn=(wrapper.set_batch_indices if wrapper else None),
                bn_eval_prefixes=bn_eval_pref,
            )
            ds_train = evaluate(model_run, train_eval_det, device=device,
                                set_batch_indices_fn=(wrapper.set_batch_indices if wrapper else None))
            ds_test = evaluate(model_run, test_loader_det, device=device,
                               set_batch_indices_fn=(wrapper.set_batch_indices if wrapper else None))
            conditions[name]["refit_downstream"] = {"train": ds_train, "test": ds_test}
            print("scramble refit_downstream train:", ds_train)
            print("scramble refit_downstream test: ", ds_test)

            sd_after_scram_refit = extract_base_state_dict(model_run)
        finally:
            if wrapper is not None:
                wrapper.close()

        # ------------------------------------------------------------------
        # S1) ORACLE RESTORE:
        # Take the weights learned under SCRAMBLED refit_downstream,
        # then run under ORACLE gates (baseline topology): i.e., disable intervention.
        # This is the strongest "sufficiency of the original topology" sanity check.
        # ------------------------------------------------------------------
        if args.recovery_mode in ["oracle", "teacher"] and sd_after_scram_refit is not None:
            base_after_scram = load_into_new_base(sd_after_scram_refit)

            # Oracle = no permutation (baseline topology)
            oracle_train = evaluate(base_after_scram, train_eval_det, device=device)
            oracle_test = evaluate(base_after_scram, test_loader_det, device=device)
            conditions[name]["oracle_restore"] = {"train": oracle_train, "test": oracle_test}
            print("oracle_restore (no intervention) train:", oracle_train)
            print("oracle_restore (no intervention) test: ", oracle_test)
            
            # BN recalibration check: distinguish BN mismatch vs true insufficiency
            print("Running BN recalibration pass (no learning, just refreshing BN stats) ...")
            bn_recalibrate(base_after_scram, train_eval_det, device=device, max_batches=None)
            
            oracle_bn_recal_train = evaluate(base_after_scram, train_eval_det, device=device)
            oracle_bn_recal_test = evaluate(base_after_scram, test_loader_det, device=device)
            conditions[name]["oracle_restore_bn_recal"] = {"train": oracle_bn_recal_train, "test": oracle_bn_recal_test}
            print("oracle_restore (after BN recalibration) train:", oracle_bn_recal_train)
            print("oracle_restore (after BN recalibration) test: ", oracle_bn_recal_test)
            
            # Compute improvement from BN recalibration
            bn_recal_improvement = oracle_bn_recal_test["acc"] - oracle_test["acc"]
            print(f"  → BN recalibration improved test acc by: {bn_recal_improvement:+.4f}")
            if bn_recal_improvement > 0.01:
                print(f"  → Significant improvement suggests BN stat mismatch (not topology insufficiency)")
            conditions[name]["bn_recal_improvement"] = float(bn_recal_improvement)

        # ------------------------------------------------------------------
        # S2) TEACHER RESTORE:
        # Use teacher-optimized gate target (same degrees) -> π_teacher
        # Evaluate using the weights learned under scrambled refit_downstream.
        # Optionally you could add a downstream refit here too (not included by default).
        # ------------------------------------------------------------------
        if args.recovery_mode == "teacher" and sd_after_scram_refit is not None:
            # Only if teacher π exists for all selected sites
            ok = all(s in site_to_pi_teacher for s in selected_sites)
            if not ok:
                print("teacher_restore skipped: missing teacher π for some selected sites.")
            else:
                # load base weights (scramble-refit) and wrap with teacher π
                m = load_into_new_base(sd_after_scram_refit)
                site_to_bn = {s: get_intervention_bn(m, s) for s in selected_sites}
                site_to_pi_all = {s: site_to_pi_teacher[s] for s in selected_sites}
                wrapper_teacher = PermutedAtBNMulti(base=m, site_to_bn=site_to_bn, site_to_pi_all=site_to_pi_all).to(device)
                try:
                    teacher_train = evaluate(wrapper_teacher, train_eval_det, device=device, set_batch_indices_fn=wrapper_teacher.set_batch_indices)
                    teacher_test = evaluate(wrapper_teacher, test_loader_det, device=device, set_batch_indices_fn=wrapper_teacher.set_batch_indices)
                    conditions[name]["teacher_restore"] = {"train": teacher_train, "test": teacher_test}
                    print("teacher_restore train:", teacher_train)
                    print("teacher_restore test: ", teacher_test)
                finally:
                    wrapper_teacher.close()

    # ------------------------------------------------------------------
    # Save + plots
    # ------------------------------------------------------------------
    results = {
        "config": vars(args),
        "baseline": {"train": base_train_det, "test": base_test_det},
        "per_site": per_site,
        "conditions": conditions,
        "conditions_order": [p[0] for p in patterns],
        "notes": {
            "gate_def": "pos_frac = mean_{h,w} 1(z>0); gates = (pos_frac>tau) or topk(pos_frac)",
            "intervention": "permute BN output channels via deterministic per-sample pi: ON->ON, OFF->OFF",
            "scramble": "degree-preserving rewiring with double swaps or L-cycle swaps; optional anneal to min_overlap",
            "teacher_recover": "degree-preserving rewiring starting from scrambled; objective max_score using baseline pos_frac scores",
            "oracle_restore": "evaluate weights learned under scrambled-refit with intervention disabled (baseline topology)",
            "oracle_restore_bn_recal": "oracle_restore after BN recalibration pass (refreshing BN stats) - distinguishes BN mismatch vs true insufficiency",
            "bn_recal_improvement": "test acc gain from BN recalibration; large gain (>0.01) suggests BN stat mismatch rather than topology insufficiency",
        }
    }

    out_json = os.path.join(args.outdir, "results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to: {out_json}")

    try:
        plot_summary(args.outdir, results)
        print(f"Saved plots to: {args.outdir}")
        print(f"  - acc_conditions_stages.png (accuracy comparison)")
        print(f"  - lz_complexity_comparison.png (LZ complexity before/after scrambling)")
        print(f"  - scramble_curve_*.png (per-site scrambling curves)")
        print(f"  - teacher_curve_*.png (per-site teacher recovery curves)")
    except Exception as e:
        print(f"Warning: Failed to generate plots: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
