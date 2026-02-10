#!/usr/bin/env python3
"""
gate_synergy_matrix.py

A runnable experiment script for *causal* gate/value decomposition in ReLU MLPs.

Implements:
  - Train baseline MLP normally -> W* (this defines "good" gates g_good implicitly)
  - Capture per-sample gate supports (active indices) from:
        * trained gate net (good)
        * a random-init net (init)
    on concatenated [train; test] with global indices.

  - Build gate interventions for a chosen set of layers (default: all hidden layers):
        g_good: identity (orig -> orig)
        g_bad : degree-preserving scramble (orig -> scrambled), EXACT row+col degrees
        g_init: identity for random-init gates (init -> init)

    NOTE: g_bad preserves per-sample row degrees and per-unit column degrees of g_good.
          g_init typically has different row/col degrees (that's okay; it's a different gating function).

  - Train value nets under fixed gates (Option C):
        V_good: trained under g_good (identity intervention)
        V_bad : trained under g_bad  (scrambled intervention)
        V_init: random-init weights (no training)

  - Evaluate endpoint interaction matrices:
        2x2: gates {good,bad} x values {V_good,V_bad}
        3x3: gates {good,bad,init} x values {V_good,V_bad,V_init}

    Each cell evaluates a decoupled model that uses the chosen gate intervention and the chosen value-net.

  - Also reports baseline "trueW" (V = W*) under each gate intervention.

This is designed to run well on a single H100 GPU; gate rewiring is CPU-bound.

Example:
  python gate_synergy_matrix.py --dataset svhn --device cuda --width 1024 --depth 5 \
      --epochs 200 --batch_size 1024 --scramble_swaps_per_row 64 \
      --v_epochs 50 --v_lr 0.005 --outdir runs/synergy_svhn

"""

import os
import json
import time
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
# Repro / misc
# -------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def save_json(obj: dict, path: str):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def one_hot(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(y.long(), num_classes=num_classes).float()

def confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int) -> np.ndarray:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm.numpy()

@torch.no_grad()
def eval_with_confusion(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> Tuple[float, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        idx = idx.to(device, non_blocking=True)
        logits = model(x, idx=idx)
        pred = logits.argmax(dim=1).detach().cpu()
        ys.append(y.detach().cpu())
        ps.append(pred)
    y_true = torch.cat(ys, dim=0).long()
    y_pred = torch.cat(ps, dim=0).long()
    acc = (y_true == y_pred).float().mean().item()
    cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    return acc, cm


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


def get_dataset(name: str, root: str):
    name = name.lower()
    if name == "mnist":
        tfm = T.Compose([T.ToTensor()])
        train = torchvision.datasets.MNIST(root=root, train=True, download=True, transform=tfm)
        test = torchvision.datasets.MNIST(root=root, train=False, download=True, transform=tfm)
        in_dim = 28 * 28
        num_classes = 10
    elif name == "fashionmnist":
        tfm = T.Compose([T.ToTensor()])
        train = torchvision.datasets.FashionMNIST(root=root, train=True, download=True, transform=tfm)
        test = torchvision.datasets.FashionMNIST(root=root, train=False, download=True, transform=tfm)
        in_dim = 28 * 28
        num_classes = 10
    elif name == "svhn":
        tfm = T.Compose([T.ToTensor()])
        train = torchvision.datasets.SVHN(root=root, split="train", download=True, transform=tfm)
        test = torchvision.datasets.SVHN(root=root, split="test", download=True, transform=tfm)
        in_dim = 32 * 32 * 3
        num_classes = 10
    elif name == "cifar10":
        tfm = T.Compose([T.ToTensor()])
        train = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=tfm)
        test = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=tfm)
        in_dim = 32 * 32 * 3
        num_classes = 10
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return train, test, in_dim, num_classes


# -------------------------
# MLP
# -------------------------

class MLP(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, num_classes: int):
        super().__init__()
        assert depth >= 1
        self.depth = depth
        self.width = width
        self.input_dim = input_dim
        self.num_classes = num_classes
        layers = []
        dims = [input_dim] + [width] * depth + [num_classes]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1], bias=True))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, return_preact: bool = False):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = x
        preacts = []
        for li in range(self.depth):
            z = self.layers[li](h)
            if return_preact:
                preacts.append(z)
            h = F.relu(z)
        logits = self.layers[self.depth](h)
        if return_preact:
            return logits, preacts
        return logits


# -------------------------
# Gate capture (per-sample supports)
# -------------------------

@torch.no_grad()
def capture_gates_all_layers(
    gate_net: MLP,
    loader: DataLoader,
    device: torch.device,
    N_total: int,
) -> Tuple[List[List[np.ndarray]], List[torch.Tensor]]:
    """
    Returns:
      row_cols_by_layer: list length depth; each is list length N_total; entry i is np array of active indices
      adj_by_layer: list length depth; each is CPU bool [N_total, width] for fast swap checks
    """
    gate_net.eval()
    depth = gate_net.depth
    width = gate_net.width
    row_cols_by_layer: List[List[Optional[np.ndarray]]] = [[None] * N_total for _ in range(depth)]
    adj_by_layer: List[torch.Tensor] = [torch.zeros((N_total, width), dtype=torch.bool, device="cpu") for _ in range(depth)]

    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        idx_np = idx.detach().cpu().numpy().astype(np.int64)
        _, preacts = gate_net(x, return_preact=True)
        for li in range(depth):
            gate = (preacts[li] > 0).to("cpu")  # [B,width] bool
            for b, gi in enumerate(idx_np):
                cols = torch.nonzero(gate[b], as_tuple=False).squeeze(1).numpy().astype(np.int16)
                row_cols_by_layer[li][gi] = cols
                adj_by_layer[li][gi, cols] = True

    for li in range(depth):
        missing = sum(1 for r in row_cols_by_layer[li] if r is None)
        assert missing == 0, f"Missing gates at layer {li} for {missing} samples"
    return [[r for r in layer_list] for layer_list in row_cols_by_layer], adj_by_layer


def build_padded_indices(row_cols: List[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    row_cols: list length N; each np array of active indices
    Returns:
      idx_padded: [N,Kmax] int16 with -1 padding
      valid: [N,Kmax] bool
    """
    N = len(row_cols)
    lengths = np.array([len(c) for c in row_cols], dtype=np.int32)
    Kmax = int(lengths.max()) if N > 0 else 0
    idx = -np.ones((N, Kmax), dtype=np.int16)
    for i, cols in enumerate(row_cols):
        c = np.array(cols, copy=True)
        c.sort()
        idx[i, :c.size] = c
    idx_t = torch.from_numpy(idx)
    valid = idx_t >= 0
    return idx_t, valid


# -------------------------
# Degree-preserving rewiring (EXACT row+col degrees) via double-edge swaps
# -------------------------

@dataclass
class RewireStats:
    swaps_attempted: int
    swaps_accepted: int
    acceptance_rate: float
    edge_overlap_with_original: float
    row_sum_maxdiff: int
    col_sum_maxdiff: int
    time_sec: float

def compute_edge_overlap(adj_a: torch.Tensor, adj_b: torch.Tensor) -> float:
    inter = (adj_a & adj_b).sum().item()
    denom = adj_a.sum().item()
    return float(inter) / float(max(1, denom))

def rewire_degree_preserving_inplace(
    row_cols: List[np.ndarray],
    adj: torch.Tensor,          # CPU bool [N,width]
    adj_orig: torch.Tensor,     # CPU bool [N,width]
    accepts_target: int,
    seed: int,
    max_tries_per_accept: int = 50,
    progress_every_accepts: int = 200_000,
    max_no_success_loops: int = 2_000_000,
) -> Tuple[List[np.ndarray], torch.Tensor, RewireStats]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    N, _ = adj.shape
    accepted = 0
    attempted = 0
    no_success_loops = 0

    while accepted < accepts_target:
        success = False
        for _ in range(max_tries_per_accept):
            attempted += 1
            r1 = int(rng.integers(0, N))
            r2 = int(rng.integers(0, N))
            if r1 == r2:
                continue
            cols1 = row_cols[r1]
            cols2 = row_cols[r2]
            if cols1.size == 0 or cols2.size == 0:
                continue
            p1 = int(rng.integers(0, cols1.size))
            p2 = int(rng.integers(0, cols2.size))
            c1 = int(cols1[p1])
            c2 = int(cols2[p2])
            if c1 == c2:
                continue
            if adj[r1, c2] or adj[r2, c1]:
                continue

            # accept swap (preserves row and column degrees exactly)
            adj[r1, c1] = False
            adj[r2, c2] = False
            adj[r1, c2] = True
            adj[r2, c1] = True
            cols1[p1] = c2
            cols2[p2] = c1
            success = True
            break

        if not success:
            no_success_loops += 1
            if max_no_success_loops > 0 and no_success_loops >= max_no_success_loops:
                raise RuntimeError(
                    f"Rewire stalled: no accepted swap for {no_success_loops} outer loops. "
                    f"accepted={accepted}/{accepts_target}, attempted={attempted}. "
                    "Try reducing --scramble_swaps_per_row or increasing --max_tries_per_accept."
                )
            continue
        no_success_loops = 0
        accepted += 1
        if progress_every_accepts > 0 and (
            accepted % progress_every_accepts == 0 or accepted == accepts_target
        ):
            elapsed = time.time() - t0
            print(
                f"    [rewire] accepted {accepted}/{accepts_target} "
                f"({100.0 * accepted / max(1, accepts_target):.1f}%), "
                f"attempted={attempted}, "
                f"acc_rate={accepted / max(1, attempted):.6f}, "
                f"elapsed={elapsed:.1f}s"
            )

    row_sum_maxdiff = int((adj.sum(dim=1) - adj_orig.sum(dim=1)).abs().max().item())
    col_sum_maxdiff = int((adj.sum(dim=0) - adj_orig.sum(dim=0)).abs().max().item())
    overlap = compute_edge_overlap(adj_orig, adj)
    t1 = time.time()
    stats = RewireStats(
        swaps_attempted=attempted,
        swaps_accepted=accepted,
        acceptance_rate=float(accepted) / float(max(1, attempted)),
        edge_overlap_with_original=overlap,
        row_sum_maxdiff=row_sum_maxdiff,
        col_sum_maxdiff=col_sum_maxdiff,
        time_sec=t1 - t0,
    )
    return row_cols, adj, stats


# -------------------------
# Multi-layer deterministic reassignment intervention
# -------------------------

class MultiLayerReassignIntervention:
    """
    For each intervened layer ℓ:
      - orig_idx[ℓ][i,:] gives source indices for values
      - rew_idx[ℓ][i,:] gives target support indices
      - valid[ℓ][i,:] indicates how many indices are active for that sample (padding mask)

    Apply at layer ℓ:
      take h = ReLU(z_val)  (nonnegative)
      gather values from orig_idx
      scatter_add those values into rew_idx
    """
    def __init__(
        self,
        layers_1based: List[int],
        orig_idx_by_layer: Dict[int, torch.Tensor],  # layer -> [N,Kmax]
        rew_idx_by_layer: Dict[int, torch.Tensor],   # layer -> [N,Kmax]
        valid_by_layer: Dict[int, torch.Tensor],     # layer -> [N,Kmax] bool
        device: torch.device,
    ):
        self.layers = sorted(list(set(int(l) for l in layers_1based)))
        self.orig_idx = {l: orig_idx_by_layer[l].to(device, non_blocking=True) for l in self.layers}
        self.rew_idx  = {l: rew_idx_by_layer[l].to(device, non_blocking=True)  for l in self.layers}
        self.valid    = {l: valid_by_layer[l].to(device, non_blocking=True)    for l in self.layers}

    @torch.no_grad()
    def apply(self, layer_1based: int, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        if layer_1based not in self.layers:
            return h
        orig = self.orig_idx[layer_1based][idx]  # [B,Kmax]
        rew  = self.rew_idx[layer_1based][idx]
        m    = self.valid[layer_1based][idx]

        orig_safe = orig.clamp(min=0).long()
        rew_safe  = rew.clamp(min=0).long()

        vals = h.gather(1, orig_safe) * m.to(h.dtype)

        out = torch.zeros_like(h)
        out.scatter_add_(1, rew_safe, vals)
        return out


# -------------------------
# Decoupled Gate-Value model
# -------------------------

class GateValueReassignMLP(nn.Module):
    """
    Uses value_net weights for linear maps; applies an intervention after each ReLU.
    """
    def __init__(self, value_net: MLP, intervention: Optional[MultiLayerReassignIntervention]):
        super().__init__()
        self.value_net = value_net
        self.intervention = intervention
        self.depth = value_net.depth

    def forward(self, x: torch.Tensor, idx: torch.Tensor):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = x
        for li in range(1, self.depth + 1):  # 1-based hidden layers
            z = self.value_net.layers[li - 1](h)
            h_relu = F.relu(z)
            if self.intervention is not None:
                h = self.intervention.apply(li, h_relu, idx)
            else:
                h = h_relu
        logits = self.value_net.layers[self.depth](h)
        return logits


# -------------------------
# Training baseline and training V under fixed gates
# -------------------------

@torch.no_grad()
def eval_simple(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        idx = idx.to(device, non_blocking=True)
        logits = model(x, idx=idx) if isinstance(model, GateValueReassignMLP) else model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(1, total)

def train_baseline(net: MLP, train_loader: DataLoader, test_loader: DataLoader,
                   device: torch.device, epochs: int, lr: float, wd: float, log_every: int = 1):
    net.to(device)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    for ep in range(1, epochs + 1):
        net.train()
        for x, y, idx in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = net(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
        if (ep % log_every) == 0:
            tr = eval_simple(net, train_loader, device)
            te = eval_simple(net, test_loader, device)
            print(f"[baseline ep {ep:03d}] train_acc={tr*100:.2f}% test_acc={te*100:.2f}%")
    return net

def train_value_under_gates(
    value_net_init: MLP,
    intervention: MultiLayerReassignIntervention,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    wd: float,
    freeze_hidden: bool = False,
    log_every: int = 1,
) -> MLP:
    """
    Train value_net under fixed intervention gates. If freeze_hidden, train head only.
    """
    value_net = value_net_init
    model = GateValueReassignMLP(value_net=value_net, intervention=intervention).to(device)

    if freeze_hidden:
        for li in range(value_net.depth):
            for p in value_net.layers[li].parameters():
                p.requires_grad_(False)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)

    for ep in range(1, epochs + 1):
        model.train()
        for x, y, idx in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            idx = idx.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x, idx=idx)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
        if (ep % log_every) == 0:
            tr = eval_simple(model, train_loader, device)
            te = eval_simple(model, test_loader, device)
            print(f"    [V-train ep {ep:03d}] train_acc={tr*100:.2f}% test_acc={te*100:.2f}%")
    return value_net


# -------------------------
# Option A: ridge head on frozen features
# -------------------------

@torch.no_grad()
def compute_penultimate_features(
    value_net: MLP,
    intervention: MultiLayerReassignIntervention,
    loader: DataLoader,
    device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns X [N,width], y [N] for penultimate h (after last hidden layer) under intervention.
    """
    model = GateValueReassignMLP(value_net=value_net, intervention=intervention).to(device)
    model.eval()
    feats, labels = [], []
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        idx = idx.to(device, non_blocking=True)
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = x
        for li in range(1, value_net.depth + 1):
            z = value_net.layers[li - 1](h)
            h_relu = F.relu(z)
            h = intervention.apply(li, h_relu, idx)
        feats.append(h.detach().cpu())
        labels.append(y.detach().cpu())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)

def solve_ridge_head(X: torch.Tensor, y: torch.Tensor, num_classes: int, ridge_lambda: float) -> Tuple[torch.Tensor, torch.Tensor]:
    N, d = X.shape
    Y = one_hot(y, num_classes)
    X_aug = torch.cat([X, torch.ones(N, 1)], dim=1)
    I = torch.eye(d + 1)
    I[-1, -1] = 0.0
    A = X_aug.T @ X_aug + ridge_lambda * I
    B = X_aug.T @ Y
    W_aug = torch.linalg.solve(A, B)
    W = W_aug[:d, :]
    b = W_aug[d:, :].squeeze(0)
    return W, b

class RidgeHeadModel(nn.Module):
    def __init__(self, value_net: MLP, intervention: MultiLayerReassignIntervention, W: torch.Tensor, b: torch.Tensor):
        super().__init__()
        self.value_net = value_net
        self.intervention = intervention
        self.W = nn.Parameter(W.clone(), requires_grad=False)
        self.b = nn.Parameter(b.clone(), requires_grad=False)

    def forward(self, x: torch.Tensor, idx: torch.Tensor):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        h = x
        for li in range(1, self.value_net.depth + 1):
            z = self.value_net.layers[li - 1](h)
            h_relu = F.relu(z)
            h = self.intervention.apply(li, h_relu, idx)
        return h @ self.W + self.b


# -------------------------
# Intervention builders
# -------------------------

def parse_layers_arg(arg: str, depth: int) -> List[int]:
    arg = arg.strip().lower()
    if arg == "all":
        return list(range(1, depth + 1))
    parts = [p.strip() for p in arg.split(",") if p.strip()]
    layers = [int(p) for p in parts]
    for l in layers:
        assert 1 <= l <= depth
    return sorted(list(set(layers)))

def make_intervention(
    layers_1based: List[int],
    orig_idx_by_layer: Dict[int, torch.Tensor],
    valid_by_layer: Dict[int, torch.Tensor],
    rew_rowcols_by_layer0: Dict[int, List[np.ndarray]],
    device: torch.device,
) -> MultiLayerReassignIntervention:
    rew_idx_by_layer: Dict[int, torch.Tensor] = {}
    for l1 in layers_1based:
        l0 = l1 - 1
        rew_idx, _ = build_padded_indices(rew_rowcols_by_layer0[l0])
        rew_idx_by_layer[l1] = rew_idx
    return MultiLayerReassignIntervention(
        layers_1based=layers_1based,
        orig_idx_by_layer=orig_idx_by_layer,
        rew_idx_by_layer=rew_idx_by_layer,
        valid_by_layer=valid_by_layer,
        device=device,
    )


# -------------------------
# Synergy evaluation utilities
# -------------------------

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

@torch.no_grad()
def eval_combo(
    gate_name: str,
    val_name: str,
    intervention: MultiLayerReassignIntervention,
    value_net: MLP,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> Dict[str, object]:
    model = GateValueReassignMLP(value_net=value_net, intervention=intervention).to(device)
    tr_acc, cm_tr = eval_with_confusion(model, train_loader, device, num_classes)
    te_acc, cm_te = eval_with_confusion(model, test_loader, device, num_classes)
    return {
        "gate": gate_name,
        "value": val_name,
        "train_acc": tr_acc,
        "test_acc": te_acc,
        "cm_train": cm_tr.tolist(),
        "cm_test": cm_te.tolist(),
    }


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./runs/gate_synergy_matrix")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist", "fashionmnist", "cifar10"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--wd", type=float, default=5e-4)

    ap.add_argument("--intervene_layers", type=str, default="all", help='all or "1,2,4" (1-based)')

    ap.add_argument("--scramble_swaps_per_row", type=float, default=8.0,
                    help="accepted swaps per row for the 'bad' scramble (fraction=1)")
    ap.add_argument("--max_tries_per_accept", type=int, default=20)
    ap.add_argument("--scramble_progress_every", type=int, default=200000,
                    help="print rewire progress every this many accepted swaps")
    ap.add_argument("--scramble_max_no_success_loops", type=int, default=2000000,
                    help="abort rewire if this many outer loops pass with no accepted swap; <=0 disables")

    # Value training under fixed gates (Option C)
    ap.add_argument("--v_epochs", type=int, default=50)
    ap.add_argument("--v_lr", type=float, default=0.005)
    ap.add_argument("--v_wd", type=float, default=5e-4)
    ap.add_argument("--v_freeze_hidden", action="store_true", help="train only head under fixed gates (sanity)")
    ap.add_argument("--v_log_every", type=int, default=1)

    # Ridge head
    ap.add_argument("--ridge_lambda", type=float, default=1e-2)

    # Matrix toggles
    ap.add_argument("--do_2x2", action="store_true", help="evaluate 2x2 (good/bad) x (V_good/V_bad)")
    ap.add_argument("--do_3x3", action="store_true", help="evaluate 3x3 adding (g_init, V_init)")

    args = ap.parse_args()

    if not args.do_2x2 and not args.do_3x3:
        args.do_2x2 = True
        args.do_3x3 = True

    ensure_dir(args.outdir)
    set_seed(args.seed)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(args.device)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")
    print(f"Runtime device: {device}")
    if device.type == "cuda":
        try:
            print(f"CUDA device: {torch.cuda.get_device_name(device)}")
        except Exception:
            pass

    # Data
    train_base, test_base, in_dim, num_classes = get_dataset(args.dataset, args.root)
    N_train, N_test = len(train_base), len(test_base)
    N_total = N_train + N_test

    train_ds = IndexedDataset(train_base, offset=0)
    test_ds = IndexedDataset(test_base, offset=N_train)
    full_ds = ConcatIndexDataset(train_ds, test_ds)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    full_loader  = DataLoader(full_ds,  batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    layers_to_intervene = parse_layers_arg(args.intervene_layers, args.depth)
    print(f"Intervening layers (1-based): {layers_to_intervene}")

    # 1) Train baseline -> W*
    print("\n== Train baseline (W*) ==")
    gate_good = MLP(in_dim, args.width, args.depth, num_classes).to(device)
    gate_good = train_baseline(gate_good, train_loader, test_loader, device, args.epochs, args.lr, args.wd, log_every=1)

    base_train = eval_simple(gate_good, train_loader, device)
    base_test = eval_simple(gate_good, test_loader, device)
    print(f"[baseline final] train_acc={base_train*100:.2f}% test_acc={base_test*100:.2f}%")

    # True value weights (W*)
    V_star = MLP(in_dim, args.width, args.depth, num_classes).to(device)
    V_star.load_state_dict(gate_good.state_dict(), strict=True)

    # 2) Build a random-init net (for g_init and V_init)
    print("\n== Build random-init net (W0) ==")
    set_seed(args.seed + 12345)
    init_net = MLP(in_dim, args.width, args.depth, num_classes).to(device)
        # (continue from: init_net = MLP(...).to(device))

    # Restore main seed (so everything else is reproducible)
    set_seed(args.seed)

    # 3) Capture gates on [train;test] for BOTH:
    #    - trained net (g_good)
    #    - random-init net (g_init)
    print("\n== Capture gates on [train;test] for trained net (g_good) ==")
    row_cols_good_by_layer, adj_good_by_layer = capture_gates_all_layers(
        gate_net=gate_good, loader=full_loader, device=device, N_total=N_total
    )

    print("\n== Capture gates on [train;test] for random-init net (g_init) ==")
    row_cols_init_by_layer, adj_init_by_layer = capture_gates_all_layers(
        gate_net=init_net, loader=full_loader, device=device, N_total=N_total
    )

    # Build padded idx/valid dicts for both gate functions (1-based layer keys)
    orig_idx_good: Dict[int, torch.Tensor] = {}
    valid_good: Dict[int, torch.Tensor] = {}
    orig_idx_init: Dict[int, torch.Tensor] = {}
    valid_init: Dict[int, torch.Tensor] = {}

    for l0 in range(args.depth):
        idx_pad, vmask = build_padded_indices(row_cols_good_by_layer[l0])
        orig_idx_good[l0 + 1] = idx_pad
        valid_good[l0 + 1] = vmask

        idx_pad0, vmask0 = build_padded_indices(row_cols_init_by_layer[l0])
        orig_idx_init[l0 + 1] = idx_pad0
        valid_init[l0 + 1] = vmask0

    # 4) Build g_bad by degree-preserving scrambling of g_good (full-scramble endpoints)
    print("\n== Build g_bad by degree-preserving scramble of g_good (full) ==")
    print("  Note: scrambling is CPU-bound (double-edge-swap MCMC), so GPU usage can be low in this phase.")
    total_accepts_full = int(round(args.scramble_swaps_per_row * N_total))
    scr_rowcols_by_layer = {l0: [c.copy() for c in row_cols_good_by_layer[l0]] for l0 in range(args.depth)}
    scr_adj_by_layer = {l0: adj_good_by_layer[l0].clone() for l0 in range(args.depth)}
    scramble_stats = {}

    for l0 in range(args.depth):
        l1 = l0 + 1
        if l1 not in layers_to_intervene:
            scramble_stats[str(l1)] = {"intervened": False}
            continue

        print(f"  Scrambling layer {l1} with accepts_target={total_accepts_full} ...")
        seed_layer = args.seed + 10000 * l1
        row_cols, adj, st = rewire_degree_preserving_inplace(
            row_cols=scr_rowcols_by_layer[l0],
            adj=scr_adj_by_layer[l0],
            adj_orig=adj_good_by_layer[l0],
            accepts_target=total_accepts_full,
            seed=seed_layer,
            max_tries_per_accept=args.max_tries_per_accept,
            progress_every_accepts=args.scramble_progress_every,
            max_no_success_loops=args.scramble_max_no_success_loops,
        )
        scr_rowcols_by_layer[l0] = row_cols
        scr_adj_by_layer[l0] = adj
        scramble_stats[str(l1)] = {
            "intervened": True,
            "swaps_attempted": st.swaps_attempted,
            "swaps_accepted": st.swaps_accepted,
            "acceptance_rate": st.acceptance_rate,
            "edge_overlap_with_original": st.edge_overlap_with_original,
            "row_sum_maxdiff": st.row_sum_maxdiff,
            "col_sum_maxdiff": st.col_sum_maxdiff,
            "time_sec": st.time_sec,
        }
        assert st.row_sum_maxdiff == 0 and st.col_sum_maxdiff == 0, "Degree preservation violated!"

    # 5) Build interventions for the three gate functions:
    #    g_good: identity on trained gates (good -> good)
    #    g_bad : trained gates mapped to scrambled targets (good -> bad)
    #    g_init: identity on random-init gates (init -> init)
    print("\n== Build interventions (g_good, g_bad, g_init) ==")
    intervention_good = make_intervention(
        layers_1based=layers_to_intervene,
        orig_idx_by_layer=orig_idx_good,
        valid_by_layer=valid_good,
        rew_rowcols_by_layer0={l0: row_cols_good_by_layer[l0] for l0 in range(args.depth)},
        device=device,
    )

    intervention_bad = make_intervention(
        layers_1based=layers_to_intervene,
        orig_idx_by_layer=orig_idx_good,
        valid_by_layer=valid_good,
        rew_rowcols_by_layer0={l0: scr_rowcols_by_layer[l0] for l0 in range(args.depth)},
        device=device,
    )

    intervention_init = make_intervention(
        layers_1based=layers_to_intervene,
        orig_idx_by_layer=orig_idx_init,
        valid_by_layer=valid_init,
        rew_rowcols_by_layer0={l0: row_cols_init_by_layer[l0] for l0 in range(args.depth)},
        device=device,
    )

    gate_interventions = {
        "good": intervention_good,
        "bad": intervention_bad,
        "init": intervention_init,
    }

    # 6) Evaluate "trueW" = V_star (trained weights) under each gate choice
    #    This is the clean "gate-necessity" diagnostic: hold V fixed, change only g.
    print("\n== Evaluate V = W* under each gate (trueW) ==")
    trueW_evals = {}
    for gname, gint in gate_interventions.items():
        out = eval_combo(
            gate_name=gname,
            val_name="W_star",
            intervention=gint,
            value_net=V_star,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            num_classes=num_classes,
        )
        trueW_evals[gname] = out
        print(f"  trueW under g_{gname}: train={out['train_acc']*100:.2f}% test={out['test_acc']*100:.2f}%")

    # 7) Train value nets under fixed gates (Option C endpoints)
    #    V_good: trained under g_good
    #    V_bad : trained under g_bad
    print("\n== Train value nets under fixed gates (Option C endpoints) ==")

    # Initialize both from W* so optimization is easy and comparisons are cleaner.
    V_good = MLP(in_dim, args.width, args.depth, num_classes).to(device)
    V_good.load_state_dict(V_star.state_dict(), strict=True)

    print("  Training V_good under g_good ...")
    V_good = train_value_under_gates(
        value_net_init=V_good,
        intervention=intervention_good,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=args.v_epochs,
        lr=args.v_lr,
        wd=args.v_wd,
        freeze_hidden=args.v_freeze_hidden,
        log_every=args.v_log_every,
    )

    V_bad = MLP(in_dim, args.width, args.depth, num_classes).to(device)
    V_bad.load_state_dict(V_star.state_dict(), strict=True)

    print("  Training V_bad under g_bad ...")
    V_bad = train_value_under_gates(
        value_net_init=V_bad,
        intervention=intervention_bad,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=args.v_epochs,
        lr=args.v_lr,
        wd=args.v_wd,
        freeze_hidden=args.v_freeze_hidden,
        log_every=args.v_log_every,
    )

    # V_init is just the random-init weights (no training)
    V_init = init_net

    value_nets = {
        "V_good": V_good,
        "V_bad": V_bad,
        "V_init": V_init,
    }

    # 8) Evaluate 2x2 and 3x3 matrices
    results = {
        "config": vars(args),
        "baseline": {"train_acc": base_train, "test_acc": base_test},
        "scramble_stats_by_layer": scramble_stats,
        "trueW_under_gates": trueW_evals,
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
                    intervention=gate_interventions[g],
                    value_net=value_nets[v],
                    train_loader=train_loader,
                    test_loader=test_loader,
                    device=device,
                    num_classes=num_classes,
                )
                mat2_cells[(g, v)] = out["test_acc"]
                mat2[f"{g}__{v}"] = out
                print(f"  (g_{g}, {v}): train={out['train_acc']*100:.2f}% test={out['test_acc']*100:.2f}%")

        print_matrix(
            title="2x2 TEST accuracy (%)",
            rows=gates_2,
            cols=vals_2,
            values=mat2_cells,
        )
        results["matrix_2x2"] = mat2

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
                    intervention=gate_interventions[g],
                    value_net=value_nets[v],
                    train_loader=train_loader,
                    test_loader=test_loader,
                    device=device,
                    num_classes=num_classes,
                )
                mat3_cells[(g, v)] = out["test_acc"]
                mat3[f"{g}__{v}"] = out
                print(f"  (g_{g}, {v}): train={out['train_acc']*100:.2f}% test={out['test_acc']*100:.2f}%")

        print_matrix(
            title="3x3 TEST accuracy (%)",
            rows=gates_3,
            cols=vals_3,
            values=mat3_cells,
        )
        results["matrix_3x3"] = mat3

    # 9) (Optional but useful) Ridge heads under each gate using V_star features
    #    This is often a nice “convex sanity” alongside Option C.
    print("\n== Ridge head sanity: solve head under each gate using V_star hidden features ==")
    ridge = {}
    for gname, gint in gate_interventions.items():
        Xtr, ytr = compute_penultimate_features(V_star, gint, train_loader, device)
        W_head, b_head = solve_ridge_head(Xtr, ytr, num_classes, args.ridge_lambda)
        ridge_model = RidgeHeadModel(V_star, gint, W_head, b_head).to(device)

        tr_acc, cm_tr = eval_with_confusion(ridge_model, train_loader, device, num_classes)
        te_acc, cm_te = eval_with_confusion(ridge_model, test_loader, device, num_classes)
        ridge[gname] = {
            "train_acc": tr_acc,
            "test_acc": te_acc,
            "cm_train": cm_tr.tolist(),
            "cm_test": cm_te.tolist(),
        }
        print(f"  ridge under g_{gname}: train={tr_acc*100:.2f}% test={te_acc*100:.2f}%")
    results["ridge_under_gates"] = ridge

    # 10) Save JSON
    outpath = os.path.join(args.outdir, "results_synergy_matrix.json")
    save_json(results, outpath)
    print(f"\nSaved results: {outpath}")


if __name__ == "__main__":
    main()

   
