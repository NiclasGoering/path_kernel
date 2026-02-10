#!/usr/bin/env python3
"""
X-only, i.i.d.-valid stress test:
  - Learn a TRAIN-ONLY degree-preserving rewiring of gates at layer l
    that maximizes within-class Hamming and minimizes between-class Hamming.
  - Apply to any x using an x-only memory router (f_S(x) with training set memory).

Key idea:
  With fixed row degrees, Hamming differences reduce to dot-product differences.

Pipeline:
  1) Train baseline MLP.
  2) Capture TRAIN gate masks at layer l: G in {0,1}^{N_train x d}.
  3) MCMC degree-preserving double-edge swaps to maximize:
        J = sum_{i<j} W_ij * (g_i · g_j)
     where W_ij = -1 for same class, +1 for different class (normalized).
  4) Build target supports S'_i from rewired G.
  5) Memory router: for any x, pick i*(x) from training set using projected h_l(x),
     then reassign x's top-k positive values to S'_{i*(x)}.
  6) Evaluate no-refit and downstream refit (freeze layers < l).

Example:
  python xonly_sme_hamming_router.py --dataset svhn --layer 3 --width 512 --depth 4 \
      --epochs 200 --swaps_per_row 64 --sme_rounds 15 --sme_probe 2048 --sme_accepts_per_round 1500 \
      --router_C 256 --router_candidates 256 --proj_dim 64 \
      --refit_epochs 120 --device cuda
"""

import argparse
import os
import time
import math
import random
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


# -------------------------
# Repro
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------
# Data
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


# -------------------------
# Model
# -------------------------
class MLP(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, num_classes: int):
        super().__init__()
        assert depth >= 1
        layers = []
        in_dim = input_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, width))
            in_dim = width
        self.fcs = nn.ModuleList(layers)
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor, intervention: Optional["MemoryRouterIntervention"] = None):
        x = x.view(x.size(0), -1)
        h = x
        for li, fc in enumerate(self.fcs, start=1):
            z = fc(h)
            h = F.relu(z)
            if intervention is not None and li == intervention.layer:
                h = intervention.apply(h)
        return self.head(h)

    @torch.no_grad()
    def postact_at(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        h = x
        for li, fc in enumerate(self.fcs, start=1):
            z = fc(h)
            h = F.relu(z)
            if li == layer:
                return h
        raise ValueError("layer out of range")


# -------------------------
# Train / eval
# -------------------------
@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: torch.device, intervention=None) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x, intervention=intervention)
        loss = F.cross_entropy(logits, y, reduction="sum")
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        loss_sum += loss.item()
        total += y.size(0)
    return {"acc": correct / total, "loss": loss_sum / total}


def train(model: nn.Module, loader: DataLoader, device: torch.device,
          epochs: int, lr: float, weight_decay: float,
          intervention=None, freeze_param_prefixes: Optional[List[str]] = None,
          log_every: int = 5, eval_loader: Optional[DataLoader] = None):

    if freeze_param_prefixes:
        for n, p in model.named_parameters():
            if any(n.startswith(pref) for pref in freeze_param_prefixes):
                p.requires_grad_(False)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x, intervention=intervention)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

        if (ep % log_every == 0) and (eval_loader is not None):
            tr = eval_model(model, loader, device, intervention=intervention)
            te = eval_model(model, eval_loader, device, intervention=intervention)
            print(f"[epoch {ep:4d}] train acc {tr['acc']:.4f} loss {tr['loss']:.4f} | "
                  f"test acc {te['acc']:.4f} loss {te['loss']:.4f}")


# -------------------------
# Capture TRAIN gates + labels + router features
# -------------------------
@torch.no_grad()
def capture_train_gates_and_feats(
    model: MLP,
    train_loader_noshuffle: DataLoader,
    device: torch.device,
    layer: int,
    width: int,
    proj_dim: int,
    seed: int,
) -> Tuple[List[np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
      row_cols: list of active indices per train sample
      adj:      bool [N_train, width] on CPU
      y:        long [N_train] on CPU
      proj:     float16 [N_train, proj_dim] on CPU (normalized projected feature)
      R:        float32 [width, proj_dim] on GPU (projection used)
    """
    model.eval()
    rng = np.random.default_rng(seed)

    # random projection
    R = torch.randn((width, proj_dim), device=device, dtype=torch.float32)
    R = R / (R.norm(dim=0, keepdim=True) + 1e-8)

    N_train = len(train_loader_noshuffle.dataset)
    row_cols: List[Optional[np.ndarray]] = [None] * N_train
    adj = torch.zeros((N_train, width), dtype=torch.bool, device="cpu")
    y = torch.zeros((N_train,), dtype=torch.long, device="cpu")
    proj = torch.zeros((N_train, proj_dim), dtype=torch.float16, device="cpu")

    cursor = 0
    for x, yy in train_loader_noshuffle:
        B = x.size(0)
        x = x.to(device)
        h = model.postact_at(x, layer=layer)  # [B,width]
        gate = (h > 0).to("cpu")

        for bi in range(B):
            i = cursor + bi
            cols = torch.nonzero(gate[bi], as_tuple=False).squeeze(1).numpy().astype(np.int16)
            row_cols[i] = cols
            if cols.size > 0:
                adj[i, cols] = True
            y[i] = int(yy[bi])

        h_norm = h / (h.norm(dim=1, keepdim=True) + 1e-8)
        p = (h_norm @ R).to(torch.float16).to("cpu")
        proj[cursor:cursor+B] = p

        cursor += B

    assert cursor == N_train and all(rc is not None for rc in row_cols)
    return [rc for rc in row_cols], adj, y, proj, R


def build_padded_indices(row_cols: List[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = len(row_cols)
    lengths = np.array([len(c) for c in row_cols], dtype=np.int32)
    Kmax = int(lengths.max()) if N > 0 else 0
    idx = -np.ones((N, Kmax), dtype=np.int16)
    k = np.zeros((N,), dtype=np.int32)
    for i, cols in enumerate(row_cols):
        cc = np.array(cols, copy=True)
        cc.sort()
        k[i] = cc.size
        idx[i, :cc.size] = cc
    idx_t = torch.from_numpy(idx)
    valid = idx_t >= 0
    k_t = torch.from_numpy(k).to(torch.long)
    return idx_t, valid, k_t


# -------------------------
# Sme MCMC: degree-preserving rewiring to ANTI-align labels
# -------------------------
@dataclass
class RecoverStats:
    rounds: int
    accepts_total: int
    attempts_total: int
    acceptance_rate: float
    time_sec: float


@torch.no_grad()
def build_W_antialign(y_probe: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    W_ij negative for same-label pairs (push dot products down => Hamming up),
    positive for different-label pairs (push dot products up => Hamming down).
    Normalized so within/between contribute similar mass.
    """
    y = y_probe.to(device)
    n = y.numel()
    yy = y.view(-1, 1)
    same = (yy == yy.t())
    diff = ~same
    eye = torch.eye(n, device=device, dtype=torch.bool)
    same = same & ~eye
    diff = diff & ~eye

    within_cnt = same.sum().clamp(min=1).float()
    between_cnt = diff.sum().clamp(min=1).float()
    W = -(same.float() / within_cnt) + (diff.float() / between_cnt)
    W = 0.5 * (W + W.t())
    W.fill_diagonal_(0.0)
    return W


def mcmc_sme_antialign(
    row_cols_start: List[np.ndarray],
    adj_start: torch.Tensor,     # CPU bool [N,width]
    y_all: torch.Tensor,         # CPU long [N] (train labels only)
    width: int,
    device: torch.device,
    seed: int,
    rounds: int,
    probe_size: int,
    accepts_per_round: int,
    max_tries_per_accept: int,
    temp0: float,
    temp_decay: float,
    log_every_round: int = 1,
) -> Tuple[List[np.ndarray], torch.Tensor, RecoverStats, List[Dict[str, float]]]:
    """
    Degree-preserving double-edge swaps on TRAIN graph.
    Objective: maximize J = sum_{i<j} W_ij * (g_i · g_j)
               where W is label-anti-align (same negative, diff positive).
    Uses stochastic probes for speed.

    Uses O(n) incremental updates per accepted swap (not O(n*d)).
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)

    N = adj_start.size(0)
    row_cols = [c.copy() for c in row_cols_start]
    adj = adj_start.clone()  # CPU bool

    accepts_total = 0
    attempts_total = 0
    hist: List[Dict[str, float]] = []

    all_idx = np.arange(N, dtype=np.int64)

    for r in range(1, rounds + 1):
        probe = rng.choice(all_idx, size=min(probe_size, N), replace=False).astype(np.int64)
        probe_t = torch.from_numpy(probe).to(device=device, dtype=torch.long)
        n = probe.shape[0]

        # build probe gate matrix on GPU: [n,width] float32
        G = adj[probe].to(device=device).to(torch.float32)
        # K = G G^T (float)
        K = G @ G.t()

        y_probe = y_all[probe].to(torch.long)
        W = build_W_antialign(y_probe, device=device)

        J = float((W * K).sum().item()) * 0.5

        pos = {int(g): i for i, g in enumerate(probe.tolist())}
        probe_rows = probe

        accepted = 0
        attempted = 0

        while accepted < accepts_per_round:
            success = False
            for _ in range(max_tries_per_accept):
                attempted += 1
                attempts_total += 1

                r1 = int(probe_rows[int(rng.integers(0, n))])
                r2 = int(probe_rows[int(rng.integers(0, n))])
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

                # avoid duplicates
                if adj[r1, c2] or adj[r2, c1]:
                    continue

                i1 = pos.get(r1, None)
                i2 = pos.get(r2, None)
                if i1 is None or i2 is None:
                    continue

                # old dot vectors
                v1_old = K[i1].clone()
                v2_old = K[i2].clone()

                # incremental update for row i1:
                # removing c1, adding c2 => dot with each j changes by (G[j,c2] - G[j,c1])
                dc1 = G[:, c1].clone()
                dc2 = G[:, c2].clone()
                v1_new = v1_old + (dc2 - dc1)

                # for row i2: removing c2, adding c1 => (G[j,c1] - G[j,c2])
                v2_new = v2_old + (dc1 - dc2)

                # apply change in G (4 flips)
                G[i1, c1] = 0.0
                G[i1, c2] = 1.0
                G[i2, c2] = 0.0
                G[i2, c1] = 1.0

                # update K rows/cols
                K[i1, :] = v1_new
                K[:, i1] = v1_new
                K[i2, :] = v2_new
                K[:, i2] = v2_new

                d1 = (v1_new - v1_old)
                d2 = (v2_new - v2_old)
                deltaJ = float((W[i1] * d1).sum().item() + (W[i2] * d2).sum().item()) * 0.5

                # MH accept
                T = max(1e-8, temp0 * (temp_decay ** attempted))
                acc_prob = 1.0 if deltaJ >= 0 else math.exp(deltaJ / T)

                if rng.random() < acc_prob:
                    # commit to global adj/row_cols
                    adj[r1, c1] = False
                    adj[r2, c2] = False
                    adj[r1, c2] = True
                    adj[r2, c1] = True
                    cols1[p1] = c2
                    cols2[p2] = c1

                    J += deltaJ
                    accepted += 1
                    accepts_total += 1
                    success = True
                    break
                else:
                    # revert G and K
                    G[i1, c1] = 1.0
                    G[i1, c2] = 0.0
                    G[i2, c2] = 1.0
                    G[i2, c1] = 0.0

                    K[i1, :] = v1_old
                    K[:, i1] = v1_old
                    K[i2, :] = v2_old
                    K[:, i2] = v2_old

            if not success:
                continue

        if (r % log_every_round) == 0:
            hist.append({
                "round": r,
                "J": float(J),
                "accepted": int(accepted),
                "attempted": int(attempted),
                "acc_rate": float(accepted / max(1, attempted)),
            })
            print(f"[sme round {r:3d}/{rounds}] J={J:.6f} acc={accepted}/{attempted} ({accepted/max(1,attempted):.3f})")

    t1 = time.time()
    stats = RecoverStats(
        rounds=rounds,
        accepts_total=accepts_total,
        attempts_total=attempts_total,
        acceptance_rate=float(accepts_total / max(1, attempts_total)),
        time_sec=t1 - t0,
    )
    return row_cols, adj, stats, hist


# -------------------------
# Router: k-means in projected space
# -------------------------
@torch.no_grad()
def assign_regions(p: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    p2 = (p * p).sum(dim=1, keepdim=True)
    c2 = (centers * centers).sum(dim=1)
    pc = p @ centers.t()
    dist2 = p2 + c2.unsqueeze(0) - 2.0 * pc
    return dist2.argmin(dim=1)


@torch.no_grad()
def fit_kmeans(p_train: torch.Tensor, C: int, iters: int, seed: int, device: torch.device) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    X = p_train.to(device=device, dtype=torch.float32)
    N, P = X.shape
    init = torch.from_numpy(rng.choice(N, size=C, replace=False)).to(device)
    centers = X[init].clone()

    bs = 4096
    for it in range(1, iters + 1):
        sums = torch.zeros((C, P), device=device)
        cnt = torch.zeros((C,), device=device, dtype=torch.long)

        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s+bs]
            xb = X[idx]
            rid = assign_regions(xb, centers)
            sums.index_add_(0, rid, xb)
            cnt.index_add_(0, rid, torch.ones_like(rid, dtype=torch.long))

        nonempty = cnt > 0
        centers[nonempty] = sums[nonempty] / cnt[nonempty].unsqueeze(1).float()

        empty = (~nonempty).nonzero(as_tuple=False).squeeze(1)
        if empty.numel() > 0:
            rp = torch.from_numpy(rng.choice(N, size=empty.numel(), replace=False)).to(device)
            centers[empty] = X[rp]

        print(f"[kmeans] iter {it}/{iters} done (nonempty={int(nonempty.sum().item())}/{C})")

    return centers


@torch.no_grad()
def build_region_members(p_train: torch.Tensor, centers: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    X = p_train.to(device=device, dtype=torch.float32)
    rid = assign_regions(X, centers)
    C = centers.size(0)
    lists = [[] for _ in range(C)]
    for i in range(rid.numel()):
        lists[int(rid[i].item())].append(i)

    lengths = torch.tensor([len(a) for a in lists], device=device, dtype=torch.long)
    Lmax = int(lengths.max().item()) if C > 0 else 0
    members = -torch.ones((C, Lmax), device=device, dtype=torch.long)
    for c in range(C):
        if lengths[c] > 0:
            members[c, :lengths[c]] = torch.tensor(lists[c], device=device, dtype=torch.long)
    return members, lengths


# -------------------------
# Intervention: memory router + top-k reassignment into target supports
# -------------------------
class MemoryRouterIntervention:
    def __init__(
        self,
        layer: int,
        centers: torch.Tensor,          # [C,P] float32 GPU
        R: torch.Tensor,               # [d,P] float32 GPU
        proj_train: torch.Tensor,       # [N,P] float16 GPU
        region_members: torch.Tensor,   # [C,L] long GPU
        region_lengths: torch.Tensor,   # [C] long GPU
        tgt_idx: torch.Tensor,          # [N,Kmax] long GPU
        tgt_valid: torch.Tensor,        # [N,Kmax] bool GPU
        k_train: torch.Tensor,          # [N] long GPU
        candidates: int,
        device: torch.device,
    ):
        self.layer = int(layer)
        self.centers = centers.to(device=device, dtype=torch.float32)
        self.R = R.to(device=device, dtype=torch.float32)
        self.proj_train = proj_train.to(device=device)
        self.region_members = region_members.to(device=device)
        self.region_lengths = region_lengths.to(device=device)
        self.tgt_idx = tgt_idx.to(device=device, dtype=torch.long)
        self.tgt_valid = tgt_valid.to(device=device)
        self.k_train = k_train.to(device=device, dtype=torch.long)
        self.candidates = int(candidates)
        self.device = device
        self.Kmax = self.tgt_idx.size(1)

    @torch.no_grad()
    def apply(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: [B,d] post-ReLU (nonnegative)
        """
        B, d = h.shape
        Kmax = self.Kmax

        # count positives
        k = (h > 0).sum(dim=1).clamp(min=0, max=Kmax)  # [B]

        # project normalized h into P dims
        h_norm = h / (h.norm(dim=1, keepdim=True) + 1e-8)
        p = (h_norm @ self.R).to(self.proj_train.dtype)  # [B,P]

        # region
        rid = assign_regions(p.to(torch.float32), self.centers)  # [B]
        lengths = self.region_lengths[rid].clamp(min=1)          # [B]
        Lmax = self.region_members.size(1)

        pos = torch.randint(0, Lmax, (B, self.candidates), device=h.device)
        pos = pos % lengths.unsqueeze(1)
        cand = self.region_members[rid.unsqueeze(1), pos].clamp(min=0)  # [B,M]

        # cosine similarity in projected space
        cand_p = self.proj_train[cand].to(torch.float32)  # [B,M,P]
        p32 = p.to(torch.float32)
        p32 = p32 / (p32.norm(dim=1, keepdim=True) + 1e-8)
        cand_p = cand_p / (cand_p.norm(dim=2, keepdim=True) + 1e-8)
        sims = (cand_p * p32.unsqueeze(1)).sum(dim=2)  # [B,M]

        # prefer candidates with k_train >= k(x)
        kc = self.k_train[cand]
        ok = (kc >= k.unsqueeze(1))
        sims_ok = sims.masked_fill(~ok, float("-inf"))

        best_ok = sims_ok.argmax(dim=1)
        best_any = sims.argmax(dim=1)
        all_bad = torch.isinf(sims_ok).all(dim=1)
        best = torch.where(all_bad, best_any, best_ok)

        i_star = cand[torch.arange(B, device=h.device), best]  # [B]

        tgt = self.tgt_idx[i_star]       # [B,Kmax]
        vmask = self.tgt_valid[i_star]   # [B,Kmax] bool

        # take top-Kmax values (descending)
        vals, _ = torch.topk(h, k=Kmax, dim=1, largest=True, sorted=True)  # [B,Kmax]

        ar = torch.arange(Kmax, device=h.device).unsqueeze(0)
        keep = (ar < k.unsqueeze(1))
        vals = vals * keep.to(vals.dtype)
        vals = vals * vmask.to(vals.dtype)

        out = torch.zeros_like(h)
        out.scatter_add_(1, tgt.clamp(min=0), vals)
        return out


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_xonly_sme_hamming")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--layer", type=int, default=3)

    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)

    # initial random scramble strength (optional pre-mix before SME)
    ap.add_argument("--swaps_per_row", type=float, default=64.0)
    ap.add_argument("--max_tries_per_accept", type=int, default=50)

    # SME MCMC
    ap.add_argument("--sme_rounds", type=int, default=15)
    ap.add_argument("--sme_probe", type=int, default=2048)
    ap.add_argument("--sme_accepts_per_round", type=int, default=1500)
    ap.add_argument("--sme_temp0", type=float, default=0.05)
    ap.add_argument("--sme_temp_decay", type=float, default=0.9995)
    ap.add_argument("--sme_log_every_round", type=int, default=1)

    # router
    ap.add_argument("--proj_dim", type=int, default=64)
    ap.add_argument("--router_C", type=int, default=256)
    ap.add_argument("--router_kmeans_iters", type=int, default=5)
    ap.add_argument("--router_candidates", type=int, default=256)

    # refit
    ap.add_argument("--refit_epochs", type=int, default=120)
    ap.add_argument("--refit_lr", type=float, default=5e-4)
    ap.add_argument("--refit_weight_decay", type=float, default=1e-4)

    ap.add_argument("--log_every", type=int, default=5)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_ds, test_ds, input_dim, num_classes = make_dataset(args.root, args.dataset)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    train_loader_ns = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = MLP(input_dim=input_dim, width=args.width, depth=args.depth, num_classes=num_classes).to(device)

    print("== Train baseline ==")
    train(model, train_loader, device, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
          intervention=None, freeze_param_prefixes=None, log_every=args.log_every, eval_loader=test_loader)
    baseline_train = eval_model(model, train_loader, device, intervention=None)
    baseline_test = eval_model(model, test_loader, device, intervention=None)
    print(f"[baseline] train acc {baseline_train['acc']:.4f} loss {baseline_train['loss']:.4f} | "
          f"test acc {baseline_test['acc']:.4f} loss {baseline_test['loss']:.4f}")

    print(f"\n== Capture TRAIN gates + feats at layer {args.layer} ==")
    row_cols, adj, y_train, proj_cpu, R = capture_train_gates_and_feats(
        model=model,
        train_loader_noshuffle=train_loader_ns,
        device=device,
        layer=args.layer,
        width=args.width,
        proj_dim=args.proj_dim,
        seed=args.seed + 77,
    )

    # Optional: quick random pre-mix (same degree-preserving swap kernel as SME uses internally)
    # We reuse SME routine directly without label objective by setting rounds=1 and temp huge is messy,
    # so we skip pre-mix here. If you want, run a few SME rounds; it mixes anyway.

    print("\n== SME MCMC: maximize within-class Hamming, minimize between-class Hamming (TRAIN ONLY) ==")
    row_cols_sme, adj_sme, sme_stats, sme_hist = mcmc_sme_antialign(
        row_cols_start=row_cols,
        adj_start=adj,
        y_all=y_train,
        width=args.width,
        device=device,
        seed=args.seed + 9000,
        rounds=args.sme_rounds,
        probe_size=args.sme_probe,
        accepts_per_round=args.sme_accepts_per_round,
        max_tries_per_accept=args.max_tries_per_accept,
        temp0=args.sme_temp0,
        temp_decay=args.sme_temp_decay,
        log_every_round=args.sme_log_every_round,
    )
    print(f"[sme stats] {sme_stats}")

    # Build target supports
    tgt_idx_cpu, tgt_valid_cpu, k_train_cpu = build_padded_indices(row_cols_sme)
    Kmax = tgt_idx_cpu.size(1)
    print(f"[targets] Kmax={Kmax}, mean k={float(k_train_cpu.float().mean().item()):.2f}")

    # Router: k-means on proj features
    print(f"\n== Fit router k-means on projected TRAIN features: C={args.router_C}, iters={args.router_kmeans_iters} ==")
    centers = fit_kmeans(proj_cpu, C=args.router_C, iters=args.router_kmeans_iters, seed=args.seed + 999, device=device)
    members, lengths = build_region_members(proj_cpu, centers, device=device)
    print(f"[router] nonempty={int((lengths>0).sum().item())}/{args.router_C}, max size={int(lengths.max().item())}")

    # Build intervention
    intervention = MemoryRouterIntervention(
        layer=args.layer,
        centers=centers,
        R=R,
        proj_train=proj_cpu.to(device=device),
        region_members=members,
        region_lengths=lengths,
        tgt_idx=tgt_idx_cpu.to(device=device, dtype=torch.long),
        tgt_valid=tgt_valid_cpu.to(device=device),
        k_train=k_train_cpu.to(device=device),
        candidates=args.router_candidates,
        device=device,
    )

    print("\n== Evaluate SME-intervention via memory router (no refit) ==")
    sme_train = eval_model(model, train_loader, device, intervention=intervention)
    sme_test = eval_model(model, test_loader, device, intervention=intervention)
    print(f"[sme no-refit] train acc {sme_train['acc']:.4f} loss {sme_train['loss']:.4f} | "
          f"test acc {sme_test['acc']:.4f} loss {sme_test['loss']:.4f}")

    # Refit: freeze layers < l (allow layer l and above to adapt)
    freeze_prefixes = [f"fcs.{i}." for i in range(max(0, args.layer - 1))]
    print("\n== Refit with SME intervention active (freeze layers < l) ==")
    refit = MLP(input_dim=input_dim, width=args.width, depth=args.depth, num_classes=num_classes).to(device)
    refit.load_state_dict(model.state_dict())
    train(
        refit,
        train_loader,
        device,
        epochs=args.refit_epochs,
        lr=args.refit_lr,
        weight_decay=args.refit_weight_decay,
        intervention=intervention,
        freeze_param_prefixes=freeze_prefixes,
        log_every=args.log_every,
        eval_loader=test_loader,
    )
    refit_train = eval_model(refit, train_loader, device, intervention=intervention)
    refit_test = eval_model(refit, test_loader, device, intervention=intervention)
    print(f"[refit] train acc {refit_train['acc']:.4f} loss {refit_train['loss']:.4f} | "
          f"test acc {refit_test['acc']:.4f} loss {refit_test['loss']:.4f}")

    summary = {
        "config": vars(args),
        "baseline": {"train": baseline_train, "test": baseline_test},
        "sme_stats": sme_stats.__dict__,
        "sme_history": sme_hist,
        "sme_no_refit": {"train": sme_train, "test": sme_test},
        "refit": {"train": refit_train, "test": refit_test},
        "notes": [
            "SME objective anti-aligns gate dot products with labels => within-class Hamming up, between-class Hamming down (row degrees fixed).",
            "Intervention is x-only: chooses training target support by memory routing from h_l(x).",
            "Predictor is f_S(x), i.i.d.-valid (depends on training sample S).",
        ],
    }
    outpath = os.path.join(args.outdir, f"summary_{args.dataset}_L{args.layer}_seed{args.seed}.json")
    with open(outpath, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary: {outpath}")


if __name__ == "__main__":
    main()
