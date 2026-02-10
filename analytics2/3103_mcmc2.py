#!/usr/bin/env python3
import os, json, math, time, random, argparse, csv
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as T


# -------------------------
# Repro / utils
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(1) == y).float().mean().item()


@torch.no_grad()
def eval_model(model, loader, device: str) -> Dict[str, float]:
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    tot_loss = 0.0
    tot_acc = 0.0
    tot_n = 0
    for x, y, idx in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x, idx=idx.to(device))
        loss = ce(logits, y).item()
        tot_loss += loss
        tot_acc += (logits.argmax(1) == y).sum().item()
        tot_n += x.shape[0]
    return {"loss": tot_loss / tot_n, "acc": tot_acc / tot_n}


# -------------------------
# Data (flatten)
# -------------------------
def load_dataset_flat(dataset: str, root: str):
    dataset = dataset.lower()
    if dataset == "mnist":
        tfm = T.Compose([T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
        tr = torchvision.datasets.MNIST(root=root, train=True, download=True, transform=tfm)
        te = torchvision.datasets.MNIST(root=root, train=False, download=True, transform=tfm)

        def to_xy(ds):
            X = torch.stack([ds[i][0] for i in range(len(ds))], 0)  # [N,1,28,28]
            y = torch.tensor([ds[i][1] for i in range(len(ds))], dtype=torch.long)
            X = X.view(X.shape[0], -1)
            return X, y

        Xtr, ytr = to_xy(tr)
        Xte, yte = to_xy(te)
        return Xtr, ytr, Xte, yte, 10

    if dataset == "svhn":
        tfm = T.Compose([
            T.ToTensor(),
            T.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970))
        ])
        tr = torchvision.datasets.SVHN(root=root, split="train", download=True, transform=tfm)
        te = torchvision.datasets.SVHN(root=root, split="test", download=True, transform=tfm)

        def to_xy(ds):
            X = torch.stack([ds[i][0] for i in range(len(ds))], 0)  # [N,3,32,32]
            y = torch.tensor([int(ds[i][1]) for i in range(len(ds))], dtype=torch.long) % 10
            X = X.view(X.shape[0], -1)
            return X, y

        Xtr, ytr = to_xy(tr)
        Xte, yte = to_xy(te)
        return Xtr, ytr, Xte, yte, 10

    raise ValueError(f"Unknown dataset {dataset}")


def make_loader(X: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool, offset: int = 0):
    idx = torch.arange(X.shape[0], dtype=torch.long) + offset
    ds = TensorDataset(X, y, idx)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


# -------------------------
# Baseline A: fixed random routing masks (independent of activations)
# -------------------------
@torch.no_grad()
def make_fixed_random_mask_table(
    N: int,
    d: int,
    keep_frac: float,
    seed: int,
    device: str,
    chunk_rows: int = 8192,
) -> torch.Tensor:
    """
    Fixed random mask per example, independent of network activations.
    Bernoulli(keep_frac) per entry; deterministic given seed + chunking.
    Returns torch.bool [N,d] on device.
    """
    keep_frac = float(keep_frac)
    if not (0.0 < keep_frac < 1.0):
        raise ValueError(f"keep_frac must be in (0,1), got {keep_frac}")

    g = torch.Generator(device=device)
    g.manual_seed(int(seed))

    out = torch.empty((N, d), dtype=torch.bool, device=device)
    for s in range(0, N, chunk_rows):
        e = min(N, s + chunk_rows)
        out[s:e] = (torch.rand((e - s, d), generator=g, device=device) < keep_frac)
    return out


# -------------------------
# MLP with optional hard routing mask at one layer
# -------------------------
class MaskedMLP(nn.Module):
    def __init__(self, in_dim: int, width: int, depth: int, num_classes: int,
                 route_layer: int = 0):
        """
        route_layer: 0 => no routing mask, normal ReLU
                    1..depth => apply mask after ReLU at that layer
        """
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.depth = depth
        self.num_classes = num_classes
        self.route_layer = route_layer

        self.hidden = nn.ModuleList()
        prev = in_dim
        for _ in range(depth):
            self.hidden.append(nn.Linear(prev, width))
            prev = width
        self.head = nn.Linear(width, num_classes)

        # mask table lives outside module parameters
        self.mask_table = None  # torch.bool [N, width] on device

    def set_mask_table(self, mask_table: Optional[torch.Tensor]):
        self.mask_table = mask_table

    def forward(self, x: torch.Tensor, idx: Optional[torch.Tensor] = None):
        h = x
        for li, lin in enumerate(self.hidden, start=1):
            z = lin(h)
            h = F.relu(z)
            if self.route_layer == li:
                if self.mask_table is not None:
                    assert idx is not None, "Need idx to index per-example masks"
                    m = self.mask_table[idx]  # bool [B,width]
                    h = h * m.to(h.dtype)      # sign-consistent post-ReLU masking
        return self.head(h)

    @torch.no_grad()
    def extract_relu_mask(self, loader: DataLoader, device: str, layer: int, N: int) -> torch.Tensor:
        """
        Extract baseline ReLU gate mask g=1[z>0] at chosen layer for all examples in loader.
        Returns torch.bool [N,width] on device.
        """
        assert 1 <= layer <= self.depth
        out = torch.zeros((N, self.width), dtype=torch.bool, device=device)
        self.eval()
        for x, y, idx in loader:
            x = x.to(device)
            idx = idx.to(device)
            h = x
            for li, lin in enumerate(self.hidden, start=1):
                z = lin(h)
                g = (z > 0)
                h = F.relu(z)
                if li == layer:
                    out[idx] = g
                    break
        return out


# -------------------------
# Degree-preserving swaps (bitset for fast membership)
# -------------------------
_POWS64 = (1 << np.arange(64, dtype=np.uint64))

@dataclass
class MaskBits:
    bits: np.ndarray  # [N, nwords] uint64
    N: int
    d: int
    nwords: int

    @staticmethod
    def from_bool_matrix(M: np.ndarray) -> "MaskBits":
        # M: [N,d] bool
        N, d = M.shape
        nwords = (d + 63) // 64
        bits = np.zeros((N, nwords), dtype=np.uint64)
        for w in range(nwords):
            j0 = 64 * w
            j1 = min(d, 64 * (w + 1))
            chunk = M[:, j0:j1].astype(np.uint64)
            if chunk.shape[1] < 64:
                pad = np.zeros((N, 64 - chunk.shape[1]), dtype=np.uint64)
                chunk = np.concatenate([chunk, pad], axis=1)
            bits[:, w] = (chunk * _POWS64[None, :]).sum(axis=1)
        return MaskBits(bits=bits, N=N, d=d, nwords=nwords)

    def copy(self):
        return MaskBits(bits=self.bits.copy(), N=self.N, d=self.d, nwords=self.nwords)

def bit_get(bits: np.ndarray, i: int, j: int) -> bool:
    w = j >> 6
    b = j & 63
    return ((bits[i, w] >> np.uint64(b)) & np.uint64(1)) != 0

def bit_set(bits: np.ndarray, i: int, j: int, val: bool):
    w = j >> 6
    b = j & 63
    m = (np.uint64(1) << np.uint64(b))
    if val:
        bits[i, w] |= m
    else:
        bits[i, w] &= ~m

def apply_swap(bits: np.ndarray, i1: int, i2: int, a: int, b: int):
    # remove (i1,a) add (i1,b); remove (i2,b) add (i2,a)
    bit_set(bits, i1, a, False)
    bit_set(bits, i1, b, True)
    bit_set(bits, i2, b, False)
    bit_set(bits, i2, a, True)

def propose_double_edge_swap(bits: np.ndarray, N: int, d: int, max_tries: int, rng: np.random.Generator, row_pool: Optional[np.ndarray] = None):
    """
    Find i1!=i2 and columns a,b s.t.:
      bits[i1,a]=1, bits[i2,a]=0
      bits[i2,b]=1, bits[i1,b]=0
    Then swap edges.
    If row_pool provided, only sample rows from that pool (e.g., train rows only).
    """
    for _ in range(max_tries):
        if row_pool is not None:
            i1 = int(rng.choice(row_pool))
            i2 = int(rng.choice(row_pool))
            while i1 == i2:
                i2 = int(rng.choice(row_pool))
        else:
            i1 = int(rng.integers(0, N))
            i2 = int(rng.integers(0, N - 1))
            if i2 >= i1:
                i2 += 1

        a = int(rng.integers(0, d))
        if not bit_get(bits, i1, a):
            continue
        if bit_get(bits, i2, a):
            continue

        b = int(rng.integers(0, d))
        if not bit_get(bits, i2, b):
            continue
        if bit_get(bits, i1, b):
            continue

        return i1, i2, a, b
    return None


# -------------------------
# Bundle score J(G) on a subset (mask-only metrics)
#   K = (M M^T)/d ; L = 1[y==y']
#   J = alpha*CKA(K,L) + beta*eigenmass + gamma*blockiness
# -------------------------
def center_kernel(K: torch.Tensor) -> torch.Tensor:
    n = K.shape[0]
    one = torch.ones((n, 1), device=K.device, dtype=K.dtype)
    Kr = (K @ one) / n
    Kc = (one.t() @ K) / n
    Km = (one.t() @ K @ one) / (n * n)
    return K - Kr - Kc + Km

def cka_centered(K: torch.Tensor, L: torch.Tensor, eps: float = 1e-12) -> float:
    Kc = center_kernel(K)
    Lc = center_kernel(L)
    num = torch.sum(Kc * Lc)
    den = torch.sqrt(torch.sum(Kc*Kc) * torch.sum(Lc*Lc) + eps)
    return (num / den).item()

def blockiness(K: torch.Tensor, y: torch.Tensor) -> float:
    eq = (y[:, None] == y[None, :])
    within = K[eq].mean()
    between = K[~eq].mean()
    return (within - between).item()

def eigenmass_class_subspace(K: torch.Tensor, y: torch.Tensor, num_classes: int) -> float:
    n = y.shape[0]
    C = torch.zeros((n, num_classes), device=K.device, dtype=K.dtype)
    C[torch.arange(n, device=K.device), y] = 1.0
    counts = C.sum(0)
    inv = torch.where(counts > 0, 1.0 / counts, torch.zeros_like(counts))
    P = (C * inv[None, :]) @ C.t()
    num = torch.trace(P @ K @ P)
    den = torch.trace(K) + 1e-12
    return (num / den).item()

@torch.no_grad()
def compute_metrics_from_mask(Msub: torch.Tensor, ysub: torch.Tensor, num_classes: int) -> Dict[str, float]:
    d = Msub.shape[1]
    K = (Msub @ Msub.t()) / float(d)
    L = (ysub[:, None] == ysub[None, :]).to(Msub.dtype)
    return {
        "cka": cka_centered(K, L),
        "block": blockiness(K, ysub),
        "eigenmass": eigenmass_class_subspace(K, ysub, num_classes)
    }

def objective_J(metrics: Dict[str, float], alpha: float, beta: float, gamma: float) -> float:
    return alpha * metrics["cka"] + beta * metrics["eigenmass"] + gamma * metrics["block"]


# -------------------------
# Routing update (SA / MCMC / Random) with incremental subset cache
# -------------------------
@torch.no_grad()
def init_subset_cache(mask_table: torch.Tensor, subset_idx: np.ndarray) -> torch.Tensor:
    # float matrix [m,d] on same device
    return mask_table[torch.from_numpy(subset_idx).to(mask_table.device)].to(torch.float32)

def edge_overlap_fraction(bits0: np.ndarray, bits: np.ndarray, row_pool: Optional[np.ndarray] = None) -> float:
    """
    Compute fraction of baseline edges retained.
    If row_pool provided, only compute overlap on those rows (e.g., train rows only).
    """
    if row_pool is not None:
        bits0 = bits0[row_pool]
        bits = bits[row_pool]

    inter = np.bitwise_and(bits0, bits)
    inter_cnt = 0
    orig_cnt = 0
    for w in range(bits.shape[1]):
        ia = inter[:, w]
        oa = bits0[:, w]
        inter_cnt += int(np.sum([int(v).bit_count() for v in ia]))
        orig_cnt += int(np.sum([int(v).bit_count() for v in oa]))
    return inter_cnt / max(orig_cnt, 1)

@torch.no_grad()
def routing_update(
    mode: str,  # "sa" | "mcmc" | "random"
    mask_bits: MaskBits,
    mask_table: torch.Tensor,     # torch.bool [N,d] on device
    y: torch.Tensor,              # labels [N] on CPU (TRAIN only for subset scoring)
    subset_idx: np.ndarray,
    num_classes: int,
    alpha: float, beta: float, gamma: float,
    steps: int,
    T0: float, T1: float,
    swap_max_tries: int,
    rng: np.random.Generator,
    bits0_for_overlap: Optional[np.ndarray] = None,
    log_every: int = 200,
    row_pool: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Performs in-place routing updates on mask_bits + mask_table (kept consistent).
    Uses subset cache Msub updated when swap touches subset rows.

    row_pool: If provided, only sample row pairs from this pool (e.g., train rows only).
              Enables train-only routing updates while preserving test at baseline.
    """
    device = mask_table.device
    N, d = mask_bits.N, mask_bits.d
    ysub = y[torch.from_numpy(subset_idx)].to(device)

    subset_pos = -np.ones((N,), dtype=np.int32)
    subset_pos[subset_idx] = np.arange(len(subset_idx), dtype=np.int32)

    Msub = init_subset_cache(mask_table, subset_idx)  # float32 [m,d]
    metrics = compute_metrics_from_mask(Msub, ysub, num_classes)
    J = objective_J(metrics, alpha, beta, gamma)

    attempted = 0
    accepted = 0
    start = time.time()

    def temp(t):
        if mode == "random":
            return float("inf")
        if mode == "mcmc":
            return float(T0)
        # SA
        if steps <= 1:
            return float(T1)
        frac = t / (steps - 1)
        return float(T0 * ((T1 / T0) ** frac))

    for t in range(steps):
        attempted += 1
        prop = propose_double_edge_swap(mask_bits.bits, N, d, swap_max_tries, rng, row_pool=row_pool)
        if prop is None:
            continue
        i1, i2, a, b = prop

        # apply swap to CPU bits
        apply_swap(mask_bits.bits, i1, i2, a, b)

        # apply swap to GPU table
        mask_table[i1, a] = False
        mask_table[i1, b] = True
        mask_table[i2, b] = False
        mask_table[i2, a] = True

        # update subset cache if affected
        p1 = subset_pos[i1]
        p2 = subset_pos[i2]
        if p1 >= 0:
            Msub[p1, a] = 0.0
            Msub[p1, b] = 1.0
        if p2 >= 0:
            Msub[p2, b] = 0.0
            Msub[p2, a] = 1.0

        # score
        metrics_new = compute_metrics_from_mask(Msub, ysub, num_classes)
        J_new = objective_J(metrics_new, alpha, beta, gamma)
        dJ = J_new - J

        Tcur = temp(t)
        accept = False
        if mode == "random":
            accept = True
        else:
            if dJ >= 0:
                accept = True
            else:
                p = math.exp(dJ / max(Tcur, 1e-12))
                if rng.random() < p:
                    accept = True

        if accept:
            accepted += 1
            J = J_new
            metrics = metrics_new
        else:
            # revert CPU bits
            apply_swap(mask_bits.bits, i1, i2, b, a)
            # revert GPU table
            mask_table[i1, a] = True
            mask_table[i1, b] = False
            mask_table[i2, b] = True
            mask_table[i2, a] = False
            # revert subset cache
            if p1 >= 0:
                Msub[p1, a] = 1.0
                Msub[p1, b] = 0.0
            if p2 >= 0:
                Msub[p2, b] = 1.0
                Msub[p2, a] = 0.0

        if (t % log_every) == 0 or t == steps - 1:
            ov = None
            if bits0_for_overlap is not None:
                ov = edge_overlap_fraction(bits0_for_overlap, mask_bits.bits, row_pool=row_pool)
            ar = accepted / max(1, attempted)
            if ov is None:
                print(f"[route-{mode}] step {t:6d}/{steps} J={J:.6f} acc_rate={ar:.3f}")
            else:
                print(f"[route-{mode}] step {t:6d}/{steps} J={J:.6f} acc_rate={ar:.3f} overlap={ov:.3f}")

    dt = time.time() - start
    return {
        "J": float(J),
        "cka": float(metrics["cka"]),
        "eigenmass": float(metrics["eigenmass"]),
        "block": float(metrics["block"]),
        "attempted": int(attempted),
        "accepted": int(accepted),
        "acceptance_rate": float(accepted / max(1, attempted)),
        "time_sec": float(dt),
        "overlap": float(edge_overlap_fraction(bits0_for_overlap, mask_bits.bits, row_pool=row_pool)) if bits0_for_overlap is not None else float("nan"),
    }


# -------------------------
# Training loop
# -------------------------
def train_epoch(model, loader, device, opt):
    model.train()
    ce = nn.CrossEntropyLoss()
    tot_loss = 0.0
    tot_acc = 0.0
    tot_n = 0
    for x, y, idx in loader:
        x = x.to(device)
        y = y.to(device)
        idx = idx.to(device)
        logits = model(x, idx=idx)
        loss = ce(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        n = x.shape[0]
        tot_loss += loss.item() * n
        tot_acc += (logits.argmax(1) == y).sum().item()
        tot_n += n
    return {"loss": tot_loss / tot_n, "acc": tot_acc / tot_n}


def main():
    """
    Train MLP with routing variants.

    Added baselines:
    - Baseline A: --algo baseline_random_fixed
      Fixed random routing masks per example, independent of activations (train+test fixed).
    - Baseline B: --algo baseline_relu_frozen
      ReLU gates extracted once after warmup, then frozen (no routing updates).
      (Alias of route_frozen, but kept explicit as a baseline.)

    Existing:
    - sgd: no routing
    - route_sa / route_mcmc / route_random: degree-preserving swaps on TRAIN only; TEST restored to baseline gates
    """
    ap = argparse.ArgumentParser("Train full MLP: SGD vs routing-SA vs routing-random (degree-preserving) + baselines")

    # basic
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_full_routing")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["mnist", "svhn"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    # model
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--route_layer", type=int, default=3, help="layer ℓ to apply routing mask (0 disables)")

    # training
    ap.add_argument(
        "--algo",
        type=str,
        default="sgd",
        choices=[
            "sgd",
            "route_sa", "route_mcmc", "route_random",
            "route_frozen",
            "baseline_relu_frozen",   # Baseline B (explicit alias)
            "baseline_random_fixed",  # Baseline A
        ],
    )
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--eval_every", type=int, default=1)

    # routing init (for ReLU-based methods)
    ap.add_argument("--mask_init", type=str, default="relu", choices=["relu", "relu_shuffled"],
                    help="relu: initialize routing from current ReLU gates; relu_shuffled: degree-preserving shuffle at init (TRAIN only)")

    # Baseline A params (fixed random routing)
    ap.add_argument("--baseline_random_keep_frac", type=float, default=0.5,
                    help="Baseline A: Bernoulli keep fraction for fixed random masks")
    ap.add_argument("--baseline_random_seed", type=int, default=-1,
                    help="Baseline A: seed for fixed random masks (-1 => seed+1337)")

    # routing update schedule (for SA/MCMC/random walk)
    ap.add_argument("--route_warmup_epochs", type=int, default=10,
                    help="epochs of plain SGD (no routing mask) before initializing mask")
    ap.add_argument("--route_update_every", type=int, default=1,
                    help="update routing every k epochs after warmup")
    ap.add_argument("--route_steps_per_update", type=int, default=20000,
                    help="number of swap proposals per routing update")
    ap.add_argument("--route_subset", type=int, default=512,
                    help="subset size to score J(G)")
    ap.add_argument("--route_subset_seed", type=int, default=123)

    # routing objective weights (mask-only)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.2)

    # SA / MCMC params
    ap.add_argument("--T0", type=float, default=0.03)
    ap.add_argument("--T1", type=float, default=0.001)
    ap.add_argument("--swap_max_tries", type=int, default=50)
    ap.add_argument("--route_log_every", type=int, default=500)

    args = ap.parse_args()
    ensure_dir(args.outdir)
    set_seed(args.seed)

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    print("device:", device)

    # data
    Xtr, ytr, Xte, yte, C = load_dataset_flat(args.dataset, args.root)
    in_dim = Xtr.shape[1]
    Ntr = Xtr.shape[0]
    Nte = Xte.shape[0]
    Ntot = Ntr + Nte

    # CRITICAL: global indexing - train [0..Ntr-1], test [Ntr..Ntr+Nte-1]
    train_loader = make_loader(Xtr, ytr, args.batch_size, shuffle=True, offset=0)
    train_eval_loader = make_loader(Xtr, ytr, args.batch_size, shuffle=False, offset=0)
    test_loader = make_loader(Xte, yte, args.batch_size, shuffle=False, offset=Ntr)

    # model
    route_layer = args.route_layer if args.algo != "sgd" else 0
    model = MaskedMLP(in_dim, args.width, args.depth, C, route_layer=route_layer).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # routing state
    mask_table = None            # torch.bool [Ntot,width] on device (train+test concatenated)
    mask_bits = None             # CPU bitset (for swap proposals + overlap)
    mask_bits0 = None            # original snapshot (for overlap)
    baseline_mask = None         # numpy bool snapshot (used to restore test rows)

    # subset for routing score (TRAIN indices only: 0..Ntr-1)
    rng_sub = np.random.default_rng(args.route_subset_seed)
    subset_idx = rng_sub.choice(np.arange(Ntr), size=min(args.route_subset, Ntr), replace=False)

    # logging
    trace_path = os.path.join(args.outdir, "train_trace.csv")
    with open(trace_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "epoch", "train_loss", "train_acc", "test_loss", "test_acc",
            "route_J", "route_cka", "route_eigenmass", "route_block",
            "route_acceptance", "route_overlap", "route_time_sec"
        ])

    results = {"config": vars(args), "epochs": []}

    for ep in range(1, args.epochs + 1):
        # Warmup: disable routing
        if args.algo != "sgd" and ep <= args.route_warmup_epochs:
            model.set_mask_table(None)  # plain ReLU
        else:
            if args.algo != "sgd":
                model.set_mask_table(mask_table)

        # Per-epoch route info (logged)
        route_info = {
            "J": float("nan"), "cka": float("nan"), "eigenmass": float("nan"),
            "block": float("nan"), "acceptance_rate": float("nan"), "overlap": float("nan"),
            "time_sec": float("nan")
        }

        # One-time routing init after warmup
        if args.algo != "sgd" and ep == args.route_warmup_epochs + 1:
            if args.algo == "baseline_random_fixed":
                print("[route] Baseline A: initializing FIXED RANDOM masks (train+test)...")
                rs = args.baseline_random_seed if args.baseline_random_seed >= 0 else (args.seed + 1337)
                mask_table = make_fixed_random_mask_table(
                    N=Ntot, d=args.width, keep_frac=args.baseline_random_keep_frac,
                    seed=rs, device=device
                )
                baseline_mask = mask_table.detach().cpu().numpy().copy()
                mask_bits = MaskBits.from_bool_matrix(baseline_mask)
                mask_bits0 = mask_bits.bits.copy()
                model.set_mask_table(mask_table)

            else:
                # Baseline B (relu frozen) + SA/MCMC/random start from ReLU gates
                # (route_frozen and baseline_relu_frozen are the same behavior)
                print("[route] initializing mask from ReLU gates (train+test concatenated)...")
                tmp_model = model
                tmp_model.set_mask_table(None)

                X_concat = torch.cat([Xtr, Xte], dim=0)
                y_concat = torch.cat([ytr, yte], dim=0)
                concat_loader = make_loader(X_concat, y_concat, args.batch_size, shuffle=False, offset=0)

                relu_mask = tmp_model.extract_relu_mask(concat_loader, device=device, layer=args.route_layer, N=Ntot)
                mask_table = relu_mask.clone()  # torch.bool [Ntot,width] on device
                baseline_mask = mask_table.detach().cpu().numpy().copy()  # used to restore TEST rows
                mask_bits = MaskBits.from_bool_matrix(baseline_mask)
                mask_bits0 = mask_bits.bits.copy()

                # optional: degree-preserving shuffle at init (TRAIN only)
                if args.mask_init == "relu_shuffled":
                    print("[route] degree-preserving shuffle at init (random swaps on TRAIN only)...")
                    train_row_pool = np.arange(Ntr, dtype=np.int64)
                    routing_update(
                        mode="random",
                        mask_bits=mask_bits,
                        mask_table=mask_table,
                        y=ytr.cpu(),
                        subset_idx=subset_idx,
                        num_classes=C,
                        alpha=args.alpha, beta=args.beta, gamma=args.gamma,
                        steps=20000,
                        T0=args.T0, T1=args.T1,
                        swap_max_tries=args.swap_max_tries,
                        rng=np.random.default_rng(args.seed + 999),
                        bits0_for_overlap=mask_bits0,
                        log_every=2000,
                        row_pool=train_row_pool
                    )
                    # Restore test rows to baseline ReLU gates
                    mask_table[Ntr:] = torch.from_numpy(baseline_mask[Ntr:]).to(mask_table.device)
                    test_bits = MaskBits.from_bool_matrix(baseline_mask[Ntr:])
                    mask_bits.bits[Ntr:] = test_bits.bits

                model.set_mask_table(mask_table)

        # Routing update (TRAIN only) for SA/MCMC/random walk
        if args.algo in ["route_sa", "route_mcmc", "route_random"] and mask_table is not None:
            if ep > args.route_warmup_epochs and ((ep - (args.route_warmup_epochs + 1)) % args.route_update_every == 0):
                mode = "sa" if args.algo == "route_sa" else ("mcmc" if args.algo == "route_mcmc" else "random")
                print(f"[route] epoch {ep}: updating routing with {mode} for {args.route_steps_per_update} steps (TRAIN only)")
                train_row_pool = np.arange(Ntr, dtype=np.int64)

                route_info = routing_update(
                    mode=mode,
                    mask_bits=mask_bits,
                    mask_table=mask_table,
                    y=ytr.cpu(),
                    subset_idx=subset_idx,
                    num_classes=C,
                    alpha=args.alpha, beta=args.beta, gamma=args.gamma,
                    steps=args.route_steps_per_update,
                    T0=args.T0, T1=args.T1,
                    swap_max_tries=args.swap_max_tries,
                    rng=np.random.default_rng(args.seed + ep),
                    bits0_for_overlap=mask_bits0,
                    log_every=args.route_log_every,
                    row_pool=train_row_pool
                )

                # Restore test rows to baseline after routing update
                mask_table[Ntr:] = torch.from_numpy(baseline_mask[Ntr:]).to(mask_table.device)
                test_bits = MaskBits.from_bool_matrix(baseline_mask[Ntr:])
                mask_bits.bits[Ntr:] = test_bits.bits

        # Frozen routing (Baseline B): initialize once and never update
        # - args.algo == route_frozen or baseline_relu_frozen
        # Nothing to do here; we already initialized masks after warmup and do not update.

        # Baseline A: fixed random routing (no updates)
        # Nothing to do; mask_table stays fixed once created.

        # Train 1 epoch (weights)
        tr_metrics = train_epoch(model, train_loader, device, opt)

        # Eval
        if ep % args.eval_every == 0 or ep == args.epochs:
            te = eval_model(model, test_loader, device)
            tr_eval = eval_model(model, train_eval_loader, device)
        else:
            te = {"loss": float("nan"), "acc": float("nan")}
            tr_eval = tr_metrics

        row = [
            ep,
            tr_eval["loss"], tr_eval["acc"],
            te["loss"], te["acc"],
            route_info["J"], route_info["cka"], route_info["eigenmass"], route_info["block"],
            route_info["acceptance_rate"], route_info["overlap"], route_info["time_sec"]
        ]
        with open(trace_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

        print(
            f"[epoch {ep:3d}] train acc {tr_eval['acc']:.4f} test acc {te['acc']:.4f} "
            f"| J {route_info['J']:.4f} overlap {route_info['overlap']:.3f}"
        )

        results["epochs"].append({
            "epoch": ep,
            "train": tr_eval,
            "test": te,
            "route": route_info
        })

        # checkpoint
        if ep % max(1, args.eval_every) == 0 or ep == args.epochs:
            ckpt = {
                "state_dict": model.state_dict(),
                "mask_table": (mask_table.detach().cpu() if mask_table is not None else None),
                "mask_bits": (mask_bits.bits if mask_bits is not None else None),
                "config": vars(args),
                "results": results
            }
            torch.save(ckpt, os.path.join(args.outdir, "ckpt.pt"))

    # final json
    with open(os.path.join(args.outdir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Wrote:", trace_path, "and results.json")


if __name__ == "__main__":
    main()
