# bundle_svhn_causal.py
import os, json, math, random, argparse, time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# -------------------------
# utils
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def to_cpu_numpy_bool(x: torch.Tensor) -> np.ndarray:
    return x.detach().to("cpu").numpy().astype(np.uint8)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

# -------------------------
# dataset wrapper to expose indices
# -------------------------
class IndexedDataset(Dataset):
    def __init__(self, base: Dataset):
        self.base = base
    def __len__(self):
        return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]
        return x, y, idx

def get_svhn_flat(root: str):
    mean = (0.4377, 0.4438, 0.4728)
    std  = (0.1980, 0.2010, 0.1970)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.Lambda(lambda x: x.view(-1)),
    ])
    train = datasets.SVHN(root=root, split="train", download=True, transform=tf)
    test  = datasets.SVHN(root=root, split="test", download=True, transform=tf)
    in_dim = 32*32*3
    num_classes = 10
    return train, test, in_dim, num_classes

# -------------------------
# model
# -------------------------
class MLP(nn.Module):
    """
    depth = number of hidden layers
    """
    def __init__(self, in_dim: int, width: int, depth: int, num_classes: int):
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.depth = depth
        self.num_classes = num_classes

        mods = []
        d = in_dim
        for _ in range(depth):
            mods.append(nn.Linear(d, width))
            mods.append(nn.ReLU(inplace=False))
            d = width
        mods.append(nn.Linear(d, num_classes))
        self.net = nn.ModuleList(mods)

    @staticmethod
    def permute_within_active(h: torch.Tensor, mode: str = "plain", bins: int = 8) -> torch.Tensor:
        """
        h is post-ReLU >=0, shape [B,D]
        Preserve per-sample:
          - support size (#nonzeros)
          - multiset of positive values
        Destroy neuron identity / co-activation.
        """
        out = h.clone()
        B, D = h.shape
        for b in range(B):
            hb = h[b]
            idx = (hb > 0).nonzero(as_tuple=False).flatten()
            k = idx.numel()
            if k <= 1:
                continue
            vals = hb[idx]
            if mode == "plain":
                perm = torch.randperm(k, device=h.device)
                out[b, idx] = vals[perm]
            elif mode == "binned":
                nb = min(bins, max(1, k // 8))
                if nb <= 1:
                    perm = torch.randperm(k, device=h.device)
                    out[b, idx] = vals[perm]
                    continue
                q = torch.linspace(0, 1, nb + 1, device=h.device)
                edges = torch.quantile(vals, q)
                edges = edges + 1e-12 * torch.arange(edges.numel(), device=h.device)
                bin_ids = torch.bucketize(vals, edges[1:-1], right=False)
                new_vals = vals.clone()
                for bi in range(nb):
                    sel = (bin_ids == bi).nonzero(as_tuple=False).flatten()
                    if sel.numel() <= 1:
                        continue
                    perm = sel[torch.randperm(sel.numel(), device=h.device)]
                    new_vals[sel] = vals[perm]
                out[b, idx] = new_vals
            else:
                raise ValueError(f"unknown permute mode {mode}")
        return out

    @staticmethod
    def reassign_to_target_active(h: torch.Tensor, target_mask: torch.Tensor, rng: Optional[torch.Generator]=None) -> torch.Tensor:
        """
        h: post-ReLU >=0 [B,D]
        target_mask: {0,1} [B,D], with SAME row-sums as (h>0) row-sums if you want exact gating-amount preservation.
        Operation:
          - extract positive values from h (current)
          - place them into positions where target_mask==1 (per sample), zeros elsewhere
        Preserves per-sample:
          - number of nonzeros (if row sums match)
          - multiset of positive values
        Achieves exactly target active set -> degree-preserving gate rewiring becomes sign-consistent.
        """
        B, D = h.shape
        out = torch.zeros_like(h)
        for b in range(B):
            vals = h[b][h[b] > 0]
            tgt = (target_mask[b] > 0).nonzero(as_tuple=False).flatten()
            k = vals.numel()
            if k == 0:
                continue
            if tgt.numel() != k:
                # If this happens, your "preserve gating amount exactly" assumption is violated for this batch.
                # For waterproof science, we raise by default; you can relax with --allow_mismatch.
                raise RuntimeError(f"row-sum mismatch in reassign: k={k} tgt={tgt.numel()}")
            if rng is None:
                perm = torch.randperm(k, device=h.device)
            else:
                perm = torch.randperm(k, generator=rng, device=h.device)
            out[b, tgt] = vals[perm]
        return out

    def forward(
        self,
        x: torch.Tensor,
        return_acts: bool=False,
        # permutation intervention
        permute_layers: Optional[List[int]]=None,  # 1-indexed hidden layer ids
        permute_mode: str="plain",
        permute_bins: int=8,
        # degree-preserving rewiring intervention (sign-consistent)
        rewire_layer: Optional[int]=None,          # 1-indexed
        rewire_masks: Optional[torch.Tensor]=None, # [N_total, width] uint8/bool on CPU or GPU; indexed by sample ids
        sample_ids: Optional[torch.Tensor]=None,   # [B] global ids aligned with rewire_masks rows
        rewire_rng: Optional[torch.Generator]=None,
        allow_mismatch: bool=False,
    ):
        if permute_layers is None:
            permute_layers = []

        acts = []
        h = x
        relu_count = 0
        for layer in self.net:
            if isinstance(layer, nn.ReLU):
                relu_count += 1
                h = layer(h)  # post-ReLU, >=0

                # degree-preserving rewiring: replace active set by rewire mask for this layer (sign-consistent)
                if rewire_layer is not None and relu_count == rewire_layer:
                    if rewire_masks is None or sample_ids is None:
                        raise ValueError("rewire_layer set but rewire_masks/sample_ids missing")
                    mask = rewire_masks[sample_ids].to(h.device)  # [B,width]
                    try:
                        h = self.reassign_to_target_active(h, mask, rng=rewire_rng)
                    except RuntimeError as e:
                        if allow_mismatch:
                            # fallback: keep as-is (or you could implement top-k placement)
                            pass
                        else:
                            raise

                # permutation intervention
                if relu_count in permute_layers:
                    h = self.permute_within_active(h, mode=permute_mode, bins=permute_bins)

                if return_acts:
                    acts.append(h.detach())
            else:
                h = layer(h)

        if return_acts:
            return h, acts
        return h

# -------------------------
# training / eval
# -------------------------
@torch.no_grad()
def eval_acc_loss(model: MLP, loader: DataLoader, device: torch.device, **fw_kwargs) -> Dict[str,float]:
    model.eval()
    total = 0
    corr = 0
    loss_sum = 0.0
    for x, y, idx in loader:
        x, y = x.to(device), y.to(device)
        idx = idx.to(device)
        logits = model(x, sample_ids=idx, **fw_kwargs)
        loss = F.cross_entropy(logits, y, reduction="sum")
        pred = logits.argmax(dim=1)
        corr += (pred == y).sum().item()
        total += y.numel()
        loss_sum += loss.item()
    return {"acc": corr/total, "loss": loss_sum/total}

def train_baseline(model: MLP, train_loader: DataLoader, test_loader: DataLoader,
                   device: torch.device, epochs: int, lr: float, wd: float):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best = {"acc": -1, "state": None}
    for ep in range(1, epochs+1):
        model.train()
        for x, y, idx in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
        if ep in [1,5,10] or ep % 10 == 0 or ep == epochs:
            tr = eval_acc_loss(model, train_loader, device)
            te = eval_acc_loss(model, test_loader, device)
            print(f"[baseline ep {ep:03d}] train {tr['acc']:.4f} test {te['acc']:.4f}")
            if te["acc"] > best["acc"]:
                best["acc"] = te["acc"]
                best["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model

def set_trainable(model: nn.Module, which: str):
    """
    which: 'head' | 'last2' | 'full'
    For MLP net structure: [Lin,ReLU, Lin,ReLU, ..., Lin_out]
    head = only last Linear
    last2 = last hidden Linear + last Linear_out
    """
    for p in model.parameters():
        p.requires_grad = False

    # collect linear layers in order
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    if which == "head":
        for p in linears[-1].parameters():
            p.requires_grad = True
    elif which == "last2":
        for p in linears[-2].parameters():
            p.requires_grad = True
        for p in linears[-1].parameters():
            p.requires_grad = True
    elif which == "full":
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError(which)

def refit_under_intervention(model: MLP, train_loader: DataLoader, test_loader: DataLoader,
                            device: torch.device, which: str, epochs: int, lr: float, wd: float,
                            **fw_kwargs):
    set_trainable(model, which)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    for ep in range(1, epochs+1):
        model.train()
        for x, y, idx in train_loader:
            x, y = x.to(device), y.to(device)
            idx = idx.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x, sample_ids=idx, **fw_kwargs)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
        if ep in [1,5,10] or ep == epochs:
            tr = eval_acc_loss(model, train_loader, device, **fw_kwargs)
            te = eval_acc_loss(model, test_loader, device, **fw_kwargs)
            print(f"[refit {which} ep {ep:03d}] train {tr['acc']:.4f} test {te['acc']:.4f}")
    return model

# -------------------------
# gate metrics
# -------------------------
def center_kernel(K: torch.Tensor) -> torch.Tensor:
    n = K.shape[0]
    one = torch.ones((n,1), device=K.device, dtype=K.dtype)
    H = torch.eye(n, device=K.device, dtype=K.dtype) - (one @ one.t())/n
    return H @ K @ H

def cka(K1: torch.Tensor, K2: torch.Tensor, eps=1e-12) -> float:
    K1c = center_kernel(K1)
    K2c = center_kernel(K2)
    num = (K1c * K2c).sum()
    den = torch.sqrt((K1c*K1c).sum() * (K2c*K2c).sum() + eps)
    return (num/den).item()

def class_subspace_eigenmass(K: torch.Tensor, y: torch.Tensor, eps=1e-12) -> float:
    y = y.long()
    n = y.numel()
    C = int(y.max().item()) + 1
    U = torch.zeros((n,C), device=K.device, dtype=K.dtype)
    U[torch.arange(n, device=K.device), y] = 1.0
    U = U - U.mean(dim=0, keepdim=True)
    G = U.t() @ U + 1e-6 * torch.eye(C, device=K.device, dtype=K.dtype)  # regularize for empty classes
    # solve G @ X = U.t() (more stable than explicit inv); P = U @ G^{-1} @ U.t()
    try:
        P = U @ torch.linalg.solve(G, U.t())
    except (torch.linalg.LinAlgError, RuntimeError):
        P = U @ torch.linalg.pinv(G) @ U.t()  # fallback for singular G
    num = torch.trace(P @ K @ P).item()
    den = torch.trace(K).item() + eps
    return num/den

@torch.no_grad()
def collect_subset_acts(model: MLP, loader: DataLoader, device: torch.device,
                        n: int, **fw_kwargs) -> Tuple[List[torch.Tensor], torch.Tensor]:
    model.eval()
    acts_accum = None
    y_accum = []
    got = 0
    for x, y, idx in loader:
        x, y, idx = x.to(device), y.to(device), idx.to(device)
        logits, acts = model(x, return_acts=True, sample_ids=idx, **fw_kwargs)
        take = min(x.shape[0], n - got)
        if take <= 0:
            break
        y_accum.append(y[:take].detach())
        if acts_accum is None:
            acts_accum = [a[:take].detach() for a in acts]
        else:
            for li in range(len(acts)):
                acts_accum[li] = torch.cat([acts_accum[li], acts[li][:take].detach()], dim=0)
        got += take
        if got >= n:
            break
    return acts_accum, torch.cat(y_accum, dim=0)

@torch.no_grad()
def deep_gate_metrics(model: MLP, loader: DataLoader, device: torch.device,
                      subset: int, deep_layer: int, **fw_kwargs) -> Dict[str,float]:
    acts, y = collect_subset_acts(model, loader, device, subset, **fw_kwargs)
    # deep_layer is 1-indexed
    h = acts[deep_layer-1]
    G = (h > 0).float()
    K = G @ G.t()
    yv = y.view(-1)
    K_label = (yv[:,None] == yv[None,:]).float()
    return {
        "deep_cka": cka(K, K_label),
        "deep_eigenmass": class_subspace_eigenmass(K, yv),
    }

# -------------------------
# Degree-preserving rewiring (double-edge swaps on bipartite adjacency)
# -------------------------
def double_edge_swaps_degree_preserving(G: np.ndarray, target_accepted: int, max_tries: int, seed: int) -> Tuple[np.ndarray, Dict]:
    """
    G: uint8 array shape [N,d], entries 0/1
    preserves row sums and column sums exactly.
    """
    rng = np.random.default_rng(seed)
    N, d = G.shape
    G = G.copy()

    # cache active indices per row (variable length arrays)
    row_idx = [np.flatnonzero(G[i]) for i in range(N)]

    accepted = 0
    attempts = 0
    t0 = time.time()

    rows = np.arange(N)

    while accepted < target_accepted:
        attempts += 1
        i1, i2 = rng.choice(rows, size=2, replace=False)
        r1 = row_idx[i1]
        r2 = row_idx[i2]
        if r1.size == 0 or r2.size == 0:
            continue
        j1 = r1[rng.integers(0, r1.size)]
        j2 = r2[rng.integers(0, r2.size)]
        if j1 == j2:
            continue

        # require new edges absent
        if G[i1, j2] == 1 or G[i2, j1] == 1:
            continue

        # swap
        G[i1, j1] = 0; G[i2, j2] = 0
        G[i1, j2] = 1; G[i2, j1] = 1

        # update cached row lists (replace)
        r1 = r1.copy()
        r2 = r2.copy()
        r1[r1 == j1] = j2
        r2[r2 == j2] = j1
        row_idx[i1] = r1
        row_idx[i2] = r2

        accepted += 1
        if attempts > target_accepted * max_tries:
            break

    stats = {
        "accepted": int(accepted),
        "attempts": int(attempts),
        "accept_rate": float(accepted / max(1, attempts)),
        "seconds": float(time.time() - t0),
    }
    return G, stats

@torch.no_grad()
def compute_gate_matrix_for_layer(model: MLP, loader: DataLoader, device: torch.device, layer_id: int, N_total: int, width: int) -> np.ndarray:
    """
    Compute G[i,j]=1 if unit j active (post-ReLU>0) for sample i at hidden layer layer_id.
    Needs loader to yield (x,y,idx) with idx in [0,N_total).
    """
    G = np.zeros((N_total, width), dtype=np.uint8)
    model.eval()
    for x, y, idx in loader:
        x = x.to(device)
        idx = idx.to(device)
        _, acts = model(x, return_acts=True, sample_ids=idx)
        h = acts[layer_id-1]  # [B,width]
        g = (h > 0).to(torch.uint8).detach().cpu().numpy()
        ii = idx.detach().cpu().numpy()
        G[ii] = g
    return G

def plot_curve(outdir: str, title: str, xs: List[str], acc: List[float], cka_v: List[float], eig: List[float]):
    ensure_dir(outdir)
    plt.figure()
    plt.plot(range(len(xs)), acc, marker="o")
    plt.xticks(range(len(xs)), xs, rotation=25, ha="right")
    plt.ylabel("test accuracy")
    plt.title(title + " — accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title}_acc.png"), dpi=160)
    plt.close()

    plt.figure()
    plt.plot(range(len(xs)), cka_v, marker="o")
    plt.xticks(range(len(xs)), xs, rotation=25, ha="right")
    plt.ylabel("deep gate CKA(label)")
    plt.title(title + " — deep CKA")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title}_cka.png"), dpi=160)
    plt.close()

    plt.figure()
    plt.plot(range(len(xs)), eig, marker="o")
    plt.xticks(range(len(xs)), xs, rotation=25, ha="right")
    plt.ylabel("deep class-subspace eigenmass")
    plt.title(title + " — deep eigenmass")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title}_eigenmass.png"), dpi=160)
    plt.close()

# -------------------------
# Experiment suite
# -------------------------
@dataclass
class Config:
    root: str = "./data"
    outdir: str = "./out_bundle_svhn"
    device: str = "cuda"
    seed: int = 0

    width: int = 512
    depth: int = 4
    batch_size: int = 256

    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4

    metrics_subset: int = 2000
    deep_layer: int = 4

    # permutation curve
    permute_mode: str = "plain"
    permute_bins: int = 8

    # degree-preserving rewiring
    do_rewire: bool = True
    rewire_layer: int = 4
    swaps_per_row: float = 8.0
    max_tries_per_swap: int = 50

    # trainability control
    do_refit: bool = True
    refit_epochs: int = 10
    refit_lr: float = 1e-3
    refit_weight_decay: float = 1e-4

    # strictness
    allow_mismatch: bool = False  # for rewired reassign; keep False for "waterproof"

def _bool_arg():
    """Parse --flag true/false. Use const for --flag (no value) = toggle."""
    def parse(x):
        return str(x).lower() in ("true", "1", "yes")
    return parse

def main():
    p = argparse.ArgumentParser()
    for k,v in asdict(Config()).items():
        if isinstance(v, bool):
            p.add_argument(f"--{k}", type=_bool_arg(), default=v, nargs="?", const=not v)
        else:
            p.add_argument(f"--{k}", type=type(v), default=v)
    args = p.parse_args()
    cfg = Config(**vars(args))

    ensure_dir(cfg.outdir)
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    train_base, test_base, in_dim, num_classes = get_svhn_flat(cfg.root)
    train_ds = IndexedDataset(train_base)
    test_ds  = IndexedDataset(test_base)

    # Build a concatenated index space [0..Ntrain+Ntest)
    Ntrain = len(train_ds)
    Ntest  = len(test_ds)
    Ntot   = Ntrain + Ntest

    # Remap test indices to global range by wrapping
    class ShiftIndex(Dataset):
        def __init__(self, base: IndexedDataset, shift: int):
            self.base = base
            self.shift = shift
        def __len__(self):
            return len(self.base)
        def __getitem__(self, i):
            x,y,idx = self.base[i]
            return x,y,idx + self.shift

    train_glob = train_ds
    test_glob  = ShiftIndex(test_ds, Ntrain)

    train_loader = DataLoader(train_glob, batch_size=cfg.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_glob,  batch_size=cfg.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # A "full pass" loader without shuffle for gate capture
    train_loader_noshuf = DataLoader(train_glob, batch_size=cfg.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader_noshuf  = DataLoader(test_glob,  batch_size=cfg.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = MLP(in_dim, cfg.width, cfg.depth, num_classes).to(device)
    print(f"Training baseline SVHN(flat) MLP width={cfg.width} depth={cfg.depth} on {device} ...")
    model = train_baseline(model, train_loader, test_loader, device, cfg.epochs, cfg.lr, cfg.weight_decay)

    baseline = {
        "train": eval_acc_loss(model, train_loader, device),
        "test":  eval_acc_loss(model, test_loader, device),
        "deep_metrics": deep_gate_metrics(model, train_loader_noshuf, device, cfg.metrics_subset, cfg.deep_layer),
    }
    print("Baseline:", baseline)

    # -------------------------
    # 1) Layerwise permutation sensitivity curve
    # -------------------------
    conds = [
        ("baseline", []),
        ("perm_L1", [1]),
        ("perm_L2", [2]),
        ("perm_L3", [3]),
        ("perm_L4", [4]),
        ("perm_L3L4", [3,4]),
        ("perm_all", [1,2,3,4]),
    ]

    perm_results = []
    for name, layers in conds:
        fw = dict(
            permute_layers=layers,
            permute_mode=cfg.permute_mode,
            permute_bins=cfg.permute_bins,
        )
        te = eval_acc_loss(model, test_loader, device, **fw)
        dm = deep_gate_metrics(model, train_loader_noshuf, device, cfg.metrics_subset, cfg.deep_layer, **fw)
        perm_results.append({"name": name, "permute_layers": layers, "test": te, **dm})
        print(f"[perm {name}] test_acc={te['acc']:.4f} deep_cka={dm['deep_cka']:.4f} deep_eigenmass={dm['deep_eigenmass']:.4f}")

    # plot
    xs = [r["name"] for r in perm_results]
    acc = [r["test"]["acc"] for r in perm_results]
    cka_v = [r["deep_cka"] for r in perm_results]
    eig = [r["deep_eigenmass"] for r in perm_results]
    plot_curve(cfg.outdir, "perm_curve", xs, acc, cka_v, eig)

    # correlation summary
    def pearson(a,b):
        a = np.asarray(a); b = np.asarray(b)
        a = a - a.mean(); b = b - b.mean()
        return float((a*b).sum() / (np.sqrt((a*a).sum())*np.sqrt((b*b).sum()) + 1e-12))
    perm_corr = {
        "corr_acc_vs_deep_cka": pearson(acc, cka_v),
        "corr_acc_vs_deep_eigenmass": pearson(acc, eig),
    }

    # -------------------------
    # 2) Degree-preserving gate rewiring at a chosen layer (sign-consistent)
    # -------------------------
    rewire_block = None
    if cfg.do_rewire:
        print(f"\nComputing gate matrix G for layer {cfg.rewire_layer} on concatenated train+test ...")
        # compute G over Ntot by running both loaders into the same array
        G_train = compute_gate_matrix_for_layer(model, train_loader_noshuf, device, cfg.rewire_layer, Ntrain, cfg.width)
        G_test  = compute_gate_matrix_for_layer(model, test_loader_noshuf,  device, cfg.rewire_layer, Ntest,  cfg.width)
        G = np.zeros((Ntot, cfg.width), dtype=np.uint8)
        G[:Ntrain] = G_train
        G[Ntrain:] = G_test

        # degree checks (before)
        row_deg0 = G.sum(axis=1)
        col_deg0 = G.sum(axis=0)

        target_accepted = int(cfg.swaps_per_row * Ntot / 2)  # ~swaps_per_row trades per row
        print(f"Rewiring via double-edge swaps: target_accepted={target_accepted} (swaps_per_row={cfg.swaps_per_row})")
        G_tilde, stats = double_edge_swaps_degree_preserving(
            G, target_accepted=target_accepted, max_tries=cfg.max_tries_per_swap, seed=cfg.seed + 1234
        )

        # degree checks (after)
        row_deg1 = G_tilde.sum(axis=1)
        col_deg1 = G_tilde.sum(axis=0)
        deg_ok = {
            "max_row_deg_diff": int(np.max(np.abs(row_deg1 - row_deg0))),
            "max_col_deg_diff": int(np.max(np.abs(col_deg1 - col_deg0))),
        }
        print("Degree preservation check:", deg_ok, "swap stats:", stats)

        # convert masks to torch for fast indexing by sample_id
        rewire_masks = torch.from_numpy(G_tilde.astype(np.uint8))  # [Ntot,width], CPU

        # strict invariant check on a single fixed batch (same batch!)
        xb, yb, ib = next(iter(train_loader_noshuf))
        xb = xb.to(device); ib = ib.to(device)
        _, acts0 = model(xb, return_acts=True, sample_ids=ib)
        h0 = acts0[cfg.rewire_layer-1]
        k0 = (h0 > 0).sum(dim=1)
        fw_rewire = dict(
            rewire_layer=cfg.rewire_layer,
            rewire_masks=rewire_masks,
            allow_mismatch=cfg.allow_mismatch,
        )
        _, acts1 = model(xb, return_acts=True, sample_ids=ib, **fw_rewire)
        h1 = acts1[cfg.rewire_layer-1]
        k1 = (h1 > 0).sum(dim=1)
        invariant = {"max_row_active_count_diff_on_fixed_batch": int((k0-k1).abs().max().item())}
        print("Rewire sign-consistent invariant check:", invariant)

        # evaluate
        te_rewire = eval_acc_loss(model, test_loader, device, **fw_rewire, rewire_masks=rewire_masks)
        dm_rewire = deep_gate_metrics(model, train_loader_noshuf, device, cfg.metrics_subset, cfg.deep_layer,
                                      **fw_rewire, rewire_masks=rewire_masks)
        print(f"[rewire L{cfg.rewire_layer}] test_acc={te_rewire['acc']:.4f} deep_cka={dm_rewire['deep_cka']:.4f} deep_eigenmass={dm_rewire['deep_eigenmass']:.4f}")

        rewire_block = {
            "swap_stats": stats,
            "degree_preservation": deg_ok,
            "invariant_check": invariant,
            "test": te_rewire,
            **dm_rewire,
        }

        # -------------------------
        # 3) Trainability controls under rewired routing
        # -------------------------
        refit_block = None
        if cfg.do_refit:
            refit_block = {}
            for which in ["head", "last2", "full"]:
                # IMPORTANT: for "waterproof" degree-preserving invariants, the truly clean control is refitting only
                # layers AFTER the rewired layer (head/last2 when rewire_layer is deep). We still allow full for completeness.
                model_refit = MLP(in_dim, cfg.width, cfg.depth, num_classes).to(device)
                model_refit.load_state_dict(model.state_dict())  # start from baseline trained weights

                print(f"\n[refit under rewired routing] which={which}")
                model_refit = refit_under_intervention(
                    model_refit, train_loader, test_loader, device,
                    which=which, epochs=cfg.refit_epochs, lr=cfg.refit_lr, wd=cfg.refit_weight_decay,
                    rewire_layer=cfg.rewire_layer, rewire_masks=rewire_masks, allow_mismatch=cfg.allow_mismatch
                )
                tr = eval_acc_loss(model_refit, train_loader, device, rewire_layer=cfg.rewire_layer, rewire_masks=rewire_masks, allow_mismatch=cfg.allow_mismatch)
                te = eval_acc_loss(model_refit, test_loader, device,  rewire_layer=cfg.rewire_layer, rewire_masks=rewire_masks, allow_mismatch=cfg.allow_mismatch)
                dm = deep_gate_metrics(model_refit, train_loader_noshuf, device, cfg.metrics_subset, cfg.deep_layer,
                                       rewire_layer=cfg.rewire_layer, rewire_masks=rewire_masks, allow_mismatch=cfg.allow_mismatch)
                refit_block[which] = {"train": tr, "test": te, **dm}
                print(f"[refit {which}] train_acc={tr['acc']:.4f} test_acc={te['acc']:.4f} deep_cka={dm['deep_cka']:.4f} deep_eigenmass={dm['deep_eigenmass']:.4f}")

            rewire_block["refit"] = refit_block

    # -------------------------
    # save + plots
    # -------------------------
    out = {
        "config": asdict(cfg),
        "baseline": baseline,
        "perm_curve": perm_results,
        "perm_curve_correlations": perm_corr,
        "rewire": rewire_block,
        "notes": {
            "perm_curve": "permutes positive post-ReLU activations within the active set at chosen layers (sign-consistent; preserves gating amount exactly per sample).",
            "degree_preserving_rewire": "rewires gate matrix at one layer with exact row/col degree preservation, then sign-consistently reassigns positive activations onto the rewired active set.",
            "trainability_control": "refit under the intervention to distinguish 'routing killed generalization' from 'weights mismatched'.",
        }
    }
    with open(os.path.join(cfg.outdir, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\nSaved summary:", os.path.join(cfg.outdir, "summary.json"))
    print("Saved plots:", os.path.join(cfg.outdir, "perm_curve_acc.png"), "...")

if __name__ == "__main__":
    main()
