#!/usr/bin/env python3
"""
SVHN: Frozen Random CONV "Full Network" Features + Unsupervised Q-Bundling + Iterative Readout Training

You asked for:
- Train Q on the full frozen network (pre-last-layer) WITHOUT any train-label signal (unsupervised bundling).
- Then iteratively: train readout layer (supervised), then Q on features (unsupervised), repeat.

This script does exactly that.

Model:
  Frozen trunk: random conv net with 3 blocks. We extract pooled features from *each* block and concatenate:
      phi(x) = [gap(h1), gap(h2), gap(h3)]  in R^D

  Router/templates/head:
    p_theta(b|x) = softmax(router(stopgrad(phi(x))) / tau)
    M_b = sigmoid(template_logits[b])   (optionally STE top-k for exact degree control)
    mask_eff(x) = sum_b p(b|x) M_b  = p(x) @ M
    phi~(x) = phi(x) ⊙ mask_eff(x)
    logits = head(phi~(x))

Training loop (outer iterations):
  For outer in 1..OUTER_ITERS:
    1) Q phase (UNSUPERVISED): update router + templates only, head frozen.
       Uses two augmented views (x1,x2), but NO labels used in Q terms.
    2) Head phase (SUPERVISED): update head only, router/templates frozen.
       Uses labels, standard CE, on routed features phi~(x).

Unsupervised Q objective (maximize "bundling" + invariance, avoid collapse):
  We MINIMIZE:
    L_Q = λ_cons * KLsym(p1, p2)
        + λ_mi   * ( α H(Z|X) - β H(Z) )               # MI routing => confident but balanced
        + λ_comp * (- compactness)                     # soft k-means in feature space
        + λ_sep  * (mean offdiag cosine among means)^2  # cluster separation
        + λ_div  * (mean offdiag cosine among templates)^2
        + λ_mass * (mean(M_b) - s0)^2                   # template mass control
        + λ_col  * Var_u                               # column-uniform usage penalty

Compactness:
  g = normalize(phi~) (masked features)
  m_b = normalize( sum_i p_i,b g_i / sum_i p_i,b )
  compactness = mean_i sum_b p_i,b <g_i, m_b>

Baseline:
  We also train a baseline linear probe on the SAME frozen phi(x) (no routing) for comparison.

Run:
  python svhn_unsup_q_iter.py --epochs-head 2 --epochs-q 2 --outer-iters 10

Tip:
  If router collapses, increase beta-mi and/or lambda-mi.
"""

import argparse
import math
import random
from dataclasses import dataclass
from typing import Tuple, Dict, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T


# ----------------------------
# Utils
# ----------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def acc_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == y).float().mean().item()


def entropy(p: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    return -(p * (p.clamp_min(eps)).log()).sum(dim=-1)


def sym_kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    kl_pq = (p * ((p.clamp_min(eps) / q.clamp_min(eps)).log())).sum(dim=-1)
    kl_qp = (q * ((q.clamp_min(eps) / p.clamp_min(eps)).log())).sum(dim=-1)
    return 0.5 * (kl_pq + kl_qp)


def cosine_matrix(X: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    Xn = X / (X.norm(dim=1, keepdim=True) + eps)
    return Xn @ Xn.T


def normalize_rows(X: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return X / (X.norm(dim=1, keepdim=True) + eps)


# ----------------------------
# Data: two-view dataset
# ----------------------------
class TwoViewSVHN(Dataset):
    """Returns (x1_aug, x2_aug, x_clean, y)."""
    def __init__(self, base: Dataset, t1, t2, t_clean):
        self.base = base
        self.t1 = t1
        self.t2 = t2
        self.tc = t_clean

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        return self.t1(x), self.t2(x), self.tc(x), int(y)


def make_loaders(data_dir: str, batch_size: int, eval_batch_size: int, workers: int) -> Tuple[DataLoader, DataLoader, DataLoader]:
    mean = (0.4377, 0.4438, 0.4728)
    std = (0.1980, 0.2010, 0.1970)
    normalize = T.Normalize(mean=mean, std=std)

    aug1 = T.Compose([
        T.RandomCrop(32, padding=4),
        T.ColorJitter(0.2, 0.2, 0.2, 0.05),
        T.ToTensor(),
        normalize,
    ])
    aug2 = T.Compose([
        T.RandomCrop(32, padding=4),
        T.ColorJitter(0.2, 0.2, 0.2, 0.05),
        T.ToTensor(),
        normalize,
    ])
    clean = T.Compose([T.ToTensor(), normalize])

    train_base = torchvision.datasets.SVHN(root=data_dir, split="train", download=True, transform=None)
    test_set = torchvision.datasets.SVHN(root=data_dir, split="test", download=True, transform=clean)
    train_set = TwoViewSVHN(train_base, aug1, aug2, clean)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=workers,
        pin_memory=True, drop_last=True, persistent_workers=(workers > 0)
    )
    train_eval_loader = DataLoader(
        train_set, batch_size=eval_batch_size, shuffle=False, num_workers=workers,
        pin_memory=True, drop_last=False, persistent_workers=(workers > 0)
    )
    test_loader = DataLoader(
        test_set, batch_size=eval_batch_size, shuffle=False, num_workers=workers,
        pin_memory=True, drop_last=False, persistent_workers=(workers > 0)
    )
    return train_loader, train_eval_loader, test_loader


# ----------------------------
# Frozen random conv trunk (multi-layer features)
# ----------------------------
class FrozenRandomConvTrunk(nn.Module):
    """
    Random CNN trunk (frozen). Returns pooled features from all blocks:
      h1: [B,c1,H,W] -> gap -> [B,c1]
      h2: [B,c2,H,W] -> gap -> [B,c2]
      h3: [B,c3,H,W] -> gap -> [B,c3]
    Concatenate => phi in R^(c1+c2+c3).
    """
    def __init__(self, c1: int, c2: int, c3: int, ksize: int = 3):
        super().__init__()
        pad = ksize // 2

        self.conv1 = nn.Conv2d(3, c1, kernel_size=ksize, padding=pad, bias=True)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=ksize, padding=pad, bias=True)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=ksize, padding=pad, bias=True)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self._init_random()
        for p in self.parameters():
            p.requires_grad_(False)

    def _init_random(self):
        for m in [self.conv1, self.conv2, self.conv3]:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.normal_(m.bias, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)  # 32->16
        h1 = x

        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)  # 16->8
        h2 = x

        x = F.relu(self.conv3(x))
        h3 = x

        f1 = self.pool(h1).flatten(1)
        f2 = self.pool(h2).flatten(1)
        f3 = self.pool(h3).flatten(1)

        phi = torch.cat([f1, f2, f3], dim=1)
        return phi, [f1, f2, f3]


# ----------------------------
# Router + Templates + Head
# ----------------------------
class RouterMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, k: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, k)
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


def ste_topk_mask(template_logits: torch.Tensor, k_feat: int) -> torch.Tensor:
    """
    template_logits: [k, D]
    Returns straight-through mask with EXACTLY k_feat ones per template in forward.
    Backprop uses sigmoid(template_logits).
    """
    k, D = template_logits.shape
    idx = torch.topk(template_logits, k=k_feat, dim=1, largest=True, sorted=False).indices
    hard = torch.zeros_like(template_logits)
    hard.scatter_(1, idx, 1.0)
    soft = torch.sigmoid(template_logits)
    return (hard + (soft - soft.detach())).clamp(0.0, 1.0)


class RoutedProbe(nn.Module):
    def __init__(self, trunk: FrozenRandomConvTrunk, D: int, k_templates: int, router_hidden: int, num_classes: int):
        super().__init__()
        self.trunk = trunk
        self.D = D
        self.k = k_templates

        self.router = RouterMLP(D, router_hidden, k_templates)
        self.template_logits = nn.Parameter(torch.full((k_templates, D), 2.0))
        self.head = nn.Linear(D, num_classes)

    def templates(self, use_ste: bool, k_feat: int) -> torch.Tensor:
        if use_ste and k_feat > 0:
            return ste_topk_mask(self.template_logits, k_feat=k_feat)
        return torch.sigmoid(self.template_logits)

    def route(self, phi: torch.Tensor, tau: float) -> torch.Tensor:
        # Router consumes stopgrad(phi)
        logits = self.router(phi.detach())
        return F.softmax(logits / max(tau, 1e-6), dim=-1)  # [B,k]

    def forward(self, x: torch.Tensor, tau: float, use_ste: bool, k_feat: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        with torch.no_grad():
            phi, _ = self.trunk(x)  # frozen
        p = self.route(phi, tau=tau)  # [B,k]
        M = self.templates(use_ste=use_ste, k_feat=k_feat)  # [k,D]
        mask_eff = p @ M  # [B,D]
        phi_tilde = phi * mask_eff
        logits = self.head(phi_tilde)
        aux = {"phi": phi, "p": p, "M": M, "mask_eff": mask_eff, "phi_tilde": phi_tilde}
        return logits, aux


class BaselineProbe(nn.Module):
    def __init__(self, trunk: FrozenRandomConvTrunk, D: int, num_classes: int):
        super().__init__()
        self.trunk = trunk
        self.head = nn.Linear(D, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            phi, _ = self.trunk(x)
        return self.head(phi)


# ----------------------------
# Unsupervised Q loss
# ----------------------------
@dataclass
class QWeights:
    lam_cons: float
    lam_mi: float
    alpha_mi: float
    beta_mi: float
    lam_comp: float
    lam_sep: float
    lam_div: float
    lam_mass: float
    lam_col: float
    target_s0: float


def unsup_Q_loss(
    aux1: Dict[str, torch.Tensor],
    aux2: Dict[str, torch.Tensor],
    qw: QWeights,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    aux1/aux2 contain: p, M, phi_tilde, mask_eff
    No labels used.

    Returns:
      L_Q (to MINIMIZE)
      stats dict
    """
    p1, p2 = aux1["p"], aux2["p"]  # [B,k]
    M = aux1["M"]                  # [k,D]
    phi_t1, phi_t2 = aux1["phi_tilde"], aux2["phi_tilde"]  # [B,D]

    # 1) Consistency (routing invariance)
    l_cons = sym_kl(p1, p2).mean()

    # 2) MI routing: alpha H(Z|X) - beta H(Z)  (minimize => encourage low cond entropy + high marginal entropy)
    h_cond = 0.5 * (entropy(p1).mean() + entropy(p2).mean())
    pbar = 0.5 * (p1.mean(dim=0) + p2.mean(dim=0))  # [k]
    h_marg = entropy(pbar).mean()
    l_mi = qw.alpha_mi * h_cond - qw.beta_mi * h_marg

    # 3) Compactness in masked feature space: soft k-means with cosine similarity
    g1 = normalize_rows(phi_t1)
    g2 = normalize_rows(phi_t2)
    g = 0.5 * (g1 + g2)  # [B,D]

    # cluster means m_b = normalize( sum_i p_i,b g_i / sum_i p_i,b )
    # use pbar_batch = 0.5*(p1+p2) per sample
    p = 0.5 * (p1 + p2)  # [B,k]
    denom = p.sum(dim=0).clamp_min(1e-6)  # [k]
    means = (p.T @ g) / denom.unsqueeze(1)  # [k,D]
    means = normalize_rows(means)

    # compactness = E_i sum_b p_i,b <g_i, mean_b>
    sim = g @ means.T  # [B,k]
    compactness = (p * sim).sum(dim=1).mean()
    l_comp = -compactness  # minimize negative => maximize compactness

    # 4) Separation among cluster means
    C_means = cosine_matrix(means)
    off = C_means - torch.eye(C_means.size(0), device=C_means.device, dtype=C_means.dtype)
    l_sep = (off ** 2).mean()

    # 5) Template diversity (prevent redundant masks)
    C_temp = cosine_matrix(M)
    off_t = C_temp - torch.eye(C_temp.size(0), device=C_temp.device, dtype=C_temp.dtype)
    l_div = (off_t ** 2).mean()

    # 6) Template mass control
    mean_mass = M.mean(dim=1)
    l_mass = ((mean_mass - qw.target_s0) ** 2).mean()

    # 7) Column uniform usage: avoid using only a few features on average
    # use expected mask over batch: u = mean(mask_eff)
    u = 0.5 * (aux1["mask_eff"].mean(dim=0) + aux2["mask_eff"].mean(dim=0))  # [D]
    l_col = u.var(unbiased=False)

    L = (
        qw.lam_cons * l_cons
        + qw.lam_mi * l_mi
        + qw.lam_comp * l_comp
        + qw.lam_sep * l_sep
        + qw.lam_div * l_div
        + qw.lam_mass * l_mass
        + qw.lam_col * l_col
    )

    stats = {
        "cons": float(l_cons.item()),
        "mi": float(l_mi.item()),
        "h_cond": float(h_cond.item()),
        "h_marg": float(h_marg.item()),
        "compact": float(compactness.item()),
        "sep": float(l_sep.item()),
        "div": float(l_div.item()),
        "mass": float(l_mass.item()),
        "col": float(l_col.item()),
        "pbar_max": float(pbar.max().item()),
        "pbar_min": float(pbar.min().item()),
    }
    return L, stats


# ----------------------------
# Eval
# ----------------------------
def _unpack_batch(batch):
    # Support both (x1, x2, x_clean, y) and (x, y) batches.
    if isinstance(batch, (list, tuple)) and len(batch) == 4:
        return batch
    if isinstance(batch, (list, tuple)) and len(batch) == 2:
        x, y = batch
        return x, x, x, y
    raise ValueError(f"Unexpected batch format (len={len(batch) if hasattr(batch, '__len__') else 'n/a'})")


@torch.no_grad()
def eval_baseline(model: BaselineProbe, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for batch in loader:
        x1, x2, xclean, y = _unpack_batch(batch)
        x = xclean.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device)
        logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.numel()
    return correct / max(1, total)


@torch.no_grad()
def eval_routed(model: RoutedProbe, loader: DataLoader, device: torch.device, tau: float, use_ste: bool, k_feat: int) -> Tuple[float, Dict[str, float]]:
    model.eval()
    correct, total = 0, 0
    ent_sum = 0.0
    counts = torch.zeros(model.k, device=device)
    n_seen = 0

    for batch in loader:
        x1, x2, xclean, y = _unpack_batch(batch)
        x = xclean.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device)
        logits, aux = model(x, tau=tau, use_ste=use_ste, k_feat=k_feat)

        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.numel()

        p = aux["p"]
        ent_sum += entropy(p).sum().item()
        counts += p.sum(dim=0)
        n_seen += p.size(0)

    acc = correct / max(1, total)
    usage = (counts / max(1, n_seen)).detach().cpu().numpy()
    stats = {
        "mean_route_entropy_nats": ent_sum / max(1, n_seen),
        "templates_used_>1pct": float((usage > 0.01).sum()),
        "usage_max": float(usage.max()),
        "usage_min": float(usage.min()),
    }
    return acc, stats


# ----------------------------
# Training phases
# ----------------------------
def train_head_phase(
    model: RoutedProbe,
    loader: DataLoader,
    device: torch.device,
    opt_head: torch.optim.Optimizer,
    tau: float,
    use_ste: bool,
    k_feat: int,
    epochs: int,
) -> Dict[str, float]:
    # freeze router/templates, train head
    for p in model.router.parameters():
        p.requires_grad_(False)
    model.template_logits.requires_grad_(False)
    for p in model.head.parameters():
        p.requires_grad_(True)

    model.train()
    avg = {"loss": 0.0, "acc": 0.0}
    n = 0
    for _ in range(epochs):
        for x1, x2, xclean, y in loader:
            x = x1.to(device, non_blocking=True)   # one aug view is enough
            y = torch.as_tensor(y, device=device)

            opt_head.zero_grad(set_to_none=True)
            logits, _ = model(x, tau=tau, use_ste=use_ste, k_feat=k_feat)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt_head.step()

            avg["loss"] += float(loss.item())
            avg["acc"] += acc_from_logits(logits, y)
            n += 1

    avg["loss"] /= max(1, n)
    avg["acc"] /= max(1, n)
    return avg


def train_q_phase(
    model: RoutedProbe,
    loader: DataLoader,
    device: torch.device,
    opt_q: torch.optim.Optimizer,
    tau: float,
    use_ste: bool,
    k_feat: int,
    epochs: int,
    qw: QWeights,
) -> Dict[str, float]:
    # freeze head, train router/templates
    for p in model.router.parameters():
        p.requires_grad_(True)
    model.template_logits.requires_grad_(True)
    for p in model.head.parameters():
        p.requires_grad_(False)

    model.train()
    sums: Dict[str, float] = {}
    n = 0

    for _ in range(epochs):
        for x1, x2, xclean, y in loader:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            opt_q.zero_grad(set_to_none=True)
            _, aux1 = model(x1, tau=tau, use_ste=use_ste, k_feat=k_feat)
            _, aux2 = model(x2, tau=tau, use_ste=use_ste, k_feat=k_feat)

            Lq, st = unsup_Q_loss(aux1, aux2, qw=qw)
            Lq.backward()
            opt_q.step()

            # accumulate stats
            if not sums:
                for k in st:
                    sums[k] = 0.0
                sums["Lq"] = 0.0
            sums["Lq"] += float(Lq.item())
            for k, v in st.items():
                sums[k] += float(v)
            n += 1

    for k in list(sums.keys()):
        sums[k] /= max(1, n)
    return sums


# ----------------------------
# Main
# ----------------------------
def main(args):
    device = torch.device(args.device)
    set_seed(args.seed)

    train_loader, train_eval_loader, test_loader = make_loaders(
        args.data_dir, args.batch_size, args.eval_batch_size, args.workers
    )

    trunk = FrozenRandomConvTrunk(c1=args.c1, c2=args.c2, c3=args.c3, ksize=args.ksize).to(device)
    D = args.c1 + args.c2 + args.c3

    # Baseline probe (same trunk)
    baseline = BaselineProbe(trunk=trunk, D=D, num_classes=10).to(device)

    # Routed probe (same trunk)
    routed = RoutedProbe(trunk=trunk, D=D, k_templates=args.k, router_hidden=args.router_hidden, num_classes=10).to(device)

    # Optimizers
    opt_base = torch.optim.AdamW(baseline.head.parameters(), lr=args.lr_head, weight_decay=args.wd_head)

    opt_head = torch.optim.AdamW(routed.head.parameters(), lr=args.lr_head, weight_decay=args.wd_head)
    opt_q = torch.optim.AdamW(
        [
            {"params": routed.router.parameters(), "lr": args.lr_router, "weight_decay": args.wd_router},
            {"params": [routed.template_logits], "lr": args.lr_templates, "weight_decay": args.wd_templates},
        ]
    )

    qw = QWeights(
        lam_cons=args.lam_cons,
        lam_mi=args.lam_mi,
        alpha_mi=args.alpha_mi,
        beta_mi=args.beta_mi,
        lam_comp=args.lam_comp,
        lam_sep=args.lam_sep,
        lam_div=args.lam_div,
        lam_mass=args.lam_mass,
        lam_col=args.lam_col,
        target_s0=args.target_s0,
    )

    # Baseline: train for same total head epochs
    total_head_epochs = args.outer_iters * args.epochs_head
    if not args.skip_baseline:
        print("\n=== Baseline: linear probe on frozen full-trunk phi(x) ===")
        for epoch in range(1, total_head_epochs + 1):
            baseline.train()
            for x1, x2, xclean, y in train_loader:
                x = x1.to(device, non_blocking=True)
                y = torch.as_tensor(y, device=device)

                opt_base.zero_grad(set_to_none=True)
                logits = baseline(x)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                opt_base.step()

            tr_acc = eval_baseline(baseline, train_eval_loader, device)
            te_acc = eval_baseline(baseline, test_loader, device)
            print(f"[baseline] epoch {epoch:03d}/{total_head_epochs}  train_clean_acc={tr_acc:.4f}  test_acc={te_acc:.4f}")

    # Routed alternating training
    print("\n=== Routed alternating: (Q unsupervised) <-> (Head supervised) ===")
    for outer in range(1, args.outer_iters + 1):
        # tau schedule across outer loops
        # start high, decay toward tau_lo
        tau = max(args.tau_lo, args.tau_hi * (args.tau_decay ** (outer - 1)))

        use_ste = (outer >= args.ste_outer_start) and (args.k_feat > 0)

        print(f"\n--- OUTER {outer:02d}/{args.outer_iters} | tau={tau:.3f} | use_ste={int(use_ste)} ---")

        # 1) Q phase (unsupervised)
        q_stats = train_q_phase(
            routed, train_loader, device, opt_q,
            tau=tau, use_ste=use_ste, k_feat=args.k_feat,
            epochs=args.epochs_q, qw=qw
        )
        print(
            "[Q] "
            + " ".join([f"{k}={v:.4f}" for k, v in q_stats.items() if k in ["Lq","cons","mi","h_cond","h_marg","compact","sep","div","mass","col"]])
            + f" pbar_max={q_stats.get('pbar_max', float('nan')):.3f}"
        )

        # 2) Head phase (supervised)
        head_stats = train_head_phase(
            routed, train_loader, device, opt_head,
            tau=tau, use_ste=use_ste, k_feat=args.k_feat,
            epochs=args.epochs_head
        )
        print(f"[Head] loss={head_stats['loss']:.4f} acc_aug={head_stats['acc']:.4f}")

        # eval
        tr_acc, tr_rstats = eval_routed(routed, train_eval_loader, device, tau=tau, use_ste=use_ste, k_feat=args.k_feat)
        te_acc, te_rstats = eval_routed(routed, test_loader, device, tau=tau, use_ste=use_ste, k_feat=args.k_feat)

        print(
            f"[Eval] train_clean_acc={tr_acc:.4f} test_acc={te_acc:.4f} "
            f"| used(test)={te_rstats['templates_used_>1pct']:.0f}/{args.k} "
            f"ent(test)={te_rstats['mean_route_entropy_nats']:.3f} "
            f"usage_max={te_rstats['usage_max']:.3f} usage_min={te_rstats['usage_min']:.3f}"
        )

    print("\nDone.")


def parse_args():
    p = argparse.ArgumentParser()

    # system
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)

    # data
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=1024)
    p.add_argument("--workers", type=int, default=4)

    # trunk
    p.add_argument("--c1", type=int, default=64)
    p.add_argument("--c2", type=int, default=128)
    p.add_argument("--c3", type=int, default=2048)
    p.add_argument("--ksize", type=int, default=3)

    # router/templates
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--router-hidden", type=int, default=512)

    # iterative schedule
    p.add_argument("--outer-iters", type=int, default=50)
    p.add_argument("--epochs-q", type=int, default=1)
    p.add_argument("--epochs-head", type=int, default=1)

    # routing temperature schedule across outer loops
    p.add_argument("--tau-hi", type=float, default=1.5)
    p.add_argument("--tau-lo", type=float, default=0.3)
    p.add_argument("--tau-decay", type=float, default=0.90)

    # degree control (templates)
    p.add_argument("--k-feat", type=int, default=0, help="If >0, use STE top-k templates with exactly k_feat active features.")
    p.add_argument("--ste-outer-start", type=int, default=999999, help="Outer iteration to start STE-topk (default: never).")

    # optim
    p.add_argument("--lr-head", type=float, default=3e-4)
    p.add_argument("--lr-router", type=float, default=3e-4)
    p.add_argument("--lr-templates", type=float, default=3e-4)
    p.add_argument("--wd-head", type=float, default=1e-4)
    p.add_argument("--wd-router", type=float, default=1e-4)
    p.add_argument("--wd-templates", type=float, default=1e-5)

    # Q weights
    p.add_argument("--lam-cons", type=float, default=1.0)
    p.add_argument("--lam-mi", type=float, default=1.0)
    p.add_argument("--alpha-mi", type=float, default=1.0)
    p.add_argument("--beta-mi", type=float, default=1.0)

    p.add_argument("--lam-comp", type=float, default=1.0)
    p.add_argument("--lam-sep", type=float, default=0.2)
    p.add_argument("--lam-div", type=float, default=0.1)
    p.add_argument("--lam-mass", type=float, default=0.1)
    p.add_argument("--lam-col", type=float, default=0.1)
    p.add_argument("--target-s0", type=float, default=0.5)

    # baseline
    p.add_argument("--skip-baseline", action="store_true")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
