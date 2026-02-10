#!/usr/bin/env python3
"""
SVHN: Frozen Random Conv Features + (MI + Consistency + Diversity + Mass) Router/Templates

Implements exactly the objective you asked for:

  phi~(x) = phi(x) ⊙ (Σ_b p_theta(b|x) M_b)

  L = CE(head(phi~(x)), y)
    + λ_cons * L_cons
    + λ_MI   * (α H(Z|X) - β H(Z))
    + λ_div  * L_div
    + λ_mass * L_mass

Scheduling:
  Epochs [0, T0):      train head only, routing OFF (mask=ones)
  Epochs [T0, T1):     enable routing, MI+cons ON, high temperature (soft routing)
  Epochs [T1, end):    anneal temperature down; ramp λ_div, λ_mass; optionally turn on STE top-k
                       for "degree control" (exact k_feat per template)

Key design choices:
- phi(x) comes from a frozen random CONV trunk (much better inductive bias for SVHN than random MLP features).
- Router consumes stopgrad(phi(x)) (so routing acts on representation, SGD-ish, without extra trainable layers).
- MI routing prevents collapse: encourages confident per-sample routing (low H(Z|X)) BUT balanced template usage (high H(Z)).
- Consistency uses two augmented views: symmetric KL between p(.|x1) and p(.|x2).

Run:
  python svhn_conv_mi_router.py --epochs 50 --width 2048 --k 16 --batch-size 256

Controls:
  Baseline only:
    python svhn_conv_mi_router.py --only-baseline

  Router but no MI/cons/div/mass (should match baseline-ish):
    python svhn_conv_mi_router.py --lambda-mi 0 --lambda-cons 0 --lambda-div 0 --lambda-mass 0

Note:
- This is still "no extra trainable feature layers" beyond router/templates/head.
- The conv trunk is frozen random features, same for baseline and routed model.
"""

import argparse
import math
import random
from dataclasses import dataclass
from typing import Tuple, Dict, Optional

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
    # p: [..., k], sums to 1
    return -(p * (p.clamp_min(eps)).log()).sum(dim=-1)


def sym_kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    # KL(p||q) + KL(q||p)
    kl_pq = (p * ((p.clamp_min(eps) / q.clamp_min(eps)).log())).sum(dim=-1)
    kl_qp = (q * ((q.clamp_min(eps) / p.clamp_min(eps)).log())).sum(dim=-1)
    return 0.5 * (kl_pq + kl_qp)


def cosine_matrix(X: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # X: [k, d]
    Xn = X / (X.norm(dim=1, keepdim=True) + eps)
    return Xn @ Xn.T


def linear_ramp(epoch: int, start: int, end: int) -> float:
    # 0 before start, 1 after end, linear in between
    if epoch < start:
        return 0.0
    if epoch >= end:
        return 1.0
    return (epoch - start) / max(1, (end - start))


def linear_anneal(epoch: int, start_epoch: int, end_epoch: int, start_val: float, end_val: float) -> float:
    if epoch <= start_epoch:
        return start_val
    if epoch >= end_epoch:
        return end_val
    t = (epoch - start_epoch) / max(1, (end_epoch - start_epoch))
    return (1 - t) * start_val + t * end_val


# ----------------------------
# Data: multi-view wrapper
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
        # SVHN labels are int 0..9 already
        return self.t1(x), self.t2(x), self.tc(x), y


def make_loaders(data_dir: str, batch_size: int, eval_batch_size: int, workers: int) -> Tuple[DataLoader, DataLoader, DataLoader]:
    mean = (0.4377, 0.4438, 0.4728)
    std = (0.1980, 0.2010, 0.1970)
    normalize = T.Normalize(mean=mean, std=std)

    # Strong-ish but standard-ish aug for SVHN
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
    test_base = torchvision.datasets.SVHN(root=data_dir, split="test", download=True, transform=None)
    test_set = TwoViewSVHN(test_base, clean, clean, clean)

    train_set = TwoViewSVHN(train_base, aug1, aug2, clean)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=workers,
        pin_memory=True, drop_last=True, persistent_workers=(workers > 0)
    )
    # For train-eval, use clean view from train_set (third return)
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
# Frozen random conv features
# ----------------------------
class FrozenRandomConvFeats(nn.Module):
    """
    A small random CNN trunk, frozen:
      Conv(3->c1) ReLU
      Conv(c1->c2) ReLU
      Conv(c2->width) ReLU
      AdaptiveAvgPool -> [B,width]
    """
    def __init__(self, width: int, c1: int = 64, c2: int = 128, ksize: int = 3):
        super().__init__()
        pad = ksize // 2
        self.conv1 = nn.Conv2d(3, c1, kernel_size=ksize, padding=pad, bias=True)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=ksize, padding=pad, bias=True)
        self.conv3 = nn.Conv2d(c2, width, kernel_size=ksize, padding=pad, bias=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self._init_random()

        for p in self.parameters():
            p.requires_grad_(False)

    def _init_random(self):
        # He-like init for ReLU convs (random features)
        for m in [self.conv1, self.conv2, self.conv3]:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.normal_(m.bias, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x).flatten(1)  # [B,width]
        return x


# ----------------------------
# Templates + Router + Head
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


def ste_topk_mask(logits: torch.Tensor, k_feat: int) -> torch.Tensor:
    """
    logits: [k, d] (template logits)
    Return STE mask in [0,1], with EXACTLY k_feat ones per template in forward.
    Soft part uses sigmoid(logits), backward through sigmoid.
    """
    k, d = logits.shape
    # hard
    topk_idx = torch.topk(logits, k=k_feat, dim=1, largest=True, sorted=False).indices  # [k,k_feat]
    hard = torch.zeros_like(logits)
    hard.scatter_(1, topk_idx, 1.0)
    # soft
    soft = torch.sigmoid(logits)
    # straight-through
    return hard + (soft - soft.detach())


class RoutedLinearProbe(nn.Module):
    """
    phi(x) is frozen random conv features.
    Router consumes stopgrad(phi) -> p(b|x).
    Templates M_b are masks in [0,1]^D.
    Effective mask = Σ_b p_b M_b.
    """
    def __init__(self, feat_extractor: FrozenRandomConvFeats, width: int, k_templates: int, router_hidden: int, num_classes: int):
        super().__init__()
        self.phi = feat_extractor
        self.width = width
        self.k = k_templates

        self.router = RouterMLP(in_dim=width, hidden=router_hidden, k=k_templates)

        # Template logits [k, width]
        # Init close to "all pass" so early training behaves like baseline
        self.template_logits = nn.Parameter(torch.full((k_templates, width), 2.0))

        self.head = nn.Linear(width, num_classes)

    def masks(self, use_ste_topk: bool, k_feat: int) -> torch.Tensor:
        if use_ste_topk:
            return ste_topk_mask(self.template_logits, k_feat=k_feat).clamp(0.0, 1.0)
        else:
            return torch.sigmoid(self.template_logits)

    def forward(
        self,
        x: torch.Tensor,
        routing_on: bool,
        tau_route: float,
        use_ste_topk: bool,
        k_feat: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        feat = self.phi(x)  # [B,width], frozen

        if not routing_on:
            logits = self.head(feat)
            aux = {
                "feat": feat,
                "p": None,
                "mask_eff": None,
                "mask_templates": None,
            }
            return logits, aux

        # router consumes stopgrad(feat) (no "trainable adapter")
        feat_r = feat.detach()
        route_logits = self.router(feat_r)  # [B,k]
        p = F.softmax(route_logits / max(tau_route, 1e-6), dim=-1)  # [B,k]

        M = self.masks(use_ste_topk=use_ste_topk, k_feat=k_feat)  # [k,width]
        mask_eff = p @ M  # [B,width]

        feat_masked = feat * mask_eff
        logits = self.head(feat_masked)

        aux = {
            "feat": feat,
            "p": p,
            "mask_eff": mask_eff,
            "mask_templates": M,
        }
        return logits, aux


class BaselineLinearProbe(nn.Module):
    def __init__(self, feat_extractor: FrozenRandomConvFeats, width: int, num_classes: int):
        super().__init__()
        self.phi = feat_extractor
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.phi(x)
        return self.head(feat)


# ----------------------------
# Training / Evaluation
# ----------------------------
@torch.no_grad()
def eval_baseline(model: BaselineLinearProbe, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for x1, x2, xclean, y in loader:
        x = xclean.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device)
        logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.numel()
    return correct / max(1, total)


@torch.no_grad()
def eval_routed(model: RoutedLinearProbe, loader: DataLoader, device: torch.device,
               tau_route: float, routing_on: bool, use_ste_topk: bool, k_feat: int) -> Tuple[float, Dict[str, float]]:
    model.eval()
    correct, total = 0, 0

    # routing stats
    ent_sum = 0.0
    counts = torch.zeros(model.k, device=device)
    n_seen = 0

    for x1, x2, xclean, y in loader:
        x = xclean.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device)
        logits, aux = model(x, routing_on=routing_on, tau_route=tau_route, use_ste_topk=use_ste_topk, k_feat=k_feat)

        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.numel()

        if routing_on and aux["p"] is not None:
            p = aux["p"]  # [B,k]
            ent_sum += entropy(p).sum().item()
            counts += p.sum(dim=0)
            n_seen += p.size(0)

    acc = correct / max(1, total)
    stats = {}
    if routing_on and n_seen > 0:
        usage = (counts / n_seen).detach().cpu().numpy()
        stats = {
            "mean_route_entropy_nats": ent_sum / n_seen,
            "templates_used_>1pct": float((usage > 0.01).sum()),
            "usage_max": float(usage.max()),
            "usage_min": float(usage.min()),
        }
    return acc, stats


@dataclass
class SchedCfg:
    T0: int
    T1: int
    tau_hi: float
    tau_lo: float
    ste_topk_start: int
    ste_topk_full: int
    div_start: int
    div_full: int
    mass_start: int
    mass_full: int


def train(args):
    device = torch.device(args.device)
    set_seed(args.seed)

    train_loader, train_eval_loader, test_loader = make_loaders(
        args.data_dir, args.batch_size, args.eval_batch_size, args.workers
    )

    # Shared frozen conv features for fairness
    feat = FrozenRandomConvFeats(width=args.width, c1=args.c1, c2=args.c2, ksize=args.ksize).to(device)

    # Baseline and Routed models share SAME frozen trunk weights
    baseline = BaselineLinearProbe(feat_extractor=feat, width=args.width, num_classes=10).to(device)
    routed = RoutedLinearProbe(feat_extractor=feat, width=args.width, k_templates=args.k,
                               router_hidden=args.router_hidden, num_classes=10).to(device)

    # Optimizers
    opt_base = torch.optim.AdamW(baseline.head.parameters(), lr=args.lr_head, weight_decay=args.wd_head)

    # Routed: head + router + templates
    params_routed = [
        {"params": routed.head.parameters(), "lr": args.lr_head, "weight_decay": args.wd_head},
        {"params": routed.router.parameters(), "lr": args.lr_router, "weight_decay": args.wd_router},
        {"params": [routed.template_logits], "lr": args.lr_templates, "weight_decay": args.wd_templates},
    ]
    opt_routed = torch.optim.AdamW(params_routed)

    sched = SchedCfg(
        T0=args.T0,
        T1=args.T1,
        tau_hi=args.tau_hi,
        tau_lo=args.tau_lo,
        ste_topk_start=args.ste_topk_start,
        ste_topk_full=args.ste_topk_full,
        div_start=args.div_start,
        div_full=args.div_full,
        mass_start=args.mass_start,
        mass_full=args.mass_full,
    )

    # --- Baseline training (always-on, for comparison) ---
    if not args.skip_baseline:
        print("\n=== Train baseline (frozen random conv features + linear head) ===")
        for epoch in range(1, args.epochs + 1):
            baseline.train()
            for x1, x2, xclean, y in train_loader:
                x = x1.to(device, non_blocking=True)   # one view is fine for baseline
                y = torch.as_tensor(y, device=device)

                logits = baseline(x)
                loss = F.cross_entropy(logits, y)

                opt_base.zero_grad(set_to_none=True)
                loss.backward()
                opt_base.step()

            tr_acc = eval_baseline(baseline, train_eval_loader, device)
            te_acc = eval_baseline(baseline, test_loader, device)
            print(f"[baseline] epoch {epoch:03d}/{args.epochs}  train_clean_acc={tr_acc:.4f}  test_acc={te_acc:.4f}")

        if args.only_baseline:
            return

    # --- Routed training ---
    print("\n=== Train routed (MI + Consistency + Diversity + Mass; frozen random conv features) ===")

    for epoch in range(1, args.epochs + 1):
        routed.train()

        # stage logic
        routing_on = (epoch > sched.T0)  # epoch 1..T0 -> OFF
        stage2 = (epoch > sched.T1)

        # tau schedule: high in [T0,T1], then anneal down after T1
        if not routing_on:
            tau_route = sched.tau_hi  # unused
        elif not stage2:
            tau_route = sched.tau_hi
        else:
            tau_route = linear_anneal(epoch, sched.T1, args.epochs, sched.tau_hi, sched.tau_lo)

        # ramp coefficients
        r_div = linear_ramp(epoch, sched.div_start, sched.div_full)
        r_mass = linear_ramp(epoch, sched.mass_start, sched.mass_full)
        r_ste = linear_ramp(epoch, sched.ste_topk_start, sched.ste_topk_full)

        lambda_div = args.lambda_div * r_div
        lambda_mass = args.lambda_mass * r_mass

        use_ste_topk = (r_ste > 0.0) and (args.k_feat > 0)
        # Option: blend STE gradually by mixing masks:
        # M = (1-r_ste)*sigmoid + r_ste*STE_topk
        # For simplicity, we just toggle on when ramp starts; you can make it blended if desired.
        # If you want blending, set --blend-ste and see below.
        blend_ste = args.blend_ste and use_ste_topk

        # If routing OFF: train only head (fast weights), no router/templates updates
        if not routing_on:
            for p in routed.router.parameters():
                p.requires_grad_(False)
            routed.template_logits.requires_grad_(False)
        else:
            for p in routed.router.parameters():
                p.requires_grad_(True)
            routed.template_logits.requires_grad_(True)

        # train loop
        sum_ce, sum_cons, sum_mi, sum_div, sum_mass, sum_total = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        sum_acc1, sum_acc2 = 0.0, 0.0
        n_batches = 0

        for x1, x2, xclean, y in train_loader:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            y = torch.as_tensor(y, device=device)

            opt_routed.zero_grad(set_to_none=True)

            if not routing_on:
                # routing off = exactly baseline-style probe but using routed.head
                logits1, _ = routed(x1, routing_on=False, tau_route=tau_route, use_ste_topk=False, k_feat=0)
                loss = F.cross_entropy(logits1, y)
                loss.backward()
                opt_routed.step()

                with torch.no_grad():
                    sum_total += float(loss.item())
                    sum_ce += float(loss.item())
                    sum_acc1 += acc_from_logits(logits1, y)
                    n_batches += 1
                continue

            # routing ON: forward on two views
            # compute masks; optionally blend STE
            if blend_ste:
                # blended masks for gradual degree-control
                M_sig = torch.sigmoid(routed.template_logits)
                M_ste = ste_topk_mask(routed.template_logits, k_feat=args.k_feat).clamp(0.0, 1.0)
                M_blend = (1.0 - r_ste) * M_sig + r_ste * M_ste
                # temporary hack: monkeypatch by using a local mask in computation
                # We'll just compute forward manually here to use M_blend:
                feat1 = routed.phi(x1)
                feat2 = routed.phi(x2)

                p1 = F.softmax(routed.router(feat1.detach()) / max(tau_route, 1e-6), dim=-1)
                p2 = F.softmax(routed.router(feat2.detach()) / max(tau_route, 1e-6), dim=-1)

                mask1 = p1 @ M_blend
                mask2 = p2 @ M_blend

                logits1 = routed.head(feat1 * mask1)
                logits2 = routed.head(feat2 * mask2)

                aux1 = {"p": p1, "M": M_blend}
                aux2 = {"p": p2, "M": M_blend}
            else:
                logits1, aux1 = routed(x1, routing_on=True, tau_route=tau_route, use_ste_topk=use_ste_topk, k_feat=args.k_feat)
                logits2, aux2 = routed(x2, routing_on=True, tau_route=tau_route, use_ste_topk=use_ste_topk, k_feat=args.k_feat)

            # CE on both views (stabilizes)
            ce = 0.5 * (F.cross_entropy(logits1, y) + F.cross_entropy(logits2, y))

            # Consistency: symmetric KL between routing distributions
            p1 = aux1["p"]
            p2 = aux2["p"]
            l_cons = sym_kl(p1, p2).mean()

            # MI routing: alpha*H(Z|X) - beta*H(Z)
            h_cond = 0.5 * (entropy(p1).mean() + entropy(p2).mean())
            pbar = 0.5 * (p1.mean(dim=0) + p2.mean(dim=0))  # [k]
            h_marg = entropy(pbar).mean()  # scalar
            l_mi = args.alpha_mi * h_cond - args.beta_mi * h_marg

            # Diversity among templates (cos^2 offdiag)
            M = aux1["M"] if "M" in aux1 else aux1["mask_templates"]  # [k,width]
            C = cosine_matrix(M)
            off = C - torch.eye(C.size(0), device=C.device, dtype=C.dtype)
            l_div = (off ** 2).mean()

            # Mass/degree: encourage mean mask per template near target_s0
            # (If STE topk is on with k_feat, this becomes nearly constant; but during ramp it matters.)
            mean_mass = M.mean(dim=1)  # [k]
            l_mass = ((mean_mass - args.target_s0) ** 2).mean()

            loss = (
                ce
                + args.lambda_cons * l_cons
                + args.lambda_mi * l_mi
                + lambda_div * l_div
                + lambda_mass * l_mass
            )

            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(routed.parameters(), args.grad_clip)
            opt_routed.step()

            with torch.no_grad():
                sum_total += float(loss.item())
                sum_ce += float(ce.item())
                sum_cons += float(l_cons.item())
                sum_mi += float(l_mi.item())
                sum_div += float(l_div.item())
                sum_mass += float(l_mass.item())
                sum_acc1 += acc_from_logits(logits1, y)
                sum_acc2 += acc_from_logits(logits2, y)
                n_batches += 1

        # eval
        tr_acc, tr_stats = eval_routed(
            routed, train_eval_loader, device,
            tau_route=tau_route, routing_on=routing_on, use_ste_topk=use_ste_topk, k_feat=args.k_feat
        )
        te_acc, te_stats = eval_routed(
            routed, test_loader, device,
            tau_route=tau_route, routing_on=routing_on, use_ste_topk=use_ste_topk, k_feat=args.k_feat
        )

        print(
            f"[routed] epoch {epoch:03d}/{args.epochs} "
            f"| routing_on={int(routing_on)} stage2={int(stage2)} tau={tau_route:.3f} "
            f"| loss={sum_total/max(1,n_batches):.4f} ce={sum_ce/max(1,n_batches):.4f} "
            f"cons={sum_cons/max(1,n_batches):.4f} mi={sum_mi/max(1,n_batches):.4f} "
            f"div={sum_div/max(1,n_batches):.4f} mass={sum_mass/max(1,n_batches):.4f} "
            f"| acc_aug1={sum_acc1/max(1,n_batches):.4f} acc_aug2={sum_acc2/max(1,n_batches):.4f} "
            f"| train_clean_acc={tr_acc:.4f} test_acc={te_acc:.4f} "
            f"| used(train)={tr_stats.get('templates_used_>1pct', float('nan'))} "
            f"used(test)={te_stats.get('templates_used_>1pct', float('nan'))} "
            f"ent(test)={te_stats.get('mean_route_entropy_nats', float('nan')):.3f} "
            f"λ_div={lambda_div:.3g} λ_mass={lambda_mass:.3g} ste={int(use_ste_topk)}"
        )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)

    # Data
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=1024)
    p.add_argument("--workers", type=int, default=4)

    # Frozen conv features
    p.add_argument("--width", type=int, default=2048)
    p.add_argument("--c1", type=int, default=64)
    p.add_argument("--c2", type=int, default=128)
    p.add_argument("--ksize", type=int, default=3)

    # Router/templates
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--router-hidden", type=int, default=512)

    # Degree control (STE top-k per template)
    p.add_argument("--k-feat", type=int, default=0,
                   help="If >0, after ste_topk_start use STE top-k templates with exactly k_feat active features.")
    p.add_argument("--blend-ste", action="store_true",
                   help="Blend sigmoid masks and STE-topk masks gradually during ramp.")

    # Training
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr-head", type=float, default=3e-4)
    p.add_argument("--lr-router", type=float, default=3e-4)
    p.add_argument("--lr-templates", type=float, default=3e-4)
    p.add_argument("--wd-head", type=float, default=1e-4)
    p.add_argument("--wd-router", type=float, default=1e-4)
    p.add_argument("--wd-templates", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=0.0)

    # Scheduling
    p.add_argument("--T0", type=int, default=5, help="Head-only epochs (routing OFF).")
    p.add_argument("--T1", type=int, default=15, help="End of soft-routing warmup; anneal tau after this.")
    p.add_argument("--tau-hi", type=float, default=1.5)
    p.add_argument("--tau-lo", type=float, default=0.3)

    p.add_argument("--div-start", type=int, default=15)
    p.add_argument("--div-full", type=int, default=25)
    p.add_argument("--mass-start", type=int, default=15)
    p.add_argument("--mass-full", type=int, default=25)

    p.add_argument("--ste-topk-start", type=int, default=20)
    p.add_argument("--ste-topk-full", type=int, default=30)

    # Loss weights
    p.add_argument("--lambda-cons", type=float, default=0.5)
    p.add_argument("--lambda-mi", type=float, default=0.5)
    p.add_argument("--alpha-mi", type=float, default=1.0, help="Weight on H(Z|X) inside MI loss.")
    p.add_argument("--beta-mi", type=float, default=1.0, help="Weight on H(Z) inside MI loss (prevents collapse).")
    p.add_argument("--lambda-div", type=float, default=0.1)
    p.add_argument("--lambda-mass", type=float, default=0.1)
    p.add_argument("--target-s0", type=float, default=0.5, help="Target mean mask value per template.")

   

    # Correct final flags
    try:
        p.add_argument("--only-baseline", action="store_true")
    except argparse.ArgumentError:
        pass
    try:
        p.add_argument("--skip-baseline", action="store_true")
    except argparse.ArgumentError:
        pass

    args = p.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    train(args)
