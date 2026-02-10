#!/usr/bin/env python3
"""
Slow–Fast / Continuous Router MLP on SVHN (PyTorch)

Key fixes vs your earlier template:
- Q is computed from *soft* gates (differentiable), not hard k-hot masks.
- Continuous scheme supported: update W and router every step with CE - lambda_q * Q.
- Correct context management: if amp is none, we still allow grads (no accidental torch.no_grad()).

Example:
  CUDA_VISIBLE_DEVICES=1 python svhn_router_q.py --scheme continuous --lambda-q 0.1 --epochs 200
Control:
  CUDA_VISIBLE_DEVICES=1 python svhn_router_q.py --scheme continuous --lambda-q 0.0 --epochs 200
"""

import argparse
import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T


# -----------------------
# Utils
# -----------------------
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


# -----------------------
# Multi-view dataset wrapper
# -----------------------
class MultiViewDataset(Dataset):
    """Returns (x_aug1, x_aug2, x_clean, y)."""
    def __init__(self, base: Dataset, t_aug1, t_aug2, t_clean):
        self.base = base
        self.t1 = t_aug1
        self.t2 = t_aug2
        self.tc = t_clean

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        return self.t1(x), self.t2(x), self.tc(x), y


# -----------------------
# Straight-through TopK gating
# -----------------------
class STE_TopKGate(nn.Module):
    """
    Router logits r (B, d) ->
      g_hard: k-hot (forward selection)
      s: soft mask in [0,1] with expected mass ~ k (differentiable)
      g_ste: hard in forward, soft in backward
      p: normalized distribution from s (for entropy-style terms)
    """
    def __init__(self, d: int, k: int, tau: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.d = d
        self.k = k
        self.tau = tau
        self.eps = eps

    def forward(self, r: torch.Tensor):
        B, d = r.shape
        assert d == self.d

        # hard top-k
        topk = torch.topk(r, k=self.k, dim=1, largest=True, sorted=False).indices  # (B,k)
        g_hard = torch.zeros_like(r)
        g_hard.scatter_(1, topk, 1.0)

        # soft gate
        s = torch.sigmoid(r / self.tau)  # (B,d)
        s = s * (float(self.k) / (s.sum(dim=1, keepdim=True) + self.eps))  # expected mass ~ k
        s = s.clamp(0.0, 1.0)

        # straight-through
        g_ste = g_hard + (s - s.detach())

        # soft distribution for entropy terms
        p = (s + self.eps) / (s.sum(dim=1, keepdim=True) + self.eps * d)

        return g_ste, g_hard, s, p


# -----------------------
# Router layer
# -----------------------
class RouterFFLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, k: int, router_hidden: int = 0, tau: float = 1.0):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

        if router_hidden > 0:
            self.router = nn.Sequential(
                nn.Linear(out_dim, router_hidden),
                nn.ReLU(),
                nn.Linear(router_hidden, out_dim),
            )
        else:
            self.router = nn.Linear(out_dim, out_dim)

        self.gate = STE_TopKGate(out_dim, k=k, tau=tau)

    def forward(self, h: torch.Tensor):
        z = self.fc(h)
        h_tilde = F.relu(z)
        r = self.router(h_tilde)

        g_ste, g_hard, s, p = self.gate(r)
        h_out = h_tilde * g_ste  # sparse forward, soft backward
        return h_out, g_hard, s, p


# -----------------------
# Full MLP
# -----------------------
class SlowFastRouterMLP(nn.Module):
    def __init__(self, in_dim: int, width: int, depth: int, num_classes: int,
                 k: int, router_hidden: int = 0, tau: float = 1.0):
        super().__init__()
        self.layers = nn.ModuleList()
        d_in = in_dim
        for _ in range(depth):
            self.layers.append(RouterFFLayer(d_in, width, k=k, router_hidden=router_hidden, tau=tau))
            d_in = width
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor, return_gates: bool = False):
        h = x.flatten(1)

        hard_gates: List[torch.Tensor] = []
        soft_gates: List[torch.Tensor] = []
        soft_ps: List[torch.Tensor] = []

        for layer in self.layers:
            h, g_hard, s, p = layer(h)
            if return_gates:
                hard_gates.append(g_hard)
                soft_gates.append(s)   # <-- differentiable gates for Q
                soft_ps.append(p)

        logits = self.head(h)
        if return_gates:
            return logits, hard_gates, soft_gates, soft_ps
        return logits


# -----------------------
# Differentiable Q
# -----------------------
@dataclass
class QCoeffs:
    alpha_compact: float = 1.0
    beta_sep: float = 1.0
    gamma_stab: float = 1.0
    delta_complex: float = 0.25
    lam_col_uniform: float = 0.25
    eta_crosslayer: float = 0.0  # keep off by default (often noisy)


def cosine_similarity(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    a = a / (a.norm(dim=1, keepdim=True) + eps)
    b = b / (b.norm(dim=1, keepdim=True) + eps)
    return (a * b).sum(dim=1)


def class_means_soft(g: torch.Tensor, y: torch.Tensor, num_classes: int, eps: float = 1e-6):
    """
    g: (B,d) soft gates in [0,1], differentiable
    y: (B,)
    Returns means: (C,d) normalized
    """
    B, d = g.shape
    device = g.device

    means = torch.zeros(num_classes, d, device=device, dtype=g.dtype)
    counts = torch.zeros(num_classes, device=device, dtype=g.dtype)

    means.scatter_add_(0, y[:, None].expand(B, d), g)
    counts.scatter_add_(0, y, torch.ones(B, device=device, dtype=g.dtype))

    present = counts > 0
    means[present] = means[present] / (counts[present, None] + eps)
    means = means / (means.norm(dim=1, keepdim=True) + eps)
    return means, present


def bundle_Q_multi_layer(
    soft_gates_1: List[torch.Tensor],
    soft_ps_1: List[torch.Tensor],
    y: torch.Tensor,
    soft_gates_2: Optional[List[torch.Tensor]] = None,
    soft_ps_2: Optional[List[torch.Tensor]] = None,
    num_classes: int = 10,
    coeffs: QCoeffs = QCoeffs(),
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Q to maximize (differentiable):
    - compactness: soft gate cosine to class mean
    - separation: 1 - avg cosine among class means
    - stability: cosine between two augmented views
    - complexity: entropy of p (penalize high entropy)
    - col-uniform: discourage collapse to a few units (low variance in per-unit usage)
    """
    L = len(soft_gates_1)
    total = 0.0

    prev_score = None
    cross = 0.0

    for ell in range(L):
        g1 = soft_gates_1[ell]  # (B,d), differentiable
        p1 = soft_ps_1[ell]

        means, present = class_means_soft(g1, y, num_classes=num_classes, eps=eps)
        m_y = means[y]  # (B,d)

        comp = cosine_similarity(g1, m_y, eps=eps).mean()

        idx = present.nonzero(as_tuple=False).squeeze(1)
        if idx.numel() >= 2:
            M = means[idx]
            S = M @ M.T
            K = S.shape[0]
            sep_sim = (S.sum() - S.diag().sum()) / (K * (K - 1) + eps)
            sep = 1.0 - sep_sim
        else:
            sep = torch.tensor(0.0, device=g1.device, dtype=g1.dtype)

        if soft_gates_2 is not None:
            g2 = soft_gates_2[ell]
            stab = cosine_similarity(g1, g2, eps=eps).mean()
        else:
            stab = torch.tensor(0.0, device=g1.device, dtype=g1.dtype)

        ent = -(p1 * (p1 + eps).log()).sum(dim=1).mean()
        ent_norm = ent / math.log(p1.shape[1] + 1.0)

        u = g1.mean(dim=0)
        col_var = u.var(unbiased=False)
        col_uniform = -col_var

        layer_term = (
            coeffs.alpha_compact * comp
            + coeffs.beta_sep * sep
            + coeffs.gamma_stab * stab
            - coeffs.delta_complex * ent_norm
            + coeffs.lam_col_uniform * col_uniform
        )
        total = total + layer_term

        if coeffs.eta_crosslayer != 0.0:
            score = cosine_similarity(g1, m_y, eps=eps)
            if prev_score is not None:
                cross = cross + (-(score - prev_score).abs().mean())
            prev_score = score

    if coeffs.eta_crosslayer != 0.0:
        total = total + coeffs.eta_crosslayer * cross

    return total


# -----------------------
# Optim
# -----------------------
def make_optim(param_groups, wd: float, fused: bool = True):
    try:
        return torch.optim.AdamW(param_groups, weight_decay=wd, fused=fused)
    except TypeError:
        return torch.optim.AdamW(param_groups, weight_decay=wd)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype: Optional[torch.dtype]):
    model.eval()
    correct = 0
    total = 0
    ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype else nullcontext()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with ctx:
            logits = model(x, return_gates=False)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(1, total)


# -----------------------
# Train
# -----------------------
def train(args):
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)

    amp_dtype = None
    if args.amp == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp == "fp16":
        amp_dtype = torch.float16

    set_seed(args.seed)

    normalize = T.Normalize(mean=[0.4377, 0.4438, 0.4728], std=[0.1980, 0.2010, 0.1970])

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
    clean_t = T.Compose([T.ToTensor(), normalize])

    train_base = torchvision.datasets.SVHN(root=args.data_dir, split="train", download=True, transform=None)
    test_set = torchvision.datasets.SVHN(root=args.data_dir, split="test", download=True, transform=clean_t)
    train_set = MultiViewDataset(train_base, aug1, aug2, clean_t)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=(args.workers > 0),
        prefetch_factor=4 if args.workers > 0 else None,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=(args.workers > 0),
        prefetch_factor=4 if args.workers > 0 else None,
    )

    in_dim = 3 * 32 * 32
    width = args.width
    k = max(1, int(round(args.topk_frac * width)))

    model = SlowFastRouterMLP(
        in_dim=in_dim,
        width=width,
        depth=args.depth,
        num_classes=10,
        k=k,
        router_hidden=args.router_hidden,
        tau=args.tau,
    ).to(device)

    if args.compile and args.device.startswith("cuda"):
        model = torch.compile(model, mode="max-autotune")

    # param groups (different LR for router vs weights)
    router_params = []
    weight_params = []
    for name, p in model.named_parameters():
        if ".router." in name:
            router_params.append(p)
        else:
            weight_params.append(p)

    opt = make_optim(
        [
            {"params": weight_params, "lr": args.lr_w},
            {"params": router_params, "lr": args.lr_r},
        ],
        wd=args.wd,
        fused=True,
    )

    qcoeffs = QCoeffs(
        alpha_compact=args.alpha_compact,
        beta_sep=args.beta_sep,
        gamma_stab=args.gamma_stab,
        delta_complex=args.delta_complex,
        lam_col_uniform=args.lam_col_uniform,
        eta_crosslayer=args.eta_crosslayer,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(amp_dtype == torch.float16))

    ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype else nullcontext()

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        sum_loss = 0.0
        sum_ce = 0.0
        sum_q = 0.0
        sum_acc_aug = 0.0
        sum_acc_clean = 0.0

        for x1, x2, xclean, y in train_loader:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            xclean = xclean.to(device, non_blocking=True)
            y = torch.as_tensor(y, device=device)

            opt.zero_grad(set_to_none=True)

            with ctx:
                logits1, _, s1, p1 = model(x1, return_gates=True)
                logits2, _, s2, p2 = model(x2, return_gates=True)
                ce = F.cross_entropy(logits1, y)

                q_val = bundle_Q_multi_layer(
                    soft_gates_1=s1,
                    soft_ps_1=p1,
                    y=y,
                    soft_gates_2=s2,
                    soft_ps_2=p2,
                    num_classes=10,
                    coeffs=qcoeffs,
                )

                # minimize: CE - lambda_q * Q
                loss = ce - args.lambda_q * q_val

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

            with torch.no_grad():
                sum_loss += float(loss.item())
                sum_ce += float(ce.item())
                sum_q += float(q_val.item())
                sum_acc_aug += accuracy(logits1, y)

                # clean acc (no crop/jitter)
                with ctx:
                    logits_clean = model(xclean, return_gates=False)
                sum_acc_clean += accuracy(logits_clean, y)

            global_step += 1

        n = len(train_loader)
        train_loss = sum_loss / max(1, n)
        train_ce = sum_ce / max(1, n)
        train_q = sum_q / max(1, n)
        train_acc_aug = sum_acc_aug / max(1, n)
        train_acc_clean = sum_acc_clean / max(1, n)

        test_acc = evaluate(model, test_loader, device, amp_dtype)

        print(
            f"Epoch {epoch:03d} | scheme={args.scheme} | k={k}/{width} | "
            f"loss {train_loss:.4f} CE {train_ce:.4f} Q {train_q:.4f} "
            f"acc_aug {train_acc_aug:.4f} train_clean_acc {train_acc_clean:.4f} test_acc {test_acc:.4f} "
            f"| lambda_q={args.lambda_q}"
        )

    print("Done.")


# -----------------------
# CLI
# -----------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--scheme", type=str, default="continuous", choices=["continuous"])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--eval-batch-size", type=int, default=4096)
    p.add_argument("--workers", type=int, default=8)

    # Model
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--topk-frac", type=float, default=0.25)
    p.add_argument("--router-hidden", type=int, default=0)
    p.add_argument("--tau", type=float, default=1.0)

    # Optim
    p.add_argument("--lr-w", type=float, default=3e-4)
    p.add_argument("--lr-r", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=0.0)

    # Q strength
    p.add_argument("--lambda-q", type=float, default=0.25)

    # Q coeffs
    p.add_argument("--alpha-compact", type=float, default=1.0)
    p.add_argument("--beta-sep", type=float, default=1.0)
    p.add_argument("--gamma-stab", type=float, default=1.0)
    p.add_argument("--delta-complex", type=float, default=0.25)
    p.add_argument("--lam-col-uniform", type=float, default=0.25)
    p.add_argument("--eta-crosslayer", type=float, default=0.0)

    # Perf
    p.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16", "fp16"])
    p.add_argument("--compile", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.amp == "none":
        args.amp = "none"
    train(args)
