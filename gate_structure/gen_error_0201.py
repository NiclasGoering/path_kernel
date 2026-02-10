#!/usr/bin/env python3
"""
THEORY-FACING VERSION (no dataset-index channel)

Key change vs your original:
  - π is computed ON-THE-FLY as a deterministic function of x (via gates from BN output),
    NOT from dataset indices.

How it works (per BN site):
  1) compute per-sample gates g(x) from BN output z using pos_frac threshold (tau) or topk
  2) define a deterministic "target gate pattern" g_tgt(x) by applying a FIXED channel permutation P:
        g_tgt(x)[c] = g(x)[P[c]]
     (P is fixed per run/site and depends only on scramble_seed)
  3) build π(g) that maps ON->ON and OFF->OFF by sorted matching:
        π_i[tgt_on_sorted]  = src_on_sorted
        π_i[tgt_off_sorted] = src_off_sorted
     This is deterministic given g(x) and P, hence depends only on x.

This preserves per-sample ON/OFF counts exactly, but (as expected) does NOT preserve dataset-level
column degrees like the index-based N×C rewiring did. That is fine for generalization-bound arguments.

Also included:
  - seeds loop (default seeds [1,2,3]) and aggregation (mean/std)
  - bound-candidate quantities computed for each model/stage:
      * weight norms (global + per-layer Fro + per-layer "spectral" of unfolded kernels)
      * margins (raw + normalized by product of spectral norms)
      * Bartlett/Neyshabur-style spectral×margin proxies
      * PAC-Bayes (Gaussian prior/posterior, KL + PAC-Bayes-kl inversion; 0-1 train error)
      * Compression/MDL proxy via prune+quantize+zlib (best over a small grid)
      * SGD stability proxy (hyperparam-based) + optional gradient-norm probe
      * Sharpness proxy (one-step SAM-style perturbation on a few batches)

We focus ONLY on L3, L4, and L3+L4 interventions, as requested.

NOTE:
  - "Spectral norm" here is the spectral norm of each weight tensor reshaped to 2D (conv unfolded),
    i.e. a common proxy, not the exact conv-operator norm.
  - PAC-Bayes and MDL are implemented in standard, defensible forms, but constants differ across papers.
    Treat them as “bound-candidate scalars” for correlation/ranking tests.

Run example:
  python resnet18_cifar10_theory_bounds.py \
    --outdir ./out_theory \
    --gate_mode tau --tau 0.2 \
    --sites layer3.0.bn1 layer4.0.bn1 \
    --seeds 1 2 3 \
    --scramble_seed 123 \
    --refit_epochs_downstream 80 \
    --bn_recal_before_eval

"""

import os, json, time, math, random, argparse, zlib
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional, Any
from multiprocessing import Process, Queue

import numpy as np
import torch
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset


# -----------------------------
# Repro / utils
# -----------------------------
def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True  # speed


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


# -----------------------------
# CIFAR10 dataset (NO indices)
# -----------------------------
class CIFAR10Plain(Dataset):
    def __init__(self, root: str, train: bool, transform, download: bool = True):
        self.ds = torchvision.datasets.CIFAR10(root=root, train=train, transform=transform, download=download)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        x, y = self.ds[idx]
        return x, y


# -----------------------------
# ResNet18 for CIFAR-10
# -----------------------------
def resnet18_cifar10(num_classes: int = 10) -> nn.Module:
    m = torchvision.models.resnet18(num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


# -----------------------------
# Hook targets (BN sites)
# -----------------------------
SITE_TO_CHANNELS = {
    "layer3.0.bn1": 256,
    "layer4.0.bn1": 512,
}


def get_intervention_bn(model: nn.Module, site: str) -> nn.Module:
    if site not in SITE_TO_CHANNELS:
        raise ValueError(f"Unknown site: {site}. Supported: {list(SITE_TO_CHANNELS.keys())}")
    obj = model
    for part in site.split('.'):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def infer_C_from_site(site: str) -> int:
    return SITE_TO_CHANNELS[site]


# -----------------------------
# Training / eval loops
# -----------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for xb, yb in tqdm(loader, desc="Evaluating", leave=False, disable=True):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb, reduction="mean")
        bs = xb.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy_from_logits(logits, yb) * bs
        n += bs
    return {"loss": total_loss / n, "acc": total_acc / n}


@torch.no_grad()
def bn_recalibrate(model: nn.Module, loader: DataLoader, device: str, max_batches: Optional[int] = None):
    """
    Refresh BN running stats by forward passes in TRAIN mode, no grads.
    """
    model.train()
    n = 0
    for xb, yb in tqdm(loader, desc="BN recalibration", leave=False, disable=True):
        xb = xb.to(device, non_blocking=True)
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
    bn_eval_all: bool = False,
):
    """
    If bn_eval_all=True, force all BN modules to eval() during training.
    """
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                          lr=lr, momentum=momentum, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    for ep in range(1, epochs + 1):
        model.train()
        if bn_eval_all:
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

        t0 = time.time()
        total_loss = 0.0
        total_acc = 0.0
        n = 0

        for xb, yb in tqdm(loader, desc=f"Epoch {ep}/{epochs}", leave=False, disable=(ep % log_every != 0)):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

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
# Freezing policies (refit ladder)
# -----------------------------
def set_requires_grad_by_name(model: nn.Module, train_prefixes: List[str]):
    for name, p in model.named_parameters():
        p.requires_grad = any(name.startswith(tp) for tp in train_prefixes)


# -----------------------------
# Gate + π(g) computed from x (no indices)
# -----------------------------
def gates_from_bn_out(z: torch.Tensor, gate_mode: str, tau: float, topk: int) -> torch.Tensor:
    """
    z: [B,C,H,W]
    returns bool [B,C]
    """
    pos_frac = (z > 0).to(torch.float32).mean(dim=(2, 3))  # [B,C]
    if gate_mode == "tau":
        return (pos_frac > tau)
    elif gate_mode == "topk":
        k = min(topk, pos_frac.shape[1])
        _, idxs = torch.topk(pos_frac, k=k, dim=1, largest=True, sorted=True)
        g = torch.zeros_like(pos_frac, dtype=torch.bool)
        g.scatter_(1, idxs, True)
        return g
    else:
        raise ValueError(f"Unknown gate_mode={gate_mode}")


def make_derangement(C: int, gen: torch.Generator) -> torch.Tensor:
    """
    Random permutation with (attempted) no fixed points.
    If it fails after a few tries, fall back to plain randperm.
    """
    for _ in range(20):
        p = torch.randperm(C, generator=gen)
        if (p == torch.arange(C)).any():
            continue
        return p
    return torch.randperm(C, generator=gen)


@dataclass
class ScrambleRule:
    """
    Fixed permutation P defines target-gate transformation:
      g_tgt[c] = g_src[P[c]]
    """
    P: torch.Tensor  # [C] long on CPU


class PermutedAtBNMultiX(nn.Module):
    """
    Wrapper that applies per-sample π(g(x)) at chosen BN sites.
    π is computed from gates on-the-fly and a fixed site-specific ScrambleRule.
    """
    def __init__(
        self,
        base: nn.Module,
        site_to_bn: Dict[str, nn.Module],
        site_to_rule: Dict[str, ScrambleRule],
        gate_mode: str,
        tau: float,
        topk: int,
    ):
        super().__init__()
        self.base = base
        self.site_to_rule = site_to_rule
        self.gate_mode = gate_mode
        self.tau = tau
        self.topk = topk
        self._handles = []

        for site, bn_mod in site_to_bn.items():
            if site not in site_to_rule:
                raise ValueError(f"Missing rule for site={site}")
            rule = site_to_rule[site]

            def make_hook(rule_local: ScrambleRule):
                def hook(module, inp, out):
                    z = out  # [B,C,H,W]
                    B, C, H, W = z.shape
                    device = z.device

                    g_src = gates_from_bn_out(z, self.gate_mode, self.tau, self.topk)  # [B,C] bool

                    # g_tgt[c] = g_src[P[c]]
                    P = rule_local.P.to(device=device, non_blocking=True).long()  # [C]
                    g_tgt = g_src[:, P]  # [B,C]

                    # build π_i: target_channel -> source_channel, ON->ON and OFF->OFF by sorted matching
                    pi = torch.empty((B, C), device=device, dtype=torch.long)
                    for i in range(B):
                        src_on = torch.nonzero(g_src[i], as_tuple=False).squeeze(1)
                        tgt_on = torch.nonzero(g_tgt[i], as_tuple=False).squeeze(1)
                        if src_on.numel() != tgt_on.numel():
                            # Should not happen because g_tgt is a column permutation of g_src
                            raise RuntimeError("ON-count mismatch (unexpected).")

                        src_off = torch.nonzero(~g_src[i], as_tuple=False).squeeze(1)
                        tgt_off = torch.nonzero(~g_tgt[i], as_tuple=False).squeeze(1)

                        if tgt_on.numel() > 0:
                            pi[i, tgt_on] = src_on
                        if tgt_off.numel() > 0:
                            pi[i, tgt_off] = src_off

                    pi_exp = pi.view(B, C, 1, 1).expand(B, C, H, W)
                    z_perm = torch.take_along_dim(z, pi_exp, dim=1)
                    return z_perm
                return hook

            h = bn_mod.register_forward_hook(make_hook(rule))
            self._handles.append(h)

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
# Bound-candidate quantities
# -----------------------------
def flatten_params(model: nn.Module) -> torch.Tensor:
    vec = []
    for p in model.parameters():
        if p.requires_grad:
            vec.append(p.detach().flatten().cpu())
    if len(vec) == 0:
        return torch.empty((0,), dtype=torch.float32)
    return torch.cat(vec, dim=0).to(torch.float32)


def power_iteration_spectral_norm(W2d: torch.Tensor, iters: int = 20) -> float:
    """
    W2d: [out, in] on CPU float32
    """
    W = W2d
    if W.numel() == 0:
        return 0.0
    u = torch.randn((W.size(0),), dtype=torch.float32)
    u = u / (u.norm() + 1e-12)
    for _ in range(iters):
        v = torch.mv(W.t(), u)
        v = v / (v.norm() + 1e-12)
        u = torch.mv(W, v)
        u = u / (u.norm() + 1e-12)
    sigma = torch.dot(u, torch.mv(W, v)).abs().item()
    return float(sigma)


def weight_norms_and_spectral(model: nn.Module, spec_iters: int = 20) -> Dict[str, Any]:
    """
    Returns:
      global_l2, per_layer_fro, per_layer_spec, prod_spec, sum_fro_over_spec_sq
    """
    per_layer = {}
    specs = []
    fro_over_spec_sq = 0.0

    global_sq = 0.0
    for name, p in model.named_parameters():
        if p is None:
            continue
        w = p.detach().cpu().to(torch.float32)
        global_sq += float((w * w).sum().item())

        # Only compute layer norms for conv/linear weights (skip BN affine, biases)
        if name.endswith(".weight") and w.ndim in (2, 4):
            if w.ndim == 4:
                outc = w.size(0)
                W2d = w.reshape(outc, -1)
            else:
                W2d = w
            fro = float(torch.norm(W2d, p="fro").item())
            spec = power_iteration_spectral_norm(W2d, iters=spec_iters)
            per_layer[name] = {"fro": fro, "spec": spec}
            specs.append(max(spec, 1e-12))
            fro_over_spec_sq += (fro / max(spec, 1e-12)) ** 2

    prod_spec = float(np.prod(specs)) if len(specs) > 0 else 0.0
    global_l2 = float(math.sqrt(global_sq))

    return {
        "global_l2": global_l2,
        "per_layer": per_layer,
        "prod_spec": prod_spec,
        "sum_fro_over_spec_sq": float(fro_over_spec_sq),
        "num_layers_measured": len(specs),
    }


@torch.no_grad()
def margin_stats(model: nn.Module, loader: DataLoader, device: str, max_batches: Optional[int] = None) -> Dict[str, Any]:
    """
    Raw margins: m(x) = f_y(x) - max_{j!=y} f_j(x)
    """
    model.eval()
    margins = []
    correct = 0
    total = 0
    for bi, (xb, yb) in enumerate(tqdm(loader, desc="Margins", leave=False, disable=True)):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)  # [B,K]
        B = logits.size(0)
        fy = logits[torch.arange(B, device=device), yb]
        tmp = logits.clone()
        tmp[torch.arange(B, device=device), yb] = -1e9
        fmax = tmp.max(dim=1).values
        m = (fy - fmax).detach().cpu().to(torch.float32)
        margins.append(m)
        correct += int((logits.argmax(dim=1) == yb).sum().item())
        total += B
        if max_batches is not None and (bi + 1) >= max_batches:
            break

    m_all = torch.cat(margins, dim=0) if margins else torch.empty((0,), dtype=torch.float32)
    if m_all.numel() == 0:
        return {"n": 0}

    q = torch.quantile(m_all, torch.tensor([0.01, 0.05, 0.10, 0.50, 0.90], dtype=torch.float32))
    return {
        "n": int(m_all.numel()),
        "acc": float(correct / max(1, total)),
        "mean": float(m_all.mean().item()),
        "min": float(m_all.min().item()),
        "frac_neg": float((m_all < 0).float().mean().item()),
        "q01": float(q[0].item()),
        "q05": float(q[1].item()),
        "q10": float(q[2].item()),
        "q50": float(q[3].item()),
        "q90": float(q[4].item()),
    }


def normalized_margin_stats(raw_margin: Dict[str, Any], prod_spec: float) -> Dict[str, Any]:
    if raw_margin.get("n", 0) == 0:
        return {"n": 0}
    denom = max(prod_spec, 1e-12)
    out = dict(raw_margin)
    for k in ["mean", "min", "q01", "q05", "q10", "q50", "q90"]:
        out[k] = float(out[k] / denom)
    out["norm_denom_prod_spec"] = float(denom)
    return out


def bartlett_spec_margin_proxy(n: int, prod_spec: float, sum_fro_over_spec_sq: float, margin_q10: float) -> float:
    """
    Proxy inspired by Bartlett et al. spectral complexity bounds:
      ~ (prod ||W||_2) * sqrt(sum ||W||_F^2 / ||W||_2^2) / (margin * sqrt(n))
    """
    if n <= 0:
        return float("nan")
    gamma = max(margin_q10, 1e-12)
    return float((prod_spec * math.sqrt(max(sum_fro_over_spec_sq, 1e-12))) / (gamma * math.sqrt(n)))


def neys_fro_margin_proxy(n: int, per_layer: Dict[str, Dict[str, float]], margin_q10: float) -> float:
    """
    Very rough Neyshabur-style proxy: product of Fro norms / (gamma * sqrt(n))
    """
    if n <= 0:
        return float("nan")
    gamma = max(margin_q10, 1e-12)
    fro_list = []
    for _, v in per_layer.items():
        fro_list.append(max(v["fro"], 1e-12))
    fro_prod = float(np.prod(fro_list)) if fro_list else 0.0
    return float(fro_prod / (gamma * math.sqrt(n)))


# ---- PAC-Bayes (Gaussian) ----
def kl_bern(p: float, q: float) -> float:
    eps = 1e-12
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def pacbayes_kl_upper_bound(emp_err: float, kl_div: float, n: int, delta: float) -> float:
    """
    PAC-Bayes-kl form:
      kl(emp_err || err_true) <= (KL + log(2*sqrt(n)/delta)) / n
    Solve for smallest err_true in [emp_err, 1] satisfying.
    """
    if n <= 0:
        return 1.0
    rhs = (kl_div + math.log((2.0 * math.sqrt(n)) / max(delta, 1e-12))) / n
    emp = min(max(emp_err, 0.0), 1.0)

    lo = emp
    hi = 1.0 - 1e-12
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if kl_bern(emp, mid) > rhs:
            lo = mid
        else:
            hi = mid
    return float(hi)


def pacbayes_gaussian_bound(
    model: nn.Module,
    train_err: float,
    delta: float = 0.05,
    sigma0: float = 0.1,
    sigmas: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Prior: N(0, sigma0^2 I)
    Posterior: N(w, sigma^2 I) for candidate sigmas; pick best bound.
    """
    if sigmas is None:
        sigmas = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]

    w = flatten_params(model)
    d = int(w.numel())
    w2 = float((w * w).sum().item())

    best = {"bound": 1.0, "sigma": None, "kl": None}
    n = None  # you pass n elsewhere; bounds use n-train; caller will adjust if needed
    # We'll return KL(sigma) and let caller compute final with their n if desired.
    # But we also compute an "as-if n=50000" placeholder if needed.
    for sigma in sigmas:
        # KL(N(w, sigma^2 I) || N(0, sigma0^2 I))
        r = (sigma * sigma) / (sigma0 * sigma0)
        kl = 0.5 * (w2 / (sigma0 * sigma0) + d * (r - 1.0 - math.log(max(r, 1e-12))))
        # caller provides n, so just store KL; but we can compute a bound with n=50000 if desired
        best_local = {"sigma": float(sigma), "kl": float(kl)}
        if best["sigma"] is None or kl < best["kl"]:
            best.update(best_local)

    return {
        "prior_sigma0": float(sigma0),
        "posterior_sigma_best": float(best["sigma"]),
        "kl_best": float(best["kl"]),
        "train_err_used": float(train_err),
        "delta": float(delta),
        "param_dim": int(d),
    }


# ---- Compression/MDL proxy ----
def _quantize_tensor(t: np.ndarray, bits: int) -> Tuple[bytes, float]:
    """
    Symmetric uniform quantization: q = round(t/scale), scale = maxabs/(2^{bits-1}-1)
    Return (bytes, scale).
    """
    maxabs = float(np.max(np.abs(t))) if t.size > 0 else 0.0
    if maxabs < 1e-12:
        scale = 1.0
        q = np.zeros_like(t, dtype=np.int8 if bits <= 8 else np.int16)
    else:
        qmax = (2 ** (bits - 1) - 1)
        scale = maxabs / qmax
        q = np.round(t / scale).astype(np.int16)
        q = np.clip(q, -qmax, qmax)
        if bits <= 8:
            q = q.astype(np.int8)
        else:
            q = q.astype(np.int16)
    return q.tobytes(), float(scale)


def compressed_size_proxy(model: nn.Module, bits_list=(8,), sparsity_list=(0.0, 0.5, 0.8)) -> Dict[str, Any]:
    """
    Grid over (bits, sparsity). Prune by magnitude globally per tensor (simple), quantize, then zlib compress.
    Returns best (smallest) compressed byte size and settings.
    """
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

    best = {"bytes": None, "bits": None, "sparsity": None, "raw_bytes": None}
    for bits in bits_list:
        for sp in sparsity_list:
            payload = bytearray()
            raw_count = 0

            for k, arr in sd.items():
                if arr.dtype not in (np.float32, np.float64, np.float16):
                    continue
                x = arr.astype(np.float32, copy=True)
                raw_count += x.nbytes

                # prune
                if sp > 0.0:
                    flat = np.abs(x).reshape(-1)
                    if flat.size > 0:
                        thr = np.quantile(flat, sp)
                        x[np.abs(x) <= thr] = 0.0

                b, scale = _quantize_tensor(x, bits=bits)
                # store: name hash length (ignored), scale float32, then bytes
                payload += np.float32(scale).tobytes()
                payload += b

            comp = zlib.compress(bytes(payload), level=9)
            comp_bytes = len(comp)
            if best["bytes"] is None or comp_bytes < best["bytes"]:
                best = {"bytes": comp_bytes, "bits": bits, "sparsity": float(sp), "raw_bytes": int(raw_count)}

    return best


def occam_mdl_bound(emp_err: float, code_bytes: int, n: int, delta: float = 0.05) -> float:
    """
    Simple Occam-style bound proxy:
      true_err <= emp_err + sqrt((DL + log(1/delta)) / (2n))
    where DL measured in nats; here we treat bytes as bits-ish proxy.
    """
    if n <= 0:
        return 1.0
    # convert bytes to bits then to nats ~ bits * ln2
    dl_nats = float(code_bytes * 8.0 * math.log(2.0))
    rad = math.sqrt((dl_nats + math.log(1.0 / max(delta, 1e-12))) / (2.0 * n))
    return float(min(1.0, emp_err + rad))


# ---- Stability proxy ----
def sgd_stability_proxy(lr: float, epochs: int, n_train: int, weight_decay: float) -> float:
    """
    Not a formal deep-net bound; a monotone proxy often used in discussions.
    """
    return float((lr * epochs) / max(1, n_train) * (1.0 / max(weight_decay, 1e-12)))


def grad_norm_probe(model: nn.Module, loader: DataLoader, device: str, num_batches: int = 5) -> Dict[str, float]:
    """
    Quick gradient norm probe on a few batches (cross-entropy).
    """
    model.train(False)
    norms = []
    for bi, (xb, yb) in enumerate(tqdm(loader, desc="Grad probe", leave=False, disable=True)):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        for p in model.parameters():
            if p.grad is not None:
                p.grad.zero_()

        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        loss.backward()

        sq = 0.0
        for p in model.parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            sq += float((g * g).sum().item())
        norms.append(math.sqrt(sq))

        if bi + 1 >= num_batches:
            break

    if len(norms) == 0:
        return {"grad_norm_mean": float("nan"), "grad_norm_std": float("nan")}
    return {
        "grad_norm_mean": float(np.mean(norms)),
        "grad_norm_std": float(np.std(norms)),
    }


# ---- Sharpness proxy ----
def sharpness_proxy_one_step(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    rho: float = 0.05,
    num_batches: int = 5,
) -> Dict[str, float]:
    """
    One-step adversarial weight perturbation along gradient direction:
      eps = rho * grad / ||grad||
    Sharpness ~ mean(loss(w+eps) - loss(w)).
    """
    model.eval()
    deltas = []
    base_losses = []
    for bi, (xb, yb) in enumerate(tqdm(loader, desc="Sharpness", leave=False, disable=True)):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        # compute grads
        for p in model.parameters():
            if p.grad is not None:
                p.grad.zero_()

        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        loss.backward()

        # grad norm
        gnorm_sq = 0.0
        for p in model.parameters():
            if p.grad is None:
                continue
            gnorm_sq += float((p.grad.detach() ** 2).sum().item())
        gnorm = math.sqrt(max(gnorm_sq, 1e-12))

        # apply perturbation
        eps_store = []
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is None:
                    eps_store.append(None)
                    continue
                eps = (rho / gnorm) * p.grad.detach()
                p.add_(eps)
                eps_store.append(eps)

        # perturbed loss
        with torch.no_grad():
            logits2 = model(xb)
            loss2 = F.cross_entropy(logits2, yb)

        # restore
        with torch.no_grad():
            for p, eps in zip(model.parameters(), eps_store):
                if eps is None:
                    continue
                p.sub_(eps)

        deltas.append(float((loss2 - loss).item()))
        base_losses.append(float(loss.item()))
        if bi + 1 >= num_batches:
            break

    if len(deltas) == 0:
        return {"sharp_delta_mean": float("nan"), "sharp_delta_std": float("nan")}
    return {
        "sharp_delta_mean": float(np.mean(deltas)),
        "sharp_delta_std": float(np.std(deltas)),
        "base_loss_mean": float(np.mean(base_losses)),
    }


# -----------------------------
# One place to compute all “bound candidate” measures for a model
# -----------------------------
def compute_bound_candidates(
    model: nn.Module,
    train_loader_eval: DataLoader,
    test_loader_eval: DataLoader,
    device: str,
    n_train: int,
    lr_for_proxy: float,
    epochs_for_proxy: int,
    wd_for_proxy: float,
    delta: float = 0.05,
) -> Dict[str, Any]:
    # weight norms
    wstats = weight_norms_and_spectral(model, spec_iters=20)

    # margins (raw + normalized by prod_spec)
    m_train = margin_stats(model, train_loader_eval, device=device)
    m_test = margin_stats(model, test_loader_eval, device=device)

    m_train_norm = normalized_margin_stats(m_train, wstats["prod_spec"])
    m_test_norm = normalized_margin_stats(m_test, wstats["prod_spec"])

    # spectral×margin proxies (use q10)
    bart = bartlett_spec_margin_proxy(
        n=n_train,
        prod_spec=wstats["prod_spec"],
        sum_fro_over_spec_sq=wstats["sum_fro_over_spec_sq"],
        margin_q10=float(m_train.get("q10", 0.0)),
    )
    neys = neys_fro_margin_proxy(
        n=n_train,
        per_layer=wstats["per_layer"],
        margin_q10=float(m_train.get("q10", 0.0)),
    )

    # PAC-Bayes (needs train 0-1 error)
    train_err = 1.0 - float(m_train.get("acc", 0.0))
    pb = pacbayes_gaussian_bound(model, train_err=train_err, delta=delta, sigma0=0.1)

    # turn KL into an actual PAC-Bayes-kl upper bound with your n_train
    pb_bound = pacbayes_kl_upper_bound(emp_err=train_err, kl_div=pb["kl_best"], n=n_train, delta=delta)

    # compression/MDL proxy + simple occam bound proxy
    comp = compressed_size_proxy(model, bits_list=(8,), sparsity_list=(0.0, 0.5, 0.8))
    mdl_bound = occam_mdl_bound(emp_err=train_err, code_bytes=int(comp["bytes"]), n=n_train, delta=delta)

    # stability proxy + grad probe
    stab = sgd_stability_proxy(lr=lr_for_proxy, epochs=epochs_for_proxy, n_train=n_train, weight_decay=wd_for_proxy)
    gprobe = grad_norm_probe(model, train_loader_eval, device=device, num_batches=5)

    # sharpness proxy
    sharp = sharpness_proxy_one_step(model, train_loader_eval, device=device, rho=0.05, num_batches=5)

    return {
        "weight_stats": wstats,
        "margins_train": m_train,
        "margins_test": m_test,
        "margins_train_normalized": m_train_norm,
        "margins_test_normalized": m_test_norm,
        "proxy_bartlett_spec_margin": float(bart),
        "proxy_neys_fro_margin": float(neys),
        "pacbayes": pb,
        "pacbayes_kl_upper_bound": float(pb_bound),
        "compression_proxy": comp,
        "mdl_occam_upper_bound": float(mdl_bound),
        "sgd_stability_proxy": float(stab),
        "grad_norm_probe": gprobe,
        "sharpness_proxy": sharp,
    }


# -----------------------------
# Experiment runner per seed
# -----------------------------
def run_one_seed(args, seed: int) -> Dict[str, Any]:
    set_seed(seed)
    device = args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    print(f"\n==================== SEED {seed}  device={device} ====================")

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

    # Datasets + loaders
    train_ds_aug = CIFAR10Plain(args.root, train=True, transform=tf_train_aug)
    train_ds_det = CIFAR10Plain(args.root, train=True, transform=tf_det)
    test_ds_det  = CIFAR10Plain(args.root, train=False, transform=tf_det)

    n_train = len(train_ds_det)

    # Use persistent_workers for efficiency when num_workers > 0
    persistent = args.num_workers > 0
    prefetch = 2 if args.num_workers > 0 else None
    
    train_loader_aug = DataLoader(train_ds_aug, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=False,
                                  persistent_workers=persistent, prefetch_factor=prefetch)
    train_loader_det = DataLoader(train_ds_det, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=False,
                                  persistent_workers=persistent, prefetch_factor=prefetch)

    train_eval_det = DataLoader(train_ds_det, batch_size=args.eval_batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True, drop_last=False,
                                persistent_workers=persistent, prefetch_factor=prefetch)
    test_loader_det = DataLoader(test_ds_det, batch_size=args.eval_batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True, drop_last=False,
                                 persistent_workers=persistent, prefetch_factor=prefetch)

    # Baseline model
    base = resnet18_cifar10(num_classes=10).to(device)

    print("\n=== Train baseline (with augmentation) ===")
    train_epochs(
        base, train_loader_aug, device=device,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        momentum=args.momentum, log_every=args.log_every,
        bn_eval_all=False
    )

    print("\n=== Evaluate baseline (deterministic) ===")
    if args.bn_recal_before_eval:
        bn_recalibrate(base, train_eval_det, device=device)
    base_train = evaluate(base, train_eval_det, device=device)
    base_test  = evaluate(base, test_loader_det, device=device)
    print("baseline train:", base_train)
    print("baseline test: ", base_test)

    base_sd = {k: v.detach().cpu() for k, v in base.state_dict().items()}

    # fixed scramble rules per site (x-only)
    # scramble_seed is separate from training seed so you can reuse across seeds if desired
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(args.scramble_seed))

    site_to_rule = {}
    for site in args.sites:
        C = infer_C_from_site(site)
        P = make_derangement(C, gen=gen).to(torch.long)
        site_to_rule[site] = ScrambleRule(P=P)

    # patterns: only L3, L4, L3+L4
    patterns = [
        ("baseline", []),
        ("perm_L3", ["layer3.0.bn1"]),
        ("perm_L4", ["layer4.0.bn1"]),
        ("perm_L3L4", ["layer3.0.bn1", "layer4.0.bn1"]),
    ]

    results: Dict[str, Any] = {
        "seed": int(seed),
        "config": vars(args),
        "baseline": {"train": base_train, "test": base_test},
        "conditions": {},
        "conditions_order": [p[0] for p in patterns],
    }

    # Helper to build model (plain or wrapped) from base weights
    def build_model(selected_sites: List[str]) -> Tuple[nn.Module, Optional[PermutedAtBNMultiX]]:
        m = resnet18_cifar10(num_classes=10).to(device)
        m.load_state_dict(base_sd, strict=True)
        if len(selected_sites) == 0:
            return m, None
        site_to_bn = {s: get_intervention_bn(m, s) for s in selected_sites}
        rule_map = {s: site_to_rule[s] for s in selected_sites}
        wrap = PermutedAtBNMultiX(
            base=m, site_to_bn=site_to_bn, site_to_rule=rule_map,
            gate_mode=args.gate_mode, tau=args.tau, topk=args.topk
        ).to(device)
        return wrap, wrap

    def extract_base_state_dict(model_run: nn.Module) -> Dict[str, torch.Tensor]:
        if isinstance(model_run, PermutedAtBNMultiX):
            sd = model_run.base.state_dict()
        else:
            sd = model_run.state_dict()
        return {k: v.detach().cpu() for k, v in sd.items()}

    def load_into_new_base(sd_cpu: Dict[str, torch.Tensor]) -> nn.Module:
        m = resnet18_cifar10(num_classes=10).to(device)
        m.load_state_dict(sd_cpu, strict=True)
        return m

    # run conditions
    for cname, selected_sites in patterns:
        print(f"\n>>> Condition: {cname} sites={selected_sites}")
        results["conditions"][cname] = {"sites": selected_sites}

        if cname == "baseline":
            # bound candidates for baseline
            bnd = compute_bound_candidates(
                base, train_eval_det, test_loader_det, device=device,
                n_train=n_train, lr_for_proxy=args.lr, epochs_for_proxy=args.epochs, wd_for_proxy=args.weight_decay
            )
            results["conditions"][cname]["no_refit"] = {"train": base_train, "test": base_test}
            results["conditions"][cname]["bounds_no_refit"] = bnd
            continue

        # --- no refit (same weights + intervention) ---
        print("=== Scrambled (no refit) ===")
        model_run, wrapper = build_model(selected_sites)
        try:
            if args.bn_recal_before_eval:
                bn_recalibrate(model_run, train_eval_det, device=device)
            tr = evaluate(model_run, train_eval_det, device=device)
            te = evaluate(model_run, test_loader_det, device=device)
            results["conditions"][cname]["no_refit"] = {"train": tr, "test": te}
            print("no_refit train:", tr)
            print("no_refit test: ", te)

            bnd = compute_bound_candidates(
                model_run, train_eval_det, test_loader_det, device=device,
                n_train=n_train, lr_for_proxy=args.lr, epochs_for_proxy=0, wd_for_proxy=args.weight_decay
            )
            results["conditions"][cname]["bounds_no_refit"] = bnd
        finally:
            if wrapper is not None:
                wrapper.close()

        # --- refit FC only ---
        print(f"=== Refit FC only (epochs={args.refit_epochs_fc}) ===")
        model_run, wrapper = build_model(selected_sites)
        try:
            set_requires_grad_by_name(model_run, train_prefixes=["base.fc"] if isinstance(model_run, PermutedAtBNMultiX) else ["fc"])
            train_epochs(
                model_run, train_loader_det, device=device,
                epochs=args.refit_epochs_fc, lr=args.refit_lr, weight_decay=args.refit_weight_decay,
                momentum=args.momentum, log_every=args.log_every,
                bn_eval_all=True
            )
            if args.bn_recal_before_eval:
                bn_recalibrate(model_run, train_eval_det, device=device)
            tr = evaluate(model_run, train_eval_det, device=device)
            te = evaluate(model_run, test_loader_det, device=device)
            results["conditions"][cname]["refit_fc"] = {"train": tr, "test": te}
            print("refit_fc train:", tr)
            print("refit_fc test: ", te)
        finally:
            if wrapper is not None:
                wrapper.close()

        # --- refit downstream (layer4 + fc) ---
        print(f"=== Refit downstream (layer4+fc, epochs={args.refit_epochs_downstream}) ===")
        model_run, wrapper = build_model(selected_sites)
        sd_after_refit = None
        try:
            prefixes = ["base.layer4", "base.fc"] if isinstance(model_run, PermutedAtBNMultiX) else ["layer4", "fc"]
            set_requires_grad_by_name(model_run, train_prefixes=prefixes)

            train_epochs(
                model_run, train_loader_det, device=device,
                epochs=args.refit_epochs_downstream, lr=args.refit_lr, weight_decay=args.refit_weight_decay,
                momentum=args.momentum, log_every=args.log_every,
                bn_eval_all=True
            )
            if args.bn_recal_before_eval:
                bn_recalibrate(model_run, train_eval_det, device=device)
            tr = evaluate(model_run, train_eval_det, device=device)
            te = evaluate(model_run, test_loader_det, device=device)
            results["conditions"][cname]["refit_downstream"] = {"train": tr, "test": te}
            print("refit_downstream train:", tr)
            print("refit_downstream test: ", te)

            # bounds for scrambled-refit (this is your “scrambled retrain” point)
            bnd = compute_bound_candidates(
                model_run, train_eval_det, test_loader_det, device=device,
                n_train=n_train, lr_for_proxy=args.refit_lr, epochs_for_proxy=args.refit_epochs_downstream, wd_for_proxy=args.refit_weight_decay
            )
            results["conditions"][cname]["bounds_refit_downstream"] = bnd

            sd_after_refit = extract_base_state_dict(model_run)
        finally:
            if wrapper is not None:
                wrapper.close()

        # --- oracle restore (disable intervention) with BN recal ---
        if args.do_oracle_restore and sd_after_refit is not None:
            print("=== Oracle restore (no intervention) ===")
            base_after = load_into_new_base(sd_after_refit)

            tr0 = evaluate(base_after, train_eval_det, device=device)
            te0 = evaluate(base_after, test_loader_det, device=device)
            results["conditions"][cname]["oracle_restore"] = {"train": tr0, "test": te0}
            print("oracle_restore train:", tr0)
            print("oracle_restore test: ", te0)

            print("=== Oracle restore + BN recalibration ===")
            bn_recalibrate(base_after, train_eval_det, device=device)
            tr1 = evaluate(base_after, train_eval_det, device=device)
            te1 = evaluate(base_after, test_loader_det, device=device)
            results["conditions"][cname]["oracle_restore_bn_recal"] = {"train": tr1, "test": te1}
            print("oracle_restore_bn_recal train:", tr1)
            print("oracle_restore_bn_recal test: ", te1)

            results["conditions"][cname]["bn_recal_improvement"] = float(te1["acc"] - te0["acc"])

            # bounds for oracle-restore-bn-recal
            bnd = compute_bound_candidates(
                base_after, train_eval_det, test_loader_det, device=device,
                n_train=n_train, lr_for_proxy=0.0, epochs_for_proxy=0, wd_for_proxy=args.refit_weight_decay
            )
            results["conditions"][cname]["bounds_oracle_restore_bn_recal"] = bnd

    return results


# -----------------------------
# Aggregate across seeds
# -----------------------------
def aggregate_across_seeds(all_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not all_runs:
        return {}
    conds = all_runs[0]["conditions_order"]

    def get_acc(run, cond, stage):
        return run["conditions"][cond].get(stage, {}).get("test", {}).get("acc", None)

    agg = {"conditions_order": conds, "by_condition": {}}
    for cond in conds:
        agg["by_condition"][cond] = {}
        for stage in ["no_refit", "refit_downstream", "oracle_restore_bn_recal"]:
            vals = []
            for r in all_runs:
                v = get_acc(r, cond, stage)
                if v is not None:
                    vals.append(float(v))
            if vals:
                agg["by_condition"][cond][stage] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "n": int(len(vals)),
                }
    return agg


# -----------------------------
# Distributed runner wrapper
# -----------------------------
def run_seed_on_gpu(args, seed: int, gpu_id: int, result_queue: Queue, total_parallel: int):
    """
    Wrapper to run a single seed on a specific GPU and return result via queue.
    """
    try:
        # Set environment variables to limit CPU thread usage per process
        # This prevents CPU oversubscription when running multiple processes
        import os as os_env
        os_env.environ['OMP_NUM_THREADS'] = '4'
        os_env.environ['MKL_NUM_THREADS'] = '4'
        os_env.environ['NUMEXPR_NUM_THREADS'] = '4'
        
        # Override device to use specific GPU
        original_device = args.device
        original_num_workers = args.num_workers
        
        args.device = f"cuda:{gpu_id}"
        
        # Reduce num_workers when running in parallel to avoid CPU/IO bottleneck
        # Distribute available workers across parallel processes
        args.num_workers = max(2, args.num_workers // total_parallel)
        
        print(f"[GPU {gpu_id}] Seed {seed}: Using {args.num_workers} workers per DataLoader")
        
        result = run_one_seed(args, seed)
        result_queue.put((seed, result, None))
        
        # Restore original settings
        args.device = original_device
        args.num_workers = original_num_workers
    except Exception as e:
        import traceback
        error_msg = f"Error in seed {seed} on GPU {gpu_id}:\n{traceback.format_exc()}"
        result_queue.put((seed, None, error_msg))


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./out_theory_bounds")
    ap.add_argument("--device", type=str, default="cuda")

    # seeds
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3,4])

    # baseline training
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--log_every", type=int, default=5)

    # gate definition
    ap.add_argument("--gate_mode", type=str, default="tau", choices=["tau", "topk"])
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--topk", type=int, default=64)

    # sites (keep only L3/L4)
    ap.add_argument("--sites", type=str, nargs="+", default=["layer3.0.bn1", "layer4.0.bn1"])

    # scramble rule seed (fixed P per run/site)
    ap.add_argument("--scramble_seed", type=int, default=123)
    ap.add_argument("--swaps_per_row", type=float, default=32.0)  # accepted swaps = swaps_per_row * N_total
    ap.add_argument("--max_tries_per_accept", type=int, default=50)

    # refit
    ap.add_argument("--refit_epochs_fc", type=int, default=80)
    ap.add_argument("--refit_epochs_downstream", type=int, default=80)
    ap.add_argument("--refit_lr", type=float, default=1e-3)
    ap.add_argument("--refit_weight_decay", type=float, default=1e-4)

    # eval controls
    ap.add_argument("--bn_recal_before_eval", action="store_true",
                    help="Run BN recalibration pass before each evaluation (recommended).")
    ap.add_argument("--do_oracle_restore", action="store_true",
                    help="After scrambled downstream refit, evaluate same weights with intervention removed + BN recal.")
    ap.add_argument("--num_gpus", type=int, default=4,
                    help="Number of GPUs to use for parallel execution.")
    ap.add_argument("--no_parallel", action="store_true",
                    help="Disable parallel execution across GPUs (run sequentially).")

    args = ap.parse_args()

    for s in args.sites:
        if s not in SITE_TO_CHANNELS:
            raise ValueError(f"Unsupported site: {s}. Supported: {list(SITE_TO_CHANNELS.keys())}")
    # force focus on L3/L4
    args.sites = [s for s in args.sites if s in ["layer3.0.bn1", "layer4.0.bn1"]]
    if not args.sites:
        raise ValueError("No valid sites left after filtering to L3/L4.")

    ensure_dir(args.outdir)

    all_runs = []
    
    if args.no_parallel:
        # Sequential execution (original behavior)
        print(f"Running {len(args.seeds)} seeds sequentially...")
        for seed in args.seeds:
            r = run_one_seed(args, seed=int(seed))
            all_runs.append(r)

            out_json = os.path.join(args.outdir, f"results_seed{seed}.json")
            with open(out_json, "w") as f:
                json.dump(r, f, indent=2)
            print(f"Saved: {out_json}")
    else:
        # Parallel execution across GPUs
        num_parallel = min(len(args.seeds), args.num_gpus)
        print(f"Running {len(args.seeds)} seeds in parallel across {num_parallel} GPUs...")
        print(f"Adjusting num_workers from {args.num_workers} to {max(1, args.num_workers // num_parallel)} per process")
        
        result_queue = Queue()
        processes = []
        
        # Launch processes
        for i, seed in enumerate(args.seeds):
            gpu_id = i % args.num_gpus  # Round-robin GPU assignment
            print(f"Launching seed {seed} on GPU {gpu_id}...")
            
            p = Process(target=run_seed_on_gpu, args=(args, int(seed), gpu_id, result_queue, num_parallel))
            p.start()
            processes.append((p, seed))
        
        # Collect results
        completed = 0
        results_dict = {}
        
        while completed < len(args.seeds):
            seed, result, error = result_queue.get()
            completed += 1
            
            if error is not None:
                print(f"\n{'='*60}")
                print(f"ERROR in seed {seed}:")
                print(error)
                print(f"{'='*60}\n")
                continue
            
            results_dict[seed] = result
            print(f"Completed seed {seed} ({completed}/{len(args.seeds)})")
            
            # Save individual result immediately
            out_json = os.path.join(args.outdir, f"results_seed{seed}.json")
            with open(out_json, "w") as f:
                json.dump(result, f, indent=2)
            print(f"Saved: {out_json}")
        
        # Wait for all processes to finish
        for p, seed in processes:
            p.join()
        
        # Sort results by seed order
        all_runs = [results_dict[seed] for seed in args.seeds if seed in results_dict]

    agg = aggregate_across_seeds(all_runs)
    out_agg = os.path.join(args.outdir, "results_aggregate.json")
    with open(out_agg, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"\nSaved aggregate: {out_agg}")

    print("\n==================== AGGREGATE (test acc mean±std) ====================")
    for cond, stages in agg.get("by_condition", {}).items():
        print(f"\n{cond}")
        for stage, st in stages.items():
            print(f"  {stage:>20s}: {st['mean']:.4f} ± {st['std']:.4f} (n={st['n']})")


if __name__ == "__main__":
    # Required for multiprocessing to work properly
    import multiprocessing
    multiprocessing.set_start_method('spawn', force=True)
    main()
