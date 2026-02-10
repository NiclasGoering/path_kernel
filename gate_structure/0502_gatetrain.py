# gate_optimizer_svhn_mlp.py
# Full training script (no argparse). Edit hyperparams in main().
#
# What this implements:
# - 4-hidden-layer FFNN on SVHN
# - Explicit slow gate parameters u^(ℓ) (per-unit offsets) that shift ReLU thresholds
# - Two-timescale training: train W for nW_epochs with gates fixed, then train gates for nG_epochs with W frozen
# - Gate optimization uses SGD (not MCMC)
# - Gate objective includes:
#     (1) task loss (CE or MSE; you can set weight to 0)
#     (2) within-class attraction + between-class repulsion via centroid-contrastive term
#     (3) routing entropy penalty (discourage coin-flip gates / route-per-example)
#     (4) stability penalty (input-noise invariance of gates)
#     (5) usage balance (avoid dead / all-on gates)
# - Supports modes: weights-only, gates-only, or both
#
# Note: using u as additive offsets means gate updates also change activation magnitudes
# (like slow biases). This is the cleanest differentiable "gate knob" for SGD.

import json
import os
import time
import math
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import torchvision
import torchvision.transforms as T


# -----------------------------
# Utilities
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


def one_hot(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(y, num_classes=num_classes).float()


def binary_entropy(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # p in [0,1]
    p = p.clamp(eps, 1 - eps)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))


def unpack_batch(batch):
    if len(batch) == 2:
        x, y = batch
        x2 = None
    elif len(batch) == 3:
        x, y, x2 = batch
    else:
        raise ValueError("Unexpected batch size; expected 2 or 3 items.")
    return x, y, x2


def build_structured_augment(cfg):
    # Structured "noise" via data augmentation (applied only for stability loss)
    aug_list = []
    if cfg.aug_crop_padding > 0:
        aug_list.append(T.RandomCrop(size=cfg.aug_crop_size, padding=cfg.aug_crop_padding))
    if cfg.aug_hflip_p > 0.0:
        aug_list.append(T.RandomHorizontalFlip(p=cfg.aug_hflip_p))
    if (
        cfg.aug_affine_degrees != 0.0
        or cfg.aug_affine_translate != 0.0
        or cfg.aug_affine_scale_min != 1.0
        or cfg.aug_affine_scale_max != 1.0
        or cfg.aug_affine_shear != 0.0
    ):
        aug_list.append(
            T.RandomAffine(
                degrees=cfg.aug_affine_degrees,
                translate=(cfg.aug_affine_translate, cfg.aug_affine_translate),
                scale=(cfg.aug_affine_scale_min, cfg.aug_affine_scale_max),
                shear=cfg.aug_affine_shear,
            )
        )
    if cfg.aug_color_jitter_p > 0.0:
        aug_list.append(
            T.RandomApply(
                [T.ColorJitter(
                    brightness=cfg.aug_brightness,
                    contrast=cfg.aug_contrast,
                    saturation=cfg.aug_saturation,
                    hue=cfg.aug_hue,
                )],
                p=cfg.aug_color_jitter_p,
            )
        )
    if cfg.aug_gray_p > 0.0:
        aug_list.append(T.RandomGrayscale(p=cfg.aug_gray_p))
    if cfg.aug_perspective_p > 0.0:
        aug_list.append(T.RandomPerspective(distortion_scale=cfg.aug_perspective_scale, p=cfg.aug_perspective_p))
    if cfg.aug_blur_p > 0.0:
        aug_list.append(T.RandomApply([T.GaussianBlur(kernel_size=cfg.aug_blur_kernel, sigma=cfg.aug_blur_sigma)], p=cfg.aug_blur_p))
    if cfg.aug_erasing_p > 0.0:
        aug_list.append(
            T.RandomErasing(
                p=cfg.aug_erasing_p,
                scale=cfg.aug_erasing_scale,
                ratio=cfg.aug_erasing_ratio,
                value="random",
            )
        )
    if len(aug_list) == 0:
        return None
    return T.Compose(aug_list)


def apply_structured_noise(x: torch.Tensor, cfg) -> torch.Tensor:
    # x: [B, D] normalized, flattened
    B = x.size(0)
    x_img = x.view(B, 3, 32, 32)
    aug = build_structured_augment(cfg)
    if aug is None:
        return x_img.view(B, -1)
    # Apply per-image; torchvision transforms operate on single images
    if cfg.aug_on_cpu:
        x_img_cpu = x_img.cpu()
        x_out = torch.stack([aug(x_img_cpu[i]) for i in range(B)], dim=0)
        return x_out.to(x.device).view(B, -1)
    x_out = torch.stack([aug(x_img[i]) for i in range(B)], dim=0)
    return x_out.view(B, -1)


def precompute_augmented_cache(dataset, cfg, batch_size: int, num_workers: int, mean, std):
    aug = build_structured_augment(cfg)
    if aug is None:
        return None
    normalize = T.Normalize(mean, std)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    n = len(dataset)
    x_base = torch.empty(n, 3, 32, 32, dtype=torch.float32)
    x_aug = torch.empty_like(x_base)
    y_all = torch.empty(n, dtype=torch.long)
    idx = 0
    for x, y in loader:
        b = x.size(0)
        x_base[idx:idx + b] = torch.stack([normalize(x[i]) for i in range(b)], dim=0)
        x_aug[idx:idx + b] = torch.stack([normalize(aug(x[i])) for i in range(b)], dim=0)
        y_all[idx:idx + b] = y
        idx += b
    return x_base, y_all, x_aug


# -----------------------------
# Model: Gate-MLP
# -----------------------------
class GateMLP(nn.Module):
    """
    4-hidden-layer FFNN with ReLU and additive gate offsets u^(ℓ):
        z^(ℓ) = W^(ℓ) h^(ℓ-1) + b^(ℓ)
        zhat^(ℓ) = z^(ℓ) + u^(ℓ)     (broadcast over batch)
        h^(ℓ) = ReLU(zhat^(ℓ))

    We also expose a differentiable "gate code":
        g_soft^(ℓ) = sigmoid( zhat^(ℓ) / tau_gate )
    and concatenate across layers: g_code ∈ (0,1)^(sum widths).
    """
    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        gate_init_std: float = 0.0,
    ):
        super().__init__()
        dims = [in_dim] + hidden_dims + [out_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i+1]) for i in range(len(dims) - 1)])

        # gate offsets for hidden layers only (exclude output layer)
        self.u = nn.ParameterList([
            nn.Parameter(torch.empty(hidden_dims[i]).normal_(mean=0.0, std=gate_init_std))
            for i in range(len(hidden_dims))
        ])

        self.hidden_dims = hidden_dims
        self.in_dim = in_dim
        self.out_dim = out_dim

    def weight_parameters(self):
        # All linear layers parameters
        return self.layers.parameters()

    def gate_parameters(self):
        return self.u.parameters()

    def freeze_weights(self, freeze: bool = True):
        for p in self.layers.parameters():
            p.requires_grad_(not freeze)

    def freeze_gates(self, freeze: bool = True):
        for p in self.u.parameters():
            p.requires_grad_(not freeze)

    def forward(self, x: torch.Tensor, tau_gate: float = 1.0, return_gates: bool = False):
        # x: [B, in_dim]
        h = x
        gate_chunks = []
        # hidden layers
        for ell, layer in enumerate(self.layers[:-1]):
            z = layer(h)                         # [B, d]
            zhat = z + self.u[ell].unsqueeze(0)   # broadcast [1,d]
            h = F.relu(zhat)
            if return_gates:
                g_soft = torch.sigmoid(zhat / tau_gate)
                gate_chunks.append(g_soft)
        # output layer (no gate offset)
        logits = self.layers[-1](h)
        if not return_gates:
            return logits
        g_code = torch.cat(gate_chunks, dim=1) if gate_chunks else None
        return logits, g_code


# -----------------------------
# Data
# -----------------------------
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)


def make_svhn_loaders(batch_size: int, num_workers: int, root: str = "./data"):
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(SVHN_MEAN, SVHN_STD),
    ])

    train_set = torchvision.datasets.SVHN(root=root, split="train", download=True, transform=transform)
    test_set  = torchvision.datasets.SVHN(root=root, split="test", download=True, transform=transform)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False
    )
    return train_loader, test_loader


# -----------------------------
# Losses for gate optimization
# -----------------------------
@torch.no_grad()
def compute_class_centroids_gcode(
    model: GateMLP,
    loader: DataLoader,
    device: torch.device,
    tau_gate: float,
    num_classes: int,
    use_amp: bool,
) -> torch.Tensor:
    """
    Compute class centroids μ_c of gate codes over the *entire* training set
    under current gate params u. Done under no_grad to avoid huge graphs.
    Returns: mu [C, D]
    """
    model.eval()
    sums = None
    counts = torch.zeros(num_classes, device=device, dtype=torch.float32)

    for batch in loader:
        x, y, _ = unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x = x.view(x.size(0), -1)

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, g = model(x, tau_gate=tau_gate, return_gates=True)
        else:
            _, g = model(x, tau_gate=tau_gate, return_gates=True)

        g = g.float()
        if sums is None:
            sums = torch.zeros(num_classes, g.size(1), device=device, dtype=torch.float32)

        for c in range(num_classes):
            mask = (y == c)
            if mask.any():
                sums[c] += g[mask].sum(dim=0)
                counts[c] += mask.sum()

    counts = counts.clamp_min(1.0).unsqueeze(1)
    mu = sums / counts
    return mu


def task_loss_fn(logits: torch.Tensor, y: torch.Tensor, kind: str, num_classes: int) -> torch.Tensor:
    if kind.lower() == "ce":
        return F.cross_entropy(logits, y)
    elif kind.lower() == "mse":
        y_oh = one_hot(y, num_classes=num_classes).to(logits.dtype)
        # MSE on logits after softmax is also common; but here keep it simple:
        probs = F.softmax(logits, dim=1)
        return F.mse_loss(probs, y_oh)
    else:
        raise ValueError(f"Unknown task loss kind: {kind}")


def gate_objective(
    logits: torch.Tensor,
    g_code: torch.Tensor,
    y: torch.Tensor,
    mu_centroids: torch.Tensor | None,
    cfg,
    num_classes: int,
) -> tuple[torch.Tensor, dict]:
    """
    Returns total gate loss and a dict of components.
    g_code: [B, D] in (0,1)
    mu_centroids: [C, D] in (0,1) (precomputed no_grad; treated as constant here)
    """
    B, D = g_code.shape
    comps = {}

    # (1) Task loss (can be weighted to 0)
    L_task = task_loss_fn(logits, y, cfg.task_loss_kind, num_classes)
    comps["L_task"] = L_task

    # (2) Within-class attraction + between-class repulsion
    # Use centroid-contrastive: each example should be most similar to its class centroid.
    # This is scalable and avoids O(B^2).
    if (mu_centroids is not None) and (cfg.w_sep != 0.0):
        g_n = F.normalize(g_code, dim=1)
        mu_n = F.normalize(mu_centroids, dim=1)
        sim_logits = (g_n @ mu_n.t()) / cfg.sep_temp  # [B,C]
        L_sep = F.cross_entropy(sim_logits, y)
    else:
        L_sep = g_code.new_tensor(0.0)
    comps["L_sep"] = L_sep

    # (3) Routing entropy penalty (discourage coin-flip gates)
    # Penalize average per-dimension Bernoulli entropy H(p_k) with p_k = mean_i g_ik.
    if cfg.w_ent != 0.0:
        p = g_code.mean(dim=0)              # [D]
        H = binary_entropy(p).mean()        # scalar
        L_ent = H
    else:
        L_ent = g_code.new_tensor(0.0)
    comps["L_ent"] = L_ent

    # (5) Usage balance / anti-degeneracy
    # Encourage mean gate usage to be near target_mean and discourage highly uneven usage.
    if cfg.w_bal != 0.0:
        p = g_code.mean(dim=0)
        L_mean = (p.mean() - cfg.target_mean_gate) ** 2
        L_var  = p.var(unbiased=False)  # penalize too-peaky / uneven usage
        L_bal = cfg.bal_mean_weight * L_mean + cfg.bal_var_weight * L_var
    else:
        L_bal = g_code.new_tensor(0.0)
    comps["L_bal"] = L_bal

    # Gate L2 regularization
    if cfg.w_u_l2 != 0.0:
        # handled outside (on parameters) or here as a placeholder
        L_u = g_code.new_tensor(0.0)
    else:
        L_u = g_code.new_tensor(0.0)
    comps["L_u_l2"] = L_u

    # Total (stability added outside since it needs a second forward)
    L_total_no_stab = (
        cfg.w_task * L_task
        + cfg.w_sep * L_sep
        + cfg.w_ent * L_ent
        + cfg.w_bal * L_bal
    )
    return L_total_no_stab, comps


# -----------------------------
# Train / Eval
# -----------------------------
@torch.no_grad()
def evaluate(model: GateMLP, loader: DataLoader, device: torch.device, use_amp: bool) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for batch in loader:
        x, y, _ = unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x = x.view(x.size(0), -1)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x, return_gates=False)
                loss = F.cross_entropy(logits, y)
        else:
            logits = model(x, return_gates=False)
            loss = F.cross_entropy(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy_from_logits(logits, y) * bs
        n += bs
    return total_loss / n, total_acc / n


def train_weights_epoch(model: GateMLP, loader: DataLoader, device: torch.device,
                        optimizer: torch.optim.Optimizer, use_amp: bool,
                        grad_clip: float | None = None):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n = 0

    for batch in loader:
        x, y, _ = unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x = x.view(x.size(0), -1)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x, return_gates=False)
                loss = F.cross_entropy(logits, y)
            loss.backward()
        else:
            logits = model(x, return_gates=False)
            loss = F.cross_entropy(logits, y)
            loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.weight_parameters(), grad_clip)

        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy_from_logits(logits.detach(), y) * bs
        n += bs

    return total_loss / n, total_acc / n


def train_gates_epoch(
    model: GateMLP,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    cfg,
    num_classes: int,
    mu_centroids: torch.Tensor | None,
    use_amp: bool,
    grad_clip: float | None = None,
):
    model.train()
    total = {k: 0.0 for k in ["L_total", "L_task", "L_sep", "L_ent", "L_bal", "L_stab", "acc"]}
    n = 0

    for batch in loader:
        x, y, x2_cached = unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x = x.view(x.size(0), -1)
        bs = x.size(0)

        optimizer.zero_grad(set_to_none=True)

        # First forward
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, g = model(x, tau_gate=cfg.tau_gate, return_gates=True)
        else:
            logits, g = model(x, tau_gate=cfg.tau_gate, return_gates=True)

        g = g.float()  # keep gate regularizers stable in fp32

        L_no_stab, comps = gate_objective(
            logits=logits.float(),
            g_code=g,
            y=y,
            mu_centroids=mu_centroids,
            cfg=cfg,
            num_classes=num_classes,
        )

        # (4) Stability penalty: gates should not change under tiny input noise
        if cfg.w_stab != 0.0:
            if cfg.noise_kind == "gaussian":
                noise = torch.randn_like(x) * cfg.noise_std
                x2 = (x + noise).clamp(cfg.input_clip_min, cfg.input_clip_max)
            elif cfg.noise_kind == "uniform":
                noise = (torch.rand_like(x) * 2 - 1.0) * cfg.noise_eps
                x2 = (x + noise).clamp(cfg.input_clip_min, cfg.input_clip_max)
            elif cfg.noise_kind == "augment":
                x2 = apply_structured_noise(x, cfg).clamp(cfg.input_clip_min, cfg.input_clip_max)
            elif cfg.noise_kind == "augment_cached":
                if x2_cached is None:
                    raise ValueError("augment_cached requires cached augmented x2 in the loader.")
                x2 = x2_cached.to(device, non_blocking=True).view(bs, -1)
                x2 = x2.clamp(cfg.input_clip_min, cfg.input_clip_max)
            else:
                raise ValueError("noise_kind must be 'gaussian', 'uniform', 'augment', or 'augment_cached'.")

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, g2 = model(x2, tau_gate=cfg.tau_gate, return_gates=True)
            else:
                _, g2 = model(x2, tau_gate=cfg.tau_gate, return_gates=True)

            g2 = g2.float()
            L_stab = (g - g2).abs().mean()
        else:
            L_stab = g.new_tensor(0.0)

        # Total
        L_total = L_no_stab + cfg.w_stab * L_stab

        # Optional L2 on gate parameters u (slow biases)
        if cfg.w_u_l2 != 0.0:
            u_l2 = 0.0
            for p in model.gate_parameters():
                u_l2 = u_l2 + (p ** 2).mean()
            L_total = L_total + cfg.w_u_l2 * u_l2

        L_total.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.gate_parameters(), grad_clip)

        optimizer.step()

        # logging
        with torch.no_grad():
            total["L_total"] += L_total.item() * bs
            total["L_task"]  += comps["L_task"].item() * bs
            total["L_sep"]   += comps["L_sep"].item() * bs
            total["L_ent"]   += comps["L_ent"].item() * bs
            total["L_bal"]   += comps["L_bal"].item() * bs
            total["L_stab"]  += L_stab.item() * bs
            total["acc"]     += accuracy_from_logits(logits.float(), y) * bs
            n += bs

    for k in total:
        total[k] /= max(1, n)
    return total


# -----------------------------
# Config
# -----------------------------
@dataclass
class GateCfg:
    # Gate code softness for regularizers
    tau_gate: float = 1.0

    # Gate objective weights
    w_task: float = 1.0   # set to 0.0 to remove direct datapoint/task signal
    w_sep: float = 1.0
    w_ent: float = 0.1
    w_stab: float = 0.2
    w_bal: float = 0.1
    w_u_l2: float = 0.0

    # Separation term (centroid-contrastive)
    sep_temp: float = 0.2

    # Entropy/balance targets
    target_mean_gate: float = 0.5
    bal_mean_weight: float = 1.0
    bal_var_weight: float = 1.0

    # Stability noise
    noise_kind: str = "gaussian"  # "gaussian", "uniform", "augment", or "augment_cached"
    noise_std: float = 0.02       # for gaussian
    noise_eps: float = 0.01       # for uniform in [-eps, eps]

    # Input clamp after noise (SVHN normalized inputs can exceed [-1,1]; keep wide)
    input_clip_min: float = -5.0
    input_clip_max: float = 5.0

    # Task loss kind for gate objective
    task_loss_kind: str = "ce"    # "ce" or "mse"

    # Structured augmentation noise (used when noise_kind == "augment" or "augment_cached")
    aug_on_cpu: bool = False
    aug_cache_batch_size: int = 512
    aug_cache_num_workers: int = 4
    aug_crop_size: int = 32
    aug_crop_padding: int = 4
    aug_hflip_p: float = 0.5
    aug_affine_degrees: float = 10.0
    aug_affine_translate: float = 0.1
    aug_affine_scale_min: float = 0.9
    aug_affine_scale_max: float = 1.1
    aug_affine_shear: float = 5.0
    aug_color_jitter_p: float = 0.5
    aug_brightness: float = 0.2
    aug_contrast: float = 0.2
    aug_saturation: float = 0.2
    aug_hue: float = 0.05
    aug_gray_p: float = 0.1
    aug_perspective_p: float = 0.2
    aug_perspective_scale: float = 0.2
    aug_blur_p: float = 0.2
    aug_blur_kernel: int = 3
    aug_blur_sigma: tuple = (0.1, 2.0)
    aug_erasing_p: float = 0.25
    aug_erasing_scale: tuple = (0.02, 0.15)
    aug_erasing_ratio: tuple = (0.3, 3.3)


# -----------------------------
# Main
# -----------------------------
def main():
    # -----------------
    # USER-EDITABLE HYPERPARAMETERS
    # -----------------
    # Output directory: train/test loss + config vs epoch and all gate loss terms are saved here
    out_dir = "out_0502_gateonlyboth"

    seed = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    set_seed(seed)

    # Data
    batch_size = 4096   # H100 can go higher
    num_workers = 8
    data_root = "./data"
    train_loader, test_loader = make_svhn_loaders(batch_size, num_workers, root=data_root)
    train_loader_gates = train_loader

    # Model
    in_dim = 3 * 32 * 32
    hidden_dims = [512, 512, 512, 512]   # "4-layer FFNN" as 4 hidden layers
    out_dim = 10
    gate_init_std = 0.0                  # try small e.g. 0.01 if you want
    model = GateMLP(in_dim, hidden_dims, out_dim, gate_init_std=gate_init_std).to(device)


    # Training schedule (two-timescale)
    num_cycles = 500          # cycles of [train W for nW_epochs] then [train gates for nG_epochs]
    nW_epochs = 100            # per cycle
    nG_epochs = 50           # per cycle

    # Modes (set exactly one True if you want)
    train_weights = True
    train_gates = True
    # Example: weights-only => train_gates=False
    # Example: gates-only   => train_weights=False

    # Optimizers
    lr_w = 0.005
    wd_w = 1e-4
    momentum_w = 0.9
    grad_clip_w = None
# add term that enforces 10 bundles in last layer or someting like this
    lr_g = 0.5               # gates (u) can use larger lr than weights
    wd_g = 0.0
    momentum_g = 0.9
    grad_clip_g = None


    # Gate objective hyperparams (EDIT HERE)
    gate_cfg = GateCfg(
        tau_gate=1.0,

        w_task=0.0,           # set to 0.0 to remove task datapoint signal from gate updates
        w_sep=0.1,            # label-using bundle alignment (centroid contrastive)
        w_ent=0.2,            # penalize high per-unit entropy
        w_stab=3.0,           # penalize gate changes under small input noise
        w_bal=2.0,            # keep usage sane
        w_u_l2=0.0,

        sep_temp=0.2,

        target_mean_gate=0.5,
        bal_mean_weight=1.0,
        bal_var_weight=1.0,

        noise_kind="augment_cached",
        noise_std=0.02,
        noise_eps=0.01,

        input_clip_min=-5.0,
        input_clip_max=5.0,

        task_loss_kind="ce",  # "ce" or "mse"
    )

    # AMP
    use_amp = True  # on H100, bfloat16 autocast is usually good

    # Create output dir and save full config
    os.makedirs(out_dir, exist_ok=True)
    run_config = {
        "out_dir": out_dir,
        "seed": seed,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "data_root": data_root,
        "in_dim": in_dim,
        "hidden_dims": hidden_dims,
        "out_dim": out_dim,
        "gate_init_std": gate_init_std,
        "num_cycles": num_cycles,
        "nW_epochs": nW_epochs,
        "nG_epochs": nG_epochs,
        "train_weights": train_weights,
        "train_gates": train_gates,
        "lr_w": lr_w,
        "wd_w": wd_w,
        "momentum_w": momentum_w,
        "grad_clip_w": grad_clip_w,
        "lr_g": lr_g,
        "wd_g": wd_g,
        "momentum_g": momentum_g,
        "grad_clip_g": grad_clip_g,
        "gate_cfg": asdict(gate_cfg),
        "use_amp": use_amp,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(run_config, f, indent=2)

    history = []  # list of {epoch, phase, train_loss, test_loss, train_acc, test_acc, gate terms...}

    if gate_cfg.noise_kind == "augment_cached":
        print("Precomputing structured augmentations for stability cache...")
        raw_train = torchvision.datasets.SVHN(
            root=data_root, split="train", download=True, transform=T.ToTensor()
        )
        cache = precompute_augmented_cache(
            raw_train,
            gate_cfg,
            batch_size=gate_cfg.aug_cache_batch_size,
            num_workers=gate_cfg.aug_cache_num_workers,
            mean=SVHN_MEAN,
            std=SVHN_STD,
        )
        if cache is None:
            raise ValueError("augment_cached selected but augmentation list is empty.")
        x_base, y_all, x_aug = cache
        train_dataset_cached = TensorDataset(x_base, y_all, x_aug)
        train_loader_gates = DataLoader(
            train_dataset_cached,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )

    # Build optimizers
    # Separate param sets cleanly.
    opt_w = torch.optim.SGD(
        list(model.weight_parameters()),
        lr=lr_w, momentum=momentum_w, weight_decay=wd_w, nesterov=True
    )
    #opt_g = torch.optim.SGD(
    #    list(model.gate_parameters()),
    #    lr=lr_g, momentum=momentum_g, weight_decay=wd_g, nesterov=True
    #)
    opt_g = torch.optim.AdamW(
        list(model.gate_parameters()),
        lr=lr_g, weight_decay=wd_g
    )
    # -----------------
    # Training loop
    # -----------------
    num_classes = out_dim

    # Initial eval
    tr_loss0, tr_acc0 = evaluate(model, train_loader, device, use_amp=use_amp)
    te_loss0, te_acc0 = evaluate(model, test_loader, device, use_amp=use_amp)
    print(f"[init] train loss {tr_loss0:.4f} acc {tr_acc0:.4f} | test loss {te_loss0:.4f} acc {te_acc0:.4f}")

    global_epoch = 0
    for cycle in range(num_cycles):
        print(f"\n=== Cycle {cycle+1}/{num_cycles} ===")

        # ---- Phase 1: Train weights, gates fixed ----
        if train_weights and nW_epochs > 0:
            model.freeze_gates(True)      # gates fixed
            model.freeze_weights(False)   # weights trainable

            for e in range(nW_epochs):
                global_epoch += 1
                t0 = time.time()
                tr_loss, tr_acc = train_weights_epoch(
                    model, train_loader, device, opt_w, use_amp=use_amp, grad_clip=grad_clip_w
                )
                te_loss, te_acc = evaluate(model, test_loader, device, use_amp=use_amp)
                dt = time.time() - t0
                record = {
                    "epoch": global_epoch,
                    "phase": "W",
                    "train_loss": tr_loss,
                    "test_loss": te_loss,
                    "train_acc": tr_acc,
                    "test_acc": te_acc,
                }
                history.append(record)
                with open(os.path.join(out_dir, "history.json"), "w") as f:
                    json.dump(history, f, indent=2)
                print(f"[W  ep {global_epoch:03d}] train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                      f"test loss {te_loss:.4f} acc {te_acc:.4f} | {dt:.1f}s")

        # ---- Phase 2: Train gates, weights frozen ----
        if train_gates and nG_epochs > 0:
            model.freeze_weights(True)    # weights fixed
            model.freeze_gates(False)     # gates trainable

            for e in range(nG_epochs):
                global_epoch += 1
                t0 = time.time()

                # Compute full-dataset class centroids of gate codes (no_grad, stable & scalable)
                mu = compute_class_centroids_gcode(
                    model=model,
                    loader=train_loader_gates,
                    device=device,
                    tau_gate=gate_cfg.tau_gate,
                    num_classes=num_classes,
                    use_amp=use_amp,
                )

                stats = train_gates_epoch(
                    model=model,
                    loader=train_loader_gates,
                    device=device,
                    optimizer=opt_g,
                    cfg=gate_cfg,
                    num_classes=num_classes,
                    mu_centroids=mu,
                    use_amp=use_amp,
                    grad_clip=grad_clip_g,
                )

                tr_loss, tr_acc = evaluate(model, train_loader, device, use_amp=use_amp)
                te_loss, te_acc = evaluate(model, test_loader, device, use_amp=use_amp)
                dt = time.time() - t0

                record = {
                    "epoch": global_epoch,
                    "phase": "G",
                    "train_loss": tr_loss,
                    "test_loss": te_loss,
                    "train_acc": tr_acc,
                    "test_acc": te_acc,
                    "L_total": stats["L_total"],
                    "L_task": stats["L_task"],
                    "L_sep": stats["L_sep"],
                    "L_ent": stats["L_ent"],
                    "L_bal": stats["L_bal"],
                    "L_stab": stats["L_stab"],
                }
                history.append(record)
                with open(os.path.join(out_dir, "history.json"), "w") as f:
                    json.dump(history, f, indent=2)

                print(f"[G  ep {global_epoch:03d}] "
                      f"Ltot {stats['L_total']:.4f} | "
                      f"task {stats['L_task']:.4f} sep {stats['L_sep']:.4f} ent {stats['L_ent']:.4f} "
                      f"bal {stats['L_bal']:.4f} stab {stats['L_stab']:.4f} | "
                      f"train acc {stats['acc']:.4f} | "
                      f"test loss {te_loss:.4f} acc {te_acc:.4f} | {dt:.1f}s")

        # Unfreeze for safety between cycles
        model.freeze_weights(False)
        model.freeze_gates(False)

    # Final eval
    tr_loss, tr_acc = evaluate(model, train_loader, device, use_amp=use_amp)
    te_loss, te_acc = evaluate(model, test_loader, device, use_amp=use_amp)
    print(f"\n[final] train loss {tr_loss:.4f} acc {tr_acc:.4f} | test loss {te_loss:.4f} acc {te_acc:.4f}")


if __name__ == "__main__":
    main()
