# Coding AI Prompt: Implement Gate-Freezing Ablation Study
# Objective:
# Implement a PyTorch/TensorFlow experiment to test whether gate dynamics or weight updates are causal for grokking. We will:
#
# Freeze gates, train weights: Keep ReLU gates fixed from a checkpoint, but allow weight gradients.
#
# Freeze weights, train gates: Keep weights fixed, but allow gates to update via a straight-through estimator (STE).
#
# Background:
#
# A "gate" is the binary activation pattern of a ReLU: g(x) = I(Wx + b > 0).
#
# The Path Kernel depends on these gates. We want to see if grokking requires gate updates.
#
# Step 1: Estimating Gates in a Forward Pass
# python
# def get_gates(model, x):
#     """
#     For a given input x, return the binary gate tensors for each ReLU layer.
#     Returns: dict[layer_name: torch.Tensor(shape=[batch_size, layer_dim])]
#     """
#     gates = {}
#     hooks = []
#
#     def hook_fn(layer_name):
#         def hook(module, input, output):
#             # For ReLU, gate = 1 if input > 0 else 0
#             gates[layer_name] = (input[0] > 0).float()  # binary
#         return hook
#
#     # Register hooks on each ReLU
#     for name, module in model.named_modules():
#         if isinstance(module, nn.ReLU):
#             hooks.append(module.register_forward_hook(hook_fn(name)))
#
#     # Forward pass
#     with torch.no_grad():
#         _ = model(x)
#
#     # Remove hooks
#     for h in hooks:
#         h.remove()
#
#     return gates
# Step 2: Freezing Gates During Training
# Option A: Store gates from a checkpoint and use them in forward pass.
#
# python
# class FrozenGateReLU(nn.Module):
#     """
#     A ReLU layer that uses pre-computed binary gates instead of dynamic ones.
#     """
#     def __init__(self, gate_tensor):
#         super().__init__()
#         self.gate = gate_tensor  # shape: [batch_size, dim]
#         self.gate.requires_grad = False
#
#     def forward(self, x):
#         # x: [batch_size, dim]
#         return x * self.gate  # element-wise multiplication with frozen gate
# Training loop with frozen gates:
#
# python
# # 1. Pick a checkpoint (e.g., at initialization or mid-training)
# checkpoint_gates = get_gates(model, train_loader.dataset[:batch_size])
#
# # 2. Replace ReLU layers with FrozenGateReLU
# for name, module in model.named_modules():
#     if isinstance(module, nn.ReLU):
#         # For simplicity, we use the same gate for all batches (may need per-batch mapping)
#         setattr(model, name, FrozenGateReLU(checkpoint_gates[name].mean(dim=0)))  # average over batch
#
# # 3. Train normally - only weights will update
# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# for epoch in range(epochs):
#     for x, y in train_loader:
#         optimizer.zero_grad()
#         out = model(x)
#         loss = criterion(out, y)
#         loss.backward()
#         optimizer.step()
# Step 3: Freezing Weights, Training Gates via Straight-Through Estimator
# We cannot directly backprop through a binary gate, but we can use a straight-through estimator (STE) by treating the gate as a
# differentiable function during backward pass.
#
# python
# class TrainableGateSTE(nn.Module):
#     """
#     A ReLU-like layer where the gate is computed via a learnable threshold
#     and trained via straight-through estimator.
#     """
#     def __init__(self, dim):
#         super().__init__()
#         self.threshold = nn.Parameter(torch.zeros(dim))  # learnable threshold per neuron
#
#     def forward(self, x):
#         # Forward: binary gate
#         gate = (x + self.threshold > 0).float()
#         # Backward: use STE - treat gate as identity in backward pass
#         ste_gate = gate + (x + self.threshold).detach() - (x + self.threshold).detach()
#         return x * ste_gate
# Training loop with frozen weights, trainable gates:
#
# python
# # 1. Freeze all weights
# for param in model.parameters():
#     param.requires_grad = False
#
# # 2. Replace ReLU layers with TrainableGateSTE
# for name, module in model.named_modules():
#     if isinstance(module, nn.ReLU):
#         dim = module.in_features if hasattr(module, 'in_features') else 512  # adjust
#         setattr(model, name, TrainableGateSTE(dim))
#
# # 3. Only gate parameters are trainable
# gate_params = [p for n, p in model.named_parameters() if 'threshold' in n]
# optimizer = torch.optim.Adam(gate_params, lr=0.01)
#
# for epoch in range(epochs):
#     for x, y in train_loader:
#         optimizer.zero_grad()
#         out = model(x)
#         loss = criterion(out, y)
#         loss.backward()
#         optimizer.step()
from __future__ import annotations

import argparse
import copy
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.modular_addition import ModularAdditionSpec, ModularAdditionDataset, make_splits
from src.data.mnist import MNISTSpec, MNISTDataset, make_mnist_splits
from src.kernels.path_kernel import PathKernelConfig, compute_path_kernel_matrix, center_kernel
from src.metrics.kta import kernel_target_alignment, compute_path_alignment_velocity, compute_rank_budget_allocation
from src.metrics.mobility import compute_gate_mobility, compute_gate_mobility_smooth
from src.metrics.ode import compute_ode_metrics, compute_gram, compute_context_kernel
from src.metrics.rank import RankConfig, kernel_rank_metrics
from src.metrics.stability import StabilityConfig, path_stability, path_stability_gaussian
from src.metrics.velocity import VelocityConfig, kernel_velocity_metrics
from src.models.mlp import MLPConfig, ReLUMLP
from src.models.smooth_gated_mlp import SmoothGatedMLPConfig, SmoothGatedMLP
from src.utils.config import load_json, apply_overrides, save_json
from src.utils.device import get_device
from src.utils.logging import CSVLogger
from src.utils.plots import plot_run_timeseries, plot_ablation_accuracy
from src.utils.seed import seed_all
# Higher-order metrics (shared with CNN)
from src.cnn.metrics.higher_order import (
    compute_higher_order_metrics,
    compute_label_relevance_decomposition,
    compute_top_pair_kta,
    flatten_higher_order_metrics,
)
from src.cnn.metrics.higher_order_plots import (
    plot_interaction_heatmap,
    plot_alignment_heatmap,
    plot_top_interactions_over_time,
    plot_all_higher_order_timeseries,
)
# Grokking-specific metrics
from src.metrics.grokking import (
    compute_topological_info_ratio,
    capture_model_state,
    compute_shapley_decomposition,
    compute_jacobian_decomposition,  # Legacy alias
    compute_gate_pattern_kernel_analysis,
    compute_swap_matrix,
    compute_swap_sensitivity_index,
    compute_gate_readout_score,
    compute_gate_separation,
    SwapState,
    SwapMode,
    BNMode,
)
from src.metrics.grokking_regression import compute_gate_distance_metrics
from src.metrics.grokking_plots import (
    plot_all_grokking_timeseries,
    plot_swap_matrix,
    plot_swap_asymmetry_matrix,
)
from src.metrics.memorization import (
    compute_gates,
    compute_Ktilde_top,
    compute_Ktilde_input,
    compute_Ktilde_path,
    compute_hat_and_leverage,
    compute_leverage_summary,
    sweep_lambda_effective_dimension,
    compute_dirichlet_energy,
    compute_memorization_metrics,
)
from src.regularization.gate_nuclear_norm import (
    GateNuclearNormConfig,
    GateNuclearNormRegularizer,
)
from src.regularization.ode_bottleneck import (
    OdeBottleneckConfig,
    OdeBottleneckRegularizer,
)
from src.cnn.regularization.schedules import RegularizationSchedule, compute_schedule_weight
from tqdm import tqdm


class FrozenGateWrapper(nn.Module):
    """ReLU MLP wrapper that uses gates from a frozen checkpoint model."""

    def __init__(self, weight_model: ReLUMLP, gate_model: ReLUMLP) -> None:
        super().__init__()
        self.weight_model = weight_model
        self.gate_model = gate_model
        self.cfg = weight_model.cfg
        self.hidden = weight_model.hidden
        self.bn = weight_model.bn
        self.out = weight_model.out
        for p in self.gate_model.parameters():
            p.requires_grad = False
        self.gate_model.eval()

    def train(self, mode: bool = True) -> "FrozenGateWrapper":
        self.weight_model.train(mode)
        self.gate_model.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_w = x
        h_g = x
        for i, lin in enumerate(self.weight_model.hidden):
            pre_w = lin(h_w)
            if self.weight_model.bn is not None:
                pre_w = self.weight_model.bn[i](pre_w)
            pre_g = self.gate_model.hidden[i](h_g)
            if self.gate_model.bn is not None:
                pre_g = self.gate_model.bn[i](pre_g)
            g = (pre_g > 0).to(dtype=pre_w.dtype)
            h_w = pre_w * g
            h_g = F.relu(pre_g)
        logits = self.weight_model.out(h_w) * float(self.weight_model.cfg.alpha)
        return logits

    @torch.no_grad()
    def forward_with_aux(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        gates: List[torch.Tensor] = []
        preacts: List[torch.Tensor] = []
        h_w = x
        h_g = x
        for i, lin in enumerate(self.weight_model.hidden):
            pre_w = lin(h_w)
            if self.weight_model.bn is not None:
                pre_w = self.weight_model.bn[i](pre_w)
            pre_g = self.gate_model.hidden[i](h_g)
            if self.gate_model.bn is not None:
                pre_g = self.gate_model.bn[i](pre_g)
            g = (pre_g > 0).to(dtype=pre_w.dtype)
            preacts.append(pre_w)
            gates.append(g)
            h_w = pre_w * g
            h_g = F.relu(pre_g)
        logits = self.weight_model.out(h_w) * float(self.weight_model.cfg.alpha)
        return logits, gates, h_w, preacts


class TrainableGateSTEWrapper(nn.Module):
    """ReLU MLP wrapper with trainable gate thresholds using STE."""

    def __init__(self, frozen_model: ReLUMLP) -> None:
        super().__init__()
        self.frozen_model = frozen_model
        self.cfg = frozen_model.cfg
        self.hidden = frozen_model.hidden
        self.bn = frozen_model.bn
        self.out = frozen_model.out
        device = next(frozen_model.parameters()).device
        self.thresholds = nn.ParameterList(
            [nn.Parameter(torch.zeros(layer.out_features, device=device)) for layer in frozen_model.hidden]
        )
        for p in self.frozen_model.parameters():
            p.requires_grad = False
        self.frozen_model.eval()

    def train(self, mode: bool = True) -> "TrainableGateSTEWrapper":
        super().train(mode)
        self.frozen_model.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, lin in enumerate(self.frozen_model.hidden):
            pre = lin(h)
            if self.frozen_model.bn is not None:
                pre = self.frozen_model.bn[i](pre)
            pre_shift = pre + self.thresholds[i]
            gate_hard = (pre_shift > 0).to(dtype=pre.dtype)
            ste_gate = gate_hard + pre_shift - pre_shift.detach()
            h = pre_shift * ste_gate
        logits = self.frozen_model.out(h) * float(self.frozen_model.cfg.alpha)
        return logits

    @torch.no_grad()
    def forward_with_aux(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        gates: List[torch.Tensor] = []
        preacts: List[torch.Tensor] = []
        h = x
        for i, lin in enumerate(self.frozen_model.hidden):
            pre = lin(h)
            if self.frozen_model.bn is not None:
                pre = self.frozen_model.bn[i](pre)
            pre_shift = pre + self.thresholds[i]
            gate_hard = (pre_shift > 0).to(dtype=pre.dtype)
            preacts.append(pre_shift)
            gates.append(gate_hard)
            h = pre_shift * gate_hard
        logits = self.frozen_model.out(h) * float(self.frozen_model.cfg.alpha)
        return logits, gates, h, preacts


def _set_requires_grad(params: List[nn.Parameter], requires_grad: bool) -> None:
    for p in params:
        p.requires_grad = requires_grad


def _trainable_params(module: nn.Module) -> List[nn.Parameter]:
    return [p for p in module.parameters() if p.requires_grad]


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def _unwrap_for_gates(model: nn.Module) -> nn.Module:
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return _unwrap_model(model)


def _ablation_base(model: nn.Module) -> nn.Module:
    if isinstance(model, FrozenGateWrapper):
        return model.weight_model
    if isinstance(model, TrainableGateSTEWrapper):
        return model.frozen_model
    return model


def _run_ablation_training(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    loss_fn: str,
    num_classes: int,
    epochs: int,
    batch_size: int,
    dtype: torch.dtype,
) -> None:
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(train_x), device=train_x.device)
        x_shuffled = train_x[perm]
        y_shuffled = train_y[perm]
        num_batches = (len(x_shuffled) + batch_size - 1) // batch_size
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(x_shuffled))
            x = x_shuffled[start_idx:end_idx]
            y = y_shuffled[start_idx:end_idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            if loss_fn == "mse":
                y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=dtype)
                loss = F.mse_loss(logits, y_onehot)
            else:
                loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return float((preds == y).float().mean().item())


def _relu_forward_with_ste_gates(
    model: ReLUMLP,
    x: torch.Tensor,
    tau: float,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    h = x
    gates: List[torch.Tensor] = []
    for i, lin in enumerate(model.hidden):
        pre = lin(h)
        if model.bn is not None:
            pre = model.bn[i](pre)
        g_soft = torch.sigmoid(pre / float(tau))
        g_hard = (pre > 0).to(dtype=pre.dtype)
        g = g_hard + g_soft - g_soft.detach()
        h = pre * g
        gates.append(g)
    logits = model.out(h) * float(model.cfg.alpha)
    return logits, gates


def _gate_cosine_within_between(
    gates: List[torch.Tensor],
    labels: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if labels.ndim != 1:
        raise ValueError("labels must be a 1D tensor.")
    B = labels.shape[0]
    if B < 2:
        nan = torch.tensor(float("nan"), device=labels.device, dtype=gates[0].dtype)
        return nan, nan
    gate_flat = torch.cat([g.reshape(B, -1) for g in gates], dim=1)
    gate_flat = gate_flat / (gate_flat.norm(dim=1, keepdim=True) + eps)
    S = gate_flat @ gate_flat.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(B, device=labels.device, dtype=torch.bool)
    within_mask = same & (~eye)
    between_mask = ~same
    nan = torch.tensor(float("nan"), device=labels.device, dtype=gate_flat.dtype)
    within_cos = S[within_mask].mean() if within_mask.any() else nan
    between_cos = S[between_mask].mean() if between_mask.any() else nan
    return within_cos, between_cos


def _sample_stratified_batch(
    X: torch.Tensor,
    y: torch.Tensor,
    class_indices: List[torch.Tensor],
    min_per_class: int,
    total_size: Optional[int],
    rng: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if min_per_class <= 0:
        raise ValueError("min_per_class must be > 0 for stratified sampling.")
    per_class_samples: List[torch.Tensor] = []
    for idx in class_indices:
        if idx.numel() == 0:
            continue
        if idx.numel() >= min_per_class:
            sel = idx[torch.randperm(idx.numel(), generator=rng, device=idx.device)[:min_per_class]]
        else:
            # Sample with replacement if a class is underrepresented.
            rand_idx = torch.randint(0, idx.numel(), (min_per_class,), generator=rng, device=idx.device)
            sel = idx[rand_idx]
        per_class_samples.append(sel)
    if not per_class_samples:
        raise ValueError("No class indices available for stratified sampling.")
    base_idx = torch.cat(per_class_samples, dim=0)
    if total_size is None or total_size <= base_idx.numel():
        idx = base_idx
    else:
        extra = total_size - base_idx.numel()
        extra_idx = torch.randint(0, y.shape[0], (extra,), generator=rng, device=y.device)
        idx = torch.cat([base_idx, extra_idx], dim=0)
    X_batch = X[idx]
    y_batch = y[idx]
    return X_batch, y_batch


def _soft_hamming_within_class(
    gates: List[torch.Tensor],
    labels: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    if labels.ndim != 1:
        raise ValueError("labels must be a 1D tensor.")
    unique_labels, inv = labels.unique(return_inverse=True)
    if unique_labels.numel() == 0:
        nan = torch.tensor(float("nan"), device=labels.device)
        return [nan for _ in gates], nan
    counts = torch.bincount(inv, minlength=unique_labels.numel()).to(dtype=gates[0].dtype)
    counts = counts.clamp_min(0)
    pair_denom = counts * (counts - 1.0)
    total_pairs = pair_denom.sum()
    total_pairs_val = float(total_pairs.item())
    per_layer: List[torch.Tensor] = []
    for g in gates:
        sum_g = torch.zeros((unique_labels.numel(), g.shape[1]), device=g.device, dtype=g.dtype)
        sum_g2 = torch.zeros_like(sum_g)
        index = inv[:, None].expand(-1, g.shape[1])
        sum_g.scatter_add_(0, index, g)
        sum_g2.scatter_add_(0, index, g * g)
        mean_g = sum_g / counts.clamp_min(1.0).unsqueeze(1)
        mean_pair = (sum_g * sum_g - sum_g2) / pair_denom.clamp_min(eps).unsqueeze(1)
        h_bits = 2.0 * mean_g - 2.0 * mean_pair
        h_class = h_bits.mean(dim=1)
        total_h = (h_class * pair_denom).sum()
        if total_pairs_val <= 0.0:
            per_layer.append(torch.tensor(float("nan"), device=g.device, dtype=g.dtype))
        else:
            per_layer.append(total_h / total_pairs)
    mean_h = torch.stack(per_layer).mean() if per_layer else torch.tensor(float("nan"))
    return per_layer, mean_h


def scramble_gates_row_permute(gates: List[torch.Tensor], classes: torch.Tensor) -> List[torch.Tensor]:
    """
    Permute gate rows within each class label.

    gates: list of (n, width) tensors
    classes: (n,) integer labels on same device
    """
    if classes.ndim != 1:
        raise ValueError("classes must be a 1D tensor of labels.")
    device = classes.device
    scrambled: List[torch.Tensor] = []
    unique_classes = classes.unique()
    for G in gates:
        Gs = G.clone()
        for y in unique_classes:
            idx = torch.where(classes == y)[0]
            if idx.numel() <= 1:
                continue
            perm = idx[torch.randperm(idx.numel(), device=device)]
            Gs[idx] = G[perm]
        scrambled.append(Gs)
    return scrambled


def _forward_with_gates(model: nn.Module, x: torch.Tensor, gates: List[torch.Tensor]) -> torch.Tensor:
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    if isinstance(model, FrozenGateWrapper):
        base = model.weight_model
        h = x
        for i, lin in enumerate(base.hidden):
            pre = lin(h)
            if base.bn is not None:
                pre = base.bn[i](pre)
            g = gates[i].to(dtype=pre.dtype)
            h = pre * g
        logits = base.out(h) * float(base.cfg.alpha)
        return logits
    if isinstance(model, TrainableGateSTEWrapper):
        base = model.frozen_model
        h = x
        for i, lin in enumerate(base.hidden):
            pre = lin(h)
            if base.bn is not None:
                pre = base.bn[i](pre)
            pre_shift = pre + model.thresholds[i]
            g = gates[i].to(dtype=pre_shift.dtype)
            h = pre_shift * g
        logits = base.out(h) * float(base.cfg.alpha)
        return logits
    if isinstance(model, SmoothGatedMLP):
        h = x
        for layer_idx, W in enumerate(model.W):
            z = W(h)
            g = gates[layer_idx].to(dtype=z.dtype)
            if model.cfg.use_residual:
                if layer_idx == 0:
                    h = z * g
                else:
                    h = h + float(model.cfg.residual_beta) * (z * g)
            else:
                h = z * g
        logits = model.out(h) * float(model.cfg.alpha)
        return logits
    if isinstance(model, ReLUMLP):
        h = x
        for i, lin in enumerate(model.hidden):
            pre = lin(h)
            if model.bn is not None:
                pre = model.bn[i](pre)
            g = gates[i].to(dtype=pre.dtype)
            h = pre * g
        logits = model.out(h) * float(model.cfg.alpha)
        return logits
    raise TypeError(f"Unsupported model type for gate-scramble forward: {type(model)}")


@torch.no_grad()
def evaluate(
    model: ReLUMLP, 
    loader: DataLoader, 
    device: torch.device,
    loss_fn: str = "cross_entropy",
    num_classes: int = 10,
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.
    
    Args:
        model: Model to evaluate
        loader: DataLoader
        device: Device to run on
        loss_fn: "cross_entropy" or "mse"
        num_classes: Number of classes (for MSE: one-hot encoding)
    """
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        
        if loss_fn == "mse":
            # Convert labels to one-hot for MSE
            y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=logits.dtype)
            loss = F.mse_loss(logits, y_onehot)
        else:  # cross_entropy
            loss = F.cross_entropy(logits, y)
        
        bs = x.shape[0]
        total_loss += loss.item() * bs
        total_acc += _accuracy(logits, y) * bs
        n += bs
    return {"loss": total_loss / max(1, n), "acc": total_acc / max(1, n)}


def sample_probe_inputs(dataset: Dataset, n: int, seed: int) -> torch.Tensor:
    n = min(n, len(dataset))
    g = torch.Generator()
    g.manual_seed(int(seed))
    idx = torch.randperm(len(dataset), generator=g)[:n]
    xs = []
    for i in idx.tolist():
        x, _ = dataset[i]
        xs.append(x)
    return torch.stack(xs, dim=0)


def sample_probe_inputs_with_labels(dataset: Dataset, n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample probe inputs along with their labels."""
    n = min(n, len(dataset))
    g = torch.Generator()
    g.manual_seed(int(seed))
    idx = torch.randperm(len(dataset), generator=g)[:n]
    xs = []
    ys = []
    for i in idx.tolist():
        x, y = dataset[i]
        xs.append(x)
        ys.append(y)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def sample_random_inputs(d_in: int, n: int, seed: int, target_norm: float = (2.0 ** 0.5), dtype: torch.dtype = torch.float32) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(int(seed))
    X = torch.randn((n, d_in), generator=g, dtype=dtype)
    # normalize to roughly match one-hot norms (sqrt(2))
    norms = torch.linalg.norm(X, dim=1, keepdim=True).clamp_min(1e-12)
    X = X / norms * float(target_norm)
    return X.to(dtype=dtype)


def pairwise_cosine(X: torch.Tensor, Xp: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute cosine similarity between paired inputs (x_i, x'_i).
    
    Args:
        X: (N, D) tensor
        Xp: (N, D) tensor
        eps: Small constant for numerical stability
    
    Returns:
        (N,) tensor of cosine similarities
    """
    x = X.reshape(X.shape[0], -1)
    xp = Xp.reshape(Xp.shape[0], -1)
    num = (x * xp).sum(dim=1)
    denom = torch.sqrt((x * x).sum(dim=1) * (xp * xp).sum(dim=1)).clamp_min(eps)
    return num / denom


def circulant_error(K: torch.Tensor) -> float:
    """Mean squared error between each row and shifted row0 (wrap-around)."""
    p = K.shape[0]
    if p <= 1:
        return float("nan")
    row0 = K[0]
    errs = []
    for shift in range(1, p):
        row_shifted = torch.roll(row0, shifts=shift, dims=0)
        errs.append(torch.mean((K[shift] - row_shifted) ** 2))
    return float(torch.stack(errs).mean().item())


def toeplitz_error(K: torch.Tensor) -> float:
    """Mean squared error of K_ij vs K_{i+1,j+1} with wrap-around."""
    p = K.shape[0]
    if p <= 1:
        return float("nan")
    diff = K - torch.roll(K, shifts=(-1, -1), dims=(0, 1))
    return float(torch.mean(diff ** 2).item())


def plot_gate_kernel_views(K: np.ndarray, out_dir: Path, tag: str) -> None:
    """Plot heatmap, row profiles, and Fourier views for gate kernel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p = K.shape[0]

    plt.figure(figsize=(8, 6))
    plt.imshow(K, cmap="viridis")
    plt.colorbar(label="Gate similarity")
    plt.xlabel("Sum s'")
    plt.ylabel("Sum s")
    plt.title(f"Gate Kernel Matrix K(s,s') [{tag}]")
    plt.tight_layout()
    plt.savefig(out_dir / f"gate_kernel_heatmap_{tag}.png", dpi=200)
    plt.close()

    row0 = K[0, :]
    row1 = K[1, :] if p > 1 else K[0, :]
    row1_shifted = np.roll(row0, shift=1)
    deltas = np.arange(p)
    diag_means = np.array([
        np.mean([K[s, (s + d) % p] for s in range(p)])
        for d in range(p)
    ])

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(row0, label="K(0, s')", linewidth=3)
    plt.plot(row1, label="K(1, s')", linestyle="--")
    plt.plot(row1_shifted, label="K(0, s'-1) shifted", linestyle=":")
    plt.xlabel("Sum s'")
    plt.ylabel("Similarity")
    plt.title("Circulant Check: Row1 vs shifted Row0")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(deltas, diag_means, "o-", markersize=4)
    plt.xlabel("Δ = s' - s")
    plt.ylabel("Mean K(s, s+Δ)")
    plt.title("Kernel as function of Δ")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / f"gate_kernel_rows_{tag}.png", dpi=200)
    plt.close()

    F = np.fft.fft(K, axis=1)
    power = np.abs(F)
    mean_power = np.mean(power, axis=0)
    phases = np.angle(F)
    phase_diff = np.std(phases, axis=0)

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(power, cmap="hot", aspect="auto")
    plt.colorbar(label="Fourier magnitude")
    plt.xlabel("Frequency k")
    plt.ylabel("Row s")
    plt.title("Row-wise Fourier Transform")

    plt.subplot(1, 3, 2)
    plt.stem(range(p), mean_power)
    plt.xlabel("Frequency k")
    plt.ylabel("Mean |F[K](k)|")
    plt.title("Power Spectrum")
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.plot(phase_diff)
    plt.xlabel("Frequency k")
    plt.ylabel("Phase std across rows")
    plt.title("Phase Consistency")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / f"gate_kernel_fft_{tag}.png", dpi=200)
    plt.close()


def _within_class_offdiag_mean(K: torch.Tensor, labels: Optional[torch.Tensor]) -> float:
    if labels is None:
        return float("nan")
    if K.numel() == 0:
        return float("nan")
    labels = labels.to(device=K.device)
    valid = labels >= 0
    if valid.sum() < 2:
        return float("nan")
    y = labels[valid]
    K_sub = K[valid][:, valid]
    same = y.unsqueeze(0) == y.unsqueeze(1)
    offdiag = ~torch.eye(y.shape[0], dtype=torch.bool, device=K.device)
    mask = same & offdiag
    if mask.sum() == 0:
        return float("nan")
    return float(K_sub[mask].mean().item())


@torch.no_grad()
def _select_probe_subset(
    X: torch.Tensor,
    y: torch.Tensor,
    max_samples: Optional[int],
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if max_samples is None or max_samples <= 0 or X.shape[0] <= max_samples:
        return X, y
    g = torch.Generator(device=X.device)
    g.manual_seed(int(seed))
    idx = torch.randperm(X.shape[0], generator=g, device=X.device)[:max_samples]
    return X[idx], y[idx]


def _within_class_grad_cosine(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    loss_fn: str,
    num_classes: int,
    max_samples: Optional[int],
    seed: int,
) -> float:
    X_sub, y_sub = _select_probe_subset(X, y, max_samples, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or X_sub.numel() == 0:
        return float("nan")
    grads = []
    model.eval()
    for i in range(X_sub.shape[0]):
        model.zero_grad(set_to_none=True)
        logits = model(X_sub[i:i + 1])
        if loss_fn == "mse":
            y_onehot = F.one_hot(y_sub[i:i + 1], num_classes=num_classes).to(dtype=logits.dtype)
            loss = F.mse_loss(logits, y_onehot)
        else:
            loss = F.cross_entropy(logits, y_sub[i:i + 1])
        grad_tensors = torch.autograd.grad(loss, params, retain_graph=False, create_graph=False, allow_unused=False)
        grads.append(torch.cat([g.reshape(-1) for g in grad_tensors]))
    G = torch.stack(grads, dim=0)
    norms = torch.linalg.norm(G, dim=1)
    valid = norms > 0
    if valid.sum() < 2:
        return float("nan")
    G_norm = G / norms.clamp_min(1e-12).unsqueeze(1)
    sim = G_norm @ G_norm.T
    labels = y_sub.clone()
    labels[~valid] = -1
    return _within_class_offdiag_mean(sim, labels)


def _compute_r2(lhs: np.ndarray, rhs: np.ndarray) -> float:
    mask = np.isfinite(lhs) & np.isfinite(rhs)
    if mask.sum() < 2:
        return float("nan")
    lhs_m = lhs[mask]
    rhs_m = rhs[mask]
    denom = np.sum((lhs_m - lhs_m.mean()) ** 2)
    if denom <= 0:
        return float("nan")
    return float(1.0 - np.sum((lhs_m - rhs_m) ** 2) / denom)


def _plot_mf_closure_diagnostic(
    mf_series: List[Dict[str, np.ndarray]],
    plots_dir: Path,
    filename: str,
) -> None:
    if not mf_series:
        return
    plots_dir.mkdir(parents=True, exist_ok=True)
    num_layers = len(mf_series)
    fig, axes = plt.subplots(2, num_layers, figsize=(4 * num_layers, 6), squeeze=False)
    last_scatter = None
    for layer_idx, series in enumerate(mf_series):
        lhs = series["lhs"]
        rhs = series["rhs"]
        epochs = series["epochs"]
        kw = series["kw"]
        beta = series["beta"]

        ax_scatter = axes[0, layer_idx]
        if lhs.size > 0 and rhs.size > 0:
            colors = epochs[1:] if epochs.size > 1 else np.arange(lhs.size)
            mask = np.isfinite(lhs) & np.isfinite(rhs) & np.isfinite(colors)
            if mask.any():
                sc = ax_scatter.scatter(
                    lhs[mask],
                    rhs[mask],
                    c=colors[mask],
                    cmap="viridis",
                    s=20,
                    alpha=0.8,
                )
                last_scatter = sc
                min_val = np.nanmin(np.concatenate([lhs[mask], rhs[mask]]))
                max_val = np.nanmax(np.concatenate([lhs[mask], rhs[mask]]))
                if np.isfinite(min_val) and np.isfinite(max_val):
                    ax_scatter.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1)
            else:
                ax_scatter.text(0.5, 0.5, "No valid data", ha="center", va="center")
        else:
            ax_scatter.text(0.5, 0.5, "Insufficient data", ha="center", va="center")
        ax_scatter.set_title(f"Layer {layer_idx}")
        ax_scatter.set_xlabel("LHS")
        ax_scatter.set_ylabel("RHS")

        ax_ts = axes[1, layer_idx]
        if epochs.size > 0:
            ax_ts.plot(epochs, kw, label="Kw")
            ax_ts.plot(epochs, beta, label="beta")
            if lhs.size > 0:
                ax_ts.plot(epochs[1:], lhs, label="LHS", linestyle="--")
            if rhs.size > 0:
                ax_ts.plot(epochs[1:], rhs, label="RHS", linestyle="--")
            ax_ts.legend()
        else:
            ax_ts.text(0.5, 0.5, "No data", ha="center", va="center")
        ax_ts.set_xlabel("epoch")
        ax_ts.set_ylabel("value")

    if last_scatter is not None:
        fig.colorbar(last_scatter, ax=axes[0, :], label="epoch")
    fig.tight_layout()
    fig.savefig(plots_dir / filename, dpi=200)
    plt.close(fig)


def _center_kernel_np(K: np.ndarray) -> np.ndarray:
    """Center a kernel matrix using double-centering."""
    row_mean = K.mean(axis=1, keepdims=True)
    col_mean = K.mean(axis=0, keepdims=True)
    total_mean = K.mean()
    return K - row_mean - col_mean + total_mean


def _kernel_order_from_final(K: np.ndarray) -> np.ndarray:
    """Order points by PC1 of centered kernel for spectral seriation."""
    Kc = _center_kernel_np(K.astype(np.float64, copy=False))
    eigvals, eigvecs = np.linalg.eigh(Kc)
    pc1 = eigvecs[:, -1]
    return np.argsort(pc1)


def _coarsen_kernel(K: np.ndarray, order: np.ndarray, bins: int) -> np.ndarray:
    """Coarsen kernel by block-averaging along a fixed ordering."""
    N = K.shape[0]
    if bins <= 0:
        raise ValueError("bins must be positive")
    bins = min(bins, N)
    groups = np.array_split(order, bins)
    out = np.zeros((bins, bins), dtype=np.float64)
    for i, gi in enumerate(groups):
        for j, gj in enumerate(groups):
            block = K[np.ix_(gi, gj)]
            out[i, j] = float(block.mean()) if block.size else 0.0
    return out


def _kernel_pca_2d(K: np.ndarray) -> np.ndarray:
    """Return 2D kernel PCA embedding from double-centered kernel."""
    if K.shape[0] < 2:
        return np.zeros((K.shape[0], 2), dtype=np.float64)
    Kc = _center_kernel_np(K.astype(np.float64, copy=False))
    eigvals, eigvecs = np.linalg.eigh(Kc)
    top = eigvals[-2:]
    top = np.clip(top, 0.0, None)
    coords = eigvecs[:, -2:] * np.sqrt(top)
    return coords


def _cosine_kernel_from_vectors(V: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute cosine similarity kernel for a batch of vectors."""
    V = V.float()
    norms = torch.linalg.norm(V, dim=1).clamp_min(eps)
    K = V @ V.T
    denom = norms.unsqueeze(1) * norms.unsqueeze(0)
    return K / denom.clamp_min(eps)


def _geom_path_kernel(
    gates: List[torch.Tensor],
    X: torch.Tensor,
    include_input: bool,
    eps: float,
) -> torch.Tensor:
    """Geometric-mean path kernel with cosine-normalized layer kernels."""
    if not gates:
        return torch.eye(X.shape[0], device=X.device, dtype=X.dtype)
    log_kernels = []
    for g in gates:
        g_flat = g.float().reshape(g.shape[0], -1)
        K_l = _cosine_kernel_from_vectors(g_flat, eps).clamp_min(eps)
        log_kernels.append(torch.log(K_l))
    mean_log = torch.stack(log_kernels, dim=0).mean(dim=0)
    K_geom = torch.exp(mean_log)
    if include_input:
        X_flat = X.reshape(X.shape[0], -1)
        K_in = _cosine_kernel_from_vectors(X_flat, eps)
        K_geom = K_geom * K_in
    return K_geom


def _procrustes_align(X: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Align X to ref with an orthogonal Procrustes transform."""
    X0 = X - X.mean(axis=0, keepdims=True)
    R0 = ref - ref.mean(axis=0, keepdims=True)
    M = X0.T @ R0
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    return X0 @ R + ref.mean(axis=0, keepdims=True)


def _normalize_similarity(K: np.ndarray) -> np.ndarray:
    """Normalize similarity matrix to [0, 1] for graph building."""
    K_min = float(np.min(K))
    K_max = float(np.max(K))
    denom = max(K_max - K_min, 1e-12)
    return (K - K_min) / denom


def _build_knn_edges(K: np.ndarray, k: int, tau: Optional[float]) -> List[Tuple[int, int]]:
    """Build undirected edges from top-k neighbors in kernel space."""
    if k <= 0:
        return []
    N = K.shape[0]
    k = min(k, max(1, N - 1))
    K_sim = _normalize_similarity(K)
    edges = set()
    for i in range(N):
        sims = K_sim[i].copy()
        sims[i] = -np.inf
        idx = np.argpartition(-sims, k - 1)[:k]
        for j in idx:
            if tau is not None and sims[j] < tau:
                continue
            a, b = (i, int(j)) if i < j else (int(j), i)
            edges.add((a, b))
    return sorted(edges)


def _build_mst_edges(K: np.ndarray) -> List[Tuple[int, int]]:
    """Build MST edges using Prim's algorithm on kernel distances."""
    N = K.shape[0]
    if N <= 1:
        return []
    K_sim = _normalize_similarity(K)
    D = 1.0 - K_sim
    in_tree = np.zeros(N, dtype=bool)
    min_cost = np.full(N, np.inf)
    parent = np.full(N, -1, dtype=int)
    min_cost[0] = 0.0

    for _ in range(N):
        u = int(np.argmin(np.where(in_tree, np.inf, min_cost)))
        in_tree[u] = True
        for v in range(N):
            if in_tree[v]:
                continue
            if D[u, v] < min_cost[v]:
                min_cost[v] = D[u, v]
                parent[v] = u

    edges = []
    for v in range(1, N):
        u = parent[v]
        if u >= 0:
            a, b = (u, v) if u < v else (v, u)
            edges.append((a, b))
    return edges


def _colors_from_labels(labels: np.ndarray) -> np.ndarray:
    """Map integer labels to colors; unlabeled points use gray."""
    labels = labels.astype(int, copy=False)
    unique = sorted({int(v) for v in labels if v >= 0})
    cmap = plt.get_cmap("tab20")
    color_map = {lab: cmap(i % cmap.N) for i, lab in enumerate(unique)}
    colors = np.zeros((labels.shape[0], 4), dtype=np.float32)
    for i, lab in enumerate(labels):
        if lab < 0:
            colors[i] = (0.5, 0.5, 0.5, 0.4)
        else:
            colors[i] = color_map[lab]
    return colors


def _plot_kernel_movie(
    kernels: Dict[int, np.ndarray],
    epochs: List[int],
    order: np.ndarray,
    bins: int,
    out_path: Path,
    title: str,
) -> None:
    """Plot a 2x2 panel of coarsened, ordered kernels."""
    panels = []
    for epoch in epochs:
        panels.append(_coarsen_kernel(kernels[epoch], order, bins))
    vmin = min(float(p.min()) for p in panels)
    vmax = max(float(p.max()) for p in panels)

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    axes = axes.flatten()
    for ax, epoch, panel in zip(axes, epochs, panels):
        im = ax.imshow(panel, cmap="magma", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(f"epoch {epoch}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_kernel_heatmap_pair(
    K_init: np.ndarray,
    K_final: np.ndarray,
    order: np.ndarray,
    bins: int,
    out_path: Path,
    title: str,
) -> None:
    """Plot init/final coarsened kernel heatmaps with a fixed ordering."""
    panels = [
        _coarsen_kernel(K_init, order, bins),
        _coarsen_kernel(K_final, order, bins),
    ]
    vmin = min(float(p.min()) for p in panels)
    vmax = max(float(p.max()) for p in panels)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, panel, label in zip(axes, panels, ["init", "final"]):
        im = ax.imshow(panel, cmap="magma", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_kernel_pca_panels(
    kernels: Dict[int, np.ndarray],
    epochs: List[int],
    labels: Optional[np.ndarray],
    edge_k: int,
    edge_tau: Optional[float],
    edge_mode: str,
    out_path: Path,
    title: str,
) -> None:
    """Plot kernel PCA embeddings with sparse edge overlays across epochs."""
    embeddings = {e: _kernel_pca_2d(kernels[e]) for e in epochs}
    ref_epoch = epochs[-1]
    ref = embeddings[ref_epoch]
    for e in epochs:
        if e != ref_epoch:
            embeddings[e] = _procrustes_align(embeddings[e], ref)

    colors = _colors_from_labels(labels) if labels is not None else None
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    axes = axes.flatten()
    for ax, epoch in zip(axes, epochs):
        emb = embeddings[epoch]
        edges: List[Tuple[int, int]] = []
        if edge_mode in {"mst", "mst+knn"}:
            edges.extend(_build_mst_edges(kernels[epoch]))
        if edge_mode in {"knn", "mst+knn"} and edge_k > 0:
            edges.extend(_build_knn_edges(kernels[epoch], edge_k, edge_tau))
        if edges:
            segs = [(emb[i], emb[j]) for i, j in edges]
            lc = LineCollection(segs, colors=(0, 0, 0, 0.15), linewidths=0.5)
            ax.add_collection(lc)
        ax.scatter(emb[:, 0], emb[:, 1], s=8, c=colors, linewidths=0)
        ax.set_title(f"epoch {epoch}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_kernel_eigenvectors_by_label(
    K: np.ndarray,
    labels: np.ndarray,
    num_vecs: int,
    num_classes: int,
    out_path: Path,
    title: str,
) -> None:
    """Plot top eigenvectors vs residue class."""
    labels = labels.astype(int, copy=False)
    valid = labels >= 0
    if not np.any(valid):
        return
    Kc = _center_kernel_np(K.astype(np.float64, copy=False))
    eigvals, eigvecs = np.linalg.eigh(Kc)
    top_vecs = eigvecs[:, -num_vecs:]
    x_vals = np.arange(num_classes)
    rows = int(np.ceil(num_vecs / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(10, 2.2 * rows), sharex=True)
    axes = np.array(axes).reshape(-1)
    for i in range(num_vecs):
        ax = axes[i]
        vec = top_vecs[:, -(i + 1)]
        means = np.full(num_classes, np.nan, dtype=np.float64)
        for c in range(num_classes):
            mask = labels == c
            if np.any(mask):
                means[c] = np.mean(vec[mask])
        ax.plot(x_vals, means, "-o", markersize=2)
        ax.set_title(f"eigvec {i+1}")
        if np.any(~np.isnan(means)):
            ymin = float(np.nanmin(means))
            ymax = float(np.nanmax(means))
            pad = 0.1 * max(abs(ymin), abs(ymax), 1e-6)
            ax.set_ylim(ymin - pad, ymax + pad)
    for j in range(num_vecs, len(axes)):
        axes[j].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_path_spectrogram(
    eigvals_by_epoch: Dict[int, np.ndarray],
    out_path: Path,
    title: str,
) -> None:
    """Plot log-eigenvalue spectrogram over epochs."""
    if not eigvals_by_epoch:
        return
    epochs = sorted(eigvals_by_epoch.keys())
    spectra = np.stack([eigvals_by_epoch[e] for e in epochs], axis=0)
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(spectra.T, aspect="auto", origin="lower", cmap="magma")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Eigenvalue Index")
    ax.set_title(title)
    ax.set_xticks(range(len(epochs)))
    ax.set_xticklabels([str(e) for e in epochs], rotation=45, ha="right", fontsize=8)
    plt.colorbar(im, ax=ax, label="log10 eigenvalue")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_hamming_heatmap(
    dist_matrix: np.ndarray,
    out_path: Path,
    title: str,
    coarsen_bins: int,
    order: Optional[np.ndarray],
) -> None:
    """Plot Hamming distance heatmap for gate vectors."""
    if dist_matrix.size == 0:
        return
    dist = dist_matrix.astype(np.float64)
    if order is not None:
        dist = dist[np.ix_(order, order)]
    N = dist.shape[0]
    if coarsen_bins > 0 and coarsen_bins < N:
        groups = np.array_split(np.arange(N), coarsen_bins)
        dist_coarse = np.zeros((coarsen_bins, coarsen_bins), dtype=np.float64)
        for i, gi in enumerate(groups):
            for j, gj in enumerate(groups):
                block = dist[np.ix_(gi, gj)]
                dist_coarse[i, j] = float(np.mean(block))
        dist = dist_coarse
    else:
        dist = dist.astype(np.float64)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(dist, cmap="viridis", origin="lower")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, label="Hamming distance")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_context_flow_panels(
    norms_by_epoch: Dict[int, List[float]],
    epochs: List[int],
    out_path: Path,
    title: str,
) -> None:
    """Plot a 2x2 panel of flow thickness between layers."""
    if not norms_by_epoch or len(epochs) < 4:
        return
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    axes = axes.flatten()
    for ax, epoch in zip(axes, epochs[:4]):
        norms = np.array(norms_by_epoch.get(epoch, []), dtype=np.float64)
        if norms.size == 0:
            ax.axis("off")
            continue
        L = norms.size
        xs = np.arange(L)
        ys = np.zeros(L)
        widths = 1.0 + 8.0 * (norms / (np.max(norms) + 1e-12))
        for i in range(L - 1):
            ax.plot(
                [xs[i], xs[i + 1]],
                [ys[i], ys[i + 1]],
                color="steelblue",
                linewidth=widths[i],
                solid_capstyle="round",
            )
        ax.set_title(f"epoch {epoch}")
        ax.set_xticks(xs)
        ax.set_yticks([])
        ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
        ax.set_ylim(-1, 1)
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _hamming_distance_matrix(bits: np.ndarray) -> np.ndarray:
    """Compute pairwise Hamming distances for binary vectors."""
    if bits.size == 0:
        return np.zeros((0, 0), dtype=np.float64)
    b = bits.astype(bool, copy=False)
    N = b.shape[0]
    D = b.shape[1]
    dist = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        xor = b[i] ^ b
        dist[i] = xor.sum(axis=1) / max(D, 1)
    return dist


def _build_threshold_edges(
    K: np.ndarray,
    threshold: float,
    max_degree: int,
) -> List[Tuple[int, int]]:
    """Build edges for nodes with similarity above threshold and degree cap."""
    N = K.shape[0]
    K_sim = _normalize_similarity(K)
    edges = []
    degrees = np.zeros(N, dtype=int)
    for i in range(N):
        for j in range(i + 1, N):
            if K_sim[i, j] >= threshold:
                if degrees[i] >= max_degree or degrees[j] >= max_degree:
                    continue
                edges.append((i, j))
                degrees[i] += 1
                degrees[j] += 1
    return edges


def _spring_layout(
    N: int,
    edges: List[Tuple[int, int]],
    seed: int,
    iterations: int = 200,
) -> np.ndarray:
    """Simple force-directed layout."""
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(N, 2)).astype(np.float64)
    if N <= 1:
        return pos
    k = np.sqrt(1.0 / N)
    t = 0.1
    edge_set = set(edges)

    for _ in range(iterations):
        disp = np.zeros_like(pos)
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=2) + 1e-6
        repulsive = (k * k / dist**2)[:, :, None] * delta
        disp += repulsive.sum(axis=1)
        for i, j in edge_set:
            diff = pos[i] - pos[j]
            d = np.linalg.norm(diff) + 1e-6
            attractive = (d * d / k) * (diff / d)
            disp[i] -= attractive
            disp[j] += attractive
        pos += (disp / np.maximum(np.linalg.norm(disp, axis=1, keepdims=True), 1e-6)) * t
        t *= 0.95
    return pos


def _plot_path_kernel_connectivity_graph(
    K: np.ndarray,
    labels: Optional[np.ndarray],
    threshold: float,
    max_degree: int,
    label_percentile: float,
    seed: int,
    out_path: Path,
    title: str,
) -> None:
    """Plot a connectivity graph from the path kernel."""
    N = K.shape[0]
    if N == 0:
        return
    edges = _build_threshold_edges(K, threshold, max_degree)
    pos = _spring_layout(N, edges, seed=seed)
    colors = _colors_from_labels(labels) if labels is not None else np.tile([0.3, 0.3, 0.3, 0.6], (N, 1))
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, j in edges:
        ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color="black", alpha=0.2, linewidth=0.5)
    ax.scatter(pos[:, 0], pos[:, 1], s=20, c=colors, linewidths=0)
    if edges:
        degrees = np.zeros(N, dtype=int)
        for i, j in edges:
            degrees[i] += 1
            degrees[j] += 1
        cutoff = np.percentile(degrees, label_percentile)
        for i in range(N):
            if degrees[i] >= cutoff and degrees[i] > 0:
                ax.text(pos[i, 0], pos[i, 1], str(i), fontsize=6)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_path_kernel_diffusion_map(
    K: np.ndarray,
    labels: Optional[np.ndarray],
    n_components: int,
    out_path: Path,
    title: str,
) -> None:
    """Plot diffusion map embedding from the path kernel."""
    if K.size == 0:
        return
    K_pos = np.maximum(K, 0.0)
    d = K_pos.sum(axis=1) + 1e-12
    D_inv_sqrt = np.diag(1.0 / np.sqrt(d))
    A = D_inv_sqrt @ K_pos @ D_inv_sqrt
    eigvals, eigvecs = np.linalg.eigh(A)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    comps = eigvecs[:, 1 : n_components + 1] * eigvals[1 : n_components + 1]
    colors = _colors_from_labels(labels) if labels is not None else None
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(comps[:, 0], comps[:, 1], s=16, c=colors, alpha=0.8, linewidths=0)
    ax.set_xlabel("Diffusion 1")
    ax.set_ylabel("Diffusion 2")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
def _nearest_epoch(target: int, epochs: List[int]) -> int:
    return min(epochs, key=lambda e: abs(e - target))


def _select_kernel_viz_epochs(
    metrics_rows: List[Dict[str, float]],
    available_epochs: List[int],
) -> List[int]:
    """Select init/plateau/transition/post epochs from available snapshots."""
    available = sorted(available_epochs)
    if not available:
        return []
    if len(available) < 4:
        return available

    init_epoch = available[0]
    post_epoch = available[-1]

    vcka_vals = [(int(r["epoch"]), float(r.get("V_cka", float("nan")))) for r in metrics_rows]
    vcka_vals = [(e, v) for e, v in vcka_vals if not np.isnan(v)]
    if vcka_vals:
        spike_epoch = max(vcka_vals, key=lambda ev: ev[1])[0]
        spike_epoch = _nearest_epoch(spike_epoch, available)
    else:
        spike_epoch = available[len(available) // 2]

    plateau_target = (init_epoch + spike_epoch) // 2
    plateau_epoch = _nearest_epoch(plateau_target, available)

    desired = [init_epoch, plateau_epoch, spike_epoch, post_epoch]
    used = set()
    chosen = []
    for epoch in desired:
        if epoch not in used:
            chosen.append(epoch)
            used.add(epoch)
            continue
        remaining = [e for e in available if e not in used]
        if not remaining:
            break
        replacement = _nearest_epoch(epoch, remaining)
        chosen.append(replacement)
        used.add(replacement)
    return chosen


@torch.no_grad()
def compute_geometric_gate_stability(
    model: ReLUMLP,
    X1: torch.Tensor,
    X2: torch.Tensor,
    eps: float = 1e-12,
    return_per_layer: bool = False,
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    """
    Compute depth-normalized gate stability using geometric mean.
    
    Uses geometric mean instead of product to avoid shrinkage with depth:
    stability = exp(mean_l log(cos_l + eps))
    
    Args:
        model: ReLUMLP model
        X1: (N, D) first batch
        X2: (N, D) second batch
        eps: Numerical stability constant
        return_per_layer: If True, also return per-layer cosine similarities
    
    Returns:
        (N,) tensor of per-sample gate stability scores (geometric mean)
        Optional list of (N,) tensors, one per layer, with cosine similarities
    """
    _, gates1, _, _ = model.forward_with_aux(X1)
    _, gates2, _, _ = model.forward_with_aux(X2)
    
    N = X1.shape[0]
    per_layer_cos = []
    
    for g1, g2 in zip(gates1, gates2):
        # g1, g2 are (N, width) binary gate tensors
        g1_flat = g1.float().reshape(N, -1)
        g2_flat = g2.float().reshape(N, -1)
        
        # Cosine similarity per sample
        dot = (g1_flat * g2_flat).sum(dim=1)
        norm1 = torch.sqrt((g1_flat * g1_flat).sum(dim=1)).clamp_min(eps)
        norm2 = torch.sqrt((g2_flat * g2_flat).sum(dim=1)).clamp_min(eps)
        cos_sim = dot / (norm1 * norm2)
        per_layer_cos.append(cos_sim)
    
    # Geometric mean: exp(mean(log(cos + eps)))
    num_layers = len(per_layer_cos)
    if num_layers == 0:
        stability = torch.ones(N, device=X1.device, dtype=X1.dtype)
    else:
        # Stack all layer cosines: (L, N)
        cos_stack = torch.stack(per_layer_cos, dim=0)  # (L, N)
        # Add eps and take log
        log_cos = torch.log(cos_stack + eps)
        # Mean over layers
        mean_log_cos = log_cos.mean(dim=0)  # (N,)
        # Exp to get geometric mean
        stability = torch.exp(mean_log_cos)
    
    if return_per_layer:
        return stability, per_layer_cos
    return stability, None


@torch.no_grad()
def compute_stability_gap(
    model: ReLUMLP,
    X_pos1: torch.Tensor,
    X_pos2: torch.Tensor,
    X_neg1: torch.Tensor,
    X_neg2: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """
    Compute stability gap: positive pairs (same sample, different neighbor) vs negative pairs (different samples).
    
    S_pos = sim(g(x), g(neighbor(x)))  for same sample
    S_neg = sim(g(x), g(x'))           for different samples
    Gap = S_pos - S_neg
    
    Args:
        model: ReLUMLP model (should be in eval mode)
        X_pos1: (N, D) first batch of positive pairs
        X_pos2: (N, D) second batch of positive pairs (neighbors of X_pos1)
        X_neg1: (N, D) first batch of negative pairs
        X_neg2: (N, D) second batch of negative pairs (different samples from X_neg1)
        eps: Numerical stability constant
    
    Returns:
        Dict with keys:
            - 'S_pos': (N,) positive pair stability
            - 'S_neg': (N,) negative pair stability  
            - 'gap': (N,) S_pos - S_neg
    """
    # Positive pairs: same samples, different neighbors
    S_pos, _ = compute_geometric_gate_stability(model, X_pos1, X_pos2, eps=eps)
    
    # Negative pairs: different samples
    S_neg, _ = compute_geometric_gate_stability(model, X_neg1, X_neg2, eps=eps)
    
    gap = S_pos - S_neg
    
    return {
        'S_pos': S_pos,
        'S_neg': S_neg,
        'gap': gap,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to JSON config.")
    p.add_argument("--set", action="append", default=[], help="Override like key=value (dot paths). Can repeat.")
    args = p.parse_args()

    overrides: List[Tuple[str, str]] = []
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        k, v = item.split("=", 1)
        overrides.append((k.strip(), v.strip()))

    cfg = load_json(args.config)
    cfg = apply_overrides(cfg, overrides)

    # Gate Hamming sweep: allow norm to be a list and launch parallel runs.
    ham_cfg = cfg.get("regularization", {}).get("gate_hamming", {})
    ham_norm_raw = ham_cfg.get("norm", None)
    ham_norm_list = ham_norm_raw if isinstance(ham_norm_raw, list) else None
    ham_norm_value = ham_norm_list[0] if ham_norm_list else ham_norm_raw
    if (
        isinstance(ham_norm_raw, list)
        and bool(ham_cfg.get("enabled", False))
        and os.environ.get("PATH_KERNEL_HAM_SWEEP") != "1"
    ):
        gpus = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        if not gpus:
            gpus = [None]
        max_parallel = min(len(gpus), len(ham_norm_raw)) if gpus[0] is not None else 1
        tasks: List[List[str]] = []
        for val in ham_norm_raw:
            cmd = [sys.executable, "-m", "src.train", "--config", args.config]
            for item in args.set:
                cmd += ["--set", item]
            cmd += ["--set", f"regularization.gate_hamming.norm={val}"]
            cmd += ["--set", "regularization.gate_hamming.enabled=true"]
            tasks.append(cmd)

        running: List[Tuple[subprocess.Popen, Optional[int], List[str]]] = []
        next_task = 0

        def _launch_one(gpu_id: Optional[int], cmd: List[str]) -> subprocess.Popen:
            env = os.environ.copy()
            env["PATH_KERNEL_HAM_SWEEP"] = "1"
            if gpu_id is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            print(f"\n[LAUNCH gpu={gpu_id}] {' '.join(cmd)}\n")
            return subprocess.Popen(cmd, env=env)

        while next_task < len(tasks) or running:
            while next_task < len(tasks) and len(running) < max_parallel:
                gpu_id = gpus[next_task % len(gpus)]
                cmd = tasks[next_task]
                proc = _launch_one(gpu_id, cmd)
                running.append((proc, gpu_id, cmd))
                next_task += 1

            time.sleep(2.0)
            still_running: List[Tuple[subprocess.Popen, Optional[int], List[str]]] = []
            for proc, gpu_id, cmd in running:
                ret = proc.poll()
                if ret is None:
                    still_running.append((proc, gpu_id, cmd))
                else:
                    status = "OK" if ret == 0 else f"FAIL({ret})"
                    print(f"[DONE gpu={gpu_id}] {status}: {' '.join(cmd)}")
            running = still_running

        print("\nGate Hamming sweep finished.\n")
        return

    # Gate cosine sweep: allow lambda_within to be a list and launch parallel runs.
    gate_cos_cfg = cfg.get("regularization", {}).get("gate_cosine", {})
    gate_cos_lambda_raw = gate_cos_cfg.get("lambda_within", None)
    gate_cos_barrier_raw = gate_cos_cfg.get("lambda_barrier", None)
    gate_cos_lambda_list = gate_cos_lambda_raw if isinstance(gate_cos_lambda_raw, list) else None
    gate_cos_barrier_list = gate_cos_barrier_raw if isinstance(gate_cos_barrier_raw, list) else None
    gate_cos_lambda_value = gate_cos_lambda_list[0] if gate_cos_lambda_list else gate_cos_lambda_raw
    gate_cos_barrier_value = gate_cos_barrier_list[0] if gate_cos_barrier_list else gate_cos_barrier_raw
    if (
        (isinstance(gate_cos_lambda_raw, list) or isinstance(gate_cos_barrier_raw, list))
        and bool(gate_cos_cfg.get("enabled", False))
        and os.environ.get("PATH_KERNEL_GATE_COS_SWEEP") != "1"
    ):
        lambda_values = gate_cos_lambda_list if gate_cos_lambda_list else [gate_cos_lambda_raw]
        barrier_values = gate_cos_barrier_list if gate_cos_barrier_list else [gate_cos_barrier_raw]
        gpus = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        if not gpus:
            gpus = [None]
        max_parallel = min(len(gpus), len(lambda_values) * len(barrier_values)) if gpus[0] is not None else 1
        tasks = []
        for lam in lambda_values:
            for barr in barrier_values:
                cmd = [sys.executable, "-m", "src.train", "--config", args.config]
                for item in args.set:
                    cmd += ["--set", item]
                cmd += ["--set", f"regularization.gate_cosine.lambda_within={lam}"]
                cmd += ["--set", f"regularization.gate_cosine.lambda_barrier={barr}"]
                cmd += ["--set", "regularization.gate_cosine.enabled=true"]
                tasks.append(cmd)

        running = []
        next_task = 0

        def _launch_one(gpu_id: Optional[int], cmd: List[str]) -> subprocess.Popen:
            env = os.environ.copy()
            env["PATH_KERNEL_GATE_COS_SWEEP"] = "1"
            if gpu_id is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            print(f"\n[LAUNCH gpu={gpu_id}] {' '.join(cmd)}\n")
            return subprocess.Popen(cmd, env=env)

        while next_task < len(tasks) or running:
            while next_task < len(tasks) and len(running) < max_parallel:
                gpu_id = gpus[next_task % len(gpus)]
                cmd = tasks[next_task]
                proc = _launch_one(gpu_id, cmd)
                running.append((proc, gpu_id, cmd))
                next_task += 1

            time.sleep(2.0)
            still_running = []
            for proc, gpu_id, cmd in running:
                ret = proc.poll()
                if ret is None:
                    still_running.append((proc, gpu_id, cmd))
                else:
                    status = "OK" if ret == 0 else f"FAIL({ret})"
                    print(f"[DONE gpu={gpu_id}] {status}: {' '.join(cmd)}")
            running = still_running

        print("\nGate cosine sweep finished.\n")
        return

    # Defaults
    exp = cfg.get("experiment", {})
    exp_name = exp.get("name", "modadd_mlp")
    runs_dir = Path(exp.get("runs_dir", "runs"))
    run_tag = exp.get("tag", "")

    seed = int(cfg.get("seed", 0))
    seed_all(seed, deterministic=bool(cfg.get("deterministic", False)))

    device = get_device(cfg.get("training", {}).get("device", "cuda"))
    
    # Data type configuration
    dtype_str = str(cfg.get("training", {}).get("dtype", "float32")).lower()
    if dtype_str == "float64":
        torch.set_default_dtype(torch.float64)
        dtype = torch.float64
    else:
        torch.set_float32_matmul_precision("high")
        dtype = torch.float32
    
    tr_cfg = cfg.get("training", {})
    save_model = bool(tr_cfg.get("save_model", False))
    save_model_accuracy_thresholds = tr_cfg.get("save_model_accuracy_thresholds", None)
    save_model_error_thresholds = tr_cfg.get("save_model_error_thresholds", None)
    if save_model_accuracy_thresholds is None and save_model_error_thresholds is not None:
        save_model_accuracy_thresholds = [1.0 - float(t) for t in save_model_error_thresholds]
    if save_model_accuracy_thresholds is None:
        save_model_accuracy_thresholds = [0.5, 0.15, 0.3]
    save_model_accuracy_thresholds = [float(t) for t in save_model_accuracy_thresholds]

    # Data
    data_cfg = cfg.get("data", {})
    dataset_type = str(data_cfg.get("type", "modular_addition")).lower()
    
    sum_inputs = None
    if dataset_type == "mnist":
        # MNIST dataset
        spec = MNISTSpec(
            train_size=int(data_cfg.get("train_size", 1000)),
            split_seed=int(data_cfg.get("split_seed", seed)),
            root=str(data_cfg.get("root", "./data")),
            download=bool(data_cfg.get("download", True)),
        )
        train_idx, test_idx = make_mnist_splits(spec)
        train_ds = MNISTDataset(train_idx, train=True, root=spec.root, download=spec.download)
        test_ds = MNISTDataset(test_idx, train=False, root=spec.root, download=spec.download)
        num_classes = 10
    else:
        # Modular addition (default)
        spec = ModularAdditionSpec(
            p=int(data_cfg.get("p", 97)),
            train_fraction=float(data_cfg.get("train_fraction", 0.2)),
            split_seed=int(data_cfg.get("split_seed", seed)),
        )
        train_idx, test_idx = make_splits(spec)
        train_ds = ModularAdditionDataset(spec.p, train_idx)
        test_ds = ModularAdditionDataset(spec.p, test_idx)
        num_classes = spec.p
        from src.metrics.stability import _ab_to_onehot
        ab = torch.stack([torch.arange(spec.p), torch.zeros(spec.p, dtype=torch.long)], dim=1)
        sum_inputs = _ab_to_onehot(ab, spec.p).to(device).to(dtype=dtype)

    # Pre-load datasets to GPU for speedup (eliminates CPU-GPU transfer bottleneck)
    print("Pre-loading datasets to GPU...")
    train_x = torch.stack([train_ds[i][0] for i in range(len(train_ds))]).to(device).to(dtype)
    train_y = torch.tensor([train_ds[i][1] for i in range(len(train_ds))]).to(device)
    test_x = torch.stack([test_ds[i][0] for i in range(len(test_ds))]).to(device).to(dtype)
    test_y = torch.tensor([test_ds[i][1] for i in range(len(test_ds))]).to(device)
    print(f"Pre-loaded {len(train_x)} train samples and {len(test_x)} test samples to {device}")

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("training", {}).get("batch_size", 256)),
        shuffle=True,
        drop_last=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg.get("training", {}).get("eval_batch_size", 512)),
        shuffle=False,
        drop_last=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    # Full train loader for evaluation (no shuffle, larger batch)
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("training", {}).get("eval_batch_size", 512)),
        shuffle=False,
        drop_last=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    # Model
    model_cfg = cfg.get("model", {})
    model_type = str(model_cfg.get("type", "relu_mlp")).lower()
    update_mode = str(tr_cfg.get("update_mode", "full")).lower()
    if update_mode not in {"full", "weights_only", "gates_only"}:
        raise ValueError(f"Unknown update_mode: {update_mode}")
    if model_type == "smooth_gated_mlp":
        mlp_cfg = SmoothGatedMLPConfig(
            d_in=train_ds.d_in,
            d_out=num_classes,
            width=int(model_cfg.get("width", 256)),
            depth=int(model_cfg.get("depth", 3)),
            init_scale=float(model_cfg.get("init_scale", 1.0)),
            init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
            alpha=float(model_cfg.get("alpha", 1.0)),
            tau_init=float(model_cfg.get("tau_init", 0.1)),
            gate_init_scale=float(model_cfg.get("gate_init_scale", 0.0)),
            use_residual=bool(model_cfg.get("use_residual", True)),
            residual_beta=float(model_cfg.get("residual_beta", 1.0)),
        )
        base_model: nn.Module = SmoothGatedMLP(mlp_cfg).to(device).to(dtype=dtype)
    else:
        mlp_cfg = MLPConfig(
            d_in=train_ds.d_in,
            d_out=num_classes,
            width=int(model_cfg.get("width", 256)),
            depth=int(model_cfg.get("depth", 3)),
            bias=bool(model_cfg.get("bias", True)),
            init_scale=float(model_cfg.get("init_scale", 1.0)),
            init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
            alpha=float(model_cfg.get("alpha", 1.0)),
            use_bn=bool(model_cfg.get("use_bn", False)),
        )
        base_model = ReLUMLP(mlp_cfg).to(device).to(dtype=dtype)

    if model_type != "smooth_gated_mlp":
        if update_mode == "weights_only":
            gate_model = copy.deepcopy(base_model)
            model = FrozenGateWrapper(base_model, gate_model)
        elif update_mode == "gates_only":
            model = TrainableGateSTEWrapper(base_model)
        else:
            model = base_model
    else:
        model = base_model

    # Optional performance knobs
    if bool(tr_cfg.get("compile", False)) and hasattr(torch, "compile") and update_mode == "full":
        # torch.compile can significantly speed up training on modern GPUs.
        # Keep it off by default for maximum compatibility.
        model = torch.compile(model)

    multi_gpu = bool(tr_cfg.get("multi_gpu", False))
    if multi_gpu and device.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model_for_metrics = _unwrap_model(model)
    train_module = _unwrap_for_gates(model)

    # ===== REGULARIZATION: Gate Nuclear Norm (Rank-Force Loss) =====
    reg_cfg = cfg.get("regularization", {})
    nuclear_cfg_dict = reg_cfg.get("gate_nuclear_norm", {})
    nuclear_cfg = GateNuclearNormConfig(
        enabled=bool(nuclear_cfg_dict.get("enabled", False)),
        lambda_nuclear=float(nuclear_cfg_dict.get("lambda_nuclear", 0.0)),
        normalize_by_rank=bool(nuclear_cfg_dict.get("normalize_by_rank", False)),
        normalize_by_n=bool(nuclear_cfg_dict.get("normalize_by_n", True)),
        probe_size=int(nuclear_cfg_dict.get("probe_size", 128)),
        temperature=float(nuclear_cfg_dict.get("temperature", 1.0)),
        eps=float(nuclear_cfg_dict.get("eps", 1e-8)),
        ramp_epochs=int(nuclear_cfg_dict.get("ramp_epochs", 0)),
        decay_start_epoch=int(nuclear_cfg_dict.get("decay_start_epoch", 1000000)),
        use_cosine_decay=bool(nuclear_cfg_dict.get("use_cosine_decay", False)),
    )
    nuclear_regularizer = GateNuclearNormRegularizer(model, nuclear_cfg)
    
    # Schedule for nuclear norm regularization
    nuclear_schedule = RegularizationSchedule(
        schedule_type="ramp_cosine_decay" if nuclear_cfg.use_cosine_decay else "ramp_constant",
        lambda_max=nuclear_cfg.lambda_nuclear,
        lambda_min=0.0,
        ramp_epochs=nuclear_cfg.ramp_epochs,
        decay_start_epoch=nuclear_cfg.decay_start_epoch,
        total_epochs=int(tr_cfg.get("epochs", 200)),
    )
    
    if nuclear_cfg.enabled:
        print(f"[Regularization] Gate Nuclear Norm enabled: λ={nuclear_cfg.lambda_nuclear}, "
              f"normalize_by_rank={nuclear_cfg.normalize_by_rank}, normalize_by_n={nuclear_cfg.normalize_by_n}")

    # ===== REGULARIZATION: ODE Bottleneck (-log β) =====
    ode_bn_cfg_dict = reg_cfg.get("ode_bottleneck", {})
    ode_bn_cfg = OdeBottleneckConfig(
        enabled=bool(ode_bn_cfg_dict.get("enabled", False)),
        lambda_ode=float(ode_bn_cfg_dict.get("lambda_ode", 0.0)),
        probe_size=int(ode_bn_cfg_dict.get("probe_size", 128)),
        temperature=float(ode_bn_cfg_dict.get("temperature", 1.0)),
        eps=float(ode_bn_cfg_dict.get("eps", 1e-8)),
        min_beta=float(ode_bn_cfg_dict.get("min_beta", 1e-6)),
        ramp_epochs=int(ode_bn_cfg_dict.get("ramp_epochs", 0)),
        decay_start_epoch=int(ode_bn_cfg_dict.get("decay_start_epoch", 1000000)),
        use_cosine_decay=bool(ode_bn_cfg_dict.get("use_cosine_decay", False)),
    )
    ode_bn_regularizer = OdeBottleneckRegularizer(model, ode_bn_cfg)
    
    # Schedule for ODE bottleneck regularization
    ode_bn_schedule = RegularizationSchedule(
        schedule_type="ramp_cosine_decay" if ode_bn_cfg.use_cosine_decay else "ramp_constant",
        lambda_max=ode_bn_cfg.lambda_ode,
        lambda_min=0.0,
        ramp_epochs=ode_bn_cfg.ramp_epochs,
        decay_start_epoch=ode_bn_cfg.decay_start_epoch,
        total_epochs=int(tr_cfg.get("epochs", 200)),
    )
    
    if ode_bn_cfg.enabled:
        print(f"[Regularization] ODE Bottleneck enabled: λ={ode_bn_cfg.lambda_ode}, min_beta={ode_bn_cfg.min_beta}")

    # ===== REGULARIZATION: Gate Hamming (soft within-class) =====
    ham_cfg_dict = reg_cfg.get("gate_hamming", {})
    ham_enabled = bool(ham_cfg_dict.get("enabled", False))
    ham_lambda = float(ham_norm_value if ham_norm_value is not None else ham_cfg_dict.get("lambda_ham", 0.0))
    ham_target = ham_cfg_dict.get("target", None)
    ham_use_initial_target = bool(ham_cfg_dict.get("use_initial_target", ham_target is None))
    ham_init_epochs = int(ham_cfg_dict.get("initial_target_epochs", 1))
    ham_init_offset = float(ham_cfg_dict.get("initial_target_offset", 0.0))
    ham_eps = float(ham_cfg_dict.get("eps", 1e-12))
    ham_tau = float(ham_cfg_dict.get("tau", 1.0))
    ham_max_samples = ham_cfg_dict.get("max_samples", None)
    ham_target_per_layer: Optional[List[torch.Tensor]] = None
    ham_init_sum_per_layer: Optional[List[torch.Tensor]] = None
    ham_init_count = 0
    ham_supported = ham_enabled and (
        isinstance(train_module, SmoothGatedMLP)
        or (isinstance(train_module, ReLUMLP) and update_mode == "full")
    )
    if ham_enabled:
        print(f"[Regularization] Gate Hamming enabled: λ={ham_lambda}")
        if not ham_supported:
            print("[Regularization] Gate Hamming is only applied for smooth_gated_mlp or relu_mlp with update_mode=full.")

    # ===== REGULARIZATION: Gate Cosine Similarity (within/between class) =====
    gate_cos_cfg_dict = reg_cfg.get("gate_cosine", {})
    if "gate_cos_lambda_value" not in locals():
        gate_cos_lambda_raw = gate_cos_cfg_dict.get("lambda_within", 0.0)
        gate_cos_lambda_value = gate_cos_lambda_raw[0] if isinstance(gate_cos_lambda_raw, list) else gate_cos_lambda_raw
    gate_cos_lambda = float(gate_cos_lambda_value if gate_cos_lambda_value is not None else 0.0)
    if "gate_cos_barrier_value" not in locals():
        gate_cos_barrier_raw = gate_cos_cfg_dict.get("lambda_barrier", 0.0)
        gate_cos_barrier_value = gate_cos_barrier_raw[0] if isinstance(gate_cos_barrier_raw, list) else gate_cos_barrier_raw
    gate_cos_barrier_lambda = float(gate_cos_barrier_value if gate_cos_barrier_value is not None else 0.0)
    gate_cos_barrier_beta = float(gate_cos_cfg_dict.get("barrier_beta", 10.0))
    gate_cos_eps = float(gate_cos_cfg_dict.get("eps", 1e-12))
    gate_cos_tau = float(gate_cos_cfg_dict.get("tau", ham_tau))
    gate_cos_max_samples = gate_cos_cfg_dict.get("max_samples", None)
    gate_cos_min_per_class = int(gate_cos_cfg_dict.get("min_per_class", 0))
    gate_cos_batch_size = gate_cos_cfg_dict.get("batch_size", None)
    gate_cos_batch_size = int(gate_cos_batch_size) if gate_cos_batch_size is not None else None
    gate_cos_seed = int(gate_cos_cfg_dict.get("seed", seed + 123))
    gate_cos_enabled = bool(
        gate_cos_cfg_dict.get("enabled", gate_cos_lambda > 0.0 or gate_cos_barrier_lambda > 0.0)
    )
    gate_cos_supported = gate_cos_enabled and (
        isinstance(train_module, SmoothGatedMLP)
        or (isinstance(train_module, ReLUMLP) and update_mode == "full")
    )
    if gate_cos_enabled:
        print(
            f"[Regularization] Gate cosine enabled: λ={gate_cos_lambda}, "
            f"λ_barrier={gate_cos_barrier_lambda}, beta={gate_cos_barrier_beta}"
        )
        if gate_cos_min_per_class > 0:
            print(
                f"[Regularization] Gate cosine stratified batch: min_per_class={gate_cos_min_per_class}, "
                f"batch_size={gate_cos_batch_size if gate_cos_batch_size is not None else 'auto'}"
            )
        if not gate_cos_supported:
            print("[Regularization] Gate cosine is only applied for smooth_gated_mlp or relu_mlp with update_mode=full.")

    gate_cos_class_indices: Optional[List[torch.Tensor]] = None
    gate_cos_rng: Optional[torch.Generator] = None
    if gate_cos_enabled and gate_cos_min_per_class > 0:
        gate_cos_rng = torch.Generator(device=train_y.device)
        gate_cos_rng.manual_seed(gate_cos_seed)
        gate_cos_class_indices = []
        for cls in range(num_classes):
            idx = torch.nonzero(train_y == cls, as_tuple=False).flatten()
            gate_cos_class_indices.append(idx)

    # Optimizer
    lr = float(tr_cfg.get("lr", 1e-3))
    weight_decay = float(tr_cfg.get("weight_decay", 1e-4))
    opt_name = str(tr_cfg.get("optimizer", "adamw")).lower()
    if model_type == "smooth_gated_mlp":
        lr_w = float(tr_cfg.get("lr_w", lr))
        lr_u = float(tr_cfg.get("lr_u", lr * 0.05))
        wd_w = float(tr_cfg.get("weight_decay_w", weight_decay))
        wd_u = float(tr_cfg.get("weight_decay_u", 0.0))
        fast_params, gate_params = model_for_metrics.get_parameter_groups()
        if update_mode == "weights_only":
            _set_requires_grad(gate_params, False)
            _set_requires_grad(fast_params, True)
            param_groups = [{"params": fast_params, "lr": lr_w, "weight_decay": wd_w, "name": "fast"}]
        elif update_mode == "gates_only":
            _set_requires_grad(fast_params, False)
            _set_requires_grad(gate_params, True)
            param_groups = [{"params": gate_params, "lr": lr_u, "weight_decay": wd_u, "name": "gate"}]
        else:
            param_groups = [
                {"params": fast_params, "lr": lr_w, "weight_decay": wd_w, "name": "fast"},
                {"params": gate_params, "lr": lr_u, "weight_decay": wd_u, "name": "gate"},
            ]
        if opt_name == "adamw":
            opt = torch.optim.AdamW(
                param_groups,
                eps=float(tr_cfg.get("adam_eps", 1e-8)),
            )
        elif opt_name == "sgd":
            momentum = float(tr_cfg.get("momentum", 0.9))
            opt = torch.optim.SGD(param_groups, momentum=momentum)
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")
        weight_decay = wd_w
    else:
        if update_mode == "gates_only":
            gate_lr = float(tr_cfg.get("gate_lr", lr))
            gate_weight_decay = float(tr_cfg.get("gate_weight_decay", 0.0))
            params = _trainable_params(model)
            if opt_name == "adamw":
                opt = torch.optim.AdamW(params, lr=gate_lr, weight_decay=gate_weight_decay)
            elif opt_name == "sgd":
                momentum = float(tr_cfg.get("momentum", 0.9))
                opt = torch.optim.SGD(params, lr=gate_lr, momentum=momentum, weight_decay=gate_weight_decay)
            else:
                raise ValueError(f"Unknown optimizer: {opt_name}")
        else:
            params = _trainable_params(model) if update_mode == "weights_only" else model.parameters()
            if opt_name == "adamw":
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
            elif opt_name == "sgd":
                momentum = float(tr_cfg.get("momentum", 0.9))
                opt = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
            else:
                raise ValueError(f"Unknown optimizer: {opt_name}")

    use_amp = bool(tr_cfg.get("amp", True)) and (device.type == "cuda") and (dtype == torch.float32)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))  # gradient clipping

    # Loss function selection
    loss_fn = str(tr_cfg.get("loss_fn", "cross_entropy")).lower()
    if loss_fn not in ["cross_entropy", "mse"]:
        raise ValueError(f"loss_fn must be 'cross_entropy' or 'mse', got: {loss_fn}")

    # Training duration: support both epochs and steps
    epochs = int(tr_cfg.get("epochs", 200))
    tau_start = float(tr_cfg.get("tau_start", 0.1))
    tau_end = float(tr_cfg.get("tau_end", 0.01))
    tau_schedule = str(tr_cfg.get("tau_schedule", "linear")).lower()
    tau_hold_epochs = int(tr_cfg.get("tau_hold_epochs", 0))
    total_steps = tr_cfg.get("total_steps", None)
    if total_steps is not None:
        total_steps = int(total_steps)
        # Calculate epochs from steps
        batch_size = int(cfg.get("training", {}).get("batch_size", 256))
        steps_per_epoch = (len(train_x) + batch_size - 1) // batch_size  # Ceiling division
        epochs = (total_steps + steps_per_epoch - 1) // steps_per_epoch  # Ceiling division
        print(f"[Training] Total steps: {total_steps}, Steps per epoch: {steps_per_epoch}, Epochs: {epochs}")

    # Run dir
    ts = time.strftime("%Y%m%d_%H%M%S")
    if dataset_type == "mnist":
        run_id = f"{ts}_seed{seed}_mnist_ts{spec.train_size}_a{mlp_cfg.alpha:g}_wd{weight_decay:g}"
    else:
        run_id = f"{ts}_seed{seed}_p{spec.p}_tf{spec.train_fraction:.3f}_a{mlp_cfg.alpha:g}_wd{weight_decay:g}"
    # Add nuclear norm params to run_id if enabled
    if nuclear_cfg.enabled:
        norm_suffix = ""
        if nuclear_cfg.normalize_by_rank:
            norm_suffix += "R"
        if nuclear_cfg.normalize_by_n:
            norm_suffix += "N"
        run_id += f"_lnuc{nuclear_cfg.lambda_nuclear:g}{norm_suffix}"
    # Add ODE bottleneck params to run_id if enabled
    if ode_bn_cfg.enabled:
        run_id += f"_lode{ode_bn_cfg.lambda_ode:g}"
    if ham_enabled:
        run_id += f"_lham{ham_lambda:g}"
    if gate_cos_enabled:
        run_id += f"_lcos{gate_cos_lambda:g}"
        if gate_cos_barrier_lambda > 0:
            run_id += f"_lcosb{gate_cos_barrier_lambda:g}"
    if run_tag:
        run_id = f"{run_tag}_{run_id}"
    run_dir = runs_dir / exp_name / run_id
    plots_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=True)

    def _save_checkpoint(checkpoint_dir: Path, tag: str, epoch_idx: Optional[int], test_acc: Optional[float]) -> None:
        state = {k: v.detach().cpu() for k, v in model_for_metrics.state_dict().items()}
        payload: Dict[str, Any] = {
            "model_state": state,
            "epoch": int(epoch_idx) if epoch_idx is not None else None,
            "test_acc": float(test_acc) if test_acc is not None else None,
        }
        checkpoint_path = checkpoint_dir / f"model_{tag}.pt"
        torch.save(payload, checkpoint_path)
        epoch_path = checkpoint_dir / f"model_{tag}.epoch.txt"
        epoch_text = "" if epoch_idx is None else str(int(epoch_idx))
        epoch_path.write_text(epoch_text, encoding="utf-8")

    # Save resolved config
    cfg_resolved = dict(cfg)
    cfg_resolved["resolved"] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "device": str(device),
        "train_size": len(train_ds),
        "test_size": len(test_ds),
        "d_in": train_ds.d_in,
        "d_out": num_classes,
        "dataset_type": dataset_type,
        "loss_fn": loss_fn,
        "dtype": dtype_str,
    }
    save_json(cfg_resolved, run_dir / "config.resolved.json")

    checkpoints_dir = None
    saved_accuracy_thresholds: set[float] = set()
    if save_model:
        checkpoints_dir = run_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        _save_checkpoint(checkpoints_dir, "init", epoch_idx=0, test_acc=None)

    analysis_cfg = cfg.get("analysis", {})
    analysis_enabled = bool(analysis_cfg.get("enabled", False))
    analysis_every = int(analysis_cfg.get("every_epochs", 1000))
    analysis_special_epochs = analysis_cfg.get("special_epochs", [2, 5, 10, 20, 40, 50, 100])
    analysis_checkpoints_dir: Optional[Path] = None
    analysis_epochs: set[int] = set()
    if analysis_enabled:
        analysis_dir = run_dir / "analysis"
        analysis_checkpoints_dir = analysis_dir / "checkpoints"
        analysis_checkpoints_dir.mkdir(parents=True, exist_ok=True)

        def _build_analysis_epochs(total_epochs: int) -> set[int]:
            epoch_set = {1, total_epochs}
            for e in analysis_special_epochs:
                e_int = int(e)
                if 1 <= e_int <= total_epochs:
                    epoch_set.add(e_int)
            if analysis_every > 0:
                for e in range(analysis_every, total_epochs + 1, analysis_every):
                    epoch_set.add(e)
            return epoch_set

        analysis_epochs = _build_analysis_epochs(epochs)
        _save_checkpoint(analysis_checkpoints_dir, "init", epoch_idx=0, test_acc=None)

    # Probes (fixed across training)
    met_cfg = cfg.get("metrics", {})
    metrics_enabled = bool(met_cfg.get("enabled", True))
    every_epochs = int(met_cfg.get("every_epochs", 1))

    probe_cfg = met_cfg.get("probe", {})
    n_probe_train = int(probe_cfg.get("train",1024))
    n_probe_test = int(probe_cfg.get("test", 1024))
    n_probe_rand = int(probe_cfg.get("rand", 1024))

    # We sample different seeds for probes so they don't accidentally coincide with training randomness
    probe_seed = int(probe_cfg.get("seed", seed + 12345))

    X_probe_train, y_probe_train = sample_probe_inputs_with_labels(train_ds, n_probe_train, seed=probe_seed)
    X_probe_train = X_probe_train.to(device).to(dtype=dtype)
    y_probe_train = y_probe_train.to(device)
    X_probe_test, y_probe_test = sample_probe_inputs_with_labels(test_ds, n_probe_test, seed=probe_seed + 1)
    X_probe_test = X_probe_test.to(device).to(dtype=dtype)
    y_probe_test = y_probe_test.to(device)
    X_probe_rand = sample_random_inputs(train_ds.d_in, n_probe_rand, seed=probe_seed + 2, dtype=dtype).to(device)

    grad_cos_cfg = met_cfg.get("grad_cosine", {})
    grad_cos_enabled = bool(grad_cos_cfg.get("enabled", True))
    grad_cos_max_samples = int(grad_cos_cfg.get("max_samples", 1024))
    grad_cos_seed = int(grad_cos_cfg.get("seed", seed + 4567))

    # Kernel probe set for velocity/rank (union by default)
    kernel_probe = probe_cfg.get("kernel_probe", {"mode": "union"})
    mode = str(kernel_probe.get("mode", "union")).lower()
    y_kernel: Optional[torch.Tensor] = None
    if mode == "train":
        X_kernel = X_probe_train.to(dtype=dtype)
        y_kernel = y_probe_train.clone()
    elif mode == "test":
        X_kernel = X_probe_test.to(dtype=dtype)
        y_kernel = y_probe_test.clone()
    elif mode == "rand":
        X_kernel = X_probe_rand.to(dtype=dtype)
        y_kernel = torch.full((X_kernel.shape[0],), -1, device=X_kernel.device, dtype=torch.long)
    elif mode == "union":
        # allow sizes to differ; we just concatenate
        parts = []
        label_parts = []
        if bool(kernel_probe.get("include_train", True)):
            parts.append(X_probe_train.to(dtype=dtype))
            label_parts.append(y_probe_train.clone())
        if bool(kernel_probe.get("include_test", True)):
            parts.append(X_probe_test.to(dtype=dtype))
            label_parts.append(y_probe_test.clone())
        if bool(kernel_probe.get("include_rand", False)):
            parts.append(X_probe_rand.to(dtype=dtype))
            label_parts.append(
                torch.full((X_probe_rand.shape[0],), -1, device=X_probe_rand.device, dtype=torch.long)
            )
        if not parts:
            raise ValueError("kernel_probe union has no parts enabled.")
        X_kernel = torch.cat(parts, dim=0)
        y_kernel = torch.cat(label_parts, dim=0) if label_parts else None
    else:
        raise ValueError(f"Unknown kernel_probe.mode: {mode}")

    # Metric configs - full kernel (with input)
    kernel_cfg = PathKernelConfig(
        include_input=bool(met_cfg.get("kernel", {}).get("include_input", True)),
        normalize=bool(met_cfg.get("kernel", {}).get("normalize", True)),
        eps=float(met_cfg.get("kernel", {}).get("eps", 1e-12)),
    )
    # Gate-only kernel (no input, isolates routing/circuit structure)
    gate_kernel_cfg = PathKernelConfig(
        include_input=False,
        normalize=bool(met_cfg.get("kernel", {}).get("normalize", True)),
        eps=float(met_cfg.get("kernel", {}).get("eps", 1e-12)),
    )
    vel_cfg = VelocityConfig(
        eps=float(met_cfg.get("velocity", {}).get("eps", 1e-12)),
        use_centering=bool(met_cfg.get("velocity", {}).get("use_centering", True)),
    )
    rank_cfg = RankConfig(
        tol=float(met_cfg.get("rank", {}).get("tol", 1e-6)),
        eps=float(met_cfg.get("rank", {}).get("eps", 1e-12)),
    )
    stab_cfg = StabilityConfig(
        neighbor_deltas=list(met_cfg.get("stability", {}).get("neighbor_deltas", [1, 2])),
        eps=float(met_cfg.get("stability", {}).get("eps", 1e-12)),
    )
    # For S_rand (random inputs, not discrete), use Gaussian noise
    rand_noise_sigma = float(met_cfg.get("stability", {}).get("rand_noise_sigma", 0.05))
    rand_noise_samples = int(met_cfg.get("stability", {}).get("rand_noise_samples", 4))

    # Logger
    fields = [
        "epoch",
        "train_loss", "train_acc",
        "test_loss", "test_acc",
        "test_acc_scrambled",
        "ablation_train_acc", "ablation_test_acc",
        "ablation_weights_train_acc", "ablation_weights_test_acc",
        "ablation_gates_train_acc", "ablation_gates_test_acc",
        # Nuclear norm regularization metrics
        "nuclear_norm_loss", "nuclear_lambda",
        # ODE bottleneck regularization metrics
        "ode_bottleneck_loss", "ode_bottleneck_lambda",
        # Gate Hamming regularization metrics
        "ham_within", "ham_reg_loss", "ham_lambda",
        # Gate cosine similarity regularization metrics
        "gate_cos_sim_within", "gate_cos_sim_between", "gate_cos_sim_gap",
        "gate_cos_reg_loss", "gate_cos_barrier_loss",
        "gate_cos_lambda", "gate_cos_barrier_lambda",
        # Full path kernel metrics
        "V_cka", "V_fro",
        "S_train", "S_test", "S_rand", "S_gap",
        "path_rank", "path_effective_rank",
        # Gate-only kernel metrics (no input, isolates circuit structure)
        "G_V_cka", "G_V_fro",
        "G_S_train", "G_S_test", "G_S_gap",
        "gate_rank", "gate_effective_rank",
        # Hidden Gram metrics
        "H_V_cka", "H_V_fro",
        "hidden_rank", "hidden_effective_rank",
        # Kernel Target Alignment (gate and hidden kernels)
        "G_KTA_train", "G_KTA_test",
        "H_KTA_train", "H_KTA_test",
        # Gate Mobility (per layer)
        "M_gate_mean", "M_gate_max",
        # Gradient alignment (within class)
        "grad_within_class_cos",
    ]
    # Add per-layer mobility fields based on model depth
    for i in range(mlp_cfg.depth):
        fields.append(f"M_gate_L{i}")
        fields.append(f"d_flip_L{i}")
    fields.append("gen_error_proxy")
    
    # ODE metrics (Deep Path Kernel discrete-time decomposition)
    fields.extend(["ode_mobility_mean", "ode_mobility_max", "ode_bottleneck",
                   "ode_bottleneck_cent", "ode_bottleneck_off", "ode_bottleneck_norm",  # New structured bottlenecks
                   "ode_r_PR_min", "ode_r_PR_min_norm",  # Participation ratio minimum (robust bottleneck)
                   "ode_E_min",  # Energy minimum across layers
                   "ode_remainder", "ode_coherence", "ode_coherence_corr",
                   "ode_delta_norm", "ode_second_order_frac"])
    # Per-layer ODE metrics
    for i in range(mlp_cfg.depth):
        fields.append(f"ode_mobility_{i}")
        fields.append(f"ode_context_norm_{i}")
        fields.append(f"ode_context_norm_cent_{i}")  # Centered context norm per layer
        fields.append(f"ode_context_norm_off_{i}")  # Off-diagonal context norm per layer
        fields.append(f"ode_context_energy_{i}")  # Energy per layer (for normalized bottleneck)
        fields.append(f"ode_context_concentration_{i}")  # Concentration per layer (for normalized bottleneck)
        fields.append(f"ode_bottleneck_norm_{i}")  # Normalized bottleneck per layer (E_ℓ · Q_ℓ)
        fields.append(f"ode_contribution_{i}")
    
    # Geometric mean stability (depth-normalized)
    fields.extend([
        "G_S_geo_train", "G_S_geo_test", "G_S_geo_gap",  # Geometric mean gate stability
        "G_S_geo_pos_train", "G_S_geo_neg_train", "G_S_geo_gap_train",  # Positive vs negative pairs (train)
        "G_S_geo_pos_test", "G_S_geo_neg_test", "G_S_geo_gap_test",  # Positive vs negative pairs (test)
    ])
    
    # Higher-order decomposition metrics (exact discrete expansion)
    fields.extend([
        "ho_rho_1", "ho_rho_2", "ho_rho_higher",
        "ho_mean_alignment", "ho_frac_neg_alignment",
        "ho_kta_linear", "ho_kta_pairwise", "ho_kta_higher_order",
        # Interaction dominance (D_max and N_eff)
        "ho_interaction_dominance", "ho_effective_num_pairs",
        # Layer contribution entropy
        "ho_layer_contrib_entropy", "ho_layer_contrib_max", "ho_layer_contrib_max_idx",
    ])
    # Top 10 interactions
    for i in range(10):
        fields.append(f"ho_top_interaction_{i}_layers")
        fields.append(f"ho_top_interaction_{i}_value")
    # Top 5 per-pair KTA
    for i in range(5):
        fields.append(f"ho_kta_top_pair_{i}")
        fields.append(f"ho_kta_top_pair_{i}_layers")
    
    # ===== GROKKING METRICS =====
    # Topological Information Ratio (τ)
    fields.extend(["tau", "tau_signed", "tau_abs", "tau_kta_gate", "tau_kta_path"])
    # Shapley decomposition (with interaction terms)
    fields.extend([
        "shap_L_00", "shap_L_t0", "shap_L_0t", "shap_L_tt",
        "shap_acc_00", "shap_acc_t0", "shap_acc_0t", "shap_acc_tt",
        "shap_phi_W", "shap_phi_G", "shap_total_improvement",
        "shap_interaction", "shap_synergy",  # Interaction and synergy terms
        "shap_gate_share", "shap_gate_share_abs",  # Raw and absolute
        "shap_phi_W_acc", "shap_phi_G_acc",
        "shap_interaction_acc", "shap_synergy_acc",  # Accuracy-based
        "shap_gate_share_acc", "shap_gate_share_acc_abs",
    ])
    # Swap Sensitivity Index
    fields.extend(["swap_E_G", "swap_E_W", "swap_relative_E_G"])
    # Gate Readout Score (probe accuracy)
    fields.extend(["gate_readout_acc", "gate_readout_train_acc", "gate_probe_frac_active"])
    # Gate Separation (Hamming-based)
    fields.extend([
        "gate_hamming_gap", "gate_nn_acc",
        "gate_within_class_hamming", "gate_between_class_hamming",
    ])
    # Gate distance metrics (smooth-gated)
    fields.extend([
        "gate_mse_within", "gate_mse_between", "gate_mse_gap",
        "gate_cos_within", "gate_cos_between", "gate_cos_gap",
    ])
    # Gate pattern kernel analysis (optional, expensive)
    # Note: "jac_*" names are legacy aliases for backwards compatibility
    fields.extend([
        "jac_kta_W", "jac_kta_G", "jac_gate_share_kernel",
        "jac_K_W_fro", "jac_K_G_fro", "jac_fro_ratio",
        # New descriptive names
        "gate_pattern_kta", "weight_ntk_kta", "gate_pattern_share",
        "gate_pattern_fro", "weight_ntk_fro", "fro_ratio",
    ])
    
    # Path Alignment Velocity (PAV) and Rank Budget Allocation (RBA) - TRAIN set
    fields.extend([
        "pav_path_train",  # ΔKTA(K_path, Y_train) / Δt
        "pav_gate_train",  # ΔKTA(K_gate, Y_train) / Δt
        "rba_path_train",  # Rank Budget Allocation for path kernel (train)
        "rba_path_train_overlap",  # Top eigenvector overlap with label subspace
        "rba_path_train_eff_rank",  # Effective rank in label subspace
        "rba_gate_train",  # Rank Budget Allocation for gate kernel (train)
        "rba_gate_train_overlap",
        "rba_gate_train_eff_rank",
    ])
    # Path Alignment Velocity (PAV) and Rank Budget Allocation (RBA) - TEST set
    fields.extend([
        "pav_path_test",  # ΔKTA(K_path, Y_test) / Δt
        "pav_gate_test",  # ΔKTA(K_gate, Y_test) / Δt
        "rba_path_test",  # Rank Budget Allocation for path kernel (test)
        "rba_path_test_overlap",
        "rba_path_test_eff_rank",
        "rba_gate_test",  # Rank Budget Allocation for gate kernel (test)
        "rba_gate_test_overlap",
        "rba_gate_test_eff_rank",
    ])

    # ===== MEMORIZATION VS GENERALIZATION METRICS =====
    # Leverage-based memorization (gate kernel)
    fields.extend([
        "mem_lev_gate_mean", "mem_lev_gate_std", "mem_lev_gate_min", "mem_lev_gate_max",
        "mem_lev_gate_frac_0.9", "mem_lev_gate_frac_0.99",
        "mem_d_eff_gate",  # Effective dimension for gate kernel
    ])
    # Leverage-based memorization (path kernel)
    fields.extend([
        "mem_lev_path_mean", "mem_lev_path_std", "mem_lev_path_min", "mem_lev_path_max",
        "mem_lev_path_frac_0.9", "mem_lev_path_frac_0.99",
        "mem_d_eff_path",  # Effective dimension for path kernel
    ])
    # Dirichlet energy (gate kernel)
    fields.extend([
        "dirichlet_gate_E", "dirichlet_gate_E_norm",
    ])
    # Dirichlet energy (path kernel)
    fields.extend([
        "dirichlet_path_E", "dirichlet_path_E_norm",
    ])
    # Circulant gate kernel metrics (modular addition)
    fields.extend([
        "gate_circulant_error",
        "gate_toeplitz_error",
        "gate_sum_effective_rank",
    ])
    
    logger = CSVLogger(run_dir / "metrics.csv", fieldnames=fields)

    metrics_rows: List[Dict[str, float]] = []
    prev_K_for_velocity = None      # Full path kernel velocity
    prev_Kg_for_velocity = None     # Gate-only kernel velocity
    prev_G_for_velocity = None      # Hidden Gram velocity
    prev_gates_for_ode = None       # Gates for ODE metrics
    prev_layer_kernels = None       # Layer kernels for higher-order metrics
    
    # Previous KTA values for Path Alignment Velocity (PAV) computation
    prev_kta_path_train = None
    prev_kta_gate_train = None
    prev_kta_path_test = None
    prev_kta_gate_test = None
    
    # Higher-order metrics storage for time series plots
    ho_top_interactions_over_time: List[List[Tuple[int, int, float]]] = []
    ho_epochs: List[int] = []

    # MF closure diagnostic storage (unnormalized gate kernels)
    mf_epochs_over_time: List[int] = []
    mf_kw_layers_over_time: Optional[List[List[float]]] = None
    mf_beta_layers_over_time: Optional[List[List[float]]] = None
    
    # ===== GROKKING METRICS STORAGE =====
    # Capture initial model state for Shapley swap experiments
    init_model_state: SwapState = capture_model_state(model_for_metrics)
    
    # Storage for swap matrix (checkpoint states at designated epochs)
    grok_cfg = met_cfg.get("grokking", {})
    grokking_enabled = bool(grok_cfg.get("enabled", True))
    grokking_every = int(grok_cfg.get("every_epochs", every_epochs))
    compute_jacobian = bool(grok_cfg.get("compute_jacobian", False))  # Expensive!
    jacobian_max_samples = int(grok_cfg.get("jacobian_max_samples", 64))
    
    # New metric options
    compute_gate_readout = bool(grok_cfg.get("compute_gate_readout", True))
    compute_gate_sep = bool(grok_cfg.get("compute_gate_separation", True))
    
    # Swap mode configuration
    swap_mode_str = grok_cfg.get("swap_mode", "linear_extension")
    if swap_mode_str == "relu_consistent":
        swap_mode = SwapMode.RELU_CONSISTENT
    else:
        swap_mode = SwapMode.LINEAR_EXTENSION
    
    # BN mode configuration
    bn_mode_str = grok_cfg.get("bn_mode", "bn_from_weights")
    if bn_mode_str == "bn_from_gates":
        bn_mode = BNMode.BN_FROM_GATES
    elif bn_mode_str == "bn_recalibrate":
        bn_mode = BNMode.BN_RECALIBRATE
    else:
        bn_mode = BNMode.BN_FROM_WEIGHTS
    
    # Swap matrix: store states at designated checkpoints
    swap_matrix_epochs = grok_cfg.get("swap_matrix_epochs", None)  # None = auto
    if swap_matrix_epochs is None:
        # Auto: 10 evenly spaced epochs
        swap_matrix_epochs = sorted(set([
            1,
            max(1, epochs // 10),
            max(1, 2 * epochs // 10),
            max(1, 3 * epochs // 10),
            max(1, 4 * epochs // 10),
            max(1, 5 * epochs // 10),
            max(1, 6 * epochs // 10),
            max(1, 7 * epochs // 10),
            max(1, 8 * epochs // 10),
            max(1, 9 * epochs // 10),
            epochs,
        ]))
    swap_checkpoint_states: List[Tuple[int, SwapState]] = []
    
    # Determine epochs for heatmap plotting (5 times: start, 25%, 50%, 75%, end)
    heatmap_epochs = sorted(set([
        1,
        max(1, epochs // 4),
        max(1, epochs // 2),
        max(1, 3 * epochs // 4),
        epochs,
    ]))
    heatmaps_dir = plots_dir / "heatmaps"

    # Kernel visualization (movie + PCA)
    kernel_movie_cfg = met_cfg.get("kernel_movie", {})
    kernel_movie_enabled = bool(kernel_movie_cfg.get("enabled", False))
    kernel_movie_every = int(kernel_movie_cfg.get("save_every_epochs", 1000))
    kernel_movie_bins = int(kernel_movie_cfg.get("coarsen_bins", 256))

    kernel_pca_cfg = met_cfg.get("kernel_pca", {})
    kernel_pca_enabled = bool(kernel_pca_cfg.get("enabled", False))
    kernel_pca_every = int(kernel_pca_cfg.get("save_every_epochs", 1000))
    kernel_pca_edge_k = int(kernel_pca_cfg.get("edge_k", 5))
    kernel_pca_edge_mode = str(kernel_pca_cfg.get("edge_mode", "mst+knn")).lower()
    edge_tau_raw = kernel_pca_cfg.get("edge_tau", None)
    kernel_pca_edge_tau = float(edge_tau_raw) if edge_tau_raw is not None else None
    kernel_pca_color_mode = str(kernel_pca_cfg.get("color_mode", "label")).lower()
    if kernel_pca_edge_mode not in {"mst", "knn", "mst+knn"}:
        kernel_pca_edge_mode = "mst+knn"

    kernel_viz_cfg = met_cfg.get("kernel_viz", {})
    kernel_viz_skip_if_nogrok = bool(kernel_viz_cfg.get("skip_if_nogrok", True))
    kernel_viz_path_mode = str(kernel_viz_cfg.get("path_kernel_mode", "standard")).lower()
    kernel_viz_gate_mode = str(kernel_viz_cfg.get("gate_kernel_mode", "cosine")).lower()
    if kernel_viz_path_mode not in {"standard"}:
        kernel_viz_path_mode = "standard"
    if kernel_viz_gate_mode not in {"cosine", "product"}:
        kernel_viz_gate_mode = "cosine"

    kernel_eig_cfg = met_cfg.get("kernel_eigvec", {})
    kernel_eig_enabled = bool(kernel_eig_cfg.get("enabled", False))
    kernel_eig_num_vecs = int(kernel_eig_cfg.get("num_vecs", 10))

    path_spec_cfg = met_cfg.get("path_spectrogram", {})
    path_spec_enabled = bool(path_spec_cfg.get("enabled", False))

    hamming_cfg = met_cfg.get("hamming_heatmap", {})
    hamming_enabled = bool(hamming_cfg.get("enabled", False))
    hamming_bins = int(hamming_cfg.get("coarsen_bins", 256))

    river_cfg = met_cfg.get("path_river", {})
    river_enabled = bool(river_cfg.get("enabled", False))

    full_kernel_cfg = met_cfg.get("full_kernel_heatmap", {})
    full_kernel_enabled = bool(full_kernel_cfg.get("enabled", False))
    full_kernel_bins = int(full_kernel_cfg.get("coarsen_bins", 256))
    full_kernel_max_n = int(full_kernel_cfg.get("max_n", 10000))

    deepseek_graph_cfg = met_cfg.get("deepseek_graph", {})
    deepseek_graph_enabled = bool(deepseek_graph_cfg.get("enabled", False))
    deepseek_graph_threshold = float(deepseek_graph_cfg.get("threshold", 0.7))
    deepseek_graph_max_degree = int(deepseek_graph_cfg.get("max_degree", 10))
    deepseek_graph_label_pct = float(deepseek_graph_cfg.get("label_percentile", 90))
    deepseek_graph_seed = int(deepseek_graph_cfg.get("seed", 0))

    deepseek_diff_cfg = met_cfg.get("deepseek_diffusion", {})
    deepseek_diff_enabled = bool(deepseek_diff_cfg.get("enabled", False))
    deepseek_diff_components = int(deepseek_diff_cfg.get("n_components", 2))

    kernel_viz_enabled = (
        kernel_movie_enabled
        or kernel_pca_enabled
        or kernel_eig_enabled
        or path_spec_enabled
        or hamming_enabled
        or river_enabled
        or full_kernel_enabled
        or deepseek_graph_enabled
        or deepseek_diff_enabled
    )
    kernel_snapshot_every = min(
        kernel_movie_every if kernel_movie_enabled else kernel_pca_every,
        kernel_pca_every if kernel_pca_enabled else kernel_movie_every,
    ) if kernel_viz_enabled else 0
    kernel_snapshot_every = max(1, int(kernel_snapshot_every)) if kernel_snapshot_every else 0
    kernel_snapshots_path: Dict[int, np.ndarray] = {}
    kernel_snapshots_gate: Dict[int, np.ndarray] = {}
    full_kernel_snapshots: Dict[int, np.ndarray] = {}

    # Optional: full dataset inputs for full-kernel heatmaps (modular addition only).
    X_full = None
    if dataset_type == "modular_addition" and full_kernel_enabled:
        p = spec.p
        full_n = p * p
        if full_n <= full_kernel_max_n:
            X_full = torch.zeros((full_n, train_ds.d_in), dtype=dtype, device=device)
            idx = torch.arange(full_n, device=device)
            a = (idx // p).long()
            b = (idx % p).long()
            X_full[torch.arange(full_n, device=device), a] = 1.0
            X_full[torch.arange(full_n, device=device), p + b] = 1.0
        else:
            print(f"Skipping full kernel heatmap: full_n={full_n} exceeds max_n={full_kernel_max_n}")
    path_eig_spectra: Dict[int, np.ndarray] = {}
    hamming_snapshots: Dict[int, np.ndarray] = {}
    context_norms_by_epoch: Dict[int, List[float]] = {}

    # Gate ablation checkpoints (train-only gates or weights from snapshots)
    ablation_cfg = cfg.get("gate_ablation", {})
    ablation_enabled = bool(ablation_cfg.get("enabled", False))
    ablation_mode = str(ablation_cfg.get("mode", "weights_only")).lower()
    ablation_every = int(ablation_cfg.get("every_epochs", 1000))
    ablation_epochs = int(ablation_cfg.get("train_epochs", 0))
    ablation_lr = float(ablation_cfg.get("lr", lr))
    ablation_weight_decay = float(ablation_cfg.get("weight_decay", 0.0))
    ablation_batch_size = int(ablation_cfg.get("batch_size", tr_cfg.get("batch_size", 256)))
    ablation_opt_name = str(ablation_cfg.get("optimizer", opt_name)).lower()
    if ablation_mode not in {"weights_only", "gates_only", "both"}:
        raise ValueError(f"Unknown gate_ablation.mode: {ablation_mode}")

    # Training loop
    def _compute_tau(epoch_idx: int) -> float:
        if epochs <= 1:
            return float(tau_end)
        if tau_hold_epochs > 0 and epoch_idx <= tau_hold_epochs:
            return float(tau_start)
        denom = max(1, epochs - 1 - tau_hold_epochs)
        t = (epoch_idx - 1 - tau_hold_epochs) / denom
        t = max(0.0, min(1.0, t))
        if tau_schedule == "linear":
            return float(tau_start + (tau_end - tau_start) * t)
        if tau_schedule == "cosine":
            return float(tau_end + 0.5 * (tau_start - tau_end) * (1.0 + torch.cos(torch.tensor(t * torch.pi)).item()))
        raise ValueError(f"Unknown tau schedule: {tau_schedule}")

    epoch_nuclear_loss = 0.0  # Track nuclear norm loss per epoch
    epoch_ode_bn_loss = 0.0  # Track ODE bottleneck loss per epoch
    epoch_ham_reg_loss = 0.0
    epoch_ham_within = float("nan")
    ham_count = 0
    epoch_gate_cos_within = float("nan")
    epoch_gate_cos_between = float("nan")
    epoch_gate_cos_reg_loss = float("nan")
    epoch_gate_cos_barrier_loss = float("nan")
    gate_cos_within_count = 0
    gate_cos_between_count = 0
    gate_cos_reg_count = 0
    gate_cos_barrier_count = 0
    global_step = 0  # Track total steps for steps-based training
    last_epoch = 0
    last_test_acc = float("nan")
    for epoch in range(1, epochs + 1):
        if model_type == "smooth_gated_mlp":
            tau_val = _compute_tau(epoch)
            model_for_metrics.set_tau(tau_val)
            if isinstance(train_module, SmoothGatedMLP):
                train_module.set_tau(tau_val)
        model.train()
        total_loss = 0.0
        total_ce_loss = 0.0
        total_nuclear_loss = 0.0
        total_ode_bn_loss = 0.0
        total_acc = 0.0
        n = 0
        epoch_ham_reg_loss = 0.0
        epoch_ham_within = 0.0
        ham_count = 0
        epoch_gate_cos_within = 0.0
        epoch_gate_cos_between = 0.0
        epoch_gate_cos_reg_loss = 0.0
        epoch_gate_cos_barrier_loss = 0.0
        gate_cos_within_count = 0
        gate_cos_between_count = 0
        gate_cos_reg_count = 0
        gate_cos_barrier_count = 0
        
        # Compute current lambda for regularization
        current_nuclear_lambda = compute_schedule_weight(nuclear_schedule, epoch) if nuclear_cfg.enabled else 0.0
        current_ode_bn_lambda = compute_schedule_weight(ode_bn_schedule, epoch) if ode_bn_cfg.enabled else 0.0

        # Shuffle training data for this epoch
        perm = torch.randperm(len(train_x), device=device)
        train_x_shuffled = train_x[perm]
        train_y_shuffled = train_y[perm]

        # Training loop with manual batching
        batch_size = int(cfg.get("training", {}).get("batch_size", 256))
        num_batches = (len(train_x_shuffled) + batch_size - 1) // batch_size

        for batch_idx in tqdm(range(num_batches), desc=f"epoch {epoch}/{epochs}", leave=False):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(train_x_shuffled))
            x = train_x_shuffled[start_idx:end_idx]
            y = train_y_shuffled[start_idx:end_idx]
            opt.zero_grad(set_to_none=True)
            
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    need_gates = (ham_enabled and ham_supported) or (gate_cos_enabled and gate_cos_supported)
                    if need_gates and isinstance(train_module, SmoothGatedMLP):
                        logits, gates = train_module.forward_with_gates(x, tau=train_module.tau)
                    elif need_gates and isinstance(train_module, ReLUMLP):
                        tau_for_gates = ham_tau if (ham_enabled and ham_supported) else gate_cos_tau
                        logits, gates = _relu_forward_with_ste_gates(train_module, x, tau=tau_for_gates)
                    else:
                        logits = model(x)
                    if loss_fn == "mse":
                        y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=dtype)
                        ce_loss = F.mse_loss(logits, y_onehot)
                    else:
                        ce_loss = F.cross_entropy(logits, y)
                    loss = ce_loss

                    ham_reg = torch.tensor(0.0, device=device, dtype=dtype)
                    ham_within = torch.tensor(float("nan"), device=device, dtype=dtype)
                    if ham_enabled and ham_supported and (isinstance(train_module, SmoothGatedMLP) or isinstance(train_module, ReLUMLP)):
                        if ham_max_samples is not None and x.shape[0] > int(ham_max_samples):
                            sub_idx = torch.randperm(x.shape[0], device=x.device)[: int(ham_max_samples)]
                            y_ham = y[sub_idx]
                            gates_ham = [g[sub_idx] for g in gates]
                        else:
                            y_ham = y
                            gates_ham = gates
                        ham_per_layer, ham_within = _soft_hamming_within_class(gates_ham, y_ham, eps=ham_eps)
                        if torch.isfinite(ham_within):
                            if ham_target_per_layer is None:
                                if ham_target is None and ham_use_initial_target:
                                    if ham_init_epochs > 1 and epoch <= ham_init_epochs:
                                        ham_bs = x.shape[0]
                                        if ham_init_sum_per_layer is None:
                                            ham_init_sum_per_layer = [h.detach() * ham_bs for h in ham_per_layer]
                                        else:
                                            for idx, h in enumerate(ham_per_layer):
                                                ham_init_sum_per_layer[idx] += h.detach() * ham_bs
                                        ham_init_count += ham_bs
                                    else:
                                        ham_target_per_layer = [h.detach() for h in ham_per_layer]
                                else:
                                    if isinstance(ham_target, list):
                                        if len(ham_target) != len(ham_per_layer):
                                            raise ValueError("gate_hamming.target length must match number of layers.")
                                        ham_target_per_layer = [
                                            torch.tensor(float(v), device=device, dtype=dtype) for v in ham_target
                                        ]
                                    else:
                                        target_val = float(ham_target) if ham_target is not None else float(ham_within)
                                        ham_target_per_layer = [
                                            torch.tensor(target_val, device=device, dtype=dtype) for _ in ham_per_layer
                                        ]
                            if ham_target_per_layer is not None and ham_per_layer:
                                hinge = [F.relu(t - h) for t, h in zip(ham_target_per_layer, ham_per_layer)]
                                ham_reg = torch.stack([h * h for h in hinge]).mean()
                                loss = loss + ham_lambda * ham_reg

                    gate_cos_within = torch.tensor(float("nan"), device=device, dtype=dtype)
                    gate_cos_between = torch.tensor(float("nan"), device=device, dtype=dtype)
                    gate_cos_reg = torch.tensor(0.0, device=device, dtype=dtype)
                    gate_cos_barrier = torch.tensor(0.0, device=device, dtype=dtype)
                    if gate_cos_enabled and gate_cos_supported and (isinstance(train_module, SmoothGatedMLP) or isinstance(train_module, ReLUMLP)):
                        if gate_cos_min_per_class > 0:
                            if gate_cos_class_indices is None or gate_cos_rng is None:
                                raise RuntimeError("Gate cosine stratified batch requested but indices are unavailable.")
                            x_cos, y_cos = _sample_stratified_batch(
                                train_x,
                                train_y,
                                gate_cos_class_indices,
                                gate_cos_min_per_class,
                                gate_cos_batch_size,
                                gate_cos_rng,
                            )
                            if isinstance(train_module, SmoothGatedMLP):
                                _, gates_cos = train_module.forward_with_gates(x_cos, tau=train_module.tau)
                            else:
                                _, gates_cos = _relu_forward_with_ste_gates(train_module, x_cos, tau=gate_cos_tau)
                        else:
                            if gate_cos_max_samples is not None and x.shape[0] > int(gate_cos_max_samples):
                                cos_idx = torch.randperm(x.shape[0], device=x.device)[: int(gate_cos_max_samples)]
                                y_cos = y[cos_idx]
                                gates_cos = [g[cos_idx] for g in gates]
                            else:
                                y_cos = y
                                gates_cos = gates
                        gate_cos_within, gate_cos_between = _gate_cosine_within_between(
                            gates_cos, y_cos, eps=gate_cos_eps
                        )
                        if torch.isfinite(gate_cos_within):
                            gate_cos_reg = gate_cos_lambda * gate_cos_within
                            loss = loss + gate_cos_reg
                            if gate_cos_barrier_lambda > 0.0:
                                within_pos = F.relu(gate_cos_within)
                                gate_cos_barrier = gate_cos_barrier_lambda * (
                                    torch.exp(gate_cos_barrier_beta * within_pos) - 1.0
                                )
                                loss = loss + gate_cos_barrier
                    
                    # Add nuclear norm regularization (compute on batch)
                    if nuclear_cfg.enabled and current_nuclear_lambda > 0:
                        nuclear_loss, _ = nuclear_regularizer.compute_loss(x, current_nuclear_lambda)
                        loss = loss + nuclear_loss
                    else:
                        nuclear_loss = torch.tensor(0.0, device=device, dtype=dtype)
                    
                    # Add ODE bottleneck regularization (-log β)
                    if ode_bn_cfg.enabled and current_ode_bn_lambda > 0:
                        ode_bn_loss, _ = ode_bn_regularizer.compute_loss(x, current_ode_bn_lambda)
                        loss = loss + ode_bn_loss
                    else:
                        ode_bn_loss = torch.tensor(0.0, device=device, dtype=dtype)
                    
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(opt)
                scaler.update()
            else:
                need_gates = (ham_enabled and ham_supported) or (gate_cos_enabled and gate_cos_supported)
                if need_gates and isinstance(train_module, SmoothGatedMLP):
                    logits, gates = train_module.forward_with_gates(x, tau=train_module.tau)
                elif need_gates and isinstance(train_module, ReLUMLP):
                    tau_for_gates = ham_tau if (ham_enabled and ham_supported) else gate_cos_tau
                    logits, gates = _relu_forward_with_ste_gates(train_module, x, tau=tau_for_gates)
                else:
                    logits = model(x)
                if loss_fn == "mse":
                    y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=dtype)
                    ce_loss = F.mse_loss(logits, y_onehot)
                else:
                    ce_loss = F.cross_entropy(logits, y)
                loss = ce_loss

                ham_reg = torch.tensor(0.0, device=device, dtype=dtype)
                ham_within = torch.tensor(float("nan"), device=device, dtype=dtype)
                if ham_enabled and ham_supported and (isinstance(train_module, SmoothGatedMLP) or isinstance(train_module, ReLUMLP)):
                    if ham_max_samples is not None and x.shape[0] > int(ham_max_samples):
                        sub_idx = torch.randperm(x.shape[0], device=x.device)[: int(ham_max_samples)]
                        y_ham = y[sub_idx]
                        gates_ham = [g[sub_idx] for g in gates]
                    else:
                        y_ham = y
                        gates_ham = gates
                    ham_per_layer, ham_within = _soft_hamming_within_class(gates_ham, y_ham, eps=ham_eps)
                    if torch.isfinite(ham_within):
                        if ham_target_per_layer is None:
                            if ham_target is None and ham_use_initial_target:
                                if ham_init_epochs > 1 and epoch <= ham_init_epochs:
                                    ham_bs = x.shape[0]
                                    if ham_init_sum_per_layer is None:
                                        ham_init_sum_per_layer = [h.detach() * ham_bs for h in ham_per_layer]
                                    else:
                                        for idx, h in enumerate(ham_per_layer):
                                            ham_init_sum_per_layer[idx] += h.detach() * ham_bs
                                    ham_init_count += ham_bs
                                else:
                                    ham_target_per_layer = [h.detach() for h in ham_per_layer]
                            else:
                                if isinstance(ham_target, list):
                                    if len(ham_target) != len(ham_per_layer):
                                        raise ValueError("gate_hamming.target length must match number of layers.")
                                    ham_target_per_layer = [
                                        torch.tensor(float(v), device=device, dtype=dtype) for v in ham_target
                                    ]
                                else:
                                    target_val = float(ham_target) if ham_target is not None else float(ham_within)
                                    ham_target_per_layer = [
                                        torch.tensor(target_val, device=device, dtype=dtype) for _ in ham_per_layer
                                    ]
                        if ham_target_per_layer is not None and ham_per_layer:
                            hinge = [F.relu(t - h) for t, h in zip(ham_target_per_layer, ham_per_layer)]
                            ham_reg = torch.stack([h * h for h in hinge]).mean()
                            loss = loss + ham_lambda * ham_reg

                gate_cos_within = torch.tensor(float("nan"), device=device, dtype=dtype)
                gate_cos_between = torch.tensor(float("nan"), device=device, dtype=dtype)
                gate_cos_reg = torch.tensor(0.0, device=device, dtype=dtype)
                gate_cos_barrier = torch.tensor(0.0, device=device, dtype=dtype)
                if gate_cos_enabled and gate_cos_supported and (isinstance(train_module, SmoothGatedMLP) or isinstance(train_module, ReLUMLP)):
                    if gate_cos_min_per_class > 0:
                        if gate_cos_class_indices is None or gate_cos_rng is None:
                            raise RuntimeError("Gate cosine stratified batch requested but indices are unavailable.")
                        x_cos, y_cos = _sample_stratified_batch(
                            train_x,
                            train_y,
                            gate_cos_class_indices,
                            gate_cos_min_per_class,
                            gate_cos_batch_size,
                            gate_cos_rng,
                        )
                        if isinstance(train_module, SmoothGatedMLP):
                            _, gates_cos = train_module.forward_with_gates(x_cos, tau=train_module.tau)
                        else:
                            _, gates_cos = _relu_forward_with_ste_gates(train_module, x_cos, tau=gate_cos_tau)
                    else:
                        if gate_cos_max_samples is not None and x.shape[0] > int(gate_cos_max_samples):
                            cos_idx = torch.randperm(x.shape[0], device=x.device)[: int(gate_cos_max_samples)]
                            y_cos = y[cos_idx]
                            gates_cos = [g[cos_idx] for g in gates]
                        else:
                            y_cos = y
                            gates_cos = gates
                    gate_cos_within, gate_cos_between = _gate_cosine_within_between(
                        gates_cos, y_cos, eps=gate_cos_eps
                    )
                    if torch.isfinite(gate_cos_within):
                        gate_cos_reg = gate_cos_lambda * gate_cos_within
                        loss = loss + gate_cos_reg
                        if gate_cos_barrier_lambda > 0.0:
                            within_pos = F.relu(gate_cos_within)
                            gate_cos_barrier = gate_cos_barrier_lambda * (
                                torch.exp(gate_cos_barrier_beta * within_pos) - 1.0
                            )
                            loss = loss + gate_cos_barrier
                
                # Add nuclear norm regularization (compute on batch)
                if nuclear_cfg.enabled and current_nuclear_lambda > 0:
                    nuclear_loss, _ = nuclear_regularizer.compute_loss(x, current_nuclear_lambda)
                    loss = loss + nuclear_loss
                else:
                    nuclear_loss = torch.tensor(0.0, device=device, dtype=dtype)
                
                # Add ODE bottleneck regularization (-log β)
                if ode_bn_cfg.enabled and current_ode_bn_lambda > 0:
                    ode_bn_loss, _ = ode_bn_regularizer.compute_loss(x, current_ode_bn_lambda)
                    loss = loss + ode_bn_loss
                else:
                    ode_bn_loss = torch.tensor(0.0, device=device, dtype=dtype)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()

            bs = x.shape[0]
            total_loss += loss.item() * bs
            total_ce_loss += ce_loss.item() * bs
            total_nuclear_loss += nuclear_loss.item() * bs if isinstance(nuclear_loss, torch.Tensor) else 0.0
            total_ode_bn_loss += ode_bn_loss.item() * bs if isinstance(ode_bn_loss, torch.Tensor) else 0.0
            total_acc += _accuracy(logits, y) * bs
            if ham_enabled and ham_supported and (isinstance(train_module, SmoothGatedMLP) or isinstance(train_module, ReLUMLP)):
                if torch.isfinite(ham_reg) and torch.isfinite(ham_within):
                    epoch_ham_reg_loss += ham_reg.item() * bs
                    epoch_ham_within += ham_within.item() * bs
                    ham_count += bs
            if gate_cos_enabled and gate_cos_supported and (isinstance(train_module, SmoothGatedMLP) or isinstance(train_module, ReLUMLP)):
                if torch.isfinite(gate_cos_within):
                    epoch_gate_cos_within += gate_cos_within.item() * bs
                    gate_cos_within_count += bs
                if torch.isfinite(gate_cos_between):
                    epoch_gate_cos_between += gate_cos_between.item() * bs
                    gate_cos_between_count += bs
                if torch.isfinite(gate_cos_reg):
                    epoch_gate_cos_reg_loss += gate_cos_reg.item() * bs
                    gate_cos_reg_count += bs
                if torch.isfinite(gate_cos_barrier):
                    epoch_gate_cos_barrier_loss += gate_cos_barrier.item() * bs
                    gate_cos_barrier_count += bs
            n += bs
            global_step += 1
            
            # Check if we've reached total_steps
            if total_steps is not None and global_step >= total_steps:
                break

        train_loss = total_loss / max(1, n)
        epoch_nuclear_loss = total_nuclear_loss / max(1, n)
        epoch_ode_bn_loss = total_ode_bn_loss / max(1, n)
        train_acc = total_acc / max(1, n)
        if ham_enabled and ham_supported and ham_count > 0:
            epoch_ham_reg_loss = epoch_ham_reg_loss / max(1, ham_count)
            epoch_ham_within = epoch_ham_within / max(1, ham_count)
        else:
            epoch_ham_reg_loss = float("nan")
            epoch_ham_within = float("nan")
        if gate_cos_enabled and gate_cos_supported and gate_cos_within_count > 0:
            epoch_gate_cos_within = epoch_gate_cos_within / max(1, gate_cos_within_count)
        else:
            epoch_gate_cos_within = float("nan")
        if gate_cos_enabled and gate_cos_supported and gate_cos_between_count > 0:
            epoch_gate_cos_between = epoch_gate_cos_between / max(1, gate_cos_between_count)
        else:
            epoch_gate_cos_between = float("nan")
        if gate_cos_enabled and gate_cos_supported and gate_cos_reg_count > 0:
            epoch_gate_cos_reg_loss = epoch_gate_cos_reg_loss / max(1, gate_cos_reg_count)
        else:
            epoch_gate_cos_reg_loss = float("nan")
        if gate_cos_enabled and gate_cos_supported and gate_cos_barrier_count > 0:
            epoch_gate_cos_barrier_loss = epoch_gate_cos_barrier_loss / max(1, gate_cos_barrier_count)
        else:
            epoch_gate_cos_barrier_loss = float("nan")

        if (
            ham_enabled
            and ham_supported
            and ham_target_per_layer is None
            and ham_target is None
            and ham_use_initial_target
            and ham_init_epochs > 1
            and epoch == ham_init_epochs
            and ham_init_sum_per_layer is not None
            and ham_init_count > 0
        ):
            ham_target_per_layer = [
                (s / ham_init_count + ham_init_offset).detach() for s in ham_init_sum_per_layer
            ]
            print(
                f"[Regularization] Gate Hamming target set from first {ham_init_epochs} epochs + {ham_init_offset:g}."
            )

        # Full evaluation on train/test sets at metrics epochs
        is_metrics_epoch = metrics_enabled and (epoch % every_epochs == 0 or epoch == 1)
        if is_metrics_epoch:
            # Full dataset evaluation
            train_stats = evaluate(model, train_eval_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            train_loss = train_stats["loss"]
            train_acc = train_stats["acc"]
            test_stats = evaluate(model, test_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            test_loss = test_stats["loss"]
            test_acc = test_stats["acc"]
        else:
            # Quick test eval (still full test set, but skip train eval)
            test_stats = evaluate(model, test_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            test_loss = test_stats["loss"]
            test_acc = test_stats["acc"]

        test_acc_scrambled = float("nan")
        if is_metrics_epoch:
            with torch.no_grad():
                _, gates_test, _, _ = model_for_metrics.forward_with_aux(test_x)
                scrambled_gates = scramble_gates_row_permute(gates_test, test_y)
                logits_scrambled = _forward_with_gates(model_for_metrics, test_x, scrambled_gates)
                test_acc_scrambled = _accuracy(logits_scrambled, test_y)

        last_epoch = epoch
        last_test_acc = float(test_acc)
        if save_model:
            for threshold in save_model_accuracy_thresholds:
                if threshold not in saved_accuracy_thresholds and test_acc >= threshold:
                    _save_checkpoint(checkpoints_dir, f"test_acc_{threshold:g}", epoch_idx=epoch, test_acc=test_acc)
                    saved_accuracy_thresholds.add(threshold)
        if analysis_enabled and analysis_checkpoints_dir is not None and epoch in analysis_epochs:
            _save_checkpoint(analysis_checkpoints_dir, f"epoch_{epoch}", epoch_idx=epoch, test_acc=test_acc)

        ablation_train_acc = float("nan")
        ablation_test_acc = float("nan")
        ablation_weights_train_acc = float("nan")
        ablation_weights_test_acc = float("nan")
        ablation_gates_train_acc = float("nan")
        ablation_gates_test_acc = float("nan")
        if ablation_enabled and ablation_epochs > 0 and (epoch % ablation_every == 0 or epoch == 1):
            base_snapshot = copy.deepcopy(_ablation_base(model_for_metrics)).to(device).to(dtype=dtype)

            def _run_single_ablation(mode: str) -> Tuple[float, float]:
                if model_type == "smooth_gated_mlp":
                    ablation_model = copy.deepcopy(base_snapshot)
                    fast_params, gate_params = ablation_model.get_parameter_groups()
                    if mode == "weights_only":
                        _set_requires_grad(gate_params, False)
                        _set_requires_grad(fast_params, True)
                        ablation_params = fast_params
                    else:
                        _set_requires_grad(fast_params, False)
                        _set_requires_grad(gate_params, True)
                        ablation_params = gate_params
                else:
                    if mode == "weights_only":
                        _set_requires_grad(list(base_snapshot.parameters()), True)
                        gate_model = copy.deepcopy(base_snapshot)
                        ablation_model = FrozenGateWrapper(base_snapshot, gate_model).to(device).to(dtype=dtype)
                    else:
                        _set_requires_grad(list(base_snapshot.parameters()), False)
                        ablation_model = TrainableGateSTEWrapper(base_snapshot).to(device).to(dtype=dtype)
                    ablation_params = _trainable_params(ablation_model)

                if ablation_opt_name == "adamw":
                    ablation_opt = torch.optim.AdamW(
                        ablation_params, lr=ablation_lr, weight_decay=ablation_weight_decay
                    )
                elif ablation_opt_name == "sgd":
                    ablation_momentum = float(ablation_cfg.get("momentum", tr_cfg.get("momentum", 0.9)))
                    ablation_opt = torch.optim.SGD(
                        ablation_params,
                        lr=ablation_lr,
                        momentum=ablation_momentum,
                        weight_decay=ablation_weight_decay,
                    )
                else:
                    raise ValueError(f"Unknown gate_ablation optimizer: {ablation_opt_name}")

                _run_ablation_training(
                    ablation_model,
                    ablation_opt,
                    train_x,
                    train_y,
                    loss_fn,
                    num_classes,
                    ablation_epochs,
                    ablation_batch_size,
                    dtype,
                )
                ablation_train_stats = evaluate(
                    ablation_model, train_eval_loader, device, loss_fn=loss_fn, num_classes=num_classes
                )
                ablation_test_stats = evaluate(
                    ablation_model, test_loader, device, loss_fn=loss_fn, num_classes=num_classes
                )
                return ablation_train_stats["acc"], ablation_test_stats["acc"]

            if ablation_mode in {"weights_only", "both"}:
                ablation_weights_train_acc, ablation_weights_test_acc = _run_single_ablation("weights_only")
            if ablation_mode in {"gates_only", "both"}:
                ablation_gates_train_acc, ablation_gates_test_acc = _run_single_ablation("gates_only")
            if ablation_mode == "both":
                ablation_train_acc = float("nan")
                ablation_test_acc = float("nan")
            elif ablation_mode == "weights_only":
                ablation_train_acc = ablation_weights_train_acc
                ablation_test_acc = ablation_weights_test_acc
            else:
                ablation_train_acc = ablation_gates_train_acc
                ablation_test_acc = ablation_gates_test_acc

        # Break if we've reached total_steps
        if total_steps is not None and global_step >= total_steps:
            break

        gate_cos_gap = float("nan")
        if np.isfinite(epoch_gate_cos_within) and np.isfinite(epoch_gate_cos_between):
            gate_cos_gap = float(epoch_gate_cos_between - epoch_gate_cos_within)

        row: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
            "test_acc_scrambled": float(test_acc_scrambled),
            "ablation_train_acc": float(ablation_train_acc),
            "ablation_test_acc": float(ablation_test_acc),
            "ablation_weights_train_acc": float(ablation_weights_train_acc),
            "ablation_weights_test_acc": float(ablation_weights_test_acc),
            "ablation_gates_train_acc": float(ablation_gates_train_acc),
            "ablation_gates_test_acc": float(ablation_gates_test_acc),
            "nuclear_norm_loss": float(epoch_nuclear_loss),
            "nuclear_lambda": float(current_nuclear_lambda),
            "ode_bottleneck_loss": float(epoch_ode_bn_loss),
            "ode_bottleneck_lambda": float(current_ode_bn_lambda),
            "ham_within": float(epoch_ham_within),
            "ham_reg_loss": float(epoch_ham_reg_loss),
            "ham_lambda": float(ham_lambda if ham_enabled else float("nan")),
            "gate_cos_sim_within": float(epoch_gate_cos_within),
            "gate_cos_sim_between": float(epoch_gate_cos_between),
            "gate_cos_sim_gap": float(gate_cos_gap),
            "gate_cos_reg_loss": float(epoch_gate_cos_reg_loss),
            "gate_cos_barrier_loss": float(epoch_gate_cos_barrier_loss),
            "gate_cos_lambda": float(gate_cos_lambda if gate_cos_enabled else float("nan")),
            "gate_cos_barrier_lambda": float(gate_cos_barrier_lambda if gate_cos_enabled else float("nan")),
        }

        if is_metrics_epoch:
            model_for_metrics.eval()

            # ===== SHARED FORWARD PASS for X_kernel =====
            # Both full and gate-only kernels share the same gates, only differ in input inclusion
            # Ensure X_kernel is in the correct dtype
            if X_kernel.dtype != dtype:
                X_kernel = X_kernel.to(dtype=dtype)
            out = compute_path_kernel_matrix(model_for_metrics, X_kernel, kernel_cfg)
            gates_kernel = out["gates"]
            hidden_kernel = out["hidden"]

            # ===== MF CLOSURE DIAGNOSTIC (unnormalized per-layer kernels) =====
            raw_layer_kernels = compute_gram(gates_kernel, eps=1e-12, normalize=False)
            if mf_kw_layers_over_time is None:
                mf_kw_layers_over_time = [[] for _ in range(len(raw_layer_kernels))]
                mf_beta_layers_over_time = [[] for _ in range(len(raw_layer_kernels))]
            mf_epochs_over_time.append(epoch)
            for layer_idx, K_l in enumerate(raw_layer_kernels):
                Kw_val = _within_class_offdiag_mean(K_l, y_kernel)
                C_l = compute_context_kernel(raw_layer_kernels, layer_idx)
                beta_val = _within_class_offdiag_mean(C_l, y_kernel)
                mf_kw_layers_over_time[layer_idx].append(Kw_val)
                mf_beta_layers_over_time[layer_idx].append(beta_val)
            
            # ===== FULL PATH KERNEL (with input) =====
            K_full = out["K_norm"] if kernel_cfg.normalize else out["K"]
            # Center kernel before rank computation for better spectral summary
            K_full_centered = center_kernel(K_full)
            rank_m = kernel_rank_metrics(K_full_centered, rank_cfg)
            row["path_rank"] = rank_m["rank"]
            row["path_effective_rank"] = rank_m["effective_rank"]

            if path_spec_enabled:
                K_np = K_full_centered.detach().cpu().float().numpy()
                eigvals = np.linalg.eigvalsh(K_np)
                eigvals = np.sort(eigvals)[::-1]
                eigvals = np.clip(eigvals, 1e-12, None)
                path_eig_spectra[epoch] = np.log10(eigvals)

            # Full path kernel velocity
            if prev_K_for_velocity is None:
                row["V_cka"] = float("nan")
                row["V_fro"] = float("nan")
            else:
                vel_m = kernel_velocity_metrics(prev_K_for_velocity, K_full, vel_cfg)
                row["V_cka"] = vel_m["V_cka"]
                row["V_fro"] = vel_m["V_fro"]
            prev_K_for_velocity = K_full.detach().clone()

            # Full path kernel stability
            # Ensure probes are in correct dtype
            X_probe_train_stab = X_probe_train.to(dtype=dtype)
            X_probe_test_stab = X_probe_test.to(dtype=dtype)
            X_probe_rand_stab = X_probe_rand.to(dtype=dtype)
            if dataset_type == "mnist":
                # For MNIST, use Gaussian noise stability only (no discrete neighbors)
                S_train = path_stability_gaussian(model_for_metrics, X_probe_train_stab, kernel_cfg, rand_noise_sigma, rand_noise_samples)
                S_test = path_stability_gaussian(model_for_metrics, X_probe_test_stab, kernel_cfg, rand_noise_sigma, rand_noise_samples)
                S_rand = path_stability_gaussian(model_for_metrics, X_probe_rand_stab, kernel_cfg, rand_noise_sigma, rand_noise_samples)
            else:
                # For modular addition, use discrete neighbors
                S_train = path_stability(model_for_metrics, X_probe_train_stab, spec.p, kernel_cfg, stab_cfg)
                S_test = path_stability(model_for_metrics, X_probe_test_stab, spec.p, kernel_cfg, stab_cfg)
                S_rand = path_stability_gaussian(model_for_metrics, X_probe_rand_stab, kernel_cfg, rand_noise_sigma, rand_noise_samples)
            row["S_train"] = float(S_train)
            row["S_test"] = float(S_test)
            row["S_rand"] = float(S_rand)
            row["S_gap"] = float(S_train - S_test)

            # ===== GATE-ONLY KERNEL (no input, reuse gates from shared forward pass) =====
            # Compute gate-only kernel without a new forward pass
            K_gate = torch.ones((X_kernel.shape[0], X_kernel.shape[0]), device=X_kernel.device, dtype=dtype)
            for g in gates_kernel:
                K_gate = K_gate * (g @ g.T)
            if gate_kernel_cfg.normalize:
                diag_gate = torch.diag(K_gate)
                denom_gate = torch.sqrt(torch.clamp(diag_gate, min=gate_kernel_cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_gate, min=gate_kernel_cfg.eps)).unsqueeze(0)
                K_gate = K_gate / torch.clamp(denom_gate, min=gate_kernel_cfg.eps)
            # Center kernel before rank computation
            K_gate_centered = center_kernel(K_gate)
            gate_rank_m = kernel_rank_metrics(K_gate_centered, rank_cfg)
            row["gate_rank"] = gate_rank_m["rank"]
            row["gate_effective_rank"] = gate_rank_m["effective_rank"]

            if kernel_viz_enabled and kernel_snapshot_every:
                if epoch == 1 or epoch == epochs or epoch % kernel_snapshot_every == 0:
                    K_path_viz = K_full
                    if kernel_viz_gate_mode == "cosine":
                        gate_flat = torch.cat([g.flatten(start_dim=1) for g in gates_kernel], dim=1)
                        K_gate_viz = _cosine_kernel_from_vectors(gate_flat, gate_kernel_cfg.eps)
                    else:
                        K_gate_viz = K_gate
                    kernel_snapshots_path[epoch] = K_path_viz.detach().cpu().float().numpy()
                    kernel_snapshots_gate[epoch] = K_gate_viz.detach().cpu().float().numpy()
            if full_kernel_enabled and X_full is not None and (epoch == 1 or epoch == epochs):
                out_full = compute_path_kernel_matrix(model_for_metrics, X_full, kernel_cfg)
                K_full_all = out_full["K_norm"] if kernel_cfg.normalize else out_full["K"]
                full_kernel_snapshots[epoch] = K_full_all.detach().cpu().float().numpy()
            if hamming_enabled and (epoch == 1 or epoch == epochs):
                gate_flat = torch.cat([g.flatten(start_dim=1) for g in gates_kernel], dim=1)
                gate_bits = (gate_flat > 0.5).detach().cpu().numpy()
                hamming_snapshots[epoch] = _hamming_distance_matrix(gate_bits)

            # Gate-only velocity
            if prev_Kg_for_velocity is None:
                row["G_V_cka"] = float("nan")
                row["G_V_fro"] = float("nan")
            else:
                g_vel_m = kernel_velocity_metrics(prev_Kg_for_velocity, K_gate, vel_cfg)
                row["G_V_cka"] = g_vel_m["V_cka"]
                row["G_V_fro"] = g_vel_m["V_fro"]
            prev_Kg_for_velocity = K_gate.detach().clone()

            # ===== CIRCULANT GATE KERNEL (modular addition sums) =====
            if dataset_type != "mnist" and sum_inputs is not None:
                sum_inputs_eval = sum_inputs.to(dtype=dtype)
                _, gates_sum, _, _ = model_for_metrics.forward_with_aux(sum_inputs_eval)
                gate_flat_sum = torch.cat([g.flatten(start_dim=1) for g in gates_sum], dim=1)
                K_sum = gate_flat_sum @ gate_flat_sum.T
                row["gate_circulant_error"] = circulant_error(K_sum)
                row["gate_toeplitz_error"] = toeplitz_error(K_sum)
                K_sum_centered = center_kernel(K_sum)
                sum_rank_m = kernel_rank_metrics(K_sum_centered, rank_cfg)
                row["gate_sum_effective_rank"] = sum_rank_m["effective_rank"]

                if epoch in [1, epochs]:
                    K_sum_np = K_sum.detach().cpu().numpy()
                    plot_gate_kernel_views(K_sum_np, plots_dir / "gate_kernel_circulant", f"epoch{epoch:04d}")
            else:
                row["gate_circulant_error"] = float("nan")
                row["gate_toeplitz_error"] = float("nan")
                row["gate_sum_effective_rank"] = float("nan")

            # Gate-only stability
            if dataset_type == "mnist":
                # For MNIST, use Gaussian noise stability only
                # Ensure probes are in correct dtype
                X_probe_train_gate = X_probe_train.to(dtype=dtype)
                X_probe_test_gate = X_probe_test.to(dtype=dtype)
                G_S_train = path_stability_gaussian(model_for_metrics, X_probe_train_gate, gate_kernel_cfg, rand_noise_sigma, rand_noise_samples)
                G_S_test = path_stability_gaussian(model_for_metrics, X_probe_test_gate, gate_kernel_cfg, rand_noise_sigma, rand_noise_samples)
                row["G_S_train"] = float(G_S_train)
                row["G_S_test"] = float(G_S_test)
                row["G_S_gap"] = float(G_S_train - G_S_test)
                
                # For MNIST, use Gaussian noise for geometric stability
                # Generate neighbors by adding Gaussian noise (ensure correct dtype)
                noise_train = torch.randn_like(X_probe_train_gate, dtype=dtype) * rand_noise_sigma
                X_train_neighbors = (X_probe_train_gate + noise_train).to(dtype=dtype)
                noise_test = torch.randn_like(X_probe_test_gate, dtype=dtype) * rand_noise_sigma
                X_test_neighbors = (X_probe_test_gate + noise_test).to(dtype=dtype)
                
                G_S_geo_train, _ = compute_geometric_gate_stability(
                    model_for_metrics, X_probe_train_gate, X_train_neighbors, return_per_layer=False
                )
                row["G_S_geo_train"] = float(G_S_geo_train.mean().item())
                
                G_S_geo_test, _ = compute_geometric_gate_stability(
                    model_for_metrics, X_probe_test_gate, X_test_neighbors, return_per_layer=False
                )
                row["G_S_geo_test"] = float(G_S_geo_test.mean().item())
                row["G_S_geo_gap"] = row["G_S_geo_train"] - row["G_S_geo_test"]
                
                # Positive vs negative pairs
                N_train = X_probe_train_gate.shape[0]
                N_test = X_probe_test_gate.shape[0]
                
                perm_train = torch.randperm(N_train, device=device)
                X_train_neg1 = X_probe_train_gate.to(dtype=dtype)
                X_train_neg2 = X_probe_train_gate[perm_train].to(dtype=dtype)
                
                perm_test = torch.randperm(N_test, device=device)
                X_test_neg1 = X_probe_test_gate.to(dtype=dtype)
                X_test_neg2 = X_probe_test_gate[perm_test].to(dtype=dtype)
                
                stab_gap_train = compute_stability_gap(
                    model_for_metrics, X_probe_train_gate, X_train_neighbors, X_train_neg1, X_train_neg2
                )
                stab_gap_test = compute_stability_gap(
                    model_for_metrics, X_probe_test_gate, X_test_neighbors, X_test_neg1, X_test_neg2
                )
                
                row["G_S_geo_pos_train"] = float(stab_gap_train["S_pos"].mean().item())
                row["G_S_geo_neg_train"] = float(stab_gap_train["S_neg"].mean().item())
                row["G_S_geo_gap_train"] = float(stab_gap_train["gap"].mean().item())
                
                row["G_S_geo_pos_test"] = float(stab_gap_test["S_pos"].mean().item())
                row["G_S_geo_neg_test"] = float(stab_gap_test["S_neg"].mean().item())
                row["G_S_geo_gap_test"] = float(stab_gap_test["gap"].mean().item())
            else:
                # For modular addition, use discrete neighbors
                # Ensure probes are in correct dtype
                X_probe_train_mod = X_probe_train.to(dtype=dtype)
                X_probe_test_mod = X_probe_test.to(dtype=dtype)
                G_S_train = path_stability(model_for_metrics, X_probe_train_mod, spec.p, gate_kernel_cfg, stab_cfg)
                G_S_test = path_stability(model_for_metrics, X_probe_test_mod, spec.p, gate_kernel_cfg, stab_cfg)
                row["G_S_train"] = float(G_S_train)
                row["G_S_test"] = float(G_S_test)
                row["G_S_gap"] = float(G_S_train - G_S_test)
                
                # Geometric mean stability (depth-normalized) using discrete neighbors
                from src.metrics.stability import _generate_discrete_neighbors, _onehot_to_ab, _ab_to_onehot
                
                # Train set: positive pairs (same sample, different neighbor)
                ab_train = _onehot_to_ab(X_probe_train_mod, spec.p)  # (N, 2)
                neighbors_train = _generate_discrete_neighbors(ab_train, spec.p, [1])  # (N, 1, 2)
                X_train_neighbors = _ab_to_onehot(neighbors_train[:, 0, :], spec.p).to(device).to(dtype=dtype)  # (N, 2p)
                
                G_S_geo_train, _ = compute_geometric_gate_stability(
                    model_for_metrics, X_probe_train_mod, X_train_neighbors, return_per_layer=False
                )
                row["G_S_geo_train"] = float(G_S_geo_train.mean().item())
                
                # Test set: positive pairs
                ab_test = _onehot_to_ab(X_probe_test_mod, spec.p)
                neighbors_test = _generate_discrete_neighbors(ab_test, spec.p, [1])
                X_test_neighbors = _ab_to_onehot(neighbors_test[:, 0, :], spec.p).to(device).to(dtype=dtype)
                
                G_S_geo_test, _ = compute_geometric_gate_stability(
                    model_for_metrics, X_probe_test_mod, X_test_neighbors, return_per_layer=False
                )
                row["G_S_geo_test"] = float(G_S_geo_test.mean().item())
                row["G_S_geo_gap"] = row["G_S_geo_train"] - row["G_S_geo_test"]
                
                # Positive vs negative pairs for gap computation
                N_train = X_probe_train_mod.shape[0]
                N_test = X_probe_test_mod.shape[0]
                
                perm_train = torch.randperm(N_train, device=device)
                X_train_neg1 = X_probe_train_mod.to(dtype=dtype)
                X_train_neg2 = X_probe_train_mod[perm_train].to(dtype=dtype)
                
                perm_test = torch.randperm(N_test, device=device)
                X_test_neg1 = X_probe_test_mod.to(dtype=dtype)
                X_test_neg2 = X_probe_test_mod[perm_test].to(dtype=dtype)
                
                stab_gap_train = compute_stability_gap(
                    model_for_metrics, X_probe_train_mod, X_train_neighbors, X_train_neg1, X_train_neg2
                )
                stab_gap_test = compute_stability_gap(
                    model_for_metrics, X_probe_test_mod, X_test_neighbors, X_test_neg1, X_test_neg2
                )
                
                row["G_S_geo_pos_train"] = float(stab_gap_train["S_pos"].mean().item())
                row["G_S_geo_neg_train"] = float(stab_gap_train["S_neg"].mean().item())
                row["G_S_geo_gap_train"] = float(stab_gap_train["gap"].mean().item())
                
                row["G_S_geo_pos_test"] = float(stab_gap_test["S_pos"].mean().item())
                row["G_S_geo_neg_test"] = float(stab_gap_test["S_neg"].mean().item())
                row["G_S_geo_gap_test"] = float(stab_gap_test["gap"].mean().item())

            # ===== HIDDEN GRAM (centered activations) =====
            H = out["hidden"]
            H_centered = H - H.mean(dim=0, keepdim=True)  # Center activations
            G = H_centered @ H_centered.T
            hidden_rank_m = kernel_rank_metrics(G, rank_cfg)
            row["hidden_rank"] = hidden_rank_m["rank"]
            row["hidden_effective_rank"] = hidden_rank_m["effective_rank"]

            # Hidden Gram velocity
            if prev_G_for_velocity is None:
                row["H_V_cka"] = float("nan")
                row["H_V_fro"] = float("nan")
            else:
                h_vel_m = kernel_velocity_metrics(prev_G_for_velocity, G, vel_cfg)
                row["H_V_cka"] = h_vel_m["V_cka"]
                row["H_V_fro"] = h_vel_m["V_fro"]
            prev_G_for_velocity = G.detach().clone()

            # ===== SHARED FORWARD PASSES for train/test probes =====
            # Single forward pass for X_probe_train (used for KTA + mobility)
            # Ensure probes are in the correct dtype
            X_probe_train = X_probe_train.to(dtype=dtype)
            X_probe_test = X_probe_test.to(dtype=dtype)
            _, gates_train, hidden_train, preacts_train = model_for_metrics.forward_with_aux(X_probe_train)
            # Single forward pass for X_probe_test (used for KTA)
            _, gates_test, hidden_test, _ = model_for_metrics.forward_with_aux(X_probe_test)

            # ===== WITHIN-CLASS GRADIENT COSINE =====
            if grad_cos_enabled:
                grad_cos = _within_class_grad_cosine(
                    model_for_metrics,
                    X_probe_train,
                    y_probe_train,
                    loss_fn,
                    num_classes,
                    grad_cos_max_samples,
                    grad_cos_seed + epoch,
                )
                row["grad_within_class_cos"] = float(grad_cos)
            else:
                row["grad_within_class_cos"] = float("nan")

            if model_type == "smooth_gated_mlp":
                gate_flat = torch.cat([g.flatten(start_dim=1) for g in gates_train], dim=1)
                gate_dist = compute_gate_distance_metrics(gate_flat, y_probe_train)
                row.update(gate_dist)
                row["gate_within_class_hamming"] = gate_dist["gate_mse_within"]
                row["gate_between_class_hamming"] = gate_dist["gate_mse_between"]
                row["gate_hamming_gap"] = gate_dist["gate_mse_gap"]

            # ===== KERNEL TARGET ALIGNMENT =====
            # Gate kernel KTA on train set (compute kernel from cached gates)
            K_gate_train = torch.ones((X_probe_train.shape[0], X_probe_train.shape[0]), device=X_probe_train.device, dtype=dtype)
            for g in gates_train:
                K_gate_train = K_gate_train * (g @ g.T)
            if gate_kernel_cfg.normalize:
                diag_tr = torch.diag(K_gate_train)
                denom_tr = torch.sqrt(torch.clamp(diag_tr, min=gate_kernel_cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_tr, min=gate_kernel_cfg.eps)).unsqueeze(0)
                K_gate_train = K_gate_train / torch.clamp(denom_tr, min=gate_kernel_cfg.eps)
            row["G_KTA_train"] = kernel_target_alignment(K_gate_train, y_probe_train)

            # Gate kernel KTA on test set (compute kernel from cached gates)
            K_gate_test = torch.ones((X_probe_test.shape[0], X_probe_test.shape[0]), device=X_probe_test.device, dtype=dtype)
            for g in gates_test:
                K_gate_test = K_gate_test * (g @ g.T)
            if gate_kernel_cfg.normalize:
                diag_te = torch.diag(K_gate_test)
                denom_te = torch.sqrt(torch.clamp(diag_te, min=gate_kernel_cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_te, min=gate_kernel_cfg.eps)).unsqueeze(0)
                K_gate_test = K_gate_test / torch.clamp(denom_te, min=gate_kernel_cfg.eps)
            row["G_KTA_test"] = kernel_target_alignment(K_gate_test, y_probe_test)

            # Hidden Gram KTA on train set (use cached hidden)
            H_train_centered = hidden_train - hidden_train.mean(dim=0, keepdim=True)
            G_train = H_train_centered @ H_train_centered.T
            # Normalize for KTA
            G_train_diag = torch.diag(G_train)
            G_train_denom = torch.sqrt(torch.clamp(G_train_diag, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(G_train_diag, min=1e-12)).unsqueeze(0)
            G_train_norm = G_train / torch.clamp(G_train_denom, min=1e-12)
            row["H_KTA_train"] = kernel_target_alignment(G_train_norm, y_probe_train)

            # Hidden Gram KTA on test set (use cached hidden)
            H_test_centered = hidden_test - hidden_test.mean(dim=0, keepdim=True)
            G_test = H_test_centered @ H_test_centered.T
            # Normalize for KTA
            G_test_diag = torch.diag(G_test)
            G_test_denom = torch.sqrt(torch.clamp(G_test_diag, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(G_test_diag, min=1e-12)).unsqueeze(0)
            G_test_norm = G_test / torch.clamp(G_test_denom, min=1e-12)
            row["H_KTA_test"] = kernel_target_alignment(G_test_norm, y_probe_test)

            # ===== PATH ALIGNMENT VELOCITY (PAV) & RANK BUDGET ALLOCATION (RBA) =====
            # Compute path kernel KTA on train and test sets
            K_path_train = torch.ones((X_probe_train.shape[0], X_probe_train.shape[0]), device=device, dtype=dtype)
            for g in gates_train:
                K_path_train = K_path_train * (g @ g.T)
            # Include input component: multiply by X @ X.T (normalized)
            X_train_flat = X_probe_train.reshape(X_probe_train.shape[0], -1).to(dtype=dtype)
            input_kernel_train = X_train_flat @ X_train_flat.T
            K_path_train = K_path_train * input_kernel_train
            # Normalize
            diag_pt = torch.diag(K_path_train)
            denom_pt = torch.sqrt(torch.clamp(diag_pt, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_pt, min=1e-12)).unsqueeze(0)
            K_path_train = K_path_train / torch.clamp(denom_pt, min=1e-12)
            
            K_path_test = torch.ones((X_probe_test.shape[0], X_probe_test.shape[0]), device=device, dtype=dtype)
            for g in gates_test:
                K_path_test = K_path_test * (g @ g.T)
            # Include input component
            X_test_flat = X_probe_test.reshape(X_probe_test.shape[0], -1).to(dtype=dtype)
            input_kernel_test = X_test_flat @ X_test_flat.T
            K_path_test = K_path_test * input_kernel_test
            # Normalize
            diag_pte = torch.diag(K_path_test)
            denom_pte = torch.sqrt(torch.clamp(diag_pte, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_pte, min=1e-12)).unsqueeze(0)
            K_path_test = K_path_test / torch.clamp(denom_pte, min=1e-12)
            
            # Current KTA values
            curr_kta_path_train = kernel_target_alignment(K_path_train, y_probe_train)
            curr_kta_gate_train = row["G_KTA_train"]
            curr_kta_path_test = kernel_target_alignment(K_path_test, y_probe_test)
            curr_kta_gate_test = row["G_KTA_test"]
            
            # Path Alignment Velocity
            if prev_kta_path_train is None:
                row["pav_path_train"] = float("nan")
                row["pav_gate_train"] = float("nan")
                row["pav_path_test"] = float("nan")
                row["pav_gate_test"] = float("nan")
            else:
                row["pav_path_train"] = compute_path_alignment_velocity(curr_kta_path_train, prev_kta_path_train)
                row["pav_gate_train"] = compute_path_alignment_velocity(curr_kta_gate_train, prev_kta_gate_train)
                row["pav_path_test"] = compute_path_alignment_velocity(curr_kta_path_test, prev_kta_path_test)
                row["pav_gate_test"] = compute_path_alignment_velocity(curr_kta_gate_test, prev_kta_gate_test)
            
            # Update previous KTA values
            prev_kta_path_train = curr_kta_path_train
            prev_kta_gate_train = curr_kta_gate_train
            prev_kta_path_test = curr_kta_path_test
            prev_kta_gate_test = curr_kta_gate_test
            
            # Rank Budget Allocation - TRAIN set
            rba_path_train = compute_rank_budget_allocation(K_path_train, y_probe_train)
            row["rba_path_train"] = rba_path_train["rank_budget_allocation"]
            row["rba_path_train_overlap"] = rba_path_train["top_eig_label_overlap"]
            row["rba_path_train_eff_rank"] = rba_path_train["effective_rank_in_label_subspace"]
            
            rba_gate_train = compute_rank_budget_allocation(K_gate_train, y_probe_train)
            row["rba_gate_train"] = rba_gate_train["rank_budget_allocation"]
            row["rba_gate_train_overlap"] = rba_gate_train["top_eig_label_overlap"]
            row["rba_gate_train_eff_rank"] = rba_gate_train["effective_rank_in_label_subspace"]
            
            # Rank Budget Allocation - TEST set
            rba_path_test = compute_rank_budget_allocation(K_path_test, y_probe_test)
            row["rba_path_test"] = rba_path_test["rank_budget_allocation"]
            row["rba_path_test_overlap"] = rba_path_test["top_eig_label_overlap"]
            row["rba_path_test_eff_rank"] = rba_path_test["effective_rank_in_label_subspace"]
            
            rba_gate_test = compute_rank_budget_allocation(K_gate_test, y_probe_test)
            row["rba_gate_test"] = rba_gate_test["rank_budget_allocation"]
            row["rba_gate_test_overlap"] = rba_gate_test["top_eig_label_overlap"]
            row["rba_gate_test_eff_rank"] = rba_gate_test["effective_rank_in_label_subspace"]

            # ===== GATE MOBILITY =====
            # Use preactivations from cached train probe forward pass
            if model_type == "smooth_gated_mlp":
                mobility_metrics = compute_gate_mobility_smooth(model_for_metrics, opt, preacts_train)
            else:
                mobility_metrics = compute_gate_mobility(model_for_metrics, opt, preacts_train)
            row.update(mobility_metrics)

            # ===== ODE METRICS (Deep Path Kernel ODE) =====
            # Use gates from kernel probe set for ODE metrics (from shared forward pass)
            curr_gates = gates_kernel
            if prev_gates_for_ode is None:
                # First epoch: no previous gates, set ODE metrics to NaN
                row["ode_mobility_mean"] = float("nan")
                row["ode_mobility_max"] = float("nan")
                row["ode_bottleneck"] = float("nan")
                row["ode_bottleneck_cent"] = float("nan")
                row["ode_bottleneck_off"] = float("nan")
                row["ode_bottleneck_norm"] = float("nan")
                row["ode_r_PR_min"] = float("nan")
                row["ode_r_PR_min_norm"] = float("nan")
                row["ode_E_min"] = float("nan")
                row["ode_remainder"] = float("nan")
                row["ode_coherence"] = float("nan")
                row["ode_coherence_corr"] = float("nan")
                row["ode_delta_norm"] = float("nan")
                row["ode_second_order_frac"] = float("nan")
                for i in range(mlp_cfg.depth):
                    row[f"ode_mobility_{i}"] = float("nan")
                    row[f"ode_context_norm_{i}"] = float("nan")
                    row[f"ode_context_norm_cent_{i}"] = float("nan")
                    row[f"ode_context_norm_off_{i}"] = float("nan")
                    row[f"ode_context_energy_{i}"] = float("nan")
                    row[f"ode_context_concentration_{i}"] = float("nan")
                    row[f"ode_bottleneck_norm_{i}"] = float("nan")
                    row[f"ode_contribution_{i}"] = float("nan")
            else:
                ode_metrics = compute_ode_metrics(prev_gates_for_ode, curr_gates)
                row.update(ode_metrics)
            # Store current gates for next epoch
            prev_gates_for_ode = [g.detach().clone() for g in curr_gates]

            if river_enabled and not np.isnan(row.get("ode_context_norm_0", float("nan"))):
                norms = []
                for i in range(mlp_cfg.depth):
                    norms.append(float(row.get(f"ode_context_norm_{i}", float("nan"))))
                context_norms_by_epoch[epoch] = norms
            
            # ===== HIGHER-ORDER METRICS (Exact Discrete Expansion) =====
            # Compute layer kernels from gates: K_l = G_l @ G_l^T (normalized)
            curr_layer_kernels = compute_gram(curr_gates, eps=1e-12, normalize=True)
            
            if prev_layer_kernels is None:
                # First epoch: no previous kernels, set HO metrics to NaN
                for field in ["ho_rho_1", "ho_rho_2", "ho_rho_higher",
                              "ho_mean_alignment", "ho_frac_neg_alignment",
                              "ho_kta_linear", "ho_kta_pairwise", "ho_kta_higher_order",
                              "ho_interaction_dominance", "ho_effective_num_pairs",
                              "ho_layer_contrib_entropy", "ho_layer_contrib_max", "ho_layer_contrib_max_idx"]:
                    row[field] = float("nan")
                for i in range(10):
                    row[f"ho_top_interaction_{i}_layers"] = float("nan")
                    row[f"ho_top_interaction_{i}_value"] = float("nan")
                for i in range(5):
                    row[f"ho_kta_top_pair_{i}"] = float("nan")
                    row[f"ho_kta_top_pair_{i}_layers"] = float("nan")
            else:
                # Compute higher-order decomposition metrics
                ho_metrics = compute_higher_order_metrics(prev_layer_kernels, curr_layer_kernels, eps=1e-12)
                ho_flat = flatten_higher_order_metrics(ho_metrics)
                row.update(ho_flat)
                
                # Store top interactions for time series plot
                ho_top_interactions_over_time.append(ho_metrics.top_interactions)
                ho_epochs.append(epoch)
                
                # Label relevance decomposition (KTA for each component)
                # Use combined train+test probe labels for KTA
                y_kernel_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
                label_kta = compute_label_relevance_decomposition(ho_metrics, y_kernel_combined, eps=1e-12)
                row["ho_kta_linear"] = label_kta["kta_linear"]
                row["ho_kta_pairwise"] = label_kta["kta_pairwise"]
                row["ho_kta_higher_order"] = label_kta["kta_higher_order"]
                
                # Per-pair KTA for top interacting pairs
                top_pair_kta = compute_top_pair_kta(ho_metrics, y_kernel_combined, eps=1e-12)
                for k, v in top_pair_kta.items():
                    if k.startswith("kta_top_pair_"):
                        row[f"ho_{k}"] = v
                
                # Plot heatmaps at designated epochs
                if epoch in heatmap_epochs:
                    heatmaps_dir.mkdir(parents=True, exist_ok=True)
                    M_np = ho_metrics.M_lm.cpu().numpy()
                    A_np = ho_metrics.A_lm.cpu().numpy()
                    
                    plot_interaction_heatmap(
                        M_np, epoch,
                        heatmaps_dir / f"interaction_matrix_epoch{epoch:04d}.png"
                    )
                    plot_alignment_heatmap(
                        A_np, epoch,
                        heatmaps_dir / f"alignment_matrix_epoch{epoch:04d}.png"
                    )
            
            # Store current layer kernels for next epoch
            prev_layer_kernels = [K.detach().clone() for K in curr_layer_kernels]

            # ===== GENERALIZATION PROXY =====
            # GenError ∝ (1 / AvgPathStability) * KernelRank  => KernelRank / Stability
            eps = 1e-12
            row["gen_error_proxy"] = float(row["path_rank"] / max(eps, row["S_train"]))

            # ===== GROKKING METRICS =====
            if grokking_enabled and (epoch % grokking_every == 0 or epoch == 1 or epoch == epochs):
                # 1. Topological Information Ratio (τ)
                # Use combined labels for KTA (consistent with higher-order metrics)
                y_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
                tau_metrics = compute_topological_info_ratio(K_gate, K_full, y_combined)
                row.update(tau_metrics)
                
                # 2. Shapley decomposition (swap/ablation)
                # Use train probe set for Shapley (most relevant for generalization analysis)
                # Ensure probes are in correct dtype
                X_probe_train_shap = X_probe_train.to(dtype=dtype)
                shap_metrics = compute_shapley_decomposition(
                    model_for_metrics, init_model_state, X_probe_train_shap, y_probe_train, device,
                    swap_mode=swap_mode, bn_mode=bn_mode,
                )
                row.update(shap_metrics)
                
                # 2b. Swap Sensitivity Index (derived from Shapley accuracies)
                swap_sens = compute_swap_sensitivity_index(
                    shap_metrics["shap_acc_tt"],
                    shap_metrics["shap_acc_t0"],
                    shap_metrics["shap_acc_0t"],
                    shap_metrics["shap_acc_00"],
                )
                row.update(swap_sens)
                
                # 3. Gate Readout Score (probe accuracy from gates)
                if compute_gate_readout:
                    X_probe_train_readout = X_probe_train.to(dtype=dtype)
                    X_probe_test_readout = X_probe_test.to(dtype=dtype)
                    readout_metrics = compute_gate_readout_score(
                        model_for_metrics, X_probe_train_readout, y_probe_train,
                        X_probe_test_readout, y_probe_test, device,
                    )
                    row.update(readout_metrics)
                
                # 4. Gate Separation (Hamming-based class separation)
                if compute_gate_sep:
                    X_probe_train_sep = X_probe_train.to(dtype=dtype)
                    X_probe_test_sep = X_probe_test.to(dtype=dtype)
                    X_combined = torch.cat([X_probe_train_sep, X_probe_test_sep], dim=0)
                    sep_metrics = compute_gate_separation(
                        model_for_metrics, X_combined, y_combined, device,
                    )
                    row.update(sep_metrics)
                
                # 5. Jacobian/Gate pattern kernel analysis (optional, expensive)
                if compute_jacobian:
                    X_probe_train_jac = X_probe_train.to(dtype=dtype)
                    jac_metrics = compute_jacobian_decomposition(
                        model_for_metrics, X_probe_train_jac, y_probe_train, device,
                        max_samples=jacobian_max_samples
                    )
                    row.update(jac_metrics)
                
                # Store checkpoint for swap matrix if this is a designated epoch
                if epoch in swap_matrix_epochs:
                    swap_checkpoint_states.append((epoch, capture_model_state(model_for_metrics)))

            # ===== MEMORIZATION VS GENERALIZATION METRICS =====
            # These are computed every metrics epoch (same as other kernel metrics)
            if True:  # Always compute if in metrics_epoch (can be made configurable later)
                # Use combined train+test probe set for memorization analysis
                X_combined = torch.cat([X_probe_train, X_probe_test], dim=0).to(dtype=dtype)
                y_combined = torch.cat([y_probe_train, y_probe_test], dim=0)

                # Compute gates for combined probe set
                gates_combined = compute_gates(model_for_metrics, X_combined)

                # Gate kernel memorization metrics
                try:
                    K_gate_mem = compute_Ktilde_top(gates_combined)
                    hat_gate = compute_hat_and_leverage(K_gate_mem, lambda_reg=1e-2, use_approximate=(K_gate_mem.shape[0] > 1000))
                    lev_summary_gate = compute_leverage_summary(hat_gate['leverage'])

                    row.update({
                        "mem_lev_gate_mean": lev_summary_gate["mean"],
                        "mem_lev_gate_std": lev_summary_gate["std"],
                        "mem_lev_gate_min": lev_summary_gate["min"],
                        "mem_lev_gate_max": lev_summary_gate["max"],
                        "mem_lev_gate_frac_0.9": lev_summary_gate["frac_above_0.9"],
                        "mem_lev_gate_frac_0.99": lev_summary_gate["frac_above_0.99"],
                        "mem_d_eff_gate": hat_gate["d_eff"],
                    })

                    # Dirichlet energy for gate kernel (guaranteed nonnegative)
                    dirichlet_gate = compute_dirichlet_energy(K_gate_mem, y_combined, classification=True, kNN=50)
                    row.update({
                        "dirichlet_gate_E": dirichlet_gate["E"],
                        "dirichlet_gate_E_norm": dirichlet_gate["E_norm"],
                    })
                except Exception as e:
                    # If computation fails, fill with NaN
                    for field in ["mem_lev_gate_mean", "mem_lev_gate_std", "mem_lev_gate_min", "mem_lev_gate_max",
                                  "mem_lev_gate_frac_0.9", "mem_lev_gate_frac_0.99", "mem_d_eff_gate",
                                  "dirichlet_gate_E", "dirichlet_gate_E_norm"]:
                        row[field] = float("nan")
                    print(f"Warning: Gate kernel memorization metrics failed: {e}")

                # Path kernel memorization metrics
                try:
                    K_path_mem = compute_Ktilde_path(X_combined, gates_combined)
                    hat_path = compute_hat_and_leverage(K_path_mem, lambda_reg=1e-2, use_approximate=(K_path_mem.shape[0] > 1000))
                    lev_summary_path = compute_leverage_summary(hat_path['leverage'])

                    row.update({
                        "mem_lev_path_mean": lev_summary_path["mean"],
                        "mem_lev_path_std": lev_summary_path["std"],
                        "mem_lev_path_min": lev_summary_path["min"],
                        "mem_lev_path_max": lev_summary_path["max"],
                        "mem_lev_path_frac_0.9": lev_summary_path["frac_above_0.9"],
                        "mem_lev_path_frac_0.99": lev_summary_path["frac_above_0.99"],
                        "mem_d_eff_path": hat_path["d_eff"],
                    })

                    # Dirichlet energy for path kernel - use topological kernel for proper graph interpretation
                    # (path kernel may have negative values which break Laplacian assumptions)
                    K_topo_for_dirichlet = compute_Ktilde_top(gates_combined)
                    dirichlet_path = compute_dirichlet_energy(K_topo_for_dirichlet, y_combined, classification=True, kNN=50)
                    row.update({
                        "dirichlet_path_E": dirichlet_path["E"],
                        "dirichlet_path_E_norm": dirichlet_path["E_norm"],
                    })
                except Exception as e:
                    # If computation fails, fill with NaN
                    for field in ["mem_lev_path_mean", "mem_lev_path_std", "mem_lev_path_min", "mem_lev_path_max",
                                  "mem_lev_path_frac_0.9", "mem_lev_path_frac_0.99", "mem_d_eff_path",
                                  "dirichlet_path_E", "dirichlet_path_E_norm"]:
                        row[field] = float("nan")
                    print(f"Warning: Path kernel memorization metrics failed: {e}")

        # Fill missing metric columns if metrics disabled early
        for k in fields:
            row.setdefault(k, float("nan"))

        logger.log(row)
        metrics_rows.append(row)

        # Also print a compact line
        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(
                f"[{run_id}] epoch={epoch:4d} "
                f"train_acc={train_acc:.3f} test_acc={test_acc:.3f} "
                f"S_train={row.get('S_train', float('nan')):.3f} "
                f"V_cka={row.get('V_cka', float('nan')):.4f} "
                f"rank={row.get('path_rank', float('nan')):.0f}"
            )

    logger.close()
    if save_model:
        _save_checkpoint(checkpoints_dir, "final", epoch_idx=last_epoch, test_acc=last_test_acc)
    if analysis_enabled and analysis_checkpoints_dir is not None:
        _save_checkpoint(analysis_checkpoints_dir, "final", epoch_idx=last_epoch, test_acc=last_test_acc)

    # Kernel visualizations (movie + PCA)
    if kernel_viz_enabled:
        final_test_acc = metrics_rows[-1].get("test_acc", float("nan")) if metrics_rows else float("nan")
        if kernel_viz_skip_if_nogrok and not np.isnan(final_test_acc) and (1.0 - final_test_acc) > 0.9:
            kernel_snapshots_path.clear()
            kernel_snapshots_gate.clear()
        else:
            available_epochs = sorted(kernel_snapshots_path.keys())
            selected_epochs = _select_kernel_viz_epochs(metrics_rows, available_epochs)
            y_kernel_np = y_kernel.detach().cpu().numpy() if y_kernel is not None else None
            color_labels = y_kernel_np if kernel_pca_color_mode == "label" else None

            if kernel_movie_enabled and len(selected_epochs) >= 4:
                movie_dir = plots_dir / "kernel_movie"
                movie_dir.mkdir(parents=True, exist_ok=True)
                K_path_final_centered = _center_kernel_np(kernel_snapshots_path[selected_epochs[-1]])
                order_path = _kernel_order_from_final(K_path_final_centered)
                _plot_kernel_movie(
                    {k: _center_kernel_np(v) for k, v in kernel_snapshots_path.items()},
                    selected_epochs[:4],
                    order_path,
                    kernel_movie_bins,
                    movie_dir / "kernel_movie_path.png",
                    "Path Kernel Movie (coarsened, fixed ordering)",
                )
                K_gate_final_centered = _center_kernel_np(kernel_snapshots_gate[selected_epochs[-1]])
                order_gate = _kernel_order_from_final(K_gate_final_centered)
                _plot_kernel_movie(
                    {k: _center_kernel_np(v) for k, v in kernel_snapshots_gate.items()},
                    selected_epochs[:4],
                    order_gate,
                    kernel_movie_bins,
                    movie_dir / "kernel_movie_gate.png",
                    "Gate Kernel Movie (coarsened, fixed ordering)",
                )
            if full_kernel_enabled and len(full_kernel_snapshots) >= 2:
                full_dir = plots_dir / "full_kernel_heatmap"
                full_dir.mkdir(parents=True, exist_ok=True)
                init_epoch = min(full_kernel_snapshots.keys())
                final_epoch = max(full_kernel_snapshots.keys())
                K_full_final_centered = _center_kernel_np(full_kernel_snapshots[final_epoch])
                order_full = _kernel_order_from_final(K_full_final_centered)
                _plot_kernel_heatmap_pair(
                    full_kernel_snapshots[init_epoch],
                    full_kernel_snapshots[final_epoch],
                    order_full,
                    full_kernel_bins,
                    full_dir / "full_kernel_standard.png",
                    "Full Path Kernel (standard, fixed order)",
                )
                _plot_kernel_heatmap_pair(
                    _center_kernel_np(full_kernel_snapshots[init_epoch]),
                    K_full_final_centered,
                    order_full,
                    full_kernel_bins,
                    full_dir / "full_kernel_centered.png",
                    "Full Path Kernel (double-centered, fixed order)",
                )
            if kernel_pca_enabled and len(selected_epochs) >= 4:
                pca_dir = plots_dir / "kernel_pca"
                pca_dir.mkdir(parents=True, exist_ok=True)
                _plot_kernel_pca_panels(
                    {k: _center_kernel_np(v) for k, v in kernel_snapshots_path.items()},
                    selected_epochs[:4],
                    color_labels,
                    kernel_pca_edge_k,
                    kernel_pca_edge_tau,
                    kernel_pca_edge_mode,
                    pca_dir / "kernel_pca_path.png",
                    "Path Kernel PCA + Skeleton",
                )
                _plot_kernel_pca_panels(
                    {k: _center_kernel_np(v) for k, v in kernel_snapshots_gate.items()},
                    selected_epochs[:4],
                    color_labels,
                    kernel_pca_edge_k,
                    kernel_pca_edge_tau,
                    kernel_pca_edge_mode,
                    pca_dir / "kernel_pca_gate.png",
                    "Gate Kernel PCA + Skeleton",
                )
            if kernel_eig_enabled and y_kernel_np is not None and dataset_type != "mnist" and selected_epochs:
                eig_dir = plots_dir / "kernel_eigvec"
                eig_dir.mkdir(parents=True, exist_ok=True)
                post_epoch = selected_epochs[-1]
                _plot_kernel_eigenvectors_by_label(
                    _center_kernel_np(kernel_snapshots_path[post_epoch]),
                    y_kernel_np,
                    kernel_eig_num_vecs,
                    num_classes,
                    eig_dir / "path_kernel_eigvec_post.png",
                    "Path Kernel Eigenvectors (post)",
                )
                init_epoch = selected_epochs[0]
                _plot_kernel_eigenvectors_by_label(
                    _center_kernel_np(kernel_snapshots_gate[init_epoch]),
                    y_kernel_np,
                    kernel_eig_num_vecs,
                    num_classes,
                    eig_dir / "gate_kernel_eigvec_init.png",
                    "Gate Kernel Eigenvectors (init)",
                )
                _plot_kernel_eigenvectors_by_label(
                    _center_kernel_np(kernel_snapshots_gate[post_epoch]),
                    y_kernel_np,
                    kernel_eig_num_vecs,
                    num_classes,
                    eig_dir / "gate_kernel_eigvec_post.png",
                    "Gate Kernel Eigenvectors (post)",
                )
            if path_spec_enabled and path_eig_spectra:
                _plot_path_spectrogram(
                    path_eig_spectra,
                    plots_dir / "kernel_spectrogram" / "path_eig_spectrogram.png",
                    "Path Kernel Eigenvalue Spectrogram",
                )
            if hamming_enabled and hamming_snapshots:
                hamming_dir = plots_dir / "hamming_heatmap"
                hamming_dir.mkdir(parents=True, exist_ok=True)
                if y_kernel_np is not None:
                    order = np.argsort(y_kernel_np)
                else:
                    order = _kernel_order_from_final(_center_kernel_np(kernel_snapshots_gate[selected_epochs[-1]])) if selected_epochs else None
                for ep, dist in hamming_snapshots.items():
                    _plot_hamming_heatmap(
                        dist,
                        hamming_dir / f"gate_hamming_epoch{ep:04d}.png",
                        f"Gate Hamming Distance (epoch {ep})",
                        hamming_bins,
                        order,
                    )
            if river_enabled and context_norms_by_epoch and len(selected_epochs) >= 4:
                _plot_context_flow_panels(
                    context_norms_by_epoch,
                    selected_epochs[:4],
                    plots_dir / "path_river" / "path_context_flow.png",
                    "Path River (context norms)",
                )
            if deepseek_graph_enabled and selected_epochs:
                ds_dir = plots_dir / "deepseek_graph"
                ds_dir.mkdir(parents=True, exist_ok=True)
                post_epoch = selected_epochs[-1]
                _plot_path_kernel_connectivity_graph(
                    _center_kernel_np(kernel_snapshots_path[post_epoch]),
                    y_kernel_np,
                    deepseek_graph_threshold,
                    deepseek_graph_max_degree,
                    deepseek_graph_label_pct,
                    deepseek_graph_seed,
                    ds_dir / "deepseek_circuit_connectivity_graph.png",
                    "Circuit Connectivity Graph",
                )
            if deepseek_diff_enabled and selected_epochs:
                dd_dir = plots_dir / "deepseek_diffusion"
                dd_dir.mkdir(parents=True, exist_ok=True)
                post_epoch = selected_epochs[-1]
                _plot_path_kernel_diffusion_map(
                    _center_kernel_np(kernel_snapshots_path[post_epoch]),
                    y_kernel_np,
                    deepseek_diff_components,
                    dd_dir / "deepseek_path_kernel_diffusion_map.png",
                    "Path Kernel Diffusion Map",
                )

    # MF closure diagnostics (LHS vs RHS)
    if mf_kw_layers_over_time is not None and mf_beta_layers_over_time is not None and mf_epochs_over_time:
        epochs_np = np.array(mf_epochs_over_time, dtype=float)
        width_val = float(mlp_cfg.width)
        epoch_to_test_acc = {
            int(r.get("epoch", -1)): float(r.get("test_acc", float("nan"))) for r in metrics_rows
        }
        grok_idx = None
        for idx, ep in enumerate(mf_epochs_over_time):
            acc = epoch_to_test_acc.get(int(ep), float("nan"))
            if np.isfinite(acc) and acc > 0.9:
                grok_idx = idx
                break

        mf_series: List[Dict[str, np.ndarray]] = []
        for layer_idx in range(len(mf_kw_layers_over_time)):
            kw = np.array(mf_kw_layers_over_time[layer_idx], dtype=float)
            beta = np.array(mf_beta_layers_over_time[layer_idx], dtype=float)
            if kw.size < 2:
                lhs = np.array([], dtype=float)
                rhs = np.array([], dtype=float)
            else:
                dt = np.diff(epochs_np)
                dt[dt == 0] = np.nan
                lhs = np.diff(kw) / dt
                rhs = beta[:-1] * (width_val - kw[:-1])
            mf_series.append({
                "kw": kw,
                "beta": beta,
                "epochs": epochs_np,
                "lhs": lhs,
                "rhs": rhs,
            })

            r2_overall = _compute_r2(lhs, rhs)
            r2_window = float("nan")
            if grok_idx is not None and lhs.size > 0:
                start = max(0, grok_idx - 20)
                end = min(len(kw) - 2, grok_idx + 20)
                if end >= start:
                    r2_window = _compute_r2(lhs[start:end + 1], rhs[start:end + 1])
            print(
                f"MF closure R2 layer {layer_idx}: "
                f"overall={r2_overall:.4f} window={r2_window:.4f}"
            )

        _plot_mf_closure_diagnostic(mf_series, plots_dir, "mf_closure_check.png")

    # Plots
    plot_run_timeseries(metrics_rows, plots_dir)
    if ablation_enabled:
        plot_ablation_accuracy(metrics_rows, plots_dir)
    
    # Higher-order plots
    plot_all_higher_order_timeseries(metrics_rows, plots_dir)
    
    # Top interactions over time
    if ho_epochs and ho_top_interactions_over_time:
        plot_top_interactions_over_time(
            ho_epochs, ho_top_interactions_over_time,
            plots_dir / "ho_top_interactions_over_time.png"
        )
    
    # ===== GROKKING PLOTS =====
    if grokking_enabled:
        plot_all_grokking_timeseries(metrics_rows, plots_dir)
        
        # Swap matrix (if we have enough checkpoints)
        if len(swap_checkpoint_states) >= 2:
            acc_matrix, loss_matrix, swap_epochs = compute_swap_matrix(
                model_for_metrics, swap_checkpoint_states, X_probe_train, y_probe_train, device,
                swap_mode=swap_mode, bn_mode=bn_mode,
            )
            # Use existing plot function (imported from grokking_plots)
            plot_swap_matrix(
                acc_matrix.cpu().numpy(), swap_epochs,
                plots_dir / "grok_swap_matrix_acc.png",
                title="Swap Matrix: acc(W_i, G_j)"
            )
            plot_swap_asymmetry_matrix(
                acc_matrix.cpu().numpy(), swap_epochs,
                plots_dir / "grok_swap_matrix_asym.png",
                title="Swap Asymmetry: acc(W_i,G_j) - acc(W_j,G_i)"
            )
            loss_np = loss_matrix.cpu().numpy()
            # Normalize loss to [0, 1] range for visualization (lower loss = higher value)
            loss_norm = 1.0 - loss_np / max(loss_np.max(), 1e-12)
            plot_swap_matrix(
                loss_norm,
                swap_epochs,
                plots_dir / "grok_swap_matrix_loss.png", 
                title="Swap Matrix: normalized 1 - loss(W_i, G_j)"
            )
    
    print(f"\nSaved run to: {run_dir}\n")


if __name__ == "__main__":
    main()
