"""
Contribution Balance Regularizer (Knob 2)

Penalizes concentration of gradient contributions across layers.
Uses gradient-norm as a proxy for the expensive kernel-based contribution metric.

Implementation:
    u_l = ||grad(θ_l)||  (gradient norm per layer group)
    c̃_l = (u_l + δ) / Σ_j (u_j + δ)  (normalized contributions)
    L_bal = Σ_l (c̃_l - 1/L)^2  (L2 deviation from uniform)

This encourages all layers to contribute equally to learning.
BN often leads to more balanced gradients; this regularizer aims to achieve
similar behavior without BN.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn


@dataclass
class ContributionBalanceConfig:
    """
    Configuration for contribution balance regularizer.
    
    Args:
        enabled: whether to use this regularizer
        lambda_bal: regularization strength
        delta: small constant for numerical stability
        group_by: how to group parameters ("layer", "block", "module")
        ramp_epochs: epochs to ramp up λ_bal
        decay_start_epoch: epoch to start cosine decay
        use_cosine_decay: whether to decay λ after decay_start_epoch
    """
    enabled: bool = False
    lambda_bal: float = 0.0
    delta: float = 1e-8
    group_by: str = "block"  # "layer", "block", or "module"
    ramp_epochs: int = 10
    decay_start_epoch: int = 50
    use_cosine_decay: bool = False


def get_parameter_groups_by_block(model: nn.Module) -> Dict[str, List[nn.Parameter]]:
    """
    Group parameters by ResNet block structure.
    
    Groups:
        - conv1: initial conv layer
        - layer1, layer2, layer3, layer4: ResNet layers
        - fc: final classifier
    
    Returns:
        Dict mapping group names to lists of parameters
    """
    groups: Dict[str, List[nn.Parameter]] = {}
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        # Determine group based on parameter name
        if name.startswith("conv1") or name.startswith("bn1"):
            group = "conv1"
        elif name.startswith("layer1"):
            group = "layer1"
        elif name.startswith("layer2"):
            group = "layer2"
        elif name.startswith("layer3"):
            group = "layer3"
        elif name.startswith("layer4"):
            group = "layer4"
        elif name.startswith("fc"):
            group = "fc"
        else:
            group = "other"
        
        if group not in groups:
            groups[group] = []
        groups[group].append(param)
    
    return groups


def compute_gradient_norms(param_groups: Dict[str, List[nn.Parameter]], delta: float = 1e-8) -> Dict[str, float]:
    """
    Compute gradient norms for each parameter group.
    
    Args:
        param_groups: dict mapping group names to parameter lists
        delta: small constant added for stability
    
    Returns:
        Dict mapping group names to gradient norms
    """
    norms = {}
    for name, params in param_groups.items():
        total_sq = 0.0
        for p in params:
            if p.grad is not None:
                total_sq += p.grad.data.norm(2).item() ** 2
        norms[name] = (total_sq ** 0.5) + delta
    return norms


def compute_contribution_balance_loss(
    param_groups: Dict[str, List[nn.Parameter]],
    delta: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute contribution balance loss from gradient norms.
    
    L_bal = Σ_l (c̃_l - 1/L)^2
    
    where c̃_l = u_l / Σ_j u_j and u_l = ||grad(θ_l)|| + delta
    
    Args:
        param_groups: dict mapping group names to parameter lists
        delta: small constant for numerical stability
    
    Returns:
        loss: scalar loss tensor
        metrics: dict with per-group contributions
    """
    if not param_groups:
        return torch.tensor(0.0), {}
    
    # Get gradient norms
    norms = compute_gradient_norms(param_groups, delta)
    
    if not norms:
        return torch.tensor(0.0), {}
    
    # Compute normalized contributions
    total_norm = sum(norms.values())
    L = len(norms)
    uniform_target = 1.0 / L
    
    contributions = {}
    loss_val = 0.0
    for name, norm in norms.items():
        c = norm / total_norm
        contributions[f"contrib_{name}"] = c
        loss_val += (c - uniform_target) ** 2
    
    # We need a differentiable loss, so let's compute it from the actual gradients
    # The above was for metrics. For the actual loss, we need to use tensors.
    device = None
    for params in param_groups.values():
        for p in params:
            if p.grad is not None:
                device = p.device
                break
        if device is not None:
            break
    
    if device is None:
        return torch.tensor(0.0), contributions
    
    # Actually, this regularizer is applied AFTER backward, 
    # so we need to add it as a separate backward call or as a hook.
    # For simplicity, we return the loss value and let the caller decide.
    # The loss value itself is not backpropagated (it's for monitoring/logging).
    # The actual regularization effect comes from modifying gradients.
    
    return torch.tensor(loss_val, device=device), contributions


class ContributionBalanceRegularizer:
    """
    Contribution balance regularizer that monitors and optionally
    modifies gradients to encourage uniform contributions.
    
    This works as a gradient modifier after backward pass.
    
    Usage:
        reg = ContributionBalanceRegularizer(model, cfg)
        
        # After loss.backward():
        metrics = reg.apply(current_lambda)
    """
    
    def __init__(self, model: nn.Module, cfg: ContributionBalanceConfig):
        self.model = model
        self.cfg = cfg
        self.param_groups = get_parameter_groups_by_block(model)
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        Compute contribution balance metrics (non-differentiable, for logging).
        
        Returns:
            Dict with contribution values and imbalance metric
        """
        norms = compute_gradient_norms(self.param_groups, self.cfg.delta)
        
        if not norms:
            return {"contrib_imbalance": 0.0}
        
        total_norm = sum(norms.values())
        L = len(norms)
        uniform_target = 1.0 / L
        
        metrics = {}
        imbalance = 0.0
        for name, norm in norms.items():
            c = norm / total_norm
            metrics[f"contrib_{name}"] = c
            imbalance += (c - uniform_target) ** 2
        
        metrics["contrib_imbalance"] = imbalance
        return metrics
    
    def apply(self, current_lambda: float) -> Dict[str, float]:
        """
        Apply contribution balance regularization by scaling gradients.
        
        This scales gradients inversely proportional to their contribution
        to encourage uniform contributions.
        
        Args:
            current_lambda: regularization strength (0 = no scaling)
        
        Returns:
            Dict with contribution metrics
        """
        metrics = self.compute_metrics()
        
        if not self.cfg.enabled or current_lambda == 0.0:
            metrics["contrib_lambda"] = 0.0
            return metrics
        
        metrics["contrib_lambda"] = current_lambda
        
        # Compute scaling factors: scale down groups that contribute too much
        norms = compute_gradient_norms(self.param_groups, self.cfg.delta)
        if not norms:
            return metrics
        
        total_norm = sum(norms.values())
        L = len(norms)
        uniform_target = 1.0 / L
        
        # Scale gradients: if c_l > 1/L, scale down by factor (1 - λ*(c_l - 1/L))
        # if c_l < 1/L, scale up by factor (1 + λ*(1/L - c_l))
        for name, params in self.param_groups.items():
            if name not in norms:
                continue
            c = norms[name] / total_norm
            deviation = c - uniform_target
            # Scaling factor: closer to 1 for small deviations
            # For positive deviation (too high), scale < 1
            # For negative deviation (too low), scale > 1
            # But we use a soft approach: (1 - λ * deviation)
            scale = 1.0 - current_lambda * deviation * L  # L to normalize magnitude
            scale = max(0.1, min(2.0, scale))  # Clamp for stability
            
            for p in params:
                if p.grad is not None:
                    p.grad.data.mul_(scale)
        
        return metrics

