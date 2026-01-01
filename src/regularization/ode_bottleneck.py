"""
ODE Bottleneck Regularizer

Regularizes the ODE bottleneck β = min_l ||C_l||_F to encourage information flow.

Loss term: L_ode = -λ * log(β)

This encourages the network to maintain a high bottleneck value, which means
all context kernels have significant norm (no layer is blocking gradient flow).

The intuition: During grokking, the ODE bottleneck often collapses as the network
"forgets" certain pathways. By adding -log(β) regularization, we encourage the
network to maintain diverse pathways through all layers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
import torch.nn as nn


@dataclass 
class OdeBottleneckConfig:
    """
    Configuration for ODE bottleneck regularizer.
    
    Args:
        enabled: whether to use this regularizer
        lambda_ode: regularization strength (positive value)
        probe_size: number of samples to use for kernel computation
        temperature: sigmoid temperature for soft gates (smaller = sharper)
        eps: numerical stability epsilon
        min_beta: minimum beta value to avoid log(0) issues
        ramp_epochs: epochs to ramp up λ (linear from 0)
        decay_start_epoch: epoch to start cosine decay
        use_cosine_decay: whether to decay λ after decay_start_epoch
    """
    enabled: bool = False
    lambda_ode: float = 0.0
    probe_size: int = 128
    temperature: float = 1.0
    eps: float = 1e-8
    min_beta: float = 1e-6  # Clamp beta to avoid log(0)
    ramp_epochs: int = 0
    decay_start_epoch: int = 1000000
    use_cosine_decay: bool = False


def compute_layer_kernels(
    preacts: List[torch.Tensor],
    temperature: float = 1.0,
    eps: float = 1e-8,
) -> List[torch.Tensor]:
    """
    Compute per-layer gate kernels from pre-activations.
    
    K_l[i,j] = <g_l(x_i), g_l(x_j)> / (||g_l(x_i)|| ||g_l(x_j)||)
    
    Args:
        preacts: list of pre-activation tensors [(N, D_l), ...]
        temperature: sigmoid temperature for soft gates
        eps: numerical stability
    
    Returns:
        List of per-layer kernel matrices [(N, N), ...]
    """
    layer_kernels = []
    
    for a in preacts:
        # Flatten spatial dims if needed
        if a.ndim > 2:
            a = a.flatten(1)  # (N, D)
        
        # Soft gates with temperature
        g = torch.sigmoid(a / max(temperature, 1e-6))  # (N, D)
        
        # Cosine similarity kernel for this layer
        g_norm = torch.sqrt((g * g).sum(dim=1, keepdim=True) + eps)
        g_normalized = g / g_norm
        
        K_layer = g_normalized @ g_normalized.T
        layer_kernels.append(K_layer)
    
    return layer_kernels


def compute_context_kernels(layer_kernels: List[torch.Tensor]) -> List[torch.Tensor]:
    """
    Compute context kernels C_l = ∏_{j≠l} K_j.
    
    C_l is the product of all layer kernels except layer l.
    
    Args:
        layer_kernels: list of L layer kernels [(N, N), ...]
    
    Returns:
        List of L context kernels [(N, N), ...]
    """
    L = len(layer_kernels)
    if L == 0:
        return []
    
    device = layer_kernels[0].device
    dtype = layer_kernels[0].dtype
    N = layer_kernels[0].shape[0]
    
    # Compute prefix and suffix products
    # prefix[l] = K_0 * K_1 * ... * K_{l-1}
    # suffix[l] = K_{l+1} * ... * K_{L-1}
    
    prefix = [torch.ones((N, N), device=device, dtype=dtype)]
    for l in range(L):
        prefix.append(prefix[-1] * layer_kernels[l])
    
    suffix = [torch.ones((N, N), device=device, dtype=dtype)]
    for l in range(L - 1, -1, -1):
        suffix.append(suffix[-1] * layer_kernels[l])
    suffix = suffix[::-1]  # Reverse to get suffix[l+1]
    
    # C_l = prefix[l] * suffix[l+1]
    context_kernels = []
    for l in range(L):
        C_l = prefix[l] * suffix[l + 1]
        context_kernels.append(C_l)
    
    return context_kernels


def compute_ode_bottleneck(
    layer_kernels: List[torch.Tensor],
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute ODE bottleneck β = min_l ||C_l||_F.
    
    Args:
        layer_kernels: list of per-layer kernels
        eps: numerical stability
    
    Returns:
        β: scalar bottleneck value (differentiable)
    """
    context_kernels = compute_context_kernels(layer_kernels)
    
    if len(context_kernels) == 0:
        return torch.tensor(1.0, device=layer_kernels[0].device if layer_kernels else "cpu")
    
    # Compute Frobenius norms of context kernels
    context_norms = []
    for C in context_kernels:
        norm = torch.linalg.norm(C, ord='fro')
        context_norms.append(norm)
    
    # Stack and take min (differentiable)
    norms_tensor = torch.stack(context_norms)
    beta = torch.min(norms_tensor)
    
    return beta


class OdeBottleneckRegularizer:
    """
    ODE bottleneck regularizer for encouraging information flow.
    
    Adds the loss term: L = -λ * log(β)
    
    where β = min_l ||C_l||_F is the ODE bottleneck.
    
    Usage:
        reg = OdeBottleneckRegularizer(model, cfg)
        
        # During training (after forward pass):
        loss, metrics = reg.compute_loss(x_batch, current_lambda)
        total_loss = ce_loss + loss  # Note: loss is already negative
    """
    
    def __init__(self, model: nn.Module, cfg: OdeBottleneckConfig):
        self.model = model
        self.cfg = cfg
        self._preacts: List[torch.Tensor] = []
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        
        if cfg.enabled:
            self._register_hooks()
    
    def _register_hooks(self):
        """Register pre-activation capture hooks on all ReLU modules."""
        for m in self.model.modules():
            if isinstance(m, nn.ReLU):
                self._hooks.append(m.register_forward_pre_hook(self._hook))
    
    def _hook(self, module: nn.Module, inputs: Tuple[torch.Tensor, ...]):
        x = inputs[0]
        self._preacts.append(x)
    
    def clear(self):
        self._preacts.clear()
    
    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
    
    def compute_loss(
        self,
        x: torch.Tensor,
        current_lambda: float,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute ODE bottleneck regularization loss.
        
        Loss = -λ * log(β) where β = min_l ||C_l||_F
        
        Args:
            x: input batch (N, D) - used for forward pass to get gates
            current_lambda: current regularization strength (after schedule)
        
        Returns:
            loss: scalar loss tensor (-λ * log(β))
            metrics: dict with additional info
        """
        device = x.device
        
        if not self.cfg.enabled or current_lambda == 0.0:
            return torch.tensor(0.0, device=device), {
                "ode_bottleneck_reg": 0.0,
                "ode_bottleneck_beta": 0.0,
                "ode_bottleneck_log_beta": 0.0,
            }
        
        self.clear()
        
        # Forward pass to capture pre-activations
        with torch.enable_grad():
            _ = self.model(x)
        
        if len(self._preacts) == 0:
            return torch.tensor(0.0, device=device), {
                "ode_bottleneck_reg": 0.0,
                "ode_bottleneck_beta": 0.0,
                "ode_bottleneck_log_beta": 0.0,
            }
        
        # Compute layer kernels
        layer_kernels = compute_layer_kernels(
            self._preacts,
            temperature=self.cfg.temperature,
            eps=self.cfg.eps,
        )
        
        # Compute bottleneck
        beta = compute_ode_bottleneck(layer_kernels, eps=self.cfg.eps)
        
        # Clamp to avoid log(0)
        beta_clamped = torch.clamp(beta, min=self.cfg.min_beta)
        
        # Loss = -λ * log(β)
        # Negative because we want to MAXIMIZE β (push bottleneck up)
        log_beta = torch.log(beta_clamped)
        loss = -current_lambda * log_beta
        
        metrics = {
            "ode_bottleneck_reg": loss.item(),
            "ode_bottleneck_beta": beta.item(),
            "ode_bottleneck_log_beta": log_beta.item(),
            "ode_bottleneck_lambda": current_lambda,
        }
        
        self.clear()
        return loss, metrics
    
    def compute_loss_from_preacts(
        self,
        preacts: List[torch.Tensor],
        current_lambda: float,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute loss from pre-computed pre-activations (avoids extra forward pass).
        
        Args:
            preacts: list of pre-activation tensors
            current_lambda: current regularization strength
        
        Returns:
            loss, metrics
        """
        if not self.cfg.enabled or current_lambda == 0.0 or len(preacts) == 0:
            device = preacts[0].device if preacts else "cpu"
            return torch.tensor(0.0, device=device), {
                "ode_bottleneck_reg": 0.0,
                "ode_bottleneck_beta": 0.0,
                "ode_bottleneck_log_beta": 0.0,
            }
        
        # Compute layer kernels
        layer_kernels = compute_layer_kernels(
            preacts,
            temperature=self.cfg.temperature,
            eps=self.cfg.eps,
        )
        
        # Compute bottleneck
        beta = compute_ode_bottleneck(layer_kernels, eps=self.cfg.eps)
        
        # Clamp to avoid log(0)
        beta_clamped = torch.clamp(beta, min=self.cfg.min_beta)
        
        # Loss = -λ * log(β)
        log_beta = torch.log(beta_clamped)
        loss = -current_lambda * log_beta
        
        metrics = {
            "ode_bottleneck_reg": loss.item(),
            "ode_bottleneck_beta": beta.item(),
            "ode_bottleneck_log_beta": log_beta.item(),
            "ode_bottleneck_lambda": current_lambda,
        }
        
        return loss, metrics

