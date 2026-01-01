"""
Gate Kernel Nuclear Norm Regularizer (Rank-Force Loss)

Forces low-rank gate kernel structure by penalizing the nuclear norm (sum of singular values).

The hypothesis: Optimizing for path kernel sparsity is equivalent to grokking.
By adding a differentiable regularizer penalizing the nuclear norm of the gate kernel:

    L = L_CE + λ ||K_gate||_*

We can force the network to grok instantly, bypassing the long random search phase.

Options:
    - normalize_by_rank: Divide by current effective rank for scale-invariant pressure
    - normalize_by_n: Divide by N (probe size) for size-invariant pressure
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
import torch.nn as nn


@dataclass
class GateNuclearNormConfig:
    """
    Configuration for gate kernel nuclear norm regularizer.
    
    Args:
        enabled: whether to use this regularizer
        lambda_nuclear: regularization strength
        normalize_by_rank: divide nuclear norm by effective rank (scale-invariant)
        normalize_by_n: divide nuclear norm by N (probe size)
        probe_size: number of samples to use for kernel computation
        temperature: sigmoid temperature for soft gates (smaller = sharper)
        eps: numerical stability epsilon
        ramp_epochs: epochs to ramp up λ (linear from 0)
        decay_start_epoch: epoch to start cosine decay
        use_cosine_decay: whether to decay λ after decay_start_epoch
    """
    enabled: bool = False
    lambda_nuclear: float = 0.0
    normalize_by_rank: bool = False
    normalize_by_n: bool = True
    probe_size: int = 128
    temperature: float = 1.0
    eps: float = 1e-8
    ramp_epochs: int = 0
    decay_start_epoch: int = 1000000
    use_cosine_decay: bool = False


def compute_effective_rank(K: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute effective rank of a kernel matrix.
    
    Effective rank = exp(entropy of normalized eigenvalues)
    
    This is differentiable and gives a smooth measure of rank.
    """
    # Symmetrize
    K_sym = (K + K.T) / 2
    
    # Eigendecomposition
    try:
        eigvals = torch.linalg.eigvalsh(K_sym)
    except RuntimeError:
        # Fallback for numerical issues
        return torch.tensor(1.0, device=K.device, dtype=K.dtype)
    
    # Clamp to positive
    eigvals = torch.clamp(eigvals, min=eps)
    
    # Normalize to probability distribution
    eigvals_norm = eigvals / eigvals.sum()
    
    # Shannon entropy
    entropy = -torch.sum(eigvals_norm * torch.log(eigvals_norm + eps))
    
    # Effective rank
    eff_rank = torch.exp(entropy)
    
    return eff_rank


def compute_nuclear_norm(K: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute nuclear norm (sum of singular values) of a matrix.
    
    For symmetric PSD matrices, this equals sum of eigenvalues = trace.
    But we use SVD for numerical stability and to handle non-PSD cases.
    """
    try:
        # Use SVD for robustness
        S = torch.linalg.svdvals(K)
        return S.sum()
    except RuntimeError:
        # Fallback: trace for symmetric matrices
        return torch.trace(K)


def compute_gate_kernel_batch(
    preacts: List[torch.Tensor],
    temperature: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute gate kernel from pre-activations.
    
    K_gate[i,j] = product over layers of <g_l(x_i), g_l(x_j)> / ||g||^2
    
    Args:
        preacts: list of pre-activation tensors [(N, D_l), ...]
        temperature: sigmoid temperature for soft gates
        eps: numerical stability
    
    Returns:
        Gate kernel matrix (N, N)
    """
    if len(preacts) == 0:
        raise ValueError("Empty preactivation list")
    
    device = preacts[0].device
    dtype = preacts[0].dtype
    N = preacts[0].shape[0]
    
    # Initialize kernel as ones (neutral for product)
    K = torch.ones((N, N), device=device, dtype=dtype)
    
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
        
        # Product kernel
        K = K * K_layer
    
    return K


class GateNuclearNormRegularizer:
    """
    Gate kernel nuclear norm regularizer for forcing low-rank structure.
    
    Usage:
        reg = GateNuclearNormRegularizer(model, cfg)
        
        # During training (after forward pass):
        loss, metrics = reg.compute_loss(x_batch, epoch, total_epochs)
        total_loss = ce_loss + loss
    """
    
    def __init__(self, model: nn.Module, cfg: GateNuclearNormConfig):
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
        Compute gate kernel nuclear norm loss.
        
        Args:
            x: input batch (N, D) - used for forward pass to get gates
            current_lambda: current regularization strength (after schedule)
        
        Returns:
            loss: scalar loss tensor (λ * normalized_nuclear_norm)
            metrics: dict with additional info
        """
        device = x.device
        
        if not self.cfg.enabled or current_lambda == 0.0:
            return torch.tensor(0.0, device=device), {
                "nuclear_norm_raw": 0.0,
                "nuclear_norm_normalized": 0.0,
                "gate_eff_rank": 0.0,
            }
        
        self.clear()
        
        # Forward pass to capture pre-activations
        with torch.enable_grad():
            _ = self.model(x)
        
        if len(self._preacts) == 0:
            return torch.tensor(0.0, device=device), {
                "nuclear_norm_raw": 0.0,
                "nuclear_norm_normalized": 0.0,
                "gate_eff_rank": 0.0,
            }
        
        # Compute gate kernel
        K_gate = compute_gate_kernel_batch(
            self._preacts,
            temperature=self.cfg.temperature,
            eps=self.cfg.eps,
        )
        
        # Compute nuclear norm
        nuclear_norm = compute_nuclear_norm(K_gate, eps=self.cfg.eps)
        
        # Compute effective rank for normalization and logging
        eff_rank = compute_effective_rank(K_gate, eps=self.cfg.eps)
        
        N = x.shape[0]
        
        # Normalize
        normalized_norm = nuclear_norm
        if self.cfg.normalize_by_n:
            normalized_norm = normalized_norm / N
        if self.cfg.normalize_by_rank:
            normalized_norm = normalized_norm / (eff_rank + self.cfg.eps)
        
        # Scale by lambda
        loss = current_lambda * normalized_norm
        
        metrics = {
            "nuclear_norm_raw": nuclear_norm.item(),
            "nuclear_norm_normalized": normalized_norm.item(),
            "gate_eff_rank": eff_rank.item(),
            "nuclear_lambda": current_lambda,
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
                "nuclear_norm_raw": 0.0,
                "nuclear_norm_normalized": 0.0,
                "gate_eff_rank": 0.0,
            }
        
        # Compute gate kernel
        K_gate = compute_gate_kernel_batch(
            preacts,
            temperature=self.cfg.temperature,
            eps=self.cfg.eps,
        )
        
        # Compute nuclear norm
        nuclear_norm = compute_nuclear_norm(K_gate, eps=self.cfg.eps)
        
        # Compute effective rank
        eff_rank = compute_effective_rank(K_gate, eps=self.cfg.eps)
        
        N = preacts[0].shape[0]
        
        # Normalize
        normalized_norm = nuclear_norm
        if self.cfg.normalize_by_n:
            normalized_norm = normalized_norm / N
        if self.cfg.normalize_by_rank:
            normalized_norm = normalized_norm / (eff_rank + self.cfg.eps)
        
        loss = current_lambda * normalized_norm
        
        metrics = {
            "nuclear_norm_raw": nuclear_norm.item(),
            "nuclear_norm_normalized": normalized_norm.item(),
            "gate_eff_rank": eff_rank.item(),
            "nuclear_lambda": current_lambda,
        }
        
        return loss, metrics

