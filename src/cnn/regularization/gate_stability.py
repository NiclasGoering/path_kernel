"""
Gate Stability Regularizer (Knob 1)

Encourages gates to agree under two augmentations of the same image.
This directly targets the BN-vs-NoBN separation seen in early invariance.

Key implementation details:
    - Use normalized pre-activations to avoid trivial "saturate gates" solution
    - Soft gates: g = sigmoid(a_norm / τ) with τ ~ 0.5–1.0
    - Loss: L_stab = mean_l mean_i |g_l(x1_i) - g_l(x2_i)|

Per-channel RMS normalization for conv layers:
    a_norm = a / (rms(a) + eps)  where rms is computed per-channel
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GateStabilityConfig:
    """
    Configuration for gate stability regularizer.
    
    Args:
        enabled: whether to use this regularizer
        lambda_stab: maximum regularization strength
        temperature: sigmoid temperature τ (smaller = sharper gates)
        eps: epsilon for RMS normalization
        ramp_epochs: epochs to ramp up λ_stab (linear from 0)
        decay_start_epoch: epoch to start cosine decay (if using cosine schedule)
        use_cosine_decay: whether to decay λ after decay_start_epoch
    """
    enabled: bool = False
    lambda_stab: float = 0.0
    temperature: float = 0.5
    eps: float = 1e-6
    ramp_epochs: int = 10
    decay_start_epoch: int = 50
    use_cosine_decay: bool = False


def compute_rms_per_channel(a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute per-channel RMS for a 4D tensor (N, C, H, W).
    
    Returns:
        Tensor of shape (N, C, 1, 1) with RMS values
    """
    # a: (N, C, H, W)
    # Compute RMS over spatial dimensions
    squared = a * a
    mean_sq = squared.mean(dim=(2, 3), keepdim=True)  # (N, C, 1, 1)
    rms = torch.sqrt(mean_sq + eps)
    return rms


def normalize_preactivations(preacts: List[torch.Tensor], eps: float = 1e-6) -> List[torch.Tensor]:
    """
    Normalize pre-activations using per-channel RMS.
    
    This prevents the model from cheating by just scaling up activations.
    
    Args:
        preacts: list of pre-activation tensors (N, C, H, W) or (N, D)
        eps: epsilon for numerical stability
    
    Returns:
        List of normalized pre-activations
    """
    normalized = []
    for a in preacts:
        if a.ndim == 4:
            # Conv: per-channel RMS normalization
            rms = compute_rms_per_channel(a, eps)
            a_norm = a / rms
        elif a.ndim == 2:
            # Linear: per-sample RMS
            rms = torch.sqrt((a * a).mean(dim=1, keepdim=True) + eps)
            a_norm = a / rms
        else:
            a_norm = a
        normalized.append(a_norm)
    return normalized


def compute_soft_gates(preacts: List[torch.Tensor], temperature: float = 0.5, eps: float = 1e-6) -> List[torch.Tensor]:
    """
    Compute soft gates from normalized pre-activations.
    
    g = sigmoid(a_norm / τ)
    
    Args:
        preacts: list of pre-activation tensors
        temperature: sigmoid temperature (smaller = sharper)
        eps: epsilon for RMS normalization
    
    Returns:
        List of soft gate tensors in [0, 1]
    """
    a_norm = normalize_preactivations(preacts, eps)
    soft_gates = []
    for a in a_norm:
        g = torch.sigmoid(a / max(temperature, 1e-6))
        soft_gates.append(g)
    return soft_gates


def compute_gate_stability_loss(
    soft_gates_1: List[torch.Tensor],
    soft_gates_2: List[torch.Tensor],
) -> torch.Tensor:
    """
    Compute gate stability loss between two augmentations.
    
    L_stab = mean_l mean_i mean_spatial |g_l(x1_i) - g_l(x2_i)|
    
    Args:
        soft_gates_1: soft gates from first augmentation
        soft_gates_2: soft gates from second augmentation
    
    Returns:
        Scalar loss tensor
    """
    if len(soft_gates_1) != len(soft_gates_2):
        raise ValueError(f"Gate list length mismatch: {len(soft_gates_1)} vs {len(soft_gates_2)}")
    
    if len(soft_gates_1) == 0:
        return torch.tensor(0.0)
    
    total_loss = torch.tensor(0.0, device=soft_gates_1[0].device, dtype=soft_gates_1[0].dtype)
    for g1, g2 in zip(soft_gates_1, soft_gates_2):
        # Mean absolute difference across all dimensions except batch
        diff = torch.abs(g1 - g2).mean()
        total_loss = total_loss + diff
    
    # Average over layers
    return total_loss / len(soft_gates_1)


class GateStabilityRegularizer:
    """
    Full gate stability regularizer with forward pass capturing.
    
    Usage:
        reg = GateStabilityRegularizer(model, cfg)
        
        # During training:
        loss, metrics = reg.compute_loss(x_aug1, x_aug2, epoch)
        total_loss = ce_loss + loss
    """
    
    def __init__(self, model: nn.Module, cfg: GateStabilityConfig):
        self.model = model
        self.cfg = cfg
        self._preacts_1: List[torch.Tensor] = []
        self._preacts_2: List[torch.Tensor] = []
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._collecting_1 = False
        
        if cfg.enabled:
            self._register_hooks()
    
    def _register_hooks(self):
        """Register pre-activation capture hooks on all ReLU modules."""
        for m in self.model.modules():
            if isinstance(m, nn.ReLU):
                self._hooks.append(m.register_forward_pre_hook(self._hook))
    
    def _hook(self, module: nn.Module, inputs: Tuple[torch.Tensor, ...]):
        x = inputs[0]
        if self._collecting_1:
            self._preacts_1.append(x)
        else:
            self._preacts_2.append(x)
    
    def clear(self):
        self._preacts_1.clear()
        self._preacts_2.clear()
    
    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
    
    def compute_loss(
        self, 
        x1: torch.Tensor, 
        x2: torch.Tensor,
        current_lambda: float,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute gate stability loss between two augmentations.
        
        Args:
            x1: first augmentation (N, C, H, W)
            x2: second augmentation (N, C, H, W)
            current_lambda: current regularization strength (after schedule)
        
        Returns:
            loss: scalar loss tensor (λ * L_stab)
            metrics: dict with additional info
        """
        if not self.cfg.enabled or current_lambda == 0.0:
            device = x1.device if x1 is not None else "cpu"
            return torch.tensor(0.0, device=device), {"gate_stab_loss_raw": 0.0}
        
        self.clear()
        
        # Forward pass for first augmentation
        self._collecting_1 = True
        _ = self.model(x1)
        
        # Forward pass for second augmentation
        self._collecting_1 = False
        _ = self.model(x2)
        
        # Compute soft gates
        soft_gates_1 = compute_soft_gates(self._preacts_1, self.cfg.temperature, self.cfg.eps)
        soft_gates_2 = compute_soft_gates(self._preacts_2, self.cfg.temperature, self.cfg.eps)
        
        # Compute loss
        raw_loss = compute_gate_stability_loss(soft_gates_1, soft_gates_2)
        scaled_loss = current_lambda * raw_loss
        
        metrics = {
            "gate_stab_loss_raw": raw_loss.item(),
            "gate_stab_lambda": current_lambda,
        }
        
        self.clear()
        return scaled_loss, metrics

