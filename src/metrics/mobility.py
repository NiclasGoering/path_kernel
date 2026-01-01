from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from src.models.mlp import ReLUMLP


@torch.no_grad()
def compute_distance_to_flip(preacts: List[torch.Tensor]) -> List[float]:
    """
    Compute average distance to flip for each layer.
    
    Distance to flip is the average absolute value of pre-activations,
    measuring the "safety margin" before a ReLU gate flips.
    
    Args:
        preacts: List of pre-activation tensors (batch, width) for each hidden layer
    
    Returns:
        List of average distances to flip, one per layer
    """
    distances = []
    for pre in preacts:
        # Average absolute value of pre-activations
        d_bar = pre.abs().mean().item()
        distances.append(d_bar)
    return distances


@torch.no_grad()
def compute_adam_gate_mobility(
    model: ReLUMLP,
    optimizer: torch.optim.Optimizer,
    preacts: List[torch.Tensor],
    eps: float = 1e-8,
) -> Dict[str, float]:
    """
    Compute Gate Mobility for AdamW optimizer.
    
    M_gate^l = (η * ||m / (√v + ε)||_F) / d̄_l
    
    Where:
    - η is the learning rate
    - m is the first moment (exp_avg) from Adam
    - v is the second moment (exp_avg_sq) from Adam  
    - d̄_l is the average distance to flip for layer l
    
    Weight decay is excluded as it only scales weights radially
    and doesn't cause gate flips.
    
    Args:
        model: The ReLU MLP model
        optimizer: AdamW optimizer
        preacts: List of pre-activation tensors from forward pass
        eps: Small constant for numerical stability
    
    Returns:
        Dict with mobility values per layer and aggregate metrics
    """
    # Get learning rate from optimizer
    lr = optimizer.param_groups[0]['lr']
    opt_eps = optimizer.param_groups[0].get('eps', 1e-8)
    
    # Compute distance to flip for each layer
    distances = compute_distance_to_flip(preacts)
    
    mobilities = []
    result = {}
    
    for layer_idx, (layer, d_bar) in enumerate(zip(model.hidden, distances)):
        weight = layer.weight
        
        # Get optimizer state for this weight
        state = optimizer.state.get(weight, {})
        
        if len(state) == 0 or 'exp_avg' not in state:
            # Early steps: use heuristic based on layer size
            # ||m / (√v + ε)|| ≈ √(num_params)
            update_norm = float(weight.numel()) ** 0.5
        else:
            m = state['exp_avg']
            v = state['exp_avg_sq']
            # Compute adaptive step (excluding weight decay)
            adaptive_step = m / (v.sqrt() + opt_eps)
            update_norm = torch.linalg.norm(adaptive_step).item()
        
        # Compute mobility: M = (η * update_norm) / d_bar
        if d_bar > eps:
            mobility = (lr * update_norm) / d_bar
        else:
            mobility = float('inf')
        
        mobilities.append(mobility)
        result[f"M_gate_L{layer_idx}"] = mobility
        result[f"d_flip_L{layer_idx}"] = d_bar
    
    # Aggregate metrics
    if mobilities:
        result["M_gate_mean"] = sum(mobilities) / len(mobilities)
        result["M_gate_max"] = max(mobilities)
    
    return result


@torch.no_grad()
def compute_sgd_gate_mobility(
    model: ReLUMLP,
    optimizer: torch.optim.Optimizer,
    preacts: List[torch.Tensor],
    eps: float = 1e-8,
) -> Dict[str, float]:
    """
    Compute Gate Mobility for SGD optimizer.
    
    M_gate^l = (η * ||∇W||_F) / d̄_l
    
    For SGD, we use the raw gradient norm (with momentum if applicable).
    
    Args:
        model: The ReLU MLP model
        optimizer: SGD optimizer
        preacts: List of pre-activation tensors from forward pass
        eps: Small constant for numerical stability
    
    Returns:
        Dict with mobility values per layer and aggregate metrics
    """
    lr = optimizer.param_groups[0]['lr']
    
    distances = compute_distance_to_flip(preacts)
    
    mobilities = []
    result = {}
    
    for layer_idx, (layer, d_bar) in enumerate(zip(model.hidden, distances)):
        weight = layer.weight
        
        if weight.grad is not None:
            # For SGD with momentum, check for momentum buffer
            state = optimizer.state.get(weight, {})
            if 'momentum_buffer' in state:
                # Use momentum buffer as effective gradient direction
                update_dir = state['momentum_buffer']
            else:
                update_dir = weight.grad
            update_norm = torch.linalg.norm(update_dir).item()
        else:
            update_norm = 0.0
        
        if d_bar > eps:
            mobility = (lr * update_norm) / d_bar
        else:
            mobility = float('inf')
        
        mobilities.append(mobility)
        result[f"M_gate_L{layer_idx}"] = mobility
        result[f"d_flip_L{layer_idx}"] = d_bar
    
    if mobilities:
        result["M_gate_mean"] = sum(mobilities) / len(mobilities)
        result["M_gate_max"] = max(mobilities)
    
    return result


def compute_gate_mobility(
    model: ReLUMLP,
    optimizer: torch.optim.Optimizer,
    preacts: List[torch.Tensor],
    eps: float = 1e-8,
) -> Dict[str, float]:
    """
    Compute Gate Mobility, automatically detecting optimizer type.
    
    Args:
        model: The ReLU MLP model
        optimizer: The optimizer (AdamW or SGD)
        preacts: List of pre-activation tensors from forward pass
        eps: Small constant for numerical stability
    
    Returns:
        Dict with mobility values per layer and aggregate metrics
    """
    opt_name = type(optimizer).__name__.lower()
    
    if 'adam' in opt_name:
        return compute_adam_gate_mobility(model, optimizer, preacts, eps)
    elif 'sgd' in opt_name:
        return compute_sgd_gate_mobility(model, optimizer, preacts, eps)
    else:
        # Default to Adam-style computation
        return compute_adam_gate_mobility(model, optimizer, preacts, eps)

