from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from src.kernels.path_kernel import PathKernelConfig
from src.models.mlp import ReLUMLP


@dataclass
class StabilityConfig:
    """Config for discrete graph-local stability metric."""
    neighbor_deltas: List[int] = None  # e.g. [1, 2] means δ ∈ {±1, ±2}
    eps: float = 1e-12

    def __post_init__(self):
        if self.neighbor_deltas is None:
            self.neighbor_deltas = [1, 2]  # default: immediate and next neighbors


def _onehot_to_ab(X: torch.Tensor, p: int) -> torch.Tensor:
    """
    Decode one-hot [one_hot(a); one_hot(b)] to (a, b) pairs.
    X: (N, 2p) one-hot tensor
    Returns: (N, 2) tensor of (a, b) pairs
    """
    # First p dims encode a, last p dims encode b
    a = X[:, :p].argmax(dim=1)
    b = X[:, p:].argmax(dim=1)
    return torch.stack([a, b], dim=1)


def _ab_to_onehot(ab: torch.Tensor, p: int) -> torch.Tensor:
    """
    Encode (a, b) pairs to one-hot [one_hot(a); one_hot(b)].
    ab: (N, 2) tensor of (a, b) pairs
    Returns: (N, 2p) one-hot tensor
    """
    N = ab.shape[0]
    X = torch.zeros(N, 2 * p, dtype=torch.float32, device=ab.device)
    a = ab[:, 0]
    b = ab[:, 1]
    X[torch.arange(N, device=ab.device), a] = 1.0
    X[torch.arange(N, device=ab.device), p + b] = 1.0
    return X


def _generate_discrete_neighbors(ab: torch.Tensor, p: int, deltas: List[int]) -> torch.Tensor:
    """
    Generate discrete neighbors for modular addition pairs.
    
    For each (a, b), generates neighbors:
      - (a+δ, b) mod p  -- perturb first operand
      - (a, b+δ) mod p  -- perturb second operand  
      - (a+δ, b-δ) mod p  -- sum-preserving perturbation
    
    For each δ in deltas, we use both +δ and -δ.
    
    ab: (N, 2) tensor of (a, b) pairs
    Returns: (N, num_neighbors, 2) tensor of neighbor pairs
    """
    N = ab.shape[0]
    a = ab[:, 0]  # (N,)
    b = ab[:, 1]  # (N,)
    
    neighbors = []
    for delta in deltas:
        for sign in [1, -1]:
            d = sign * delta
            # (a+d, b)
            neighbors.append(torch.stack([(a + d) % p, b], dim=1))
            # (a, b+d)
            neighbors.append(torch.stack([a, (b + d) % p], dim=1))
            # (a+d, b-d) -- preserves sum
            neighbors.append(torch.stack([(a + d) % p, (b - d) % p], dim=1))
    
    # Stack: (N, num_neighbors, 2)
    return torch.stack(neighbors, dim=1)


@torch.no_grad()
def path_stability(
    model: ReLUMLP,
    X: torch.Tensor,
    p: int,
    kernel_cfg: PathKernelConfig,
    stab_cfg: StabilityConfig,
) -> float:
    """
    Compute discrete graph-local stability for modular addition.
    
    For each input x = (a, b), compute average path kernel similarity
    to its discrete neighbors in the modular arithmetic structure.
    
    Higher => more stable / larger effective region.
    
    Args:
        model: The MLP model
        X: (N, 2p) one-hot encoded inputs
        p: The modulus
        kernel_cfg: Path kernel configuration
        stab_cfg: Stability configuration
    
    Returns:
        Average kernel similarity to discrete neighbors
    """
    # Use model dtype to ensure consistency
    model_dtype = next(model.parameters()).dtype
    X = X.to(dtype=model_dtype)
    device = X.device
    
    # Decode to (a, b) pairs
    ab = _onehot_to_ab(X, p)  # (N, 2)
    
    # Generate discrete neighbors
    neighbors = _generate_discrete_neighbors(ab, p, stab_cfg.neighbor_deltas)  # (N, K, 2)
    N, K, _ = neighbors.shape
    
    # Batch all neighbors together for efficient forward pass
    # X_all_neighbors: (N*K, 2p)
    X_all_neighbors = _ab_to_onehot(neighbors.reshape(N * K, 2), p).to(device)
    
    # Single forward pass for X (shared across all neighbors)
    _, g, _, _ = model.forward_with_aux(X)
    # Single forward pass for all neighbors batched together
    _, gp_batched, _, _ = model.forward_with_aux(X_all_neighbors)
    
    # Compute pairwise kernel similarities in batched manner
    # For each layer, reshape gp from (N*K, width) to (N, K, width)
    # Then compute dot products with g (N, width) broadcast over K
    
    if kernel_cfg.include_input:
        # X: (N, 2p), X_all_neighbors: (N*K, 2p) -> reshape to (N, K, 2p)
        X_neighbors_reshaped = X_all_neighbors.reshape(N, K, -1)
        # k[n,k] = sum over d of X[n,d] * X_neighbors[n,k,d]
        k = (X.unsqueeze(1) * X_neighbors_reshaped).sum(dim=2)  # (N, K)
        k_xx = (X * X).sum(dim=1, keepdim=True)  # (N, 1)
        k_pp = (X_neighbors_reshaped * X_neighbors_reshaped).sum(dim=2)  # (N, K)
    else:
        k = torch.ones(N, K, device=device)
        k_xx = torch.ones(N, 1, device=device)
        k_pp = torch.ones(N, K, device=device)
    
    for gl, gpl_batched in zip(g, gp_batched):
        # gl: (N, width), gpl_batched: (N*K, width) -> (N, K, width)
        gpl = gpl_batched.reshape(N, K, -1)
        # Hadamard with gate Gram products
        k = k * (gl.unsqueeze(1) * gpl).sum(dim=2)  # (N, K)
        k_xx = k_xx * (gl * gl).sum(dim=1, keepdim=True)  # (N, 1)
        k_pp = k_pp * (gpl * gpl).sum(dim=2)  # (N, K)
    
    denom = torch.sqrt(torch.clamp(k_xx, min=kernel_cfg.eps) * torch.clamp(k_pp, min=kernel_cfg.eps))
    similarities = k / torch.clamp(denom, min=kernel_cfg.eps)  # (N, K)
    
    return float(similarities.mean().item())


# Legacy function for backward compatibility with random inputs
@torch.no_grad()
def path_stability_gaussian(
    model: ReLUMLP,
    X: torch.Tensor,
    kernel_cfg: PathKernelConfig,
    noise_sigma: float = 0.05,
    noise_samples: int = 4,
) -> float:
    """
    Legacy Gaussian noise stability (for random/non-discrete inputs).
    Returns average normalized path kernel similarity between x and x+noise.
    """
    # Use model dtype to ensure consistency
    model_dtype = next(model.parameters()).dtype
    X = X.to(dtype=model_dtype)
    device = X.device
    N = X.shape[0]
    K = noise_samples
    
    # Generate all noise samples at once: (N, K, d_in)
    noise = torch.randn(N, K, X.shape[1], device=device, dtype=model_dtype) * noise_sigma
    Xp_all = X.unsqueeze(1) + noise  # (N, K, d_in)
    Xp_batched = Xp_all.reshape(N * K, -1)  # (N*K, d_in)
    
    # Single forward pass for X, single forward pass for all noisy versions
    _, g, _, _ = model.forward_with_aux(X)
    _, gp_batched, _, _ = model.forward_with_aux(Xp_batched)
    
    # Compute batched pairwise kernel similarities
    if kernel_cfg.include_input:
        Xp_reshaped = Xp_batched.reshape(N, K, -1)
        k = (X.unsqueeze(1) * Xp_reshaped).sum(dim=2)  # (N, K)
        k_xx = (X * X).sum(dim=1, keepdim=True)  # (N, 1)
        k_pp = (Xp_reshaped * Xp_reshaped).sum(dim=2)  # (N, K)
    else:
        k = torch.ones(N, K, device=device)
        k_xx = torch.ones(N, 1, device=device)
        k_pp = torch.ones(N, K, device=device)
    
    for gl, gpl_batched in zip(g, gp_batched):
        gpl = gpl_batched.reshape(N, K, -1)
        k = k * (gl.unsqueeze(1) * gpl).sum(dim=2)
        k_xx = k_xx * (gl * gl).sum(dim=1, keepdim=True)
        k_pp = k_pp * (gpl * gpl).sum(dim=2)
    
    denom = torch.sqrt(torch.clamp(k_xx, min=kernel_cfg.eps) * torch.clamp(k_pp, min=kernel_cfg.eps))
    similarities = k / torch.clamp(denom, min=kernel_cfg.eps)
    
    return float(similarities.mean().item())
