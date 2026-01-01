from __future__ import annotations

from typing import Dict

import torch


@torch.no_grad()
def kernel_target_alignment(K: torch.Tensor, y: torch.Tensor) -> float:
    """
    Compute Kernel Target Alignment (KTA) between kernel K and labels y.
    
    KTA(K, Y) = corr(vec(K), vec(Y @ Y.T))
    
    where Y @ Y.T is the ideal kernel: 1 if y_i == y_j, else 0.
    
    Args:
        K: (N, N) kernel matrix (should be normalized)
        y: (N,) integer labels
    
    Returns:
        Pearson correlation between flattened kernel and target kernel
    """
    N = K.shape[0]
    if K.shape != (N, N):
        raise ValueError(f"K must be square, got {K.shape}")
    if y.shape[0] != N:
        raise ValueError(f"y must have length N={N}, got {y.shape[0]}")
    
    # Build target kernel: Y_ij = 1 if y_i == y_j, else 0
    # Use K's dtype to ensure consistency (don't force float32)
    Y = (y.unsqueeze(0) == y.unsqueeze(1)).to(dtype=K.dtype)  # (N, N)
    
    # Flatten both
    k_vec = K.flatten()
    y_vec = Y.flatten()
    
    # Pearson correlation
    k_mean = k_vec.mean()
    y_mean = y_vec.mean()
    k_centered = k_vec - k_mean
    y_centered = y_vec - y_mean
    
    num = (k_centered * y_centered).sum()
    denom = torch.sqrt((k_centered ** 2).sum() * (y_centered ** 2).sum())
    
    if denom < 1e-12:
        return 0.0
    
    return float((num / denom).item())


@torch.no_grad()
def compute_path_alignment_velocity(
    kta_curr: float, 
    kta_prev: float,
    delta_t: float = 1.0,
) -> float:
    """
    Compute Path Alignment Velocity (PAV).
    
    PAV = ΔKTA(K_path, Y) / Δt
    
    Measures how fast the path kernel alignment with labels is changing.
    Positive values indicate improving alignment, negative values indicate degradation.
    
    Args:
        kta_curr: Current epoch KTA value
        kta_prev: Previous epoch KTA value
        delta_t: Time step (number of epochs between measurements, default=1)
    
    Returns:
        Path alignment velocity (rate of KTA change per epoch)
    """
    return (kta_curr - kta_prev) / delta_t


@torch.no_grad()
def compute_rank_budget_allocation(
    K: torch.Tensor,
    y: torch.Tensor,
    top_k: int = 10,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Compute Rank Budget Allocation (RBA): fraction of effective rank in label-aligned subspace.
    
    This measures how much of the kernel's representational capacity (effective rank)
    is allocated to label-relevant directions vs other (possibly spurious) directions.
    
    Method:
    1. Compute label kernel K_Y = (Y == Y.T) where Y_ij = 1 if labels match
    2. Compute top eigenvectors of K (the "budget" directions)
    3. Measure overlap of K's top eigenvectors with the label kernel's principal subspace
    
    The RBA is high when the network dedicates its representational capacity to
    label-discriminative features, and low when capacity is wasted on noise/spurious features.
    
    Args:
        K: (N, N) kernel matrix (path kernel or gate kernel)
        y: (N,) integer labels
        top_k: Number of top eigenvectors to consider for overlap
        eps: Small constant for numerical stability
    
    Returns:
        Dict with:
            - rank_budget_allocation: fraction of top-k eigenspace overlapping with label subspace
            - top_eig_label_overlap: average cosine similarity of top eigenvectors with label kernel
            - effective_rank_in_label_subspace: estimated effective rank devoted to label structure
    """
    N = K.shape[0]
    if K.shape != (N, N):
        raise ValueError(f"K must be square, got {K.shape}")
    if y.shape[0] != N:
        raise ValueError(f"y must have length N={N}, got {y.shape[0]}")
    
    # Limit top_k to valid range
    top_k = min(top_k, N - 1)
    if top_k < 1:
        return {
            "rank_budget_allocation": float("nan"),
            "top_eig_label_overlap": float("nan"),
            "effective_rank_in_label_subspace": float("nan"),
        }
    
    # Build label kernel: Y_ij = 1 if y_i == y_j, else 0
    # Use K's dtype to ensure consistency
    K_Y = (y.unsqueeze(0) == y.unsqueeze(1)).to(dtype=K.dtype)  # (N, N)
    
    # Center both kernels
    # Explicitly ensure both tensors have the same dtype
    # Create tensors and explicitly convert to K's dtype to avoid any dtype promotion issues
    eye_mat = torch.eye(N, device=K.device).to(dtype=K.dtype)
    ones_mat = (torch.ones(N, N, device=K.device) / N).to(dtype=K.dtype)
    H = (eye_mat - ones_mat).to(dtype=K.dtype)
    K_centered = H @ K @ H
    K_Y_centered = H @ K_Y @ H
    
    # Eigen decomposition of path kernel (get top eigenvectors)
    try:
        eigenvalues_K, eigenvectors_K = torch.linalg.eigh(K_centered)
    except RuntimeError:
        # Fallback if eigh fails
        return {
            "rank_budget_allocation": float("nan"),
            "top_eig_label_overlap": float("nan"),
            "effective_rank_in_label_subspace": float("nan"),
        }
    
    # Sort by descending eigenvalue
    idx_K = torch.argsort(eigenvalues_K, descending=True)
    eigenvalues_K = eigenvalues_K[idx_K]
    eigenvectors_K = eigenvectors_K[:, idx_K]
    
    # Eigen decomposition of label kernel (get principal subspace)
    try:
        eigenvalues_Y, eigenvectors_Y = torch.linalg.eigh(K_Y_centered)
    except RuntimeError:
        return {
            "rank_budget_allocation": float("nan"),
            "top_eig_label_overlap": float("nan"),
            "effective_rank_in_label_subspace": float("nan"),
        }
    
    # Sort by descending eigenvalue
    idx_Y = torch.argsort(eigenvalues_Y, descending=True)
    eigenvalues_Y = eigenvalues_Y[idx_Y]
    eigenvectors_Y = eigenvectors_Y[:, idx_Y]
    
    # Number of classes determines the label subspace dimension
    n_classes = int(y.max().item()) + 1
    label_subspace_dim = min(n_classes - 1, N - 1)  # At most n_classes - 1 non-zero eigenvalues
    
    # Get top eigenvectors
    V_K_top = eigenvectors_K[:, :top_k]  # (N, top_k)
    V_Y_label = eigenvectors_Y[:, :label_subspace_dim]  # (N, label_subspace_dim)
    
    # Compute overlap: how much of V_K_top lies in the span of V_Y_label
    # Project V_K_top onto the label subspace
    # Overlap = ||V_Y_label.T @ V_K_top||_F^2 / ||V_K_top||_F^2
    projection = V_Y_label.T @ V_K_top  # (label_subspace_dim, top_k)
    projection_norm_sq = (projection ** 2).sum()
    total_norm_sq = top_k  # Each eigenvector has unit norm
    
    rank_budget_allocation = float((projection_norm_sq / max(total_norm_sq, eps)).item())
    
    # Average overlap per eigenvector (cosine^2 with label subspace)
    per_eigenvector_overlap = (projection ** 2).sum(dim=0)  # (top_k,)
    top_eig_label_overlap = float(per_eigenvector_overlap.mean().item())
    
    # Weighted by eigenvalues: effective rank devoted to label structure
    # Sum of eigenvalues weighted by their overlap with label subspace
    eigenvalues_K_top = eigenvalues_K[:top_k].clamp(min=0)
    weighted_overlap = (eigenvalues_K_top * per_eigenvector_overlap).sum()
    total_eigenvalue_mass = eigenvalues_K_top.sum()
    
    if total_eigenvalue_mass > eps:
        effective_rank_in_label = float((weighted_overlap / total_eigenvalue_mass).item())
    else:
        effective_rank_in_label = 0.0
    
    return {
        "rank_budget_allocation": rank_budget_allocation,
        "top_eig_label_overlap": top_eig_label_overlap,
        "effective_rank_in_label_subspace": effective_rank_in_label,
    }

