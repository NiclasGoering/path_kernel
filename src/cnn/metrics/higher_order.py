"""
Higher-Order ODE Decomposition Metrics.

This module computes explicit 2nd-order and higher-order metrics for the 
exact discrete product-rule expansion of the gate kernel evolution:

    K^G = ⊙_{l=1}^L K_l   (Hadamard product of layer kernels)
    ΔK_l = K_{l,curr} - K_{l,prev}

The exact discrete expansion around K_prev is:

    ΔK^G = (⊙_l (K_{l,prev} + ΔK_l)) - (⊙_l K_{l,prev})
         = Σ_{∅≠S⊆[L]} (⊙_{j∉S} K_{j,prev}) ⊙ (⊙_{i∈S} ΔK_i)

We compute:
    - |S|=1 terms: T_l = (⊙_{j≠l} K_{j,prev}) ⊙ ΔK_l        (first-order / linear)
    - |S|=2 terms: Q_lm = (⊙_{j∉{l,m}} K_{j,prev}) ⊙ ΔK_l ⊙ ΔK_m  (second-order / pairwise)
    - |S|≥3 terms: R_3 = ΔK^G - T_sum - Q                  (higher-order remainder)

IMPORTANT: We use K_prev for context kernels to get the EXACT discrete expansion.
Using midpoint contexts breaks this by mixing higher-order terms into the linear 
component, causing double-counting and cancellation artifacts.

Metrics computed:
    - ρ₁: ||T_sum||_F / ||ΔK^G||_F (linear magnitude, can exceed 1)
    - ρ₂: ||Q||_F / ||ΔK^G||_F (pairwise magnitude, can exceed 1)
    - ρ_higher: ||R_3||_F / ||ΔK^G||_F (3rd+ order magnitude)
    - M_lm: interaction matrix (which layers co-adapt)
    - A_lm: alignment matrix (how linear terms align)
    - Interaction dominance: D_max, N_eff
    - Layer contribution entropy: H(p_l), max(p_l)
    - Label-relevance: KTA for each decomposition component

Note: ρ₁, ρ₂, ρ_higher are relative magnitudes, NOT a partition of energy.
They can each exceed 1.0 and do not sum to 1 (components aren't orthogonal).
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Dict, List, Tuple

import torch


@dataclass
class HigherOrderMetrics:
    """Container for higher-order decomposition metrics."""
    # Scalar metrics (relative magnitudes, can exceed 1.0)
    rho_1: float  # Linear magnitude: ||T_sum||_F / ||ΔK^G||_F
    rho_2: float  # Pairwise magnitude: ||Q||_F / ||ΔK^G||_F
    rho_higher: float  # Higher-order magnitude: ||R_3||_F / ||ΔK^G||_F
    
    # Matrix metrics (always float32)
    M_lm: torch.Tensor  # Interaction matrix: ||C_lm ⊙ ΔK_l ⊙ ΔK_m||_F
    A_lm: torch.Tensor  # Alignment matrix: <T_l, T_m> / (||T_l|| ||T_m||)
    
    # Decomposition matrices (for label-relevance)
    T_sum: torch.Tensor  # Linear part
    Q: torch.Tensor  # Pairwise part
    R_3: torch.Tensor  # Higher-order remainder
    
    # Per-layer linear terms (for detailed analysis)
    T_norms: List[float]
    
    # Summary statistics
    mean_off_diag_alignment: float
    frac_negative_alignment: float
    top_interactions: List[Tuple[int, int, float]]  # (l, m, value) for top M_lm entries
    
    # Interaction Dominance Metrics
    # D_max = max(M_lm) / sum(M_lm) - how dominated by single pair
    interaction_dominance: float
    # N_eff = exp(H(p_lm)) where p_lm ∝ M_lm - effective number of pairs
    effective_num_pairs: float
    
    # Layer Contribution Entropy
    # p_l = ||T_l|| / sum(||T_j||), then H(p_l) = -sum(p log p)
    layer_contrib_entropy: float
    # max(p_l) - which layer dominates linear contribution
    layer_contrib_max: float
    layer_contrib_max_idx: int  # Index of max contributing layer
    
    # Per-pair Q_lm matrices for top interactions (for KTA analysis)
    # List of (l, m, Q_lm tensor) for top pairs - MEMORY EFFICIENT: only top-k stored
    top_Q_lm: List[Tuple[int, int, torch.Tensor]]


@torch.no_grad()
def compute_context_products(kernels: List[torch.Tensor]) -> List[torch.Tensor]:
    """Compute C_l = ⊙_{j≠l} K_j efficiently using prefix/suffix products."""
    L = len(kernels)
    if L == 1:
        return [torch.ones_like(kernels[0])]

    # Prefix/suffix products
    prefix = [None] * L
    suffix = [None] * L
    prefix[0] = kernels[0]
    for i in range(1, L):
        prefix[i] = prefix[i - 1] * kernels[i]
    suffix[L - 1] = kernels[L - 1]
    for i in range(L - 2, -1, -1):
        suffix[i] = suffix[i + 1] * kernels[i]

    C = []
    for l in range(L):
        if l == 0:
            C.append(suffix[1].clone())
        elif l == L - 1:
            C.append(prefix[L - 2].clone())
        else:
            C.append(prefix[l - 1] * suffix[l + 1])
    return C


@torch.no_grad()
def compute_context_exclude_two(kernels: List[torch.Tensor], l: int, m: int) -> torch.Tensor:
    """Compute C_{l,m} = ⊙_{j ∉ {l, m}} K_j."""
    L = len(kernels)
    if L <= 2:
        return torch.ones_like(kernels[0])
    
    result = None
    for i, K in enumerate(kernels):
        if i == l or i == m:
            continue
        if result is None:
            result = K.clone()
        else:
            result = result * K
    return result


@torch.no_grad()
def compute_higher_order_metrics(
    K_prev: List[torch.Tensor],
    K_curr: List[torch.Tensor],
    eps: float = 1e-12,
    acc_dtype: torch.dtype = torch.float32,
    top_k_pairs: int = 5,
) -> HigherOrderMetrics:
    """
    Compute higher-order decomposition metrics using exact discrete expansion.
    
    Uses K_prev for context kernels to compute the EXACT subset expansion:
        ΔK^G = Σ_{∅≠S⊆[L]} (⊙_{j∉S} K_{j,prev}) ⊙ (⊙_{i∈S} ΔK_i)
    
    The linear terms (|S|=1), pairwise terms (|S|=2), and higher-order remainder
    (|S|≥3) are computed exactly with no approximation.
    
    NOTE: Using midpoint contexts would break this exact expansion by mixing
    higher-order terms into the linear component, causing artifacts.
    
    Args:
        K_prev: List of L normalized layer kernels at t-1
        K_curr: List of L normalized layer kernels at t
        eps: Numerical stability constant
        acc_dtype: Accumulator dtype (float32 recommended for stability)
        top_k_pairs: Number of top Q_lm matrices to store for KTA analysis
    
    Returns:
        HigherOrderMetrics dataclass with all computed metrics
    """
    L = len(K_prev)
    assert len(K_curr) == L and L > 0
    device = K_prev[0].device
    N = K_prev[0].shape[0]
    
    # Cast to accumulator dtype for stability
    Kp = [K.to(dtype=acc_dtype) for K in K_prev]
    Kc = [K.to(dtype=acc_dtype) for K in K_curr]
    
    # Layer differences: ΔK_l = K_{l,curr} - K_{l,prev}
    dK = [Kc[l] - Kp[l] for l in range(L)]
    
    # Global kernel change (exact): ΔK^G = K^G_curr - K^G_prev
    K_G_prev = Kp[0].clone()
    K_G_curr = Kc[0].clone()
    for l in range(1, L):
        K_G_prev = K_G_prev * Kp[l]
        K_G_curr = K_G_curr * Kc[l]
    dK_G = K_G_curr - K_G_prev
    dK_G_norm = torch.linalg.norm(dK_G, ord="fro").item()
    
    # ========== LINEAR TERMS: T_l = C_l ⊙ ΔK_l (|S|=1) ==========
    # Context products use K_prev for exact expansion
    C = compute_context_products(Kp)  # C_l = ⊙_{j≠l} K_{j,prev}
    T = [C[l] * dK[l] for l in range(L)]
    T_norms = [torch.linalg.norm(t, ord="fro").item() for t in T]
    
    T_sum = torch.zeros((N, N), device=device, dtype=acc_dtype)
    for t in T:
        T_sum = T_sum + t
    T_sum_norm = torch.linalg.norm(T_sum, ord="fro").item()
    
    # ========== PAIRWISE TERMS: Q = Σ_{l<m} C_{lm} ⊙ ΔK_l ⊙ ΔK_m (|S|=2) ==========
    Q = torch.zeros((N, N), device=device, dtype=acc_dtype)
    # Always use float32 for M_lm and A_lm regardless of kernel dtype
    M_lm = torch.zeros((L, L), device=device, dtype=torch.float32)
    
    # MEMORY EFFICIENT: Use a min-heap to track top-k pairs by norm
    # Heap entries are (norm, l, m, Q_lm_tensor)
    # We use negative norm because heapq is a min-heap
    top_pairs_heap: List[Tuple[float, int, int, torch.Tensor]] = []
    
    for l in range(L):
        for m in range(l + 1, L):
            C_lm = compute_context_exclude_two(Kp, l, m)  # ⊙_{j∉{l,m}} K_{j,prev}
            term = C_lm * dK[l] * dK[m]
            Q = Q + term
            
            # Store interaction strength in float32
            val = torch.linalg.norm(term, ord="fro").to(dtype=torch.float32).item()
            M_lm[l, m] = val
            M_lm[m, l] = val
            
            # Track top-k pairs efficiently using a min-heap
            if len(top_pairs_heap) < top_k_pairs:
                heapq.heappush(top_pairs_heap, (val, l, m, term.clone()))
            elif val > top_pairs_heap[0][0]:
                # Replace smallest if this one is larger
                heapq.heapreplace(top_pairs_heap, (val, l, m, term.clone()))
    
    Q_norm = torch.linalg.norm(Q, ord="fro").item()
    
    # ========== HIGHER-ORDER REMAINDER: R_3 = ΔK^G - T_sum - Q (|S|≥3) ==========
    R_3 = dK_G - T_sum - Q
    R_3_norm = torch.linalg.norm(R_3, ord="fro").item()
    
    # ========== ALIGNMENT MATRIX: A_lm = <T_l, T_m> / (||T_l|| ||T_m||) ==========
    # Always use float32 for alignment matrix
    A_lm = torch.zeros((L, L), device=device, dtype=torch.float32)
    for l in range(L):
        A_lm[l, l] = 1.0
        for m in range(l + 1, L):
            denom = T_norms[l] * T_norms[m]
            if denom > eps:
                inner = (T[l] * T[m]).sum().to(dtype=torch.float32).item()
                a = inner / denom
            else:
                a = 0.0
            A_lm[l, m] = a
            A_lm[m, l] = a
    
    # ========== COMPUTE RELATIVE MAGNITUDES (can exceed 1.0) ==========
    if dK_G_norm > eps:
        rho_1 = T_sum_norm / dK_G_norm
        rho_2 = Q_norm / dK_G_norm
        rho_higher = R_3_norm / dK_G_norm
    else:
        rho_1 = float('nan')
        rho_2 = float('nan')
        rho_higher = float('nan')
    
    # ========== ALIGNMENT STATISTICS ==========
    if L > 1:
        off_diag_mask = ~torch.eye(L, dtype=torch.bool, device=device)
        off_diag_values = A_lm[off_diag_mask]
        mean_off_diag = off_diag_values.mean().item()
        frac_negative = (off_diag_values < -0.1).float().mean().item()
    else:
        mean_off_diag = 0.0
        frac_negative = 0.0
    
    # Top interactions (sorted by M_lm value) for logging
    top_interactions: List[Tuple[int, int, float]] = []
    for l in range(L):
        for m in range(l + 1, L):
            top_interactions.append((l, m, float(M_lm[l, m].item())))
    top_interactions.sort(key=lambda x: -x[2])
    top_interactions = top_interactions[:10]  # Keep top 10 for logging
    
    # ========== INTERACTION DOMINANCE METRICS ==========
    # Get upper triangle of M_lm (l < m)
    M_upper = []
    for l in range(L):
        for m in range(l + 1, L):
            M_upper.append(M_lm[l, m].item())
    
    if M_upper and sum(M_upper) > eps:
        M_sum = sum(M_upper)
        M_max = max(M_upper)
        
        # D_max = max(M_lm) / sum(M_lm) - interaction dominance
        interaction_dominance = M_max / M_sum
        
        # N_eff = exp(H(p_lm)) where p_lm = M_lm / sum(M_lm)
        # H = -sum(p log p)
        p_lm = [m_val / M_sum for m_val in M_upper]
        entropy = 0.0
        for p in p_lm:
            if p > eps:
                entropy -= p * math.log(p)  # No +eps needed since we check p > eps
        # Use max(entropy, 0.0) for numerical stability
        effective_num_pairs = math.exp(max(entropy, 0.0))
    else:
        interaction_dominance = float('nan')
        effective_num_pairs = float('nan')
    
    # ========== LAYER CONTRIBUTION ENTROPY ==========
    T_norm_sum = sum(T_norms)
    if T_norm_sum > eps:
        p_l = [t / T_norm_sum for t in T_norms]
        
        # max(p_l) and argmax
        layer_contrib_max = max(p_l)
        layer_contrib_max_idx = p_l.index(layer_contrib_max)
        
        # H(p_l) = -sum(p log p)
        layer_entropy = 0.0
        for p in p_l:
            if p > eps:
                layer_entropy -= p * math.log(p)  # No +eps needed since we check p > eps
        layer_contrib_entropy = layer_entropy
    else:
        layer_contrib_entropy = float('nan')
        layer_contrib_max = float('nan')
        layer_contrib_max_idx = -1
    
    # ========== TOP Q_lm MATRICES FOR KTA ANALYSIS ==========
    # Sort heap by norm (descending) and extract top-k
    top_Q_lm: List[Tuple[int, int, torch.Tensor]] = []
    sorted_pairs = sorted(top_pairs_heap, key=lambda x: -x[0])
    for val, l, m, Q_lm_tensor in sorted_pairs:
        top_Q_lm.append((l, m, Q_lm_tensor))
    
    return HigherOrderMetrics(
        rho_1=rho_1,
        rho_2=rho_2,
        rho_higher=rho_higher,
        M_lm=M_lm,
        A_lm=A_lm,
        T_sum=T_sum,
        Q=Q,
        R_3=R_3,
        T_norms=T_norms,
        mean_off_diag_alignment=mean_off_diag,
        frac_negative_alignment=frac_negative,
        top_interactions=top_interactions,
        interaction_dominance=interaction_dominance,
        effective_num_pairs=effective_num_pairs,
        layer_contrib_entropy=layer_contrib_entropy,
        layer_contrib_max=layer_contrib_max,
        layer_contrib_max_idx=layer_contrib_max_idx,
        top_Q_lm=top_Q_lm,
    )


@torch.no_grad()
def center_kernel(K: torch.Tensor) -> torch.Tensor:
    """
    Double-centering: Kc = C K C, where C = I - 11^T/n.
    
    This is the proper kernel centering for KTA comparisons.
    """
    mean_row = K.mean(dim=1, keepdim=True)
    mean_col = K.mean(dim=0, keepdim=True)
    mean_all = K.mean()
    return K - mean_row - mean_col + mean_all


@torch.no_grad()
def compute_kta(K: torch.Tensor, labels: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Compute Kernel Target Alignment (KTA) with proper double-centering.
    
    KTA = <Kc, Yc> / (||Kc||_F ||Yc||_F)
    
    where Kc and Yc are double-centered kernel matrices.
    
    Note: For imbalanced classes, the label kernel Y_{ij} = 1[y_i == y_j]
    is still valid, but KTA scale depends on imbalance. Interpret accordingly.
    
    Args:
        K: Kernel matrix on any device
        labels: Label tensor (will be moved to same device as K)
        eps: Numerical stability constant
    
    Returns:
        KTA value in [-1, 1]
    """
    device = K.device
    # Move labels to same device as K
    labels = labels.to(device)
    
    # Create label kernel on SAME device as K
    Y = (labels[:, None] == labels[None, :]).to(dtype=torch.float32, device=device)
    
    # Double-center both kernels in float32 for stability
    Kc = center_kernel(K.to(dtype=torch.float32))
    Yc = center_kernel(Y)
    
    # Compute alignment
    numer = (Kc * Yc).sum()
    denom = torch.linalg.norm(Kc, ord="fro") * torch.linalg.norm(Yc, ord="fro")
    denom = torch.clamp(denom, min=eps)
    
    return (numer / denom).item()


@torch.no_grad()
def compute_label_relevance_decomposition(
    metrics: HigherOrderMetrics,
    labels: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Compute KTA for each decomposition component.
    
    This reveals whether higher-order structure is more label-aligned
    than the linear part.
    
    Args:
        metrics: HigherOrderMetrics from compute_higher_order_metrics
        labels: Label tensor of shape (N,)
        eps: Numerical stability constant
    
    Returns:
        Dict with KTA for linear (T_sum), pairwise (Q), and higher-order (R_3)
    """
    return {
        "kta_linear": compute_kta(metrics.T_sum, labels, eps),
        "kta_pairwise": compute_kta(metrics.Q, labels, eps),
        "kta_higher_order": compute_kta(metrics.R_3, labels, eps),
    }


@torch.no_grad()
def compute_top_pair_kta(
    metrics: HigherOrderMetrics,
    labels: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Compute KTA for each of the top interacting pairs individually.
    
    This answers: "Is the dominant interaction pair actually label-aligned
    or just an internal feedback loop?"
    
    Args:
        metrics: HigherOrderMetrics from compute_higher_order_metrics
        labels: Label tensor of shape (N,)
        eps: Numerical stability constant
    
    Returns:
        Dict with KTA for each top pair (e.g., "kta_pair_3_7": 0.15)
    """
    result = {}
    for i, (l, m, Q_lm) in enumerate(metrics.top_Q_lm):
        kta_val = compute_kta(Q_lm, labels, eps)
        result[f"kta_pair_{l}_{m}"] = kta_val
        # Also store as indexed for easy plotting
        result[f"kta_top_pair_{i}"] = kta_val
        result[f"kta_top_pair_{i}_layers"] = float(l * 100 + m)  # Encode as l*100+m
    return result


def flatten_higher_order_metrics(metrics: HigherOrderMetrics) -> Dict[str, float]:
    """Convert HigherOrderMetrics to flat dict for logging."""
    result = {
        "ho_rho_1": metrics.rho_1,
        "ho_rho_2": metrics.rho_2,
        "ho_rho_higher": metrics.rho_higher,
        "ho_mean_alignment": metrics.mean_off_diag_alignment,
        "ho_frac_neg_alignment": metrics.frac_negative_alignment,
        # Interaction dominance metrics
        "ho_interaction_dominance": metrics.interaction_dominance,
        "ho_effective_num_pairs": metrics.effective_num_pairs,
        # Layer contribution entropy
        "ho_layer_contrib_entropy": metrics.layer_contrib_entropy,
        "ho_layer_contrib_max": metrics.layer_contrib_max,
        "ho_layer_contrib_max_idx": float(metrics.layer_contrib_max_idx),
    }
    
    # Add top 10 interactions
    for i, (l, m, val) in enumerate(metrics.top_interactions):
        result[f"ho_top_interaction_{i}_layers"] = float(l * 100 + m)  # Encode as l*100+m
        result[f"ho_top_interaction_{i}_value"] = val
    
    return result
