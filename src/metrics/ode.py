"""
Deep Path Kernel Discrete-Time Product-Rule Decomposition Metrics.

This module computes topological metrics derived from a discrete-time 
product-rule decomposition of the gate kernel evolution. These metrics
characterize how the gating topology evolves during training.

Note: This is a finite-difference decomposition, not a continuous ODE.
The "ODE" prefix is kept for API compatibility but represents discrete updates.

Metrics:
    A. Mobility (μ_l): Layerwise normalized velocity of internal topology
    B. Bottleneck (β): Strength of the weakest link in the deep circuit (now normalized)
    C. Contribution (c_l): Fraction of total activity driven by each layer (sums to 1.0)
    D. Remainder (ρ): Chaos ratio measuring layer interference
    E. Coherence (γ): Ratio of |Sum| to Sum(|Norms|), measures constructive (1) vs destructive (0) interference
    F. Coherence_corr (γ_corr): Correlation between actual and predicted change
    G. Second-order fraction: Fraction of remainder explained by pairwise interactions
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch


@torch.no_grad()
def normalize_kernel(K: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Apply cosine normalization to a kernel matrix.
    
    K̃(i,j) = K(i,j) / (sqrt(K(i,i) * K(j,j)) + eps)
    
    This normalizes the kernel to [0, 1] range for binary gates.
    
    Args:
        K: Kernel matrix of shape (N, N)
        eps: Stability constant
    
    Returns:
        Normalized kernel matrix of shape (N, N)
    """
    diag = torch.diag(K)
    # sqrt(K(i,i)) for each i
    sqrt_diag = torch.sqrt(torch.clamp(diag, min=eps))
    # Outer product: sqrt(K(i,i)) * sqrt(K(j,j))
    denom = sqrt_diag.unsqueeze(1) * sqrt_diag.unsqueeze(0)
    return K / (denom + eps)


@torch.no_grad()
def compute_gram(gates: List[torch.Tensor], eps: float = 1e-12, normalize: bool = True) -> List[torch.Tensor]:
    """
    Compute layer-wise Gram matrices from gate matrices.
    
    Args:
        gates: List of L tensors, each shape (N, width) with 0/1 entries
        eps: Stability constant for normalization
        normalize: If True, apply cosine normalization to each kernel
    
    Returns:
        List of L kernel matrices, each shape (N, N)
        If normalize=True: K̃_l with entries in [0, 1]
        If normalize=False: K_l = G_l @ G_l^T (count kernel)
    """
    kernels = []
    for g in gates:
        # Ensure float32 for matrix operations
        g = g.to(dtype=torch.float32)
        # K_l = G_l @ G_l^T
        K_l = g @ g.T
        if normalize:
            K_l = normalize_kernel(K_l, eps)
        kernels.append(K_l)
    return kernels


@torch.no_grad()
def compute_global_kernel(kernels: List[torch.Tensor]) -> torch.Tensor:
    """
    Compute global gate kernel via Hadamard product of all layer kernels.
    
    K^G = K_1 ⊙ K_2 ⊙ ... ⊙ K_L
    
    Args:
        kernels: List of L kernel matrices, each shape (N, N)
    
    Returns:
        Global kernel K^G of shape (N, N)
    """
    K_global = kernels[0].clone()
    for K_l in kernels[1:]:
        K_global = K_global * K_l  # Hadamard product
    return K_global


@torch.no_grad()
def compute_context_kernel(kernels: List[torch.Tensor], exclude_idx: int) -> torch.Tensor:
    """
    Compute context kernel for layer l by taking Hadamard product of all OTHER layers.
    
    C_l = ⊙_{j ≠ l} K_j
    
    This is the alignment of all layers except layer l.
    
    Args:
        kernels: List of L kernel matrices
        exclude_idx: Index of layer to exclude
    
    Returns:
        Context kernel C_l of shape (N, N)
    """
    if len(kernels) == 1:
        # Only one layer: context is identity-like (all ones)
        return torch.ones_like(kernels[0])
    
    result = None
    for i, K_l in enumerate(kernels):
        if i == exclude_idx:
            continue
        if result is None:
            result = K_l.clone()
        else:
            result = result * K_l
    
    return result


@torch.no_grad()
def compute_context_kernel_normalized(
    raw_kernels: List[torch.Tensor], 
    exclude_idx: int, 
    eps: float = 1e-12
) -> torch.Tensor:
    """
    Compute context kernel using Option B: normalize only once at the end.
    
    Steps:
    1. K_l^raw = G_l @ G_l^T (raw overlap, unnormalized)
    2. C_l^raw = ⊙_{j≠l} K_j^raw (Hadamard product of raw kernels)
    3. C_l = cosine_normalize(C_l^raw) (normalize final context kernel)
    
    This avoids double normalization issues and ensures proper scaling.
    
    Args:
        raw_kernels: List of L raw (unnormalized) kernel matrices
        exclude_idx: Index of layer to exclude
        eps: Small constant for numerical stability
    
    Returns:
        Normalized context kernel C_l of shape (N, N) with diag = 1
    """
    if len(raw_kernels) == 1:
        # Only one layer: context is identity-like (all ones)
        return torch.ones_like(raw_kernels[0])
    
    # Step 1 & 2: Compute raw context kernel via Hadamard product
    C_raw = None
    for i, K_raw in enumerate(raw_kernels):
        if i == exclude_idx:
            continue
        # Validate input kernel
        if torch.any(torch.isnan(K_raw)) or torch.any(torch.isinf(K_raw)):
            # Replace NaN/inf with 0 to prevent propagation
            K_raw = torch.nan_to_num(K_raw, nan=0.0, posinf=0.0, neginf=0.0)
        if C_raw is None:
            C_raw = K_raw.clone()
        else:
            C_raw = C_raw * K_raw  # Hadamard product
            # Check for NaN/inf after Hadamard product
            if torch.any(torch.isnan(C_raw)) or torch.any(torch.isinf(C_raw)):
                # If product produces NaN/inf, clamp to prevent propagation
                C_raw = torch.nan_to_num(C_raw, nan=0.0, posinf=C_raw[~torch.isinf(C_raw)].max().item() if torch.any(~torch.isinf(C_raw)) else 0.0, neginf=0.0)
    
    # Ensure diagonal is positive for normalization
    diag = torch.diag(C_raw)
    if torch.any(diag <= 0):
        # If diagonal has zeros or negatives, add small regularization
        C_raw = C_raw + eps * torch.eye(C_raw.shape[0], device=C_raw.device, dtype=C_raw.dtype)
    
    # Step 3: Cosine-normalize the final context kernel
    return normalize_kernel(C_raw, eps)


@torch.no_grad()
def compute_context_kernel_geo(kernels: List[torch.Tensor], exclude_idx: int, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute depth-normalized context kernel using geometric mean instead of raw product.
    
    C_l^(geo) = exp(1/(L-1) * sum_{j≠l} log(K_j + ε))
    
    This preserves multiplicative meaning but removes exponential shrinkage with depth.
    
    Args:
        kernels: List of L kernel matrices
        exclude_idx: Index of layer to exclude
        eps: Small constant for numerical stability
    
    Returns:
        Geometric mean context kernel C_l^(geo) of shape (N, N)
    """
    if len(kernels) == 1:
        # Only one layer: context is identity-like (all ones)
        return torch.ones_like(kernels[0])
    
    logs = []
    for i, K in enumerate(kernels):
        if i == exclude_idx:
            continue
        logs.append(torch.log(K.clamp_min(eps)))
    
    if len(logs) == 0:
        return torch.ones_like(kernels[0])
    
    logC = sum(logs) / max(1, len(logs))
    return torch.exp(logC)


@torch.no_grad()
def compute_context_kernel_exclude_two(kernels: List[torch.Tensor], exclude_l: int, exclude_m: int) -> torch.Tensor:
    """
    Compute context kernel excluding two layers (for second-order terms).
    
    C_{l,m} = ⊙_{j ∉ {l, m}} K_j
    
    Args:
        kernels: List of L kernel matrices
        exclude_l: First index to exclude
        exclude_m: Second index to exclude
    
    Returns:
        Context kernel C_{l,m} of shape (N, N)
    """
    if len(kernels) <= 2:
        # Two or fewer layers: context excluding two is all ones
        return torch.ones_like(kernels[0])
    
    result = None
    for i, K_l in enumerate(kernels):
        if i == exclude_l or i == exclude_m:
            continue
        if result is None:
            result = K_l.clone()
        else:
            result = result * K_l
    
    return result


@torch.no_grad()
def compute_midpoint_kernels(K_prev: List[torch.Tensor], K_curr: List[torch.Tensor]) -> List[torch.Tensor]:
    """
    Compute midpoint kernels for symmetric linearization.
    
    K_l^mid = (K_l^(t) + K_l^(t-1)) / 2
    
    Args:
        K_prev: List of kernels at t-1
        K_curr: List of kernels at t
    
    Returns:
        List of midpoint kernels
    """
    return [(K_prev[l] + K_curr[l]) / 2 for l in range(len(K_prev))]


@torch.no_grad()
def compute_ode_metrics(
    gates_prev: List[torch.Tensor],
    gates_curr: List[torch.Tensor],
    eps: float = 1e-12,
    small_change_threshold: float = 1e-8,
) -> Dict[str, float]:
    """
    Compute discrete-time product-rule decomposition metrics.
    
    These metrics characterize how the gating topology evolves between
    two checkpoints (time steps) using a first-order Taylor expansion
    of the Hadamard product.
    
    Improvements over naive implementation:
    - A) Cosine-normalized layer kernels for scale-invariant metrics
    - B) Symmetric midpoint linearization for better approximation quality
    - C) NaN for remainder when change is below threshold (avoids unstable ratios)
    - D) Second-order fraction diagnostic
    
    Args:
        gates_prev: List of L tensors, each shape (N, width). Gate matrices from step t-1.
        gates_curr: List of L tensors, each shape (N, width). Gate matrices from step t.
        eps: Stability constant for numerical stability.
        small_change_threshold: Threshold below which remainder is set to NaN.
    
    Returns:
        Dictionary with flattened metrics:
            - mobility_0, mobility_1, ...: Per-layer mobility μ_l
            - bottleneck: Scalar β (weakest link strength, now normalized)
            - contribution_0, contribution_1, ...: Per-layer contribution c_l (sum to 1.0)
            - remainder: Scalar ρ (chaos ratio, NaN if change too small)
            - coherence: Scalar γ (1.0=constructive, 0.0=destructive interference)
            - coherence_corr: Scalar γ_corr, correlation between actual and predicted change
            - delta_norm: ||ΔK^G||_F for filtering small-change steps
            - second_order_frac: Fraction of remainder explained by pairwise interactions
    """
    L = len(gates_prev)
    assert len(gates_curr) == L, "Mismatched number of layers"
    
    result: Dict[str, float] = {}
    
    # ========== IMPROVEMENT A: Cosine-normalized layer kernels ==========
    # This makes β comparable across architectures and prevents scaling issues
    K_prev = compute_gram(gates_prev, eps, normalize=True)  # Normalized kernels at t-1
    K_curr = compute_gram(gates_curr, eps, normalize=True)  # Normalized kernels at t
    
    # Also compute unnormalized for mobility (relative change in count space)
    K_prev_raw = compute_gram(gates_prev, eps, normalize=False)
    K_curr_raw = compute_gram(gates_curr, eps, normalize=False)
    
    # Layer differences (on normalized kernels)
    delta_K = [K_curr[l] - K_prev[l] for l in range(L)]
    
    # ========== IMPROVEMENT B: Symmetric midpoint linearization ==========
    # C_l^mid = ⊙_{j ≠ l} (K_j^(t) + K_j^(t-1)) / 2
    # This improves the quality of the first-order approximation
    K_mid = compute_midpoint_kernels(K_prev, K_curr)
    
    # Also compute raw midpoint kernels for Option B context kernel computation
    K_mid_raw = compute_midpoint_kernels(K_prev_raw, K_curr_raw)
    
    # Compute global kernels (on normalized)
    K_G_prev = compute_global_kernel(K_prev)
    K_G_curr = compute_global_kernel(K_curr)
    delta_K_G = K_G_curr - K_G_prev
    
    # ==================== GLOBAL KERNEL ENERGY AND PARTICIPATION RATIO ====================
    # Compute Energy and Participation Ratio for the Global Kernel
    # This represents the effective end-to-end collapse state
    if K_G_curr.shape[0] > 0:
        N = K_G_curr.shape[0]
        # Centering matrix: H = I - (1/N) * ones(N, N)
        I = torch.eye(N, device=K_G_curr.device, dtype=K_G_curr.dtype)
        ones_matrix = torch.ones(N, N, device=K_G_curr.device, dtype=K_G_curr.dtype)
        H = I - (1.0 / N) * ones_matrix
        
        # Center the Global Kernel: K_G_cent = H @ K_G_curr @ H
        K_G_cent = H @ K_G_curr @ H
        
        # Add small regularization for numerical stability
        K_G_cent_psd = K_G_cent + eps * I
        
        # Energy: E_global = tr(K_G_cent) / (N-1) ∈ [0,1]
        try:
            trace_G = torch.trace(K_G_cent_psd).item()
            global_energy = trace_G / max(N - 1, 1)
            result["ode_global_energy"] = global_energy
            
            # Off-diagonal structured energy: E_global^off = ||K_G_cent - diag(K_G_cent)||_F² / (N(N-1))
            try:
                K_G_cent_off = K_G_cent_psd.clone()
                K_G_cent_off.fill_diagonal_(0.0)  # Remove diagonal
                norm_off_sq_G = torch.linalg.norm(K_G_cent_off, ord='fro').item() ** 2
                global_energy_off = norm_off_sq_G / max(N * (N - 1), 1)
                result["ode_global_energy_off"] = global_energy_off
            except Exception:
                result["ode_global_energy_off"] = float('nan')
            
            # Participation ratio: r_PR_global = (tr(K_G_cent))² / tr((K_G_cent)²) ∈ [1, N-1]
            try:
                trace_sq_G = trace_G * trace_G
                K_G_cent_sq = K_G_cent_psd @ K_G_cent_psd
                trace_K_G_sq = torch.trace(K_G_cent_sq).item()
                if trace_K_G_sq > eps:
                    r_PR_global = trace_sq_G / trace_K_G_sq
                    # Clamp to valid range [1, N-1]
                    r_PR_global = max(1.0, min(r_PR_global, float(N - 1)))
                else:
                    r_PR_global = float('nan')
                result["ode_r_PR_min_global"] = r_PR_global
                
                # Normalized version: r̃_global = (r_PR_global - 1) / ((N-1) - 1) ∈ [0,1]
                if N > 1:
                    result["ode_r_PR_min_global_norm"] = (r_PR_global - 1.0) / float(N - 2)
                else:
                    result["ode_r_PR_min_global_norm"] = float('nan')
            except Exception:
                result["ode_r_PR_min_global"] = float('nan')
                result["ode_r_PR_min_global_norm"] = float('nan')
        except Exception:
            result["ode_global_energy"] = float('nan')
            result["ode_global_energy_off"] = float('nan')
            result["ode_r_PR_min_global"] = float('nan')
            result["ode_r_PR_min_global_norm"] = float('nan')
    else:
        result["ode_global_energy"] = float('nan')
        result["ode_global_energy_off"] = float('nan')
        result["ode_r_PR_min_global"] = float('nan')
        result["ode_r_PR_min_global_norm"] = float('nan')
    
    # Context kernels using midpoint for symmetric linearization
    C_mid = [compute_context_kernel(K_mid, l) for l in range(L)]
    
    # Linear terms with midpoint context: T_l = C_l^mid ⊙ ΔK_l
    T = [C_mid[l] * delta_K[l] for l in range(L)]
    
    # Sum of linear terms (first-order approximation)
    T_sum = T[0].clone()
    for l in range(1, L):
        T_sum = T_sum + T[l]
    
    # Pre-compute norms
    T_norms = [torch.linalg.norm(t, ord='fro').item() for t in T]
    sum_of_T_norms = sum(T_norms)
    T_sum_norm = torch.linalg.norm(T_sum, ord='fro').item()
    delta_K_G_norm = torch.linalg.norm(delta_K_G, ord='fro').item()
    
    # ========== IMPROVEMENT C: Log ||ΔK^G|| for filtering ==========
    result["ode_delta_norm"] = delta_K_G_norm
    
    # ==================== METRIC A: Layerwise Mobility ====================
    # μ_l = ||ΔK_l||_F / (||K_l^(t-1)||_F + eps)
    # Computed on RAW (unnormalized) kernels for meaningful velocity
    mobilities = []
    for l in range(L):
        delta_raw = K_curr_raw[l] - K_prev_raw[l]
        delta_norm = torch.linalg.norm(delta_raw, ord='fro').item()
        K_prev_norm = torch.linalg.norm(K_prev_raw[l], ord='fro').item()
        mu_l = delta_norm / (K_prev_norm + eps)
        mobilities.append(mu_l)
        result[f"ode_mobility_{l}"] = mu_l
    
    if mobilities:
        result["ode_mobility_mean"] = sum(mobilities) / len(mobilities)
        result["ode_mobility_max"] = max(mobilities)
    
    # ==================== METRIC B: Context Bottleneck ====================
    # β = min_l ||C_l^mid||_F
    # Now computed on NORMALIZED kernels, so values are meaningful
    context_norms = [torch.linalg.norm(c, ord='fro').item() for c in C_mid]
    for l in range(L):
        result[f"ode_context_norm_{l}"] = context_norms[l]
    result["ode_bottleneck"] = min(context_norms) if context_norms else 0.0
    
    # ==================== METRIC B1: Centered Context Bottleneck ====================
    # β_cent = min_l ||H C_l^mid H||_F
    # H = I - (1/N) * ones(N, N) is the centering matrix
    # This removes the constant component and measures structured context
    # 
    # IMPORTANT: For energy computation, use Option B:
    # 1. Compute raw context kernels: C_l^raw = ⊙_{j≠l} K_j^raw
    # 2. Normalize final context: C_l = cosine_normalize(C_l^raw)
    # 3. Center: C_l^c = H C_l H
    if len(C_mid) > 0 and C_mid[0].shape[0] > 0:
        N = C_mid[0].shape[0]
        # Validate K_mid_raw before computing context kernels
        for l_idx, K_raw in enumerate(K_mid_raw):
            if torch.any(torch.isnan(K_raw)) or torch.any(torch.isinf(K_raw)):
                print(f"[DEBUG] K_mid_raw[{l_idx}] contains NaN/inf! NaN count: {torch.sum(torch.isnan(K_raw)).item()}, inf count: {torch.sum(torch.isinf(K_raw)).item()}")
                # Replace NaN/inf with 0
                K_mid_raw[l_idx] = torch.nan_to_num(K_mid_raw[l_idx], nan=0.0, posinf=0.0, neginf=0.0)
        # Compute context kernels using Option B (raw -> Hadamard -> normalize)
        C_mid_normalized = []
        for l in range(L):
            try:
                C_l = compute_context_kernel_normalized(K_mid_raw, l, eps)
                # Validate result
                if torch.any(torch.isnan(C_l)) or torch.any(torch.isinf(C_l)):
                    print(f"[DEBUG] compute_context_kernel_normalized for layer {l} returned NaN/inf! Replacing with identity.")
                    # Replace with identity matrix (all ones, diag=1) as fallback
                    C_l = torch.ones_like(C_mid[0]) if len(C_mid) > 0 else torch.eye(N, device=K_mid_raw[0].device, dtype=K_mid_raw[0].dtype)
                C_mid_normalized.append(C_l)
            except Exception as e:
                print(f"[DEBUG] compute_context_kernel_normalized for layer {l} failed: {e}")
                # Fallback to identity matrix
                C_mid_normalized.append(torch.ones_like(C_mid[0]) if len(C_mid) > 0 else torch.eye(N, device=K_mid_raw[0].device, dtype=K_mid_raw[0].dtype))
        
        # Ensure C_mid_normalized is not empty and has valid shape
        # Debug: always print to understand what's happening
        if not C_mid_normalized:
            print(f"[DEBUG compute_ode_metrics] C_mid_normalized is None or empty list")
        elif C_mid_normalized[0].shape[0] == 0:
            print(f"[DEBUG compute_ode_metrics] C_mid_normalized[0].shape[0] == 0, shape={C_mid_normalized[0].shape}")
        else:
            print(f"[DEBUG compute_ode_metrics] Conditional PASSED: L={len(C_mid_normalized)}, N={C_mid_normalized[0].shape[0]}")
        
        if C_mid_normalized and C_mid_normalized[0].shape[0] > 0:
            # Centering matrix: H = I - (1/N) * ones(N, N)
            # This subtracts the mean from each row and column
            # Use device/dtype from C_mid_normalized to ensure compatibility
            I = torch.eye(N, device=C_mid_normalized[0].device, dtype=C_mid_normalized[0].dtype)
            ones_matrix = torch.ones(N, N, device=C_mid_normalized[0].device, dtype=C_mid_normalized[0].dtype)
            H = I - (1.0 / N) * ones_matrix
            
            centered_context_norms = []
            energy_values = []  # For normalized bottleneck
            energy_off_values = []  # Off-diagonal structured energy
            concentration_values = []  # For normalized bottleneck
            participation_ratios = []  # For r_PR_min metric
            
            for l_idx, c in enumerate(C_mid_normalized):
                try:
                    # Ensure device/dtype compatibility
                    c = c.to(device=H.device, dtype=H.dtype)
                    
                    # Validate input matrices before computation
                    if torch.any(torch.isnan(c)) or torch.any(torch.isinf(c)):
                        if l_idx == 0:
                            print(f"[DEBUG] Layer {l_idx}: c contains NaN/inf! c has {torch.sum(torch.isnan(c)).item()} NaN, {torch.sum(torch.isinf(c)).item()} inf")
                        # Replace NaN/inf with 0
                        c = torch.nan_to_num(c, nan=0.0, posinf=1.0, neginf=0.0)
                    
                    if torch.any(torch.isnan(H)) or torch.any(torch.isinf(H)):
                        if l_idx == 0:
                            print(f"[DEBUG] Layer {l_idx}: H contains NaN/inf!")
                        raise ValueError("H matrix contains NaN/inf - this should not happen")
                    
                    # Compute H C H
                    HC = H @ c
                    # Check for NaN/inf in intermediate result
                    if torch.any(torch.isnan(HC)) or torch.any(torch.isinf(HC)):
                        if l_idx == 0:
                            print(f"[DEBUG] Layer {l_idx}: HC contains NaN/inf after H @ c")
                        HC = torch.nan_to_num(HC, nan=0.0, posinf=1.0, neginf=0.0)
                    
                    HCH = HC @ H
                    # Check for NaN/inf in final result
                    if torch.any(torch.isnan(HCH)) or torch.any(torch.isinf(HCH)):
                        if l_idx == 0:
                            print(f"[DEBUG] Layer {l_idx}: HCH contains NaN/inf after HC @ H")
                            print(f"[DEBUG] HCH stats: min={HCH.min().item():.6e}, max={HCH.max().item():.6e}, mean={HCH.mean().item():.6e}")
                        # Replace NaN/inf with 0
                        HCH = torch.nan_to_num(HCH, nan=0.0, posinf=HCH[~torch.isinf(HCH)].max().item() if torch.any(~torch.isinf(HCH)) else 0.0, neginf=0.0)
                    
                    # Frobenius norm
                    norm = torch.linalg.norm(HCH, ord='fro').item()
                    # Validate norm
                    if norm != norm or norm == float('inf') or norm == float('-inf'):
                        if l_idx == 0:
                            print(f"[DEBUG] Layer {l_idx}: norm is invalid: {norm}")
                        norm = 0.0  # Fallback to 0 if invalid
                    centered_context_norms.append(norm)
                    
                    # For normalized bottleneck: ensure PSD (add small regularization if needed)
                    # HCH should be PSD if C is PSD (Schur product theorem)
                    # But add small regularization for numerical stability
                    # Use adaptive regularization: check condition number estimate
                    # For large matrices (N > 100), use larger regularization to avoid ill-conditioning
                    reg_eps = max(eps, 1e-8 if N < 100 else 1e-7)
                    HCH_psd = HCH + reg_eps * I
                    
                    # Energy: E_ℓ = tr(C_ℓ^c) / (N-1) ∈ [0,1]
                    try:
                        trace = torch.trace(HCH_psd).item()
                        E_l = trace / max(N - 1, 1)  # Clamp to avoid division by zero
                        energy_values.append(E_l)
                        
                        # Off-diagonal structured energy: E_ℓ^off = ||C_ℓ^c - diag(C_ℓ^c)||_F² / (N(N-1))
                        try:
                            HCH_off = HCH_psd.clone()
                            HCH_off.fill_diagonal_(0.0)  # Remove diagonal
                            norm_off_sq = torch.linalg.norm(HCH_off, ord='fro').item() ** 2
                            E_l_off = norm_off_sq / max(N * (N - 1), 1)
                            energy_off_values.append(E_l_off)
                        except Exception:
                            energy_off_values.append(float('nan'))
                        
                        # Participation ratio: r_PR,ℓ = (tr(C_ℓ^c))² / tr((C_ℓ^c)²) ∈ [1, N-1]
                        try:
                            trace_sq = trace * trace
                            HCH_sq = HCH_psd @ HCH_psd
                            trace_HCH_sq = torch.trace(HCH_sq).item()
                            if trace_HCH_sq > eps:
                                r_PR_l = trace_sq / trace_HCH_sq
                                # Clamp to valid range [1, N-1]
                                r_PR_l = max(1.0, min(r_PR_l, float(N - 1)))
                            else:
                                r_PR_l = float('nan')
                            participation_ratios.append(r_PR_l)
                        except Exception:
                            participation_ratios.append(float('nan'))
                        
                        # Concentration: Q_ℓ = λ_max(C_ℓ^c) / (tr(C_ℓ^c) + ε) ∈ [0,1]
                        try:
                            # Try standard eigendecomposition first
                            eigenvals = torch.linalg.eigvalsh(HCH_psd)  # Real eigenvalues for PSD matrix
                            lambda_max = eigenvals[-1].item()  # Largest eigenvalue
                            Q_l = lambda_max / (trace + eps)
                        except Exception:
                            # If eigendecomposition fails (ill-conditioned), use power iteration as fallback
                            try:
                                # Power iteration to get largest eigenvalue: v = A @ v / ||A @ v||
                                # HCH_psd is PSD, so this should converge to the largest eigenvalue
                                v = torch.randn(N, device=HCH_psd.device, dtype=HCH_psd.dtype)
                                v = v / torch.norm(v)
                                lambda_max = 0.0
                                for iter_idx in range(15):  # Usually converges in a few iterations, use more for stability
                                    v_new = HCH_psd @ v
                                    v_norm = torch.norm(v_new)
                                    if v_norm < 1e-12:  # Matrix is effectively zero
                                        lambda_max = 0.0
                                        break
                                    v = v_new / v_norm
                                    # Compute Rayleigh quotient: λ = v^T A v (for PSD matrices, this converges to λ_max)
                                    Av = HCH_psd @ v
                                    lambda_max = (v @ Av).item()  # Use v @ (A @ v) instead of v.T @ A @ v
                                    # Check for convergence (optional, but helps) - skip for now to avoid errors
                                    # if iter_idx > 5 and abs(lambda_max - (v_new @ Av / (v_norm * v_norm)).item()) < 1e-6:
                                    #     break
                                # Ensure lambda_max is valid
                                if lambda_max != lambda_max or lambda_max == float('inf') or lambda_max == float('-inf'):
                                    raise ValueError(f"Power iteration produced invalid lambda_max: {lambda_max}")
                                Q_l = lambda_max / (trace + eps)
                                Q_l = min(max(Q_l, 0.0), 1.0)  # Clamp to [0,1]
                            except Exception:
                                # If even power iteration fails, use Frobenius norm as proxy
                                # For PSD matrices: λ_max ≤ ||A||_F / sqrt(rank), but rank ≤ N
                                # Use a conservative estimate
                                try:
                                    fro_norm = torch.linalg.norm(HCH_psd, ord='fro').item()
                                    # Conservative upper bound: λ_max ≤ ||A||_F
                                    lambda_max_est = min(fro_norm, trace * 2.0)  # Shouldn't exceed trace * N, but be conservative
                                    Q_l = lambda_max_est / (trace + eps)
                                    Q_l = min(Q_l, 1.0)  # Clamp to [0,1]
                                except Exception:
                                    # Last resort: use trace-based estimate
                                    # For PSD matrices: λ_max ≥ trace / N (since trace = sum of eigenvalues)
                                    # Use trace / N as a conservative lower bound
                                    Q_l = (trace / N) / (trace + eps) if trace > 0 else 0.0
                                    Q_l = min(Q_l, 1.0)  # Clamp to [0,1]
                        concentration_values.append(Q_l)
                    except Exception as e:
                        # If trace computation fails, skip this layer
                        energy_values.append(float('nan'))
                        energy_off_values.append(float('nan'))
                        concentration_values.append(float('nan'))
                        participation_ratios.append(float('nan'))
                        # Debug: print exception for first layer only
                        if l_idx == 0:
                            import traceback
                            print(f"[DEBUG] Layer {l_idx} trace computation failed: {type(e).__name__}: {e}")
                            traceback.print_exc()
                        # Always append to centered_context_norms even if trace fails
                        # (norm was already computed successfully above)
                except Exception as e:
                    # If matrix multiplication fails, skip this layer
                    centered_context_norms.append(0.0)
                    energy_values.append(float('nan'))
                    energy_off_values.append(float('nan'))
                    concentration_values.append(float('nan'))
                    participation_ratios.append(float('nan'))
                    # Debug: print exception for first layer only
                    if l_idx == 0:
                        import traceback
                        print(f"[DEBUG] Layer {l_idx} matrix multiplication failed: {type(e).__name__}: {e}")
                        print(f"[DEBUG] H shape: {H.shape}, H device: {H.device}, H dtype: {H.dtype}")
                        print(f"[DEBUG] c shape: {c.shape}, c device: {c.device}, c dtype: {c.dtype}")
                        traceback.print_exc()
            
            # Normalized centered bottleneck per layer: β_norm_ℓ = E_ℓ · Q_ℓ ∈ [0,1]
            normalized_bottlenecks = []
            if energy_values and concentration_values:
                for E, Q in zip(energy_values, concentration_values):
                    if isinstance(E, float) and (E != E or E == float('inf') or E == float('-inf')):
                        normalized_bottlenecks.append(float('nan'))
                    elif isinstance(Q, float) and (Q != Q or Q == float('inf') or Q == float('-inf')):
                        normalized_bottlenecks.append(float('nan'))
                    else:
                        normalized_bottlenecks.append(E * Q)
            
            for l in range(L):
                result[f"ode_context_norm_cent_{l}"] = centered_context_norms[l] if l < len(centered_context_norms) else 0.0
                result[f"ode_context_energy_{l}"] = energy_values[l] if l < len(energy_values) else float('nan')
                result[f"ode_context_energy_off_{l}"] = energy_off_values[l] if l < len(energy_off_values) else float('nan')
                result[f"ode_context_concentration_{l}"] = concentration_values[l] if l < len(concentration_values) else float('nan')
                result[f"ode_bottleneck_norm_{l}"] = normalized_bottlenecks[l] if l < len(normalized_bottlenecks) else 0.0
            
            result["ode_bottleneck_cent"] = min(centered_context_norms) if centered_context_norms else 0.0
            
            # Normalized centered bottleneck: β_norm = min_ℓ (E_ℓ · Q_ℓ) ∈ [0,1]
            result["ode_bottleneck_norm"] = min(normalized_bottlenecks) if normalized_bottlenecks else 0.0
            
            # Participation ratio minimum: r_PR_min = min_ℓ r_PR,ℓ ∈ [1, N-1]
            # More robust than λ_max/tr, measures effective number of active eigenmodes
            valid_r_PR = [r for r in participation_ratios if not (isinstance(r, float) and (r != r or r == float('inf') or r == float('-inf')))]
            if valid_r_PR:
                result["ode_r_PR_min"] = min(valid_r_PR)
                # Optional normalized version: r̃_min = (r_PR_min - 1) / ((N-1) - 1) ∈ [0,1]
                if N > 1:
                    result["ode_r_PR_min_norm"] = (result["ode_r_PR_min"] - 1.0) / float(N - 2)
                else:
                    result["ode_r_PR_min_norm"] = float('nan')
            else:
                result["ode_r_PR_min"] = float('nan')
                result["ode_r_PR_min_norm"] = float('nan')
            
            # Energy minimum: E_min = min_ℓ E_ℓ ∈ [0,1]
            valid_energies = [e for e in energy_values if not (isinstance(e, float) and (e != e or e == float('inf') or e == float('-inf')))]
            if not valid_energies:
                print(f"[DEBUG] No valid energies! energy_values length: {len(energy_values)}, first few: {energy_values[:3] if energy_values else 'empty'}")
            if valid_energies:
                result["ode_E_min"] = min(valid_energies)
            else:
                result["ode_E_min"] = float('nan')
            
            # Off-diagonal energy minimum: E_min_off = min_ℓ E_ℓ^off ∈ [0,1]
            valid_energies_off = [e for e in energy_off_values if not (isinstance(e, float) and (e != e or e == float('inf') or e == float('-inf')))]
            if valid_energies_off:
                result["ode_E_min_off"] = min(valid_energies_off)
            else:
                result["ode_E_min_off"] = float('nan')
            
            # ==================== METRIC: Geometric Mean Context Energy ====================
            # Compute depth-normalized context kernels using geometric mean
            # C_l^(geo) = exp(1/(L-1) * sum_{j≠l} log(K_j + ε))
            # IMPORTANT: Geometric mean must be computed in similarity space (cosine-normalized kernels),
            # otherwise outputs are unbounded and energy is not in [0,1].
            C_mid_geo = [compute_context_kernel_geo(K_mid, l, eps) for l in range(L)]
            
            # Defensive check: ensure geometric mean kernels are properly normalized (diag ≈ 1)
            # This is critical: if inputs are raw kernels, diag will be >> 1 and energy will be unbounded
            for l, c_geo in enumerate(C_mid_geo):
                diag = torch.diag(c_geo)
                diag_mean = diag.mean().item()
                diag_max_diff = (diag - torch.ones_like(diag)).abs().max().item()
                # If diagonal is way off (e.g., > 10), this indicates raw kernels were used - raise error
                if diag_mean > 10.0 or diag_max_diff > 5.0:
                    raise ValueError(
                        f"Geometric mean context kernel at layer {l} has diag mean={diag_mean:.2f}, "
                        f"max_diff={diag_max_diff:.2f}. This suggests raw (unnormalized) kernels were used. "
                        f"Geometric mean must be computed on cosine-normalized kernels (diag=1) for energy ∈ [0,1]."
                    )
                # For smaller deviations, just ensure we're close (tolerance for numerical precision)
                if not torch.allclose(diag, torch.ones_like(diag), atol=1e-2):
                    # This might indicate a numerical issue or edge case
                    pass
            
            # Compute energies on geometric mean context kernels
            energy_geo_values = []
            for c_geo in C_mid_geo:
                # Ensure device/dtype compatibility with H
                c_geo = c_geo.to(device=H.device, dtype=H.dtype)
                # Compute H C_geo H
                HC_geo = H @ c_geo
                HCH_geo = HC_geo @ H
                # Add small regularization for numerical stability
                HCH_geo_psd = HCH_geo + eps * I
                
                # Energy: E_ℓ^(geo) = tr(C_ℓ^(geo,c)) / (N-1) ∈ [0,1]
                try:
                    trace_geo = torch.trace(HCH_geo_psd).item()
                    E_l_geo = trace_geo / max(N - 1, 1)
                    energy_geo_values.append(E_l_geo)
                except Exception:
                    energy_geo_values.append(float('nan'))
            
            # Store per-layer geometric mean energy
            for l in range(L):
                result[f"ode_context_energy_geo_{l}"] = energy_geo_values[l] if l < len(energy_geo_values) else float('nan')
            
            # Geometric mean energy minimum: E_min_geo = min_ℓ E_ℓ^(geo) ∈ [0,1]
            valid_energies_geo = [e for e in energy_geo_values if not (isinstance(e, float) and (e != e or e == float('inf') or e == float('-inf')))]
            if valid_energies_geo:
                result["ode_E_min_geo"] = min(valid_energies_geo)
            else:
                result["ode_E_min_geo"] = float('nan')
    else:
        for l in range(L):
            result[f"ode_context_norm_cent_{l}"] = 0.0
            result[f"ode_context_energy_{l}"] = 0.0
            result[f"ode_context_energy_off_{l}"] = 0.0
            result[f"ode_context_energy_geo_{l}"] = 0.0
            result[f"ode_context_concentration_{l}"] = 0.0
            result[f"ode_bottleneck_norm_{l}"] = 0.0
        result["ode_bottleneck_cent"] = 0.0
        result["ode_bottleneck_norm"] = 0.0
        result["ode_r_PR_min"] = float('nan')
        result["ode_r_PR_min_norm"] = float('nan')
        result["ode_E_min"] = float('nan')
        result["ode_E_min_off"] = float('nan')
        result["ode_E_min_geo"] = float('nan')
    
    # ==================== METRIC B2: Off-Diagonal Bottleneck ====================
    # β_off = min_l ||C_l - diag(C_l)||_F
    # This ignores the diagonal and focuses on pairwise structure
    off_diag_context_norms = []
    for c in C_mid:
        # Remove diagonal: set diagonal to zero
        C_off_diag = c.clone()
        C_off_diag.fill_diagonal_(0.0)
        # Frobenius norm of off-diagonal part
        norm = torch.linalg.norm(C_off_diag, ord='fro').item()
        off_diag_context_norms.append(norm)
    
    for l in range(L):
        result[f"ode_context_norm_off_{l}"] = off_diag_context_norms[l]
    result["ode_bottleneck_off"] = min(off_diag_context_norms) if off_diag_context_norms else 0.0
    
    # ==================== METRIC C: Layer Contribution ====================
    # c_l = ||T_l||_F / Σ_l ||T_l||_F
    for l in range(L):
        if sum_of_T_norms > eps:
            c_l = T_norms[l] / sum_of_T_norms
        else:
            c_l = 1.0 / L
        result[f"ode_contribution_{l}"] = c_l
    
    # ==================== METRIC D: Remainder (Chaos Ratio) ====================
    # ρ = ||ΔK^G - ∑_l T_l||_F / ||ΔK^G||_F
    # IMPROVEMENT C: Set to NaN when ||ΔK^G|| is below threshold
    remainder_matrix = delta_K_G - T_sum
    remainder_norm = torch.linalg.norm(remainder_matrix, ord='fro').item()
    
    if delta_K_G_norm > small_change_threshold:
        result["ode_remainder"] = remainder_norm / delta_K_G_norm
    else:
        result["ode_remainder"] = float("nan")
    
    # ==================== METRIC E: Coherence ====================
    # γ = ||∑_l T_l||_F / Σ_l ||T_l||_F
    if sum_of_T_norms > eps:
        result["ode_coherence"] = T_sum_norm / sum_of_T_norms
    else:
        result["ode_coherence"] = 1.0
    
    # ==================== METRIC F: Coherence Correlation ====================
    # γ_corr = corr(vec(ΔK_t), vec(ΔK̂_t))
    vec_actual = delta_K_G.flatten()
    vec_predicted = T_sum.flatten()
    
    mean_actual = vec_actual.mean()
    mean_predicted = vec_predicted.mean()
    vec_actual_centered = vec_actual - mean_actual
    vec_predicted_centered = vec_predicted - mean_predicted
    
    cov = (vec_actual_centered * vec_predicted_centered).sum()
    std_actual = torch.sqrt((vec_actual_centered ** 2).sum())
    std_predicted = torch.sqrt((vec_predicted_centered ** 2).sum())
    
    denom = std_actual * std_predicted
    if denom.item() > eps:
        result["ode_coherence_corr"] = (cov / denom).item()
    else:
        result["ode_coherence_corr"] = 1.0 if (vec_actual - vec_predicted).abs().sum().item() < eps else 0.0
    
    # ========== IMPROVEMENT D: Second-order fraction ==========
    # Exact expansion: ΔK^G = Σ_l C_l ⊙ ΔK_l + Σ_{l<m} C_{l,m} ⊙ ΔK_l ⊙ ΔK_m + ...
    # Second-order term: Σ_{l<m} C_{l,m}^mid ⊙ ΔK_l ⊙ ΔK_m
    # This tells us if "chaos" is mostly pairwise or higher-order
    
    if L >= 2 and remainder_norm > eps:
        second_order_sum = torch.zeros_like(delta_K_G)
        for l in range(L):
            for m in range(l + 1, L):
                # C_{l,m} = context excluding both l and m
                C_lm = compute_context_kernel_exclude_two(K_mid, l, m)
                # Second-order term: C_{l,m} ⊙ ΔK_l ⊙ ΔK_m
                second_order_term = C_lm * delta_K[l] * delta_K[m]
                second_order_sum = second_order_sum + second_order_term
        
        second_order_norm = torch.linalg.norm(second_order_sum, ord='fro').item()
        
        # What fraction of the remainder is explained by second-order terms?
        # If second_order_frac ≈ 1: remainder is mostly pairwise interference
        # If second_order_frac ≈ 0: remainder is higher-order (3+ layers interacting)
        if remainder_norm > eps:
            # Compute how much of remainder is second-order
            # Remainder after first+second order
            higher_order_remainder = remainder_matrix - second_order_sum
            higher_order_norm = torch.linalg.norm(higher_order_remainder, ord='fro').item()
            
            # Second-order explains: 1 - (higher_order_norm / remainder_norm)
            # Clamped to [0, 1] for stability
            second_order_frac = max(0.0, min(1.0, 1.0 - higher_order_norm / remainder_norm))
            result["ode_second_order_frac"] = second_order_frac
        else:
            result["ode_second_order_frac"] = float("nan")
    else:
        result["ode_second_order_frac"] = float("nan")
    
    return result
