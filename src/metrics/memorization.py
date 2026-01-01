from __future__ import annotations

import numpy as np
import torch
from typing import List, Tuple, Dict, Optional, Union
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg
import warnings


def compute_gates(model, X: torch.Tensor, return_per_layer: bool = False) -> Union[List[torch.Tensor], Tuple[List[torch.Tensor], List[torch.Tensor]]]:
    """
    Extract binary gate matrices for each layer of a ReLU network.

    Note: forward_with_aux already returns binary gates, so this function
    primarily serves as a clean interface and ensures proper device/dtype.

    Args:
        model: ReLU MLP model with forward_with_aux method
        X: Input tensor of shape (N, d_in)
        return_per_layer: If True, also return preactivations per layer

    Returns:
        List of gate tensors G_ℓ of shape (N, d_ℓ) with values in {0,1}
        If return_per_layer=True, also returns list of preactivation tensors
    """
    with torch.no_grad():
        _, gates, _, preacts = model.forward_with_aux(X)

    # forward_with_aux already returns binary gates, but ensure they're in the right format
    gate_matrices = []
    for g in gates:
        # Ensure binary and float dtype
        gate_matrices.append(g.to(dtype=torch.float32))

    if return_per_layer:
        return gate_matrices, preacts
    return gate_matrices


def compute_Ktilde_top(gate_list: List[torch.Tensor], normalize: bool = True, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute normalized topological kernel from gate matrices.

    Uses log-space accumulation to avoid numerical underflow when multiplying many [0,1] matrices.

    Args:
        gate_list: List of gate tensors G_ℓ of shape (N, d_ℓ)
        normalize: Whether to normalize by layer width (recommended)
        eps: Small epsilon for numerical stability in log computation

    Returns:
        K_top: (N, N) topological kernel matrix
    """
    N = gate_list[0].shape[0]
    device = gate_list[0].device
    dtype = gate_list[0].dtype

    # Use log-space accumulation to avoid underflow
    log_K_accum = torch.zeros(N, N, device=device, dtype=dtype)

    for gates in gate_list:
        if normalize:
            # Normalize by layer width: K_ℓ(i,j) = <g_i, g_j> / d_ℓ
            d_ell = gates.shape[1]
            gate_kernel = (gates @ gates.T) / d_ell
        else:
            # Raw dot product
            gate_kernel = gates @ gates.T

        # Add in log space: log(K) += log(gate_kernel + eps)
        log_K_accum = log_K_accum + torch.log(gate_kernel + eps)

    # Exponentiate back to original space
    K_top = torch.exp(log_K_accum)

    return K_top


def compute_Ktilde_input(X: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute normalized input kernel (cosine similarity).

    Args:
        X: Input tensor of shape (N, d_in)
        eps: Small epsilon for numerical stability

    Returns:
        K_in: (N, N) input kernel matrix with cosine similarities
    """
    # Flatten if needed
    X_flat = X.reshape(X.shape[0], -1)

    # Compute norms
    norms = torch.sqrt((X_flat * X_flat).sum(dim=1, keepdim=True)).clamp_min(eps)

    # Normalize
    X_norm = X_flat / norms

    # Cosine similarity matrix
    K_in = X_norm @ X_norm.T

    return K_in


def compute_Ktilde_path(X: torch.Tensor, gate_list: List[torch.Tensor], nonnegative: bool = True) -> torch.Tensor:
    """
    Compute full path kernel: K_path = K_in ⊙ K_top

    Note: The Hadamard product of PSD matrices is not guaranteed to be PSD when
    one matrix has negative entries. To ensure PSD, we can make K_in nonnegative.

    Args:
        X: Input tensor of shape (N, d_in)
        gate_list: List of gate tensors G_ℓ
        nonnegative: If True, transform K_in to [0, 1] range to ensure PSD result

    Returns:
        K_path: (N, N) full path kernel matrix
    """
    K_in = compute_Ktilde_input(X)
    K_top = compute_Ktilde_top(gate_list)

    if nonnegative:
        # Transform cosine similarities from [-1, 1] to [0, 1] to ensure PSD
        # This maps negative similarities to positive values
        K_in = (K_in + 1.0) / 2.0

    return K_in * K_top


def _solve_hat_matrix_exact(K: torch.Tensor, lambda_reg: float) -> torch.Tensor:
    """
    Solve for hat matrix H = K (K + λI)^{-1} using exact linear algebra.

    Args:
        K: (N, N) kernel matrix
        lambda_reg: Regularization parameter λ

    Returns:
        H: (N, N) hat matrix
    """
    N = K.shape[0]
    device = K.device
    dtype = K.dtype

    # Form K + λI
    K_reg = K + lambda_reg * torch.eye(N, device=device, dtype=dtype)

    # Solve (K + λI) A = K for A, then H = A
    # This is more stable than explicit inversion
    try:
        A = torch.linalg.solve(K_reg, K)
        return A
    except torch.linalg.LinAlgError:
        # Fallback to pseudoinverse for numerical stability
        warnings.warn(f"LinAlgError in exact solve, using pseudoinverse for λ={lambda_reg}")
        K_reg_pinv = torch.linalg.pinv(K_reg)
        return K @ K_reg_pinv


def _rademacher(shape, device, dtype):
    """Generate Rademacher random variables (±1 with equal probability)."""
    return (torch.empty(shape, device=device).bernoulli_(0.5) * 2 - 1).to(dtype)


def _hutchinson_trace_estimator(K: torch.Tensor, lambda_reg: float, num_probes: int = 10,
                               tol: float = 1e-6, max_iter: int = 100) -> float:
    """
    Estimate trace(K(K + λI)^{-1}) using Hutchinson's method with random probes.

    Args:
        K: (N, N) kernel matrix
        lambda_reg: Regularization parameter λ
        num_probes: Number of random probes for stochastic estimation
        tol, max_iter: CG solver parameters

    Returns:
        Estimated trace value
    """
    N = K.shape[0]
    device = K.device
    dtype = K.dtype

    trace_estimates = []

    for _ in range(num_probes):
        # Generate random probe (Rademacher distribution: ±1)
        z = _rademacher((N,), device, dtype)

        # Solve (K + λI) x = z
        x = _cg_solve(K, lambda_reg, z, tol=tol, max_iter=max_iter)

        # Compute z^T @ K @ x = z^T @ (K(K + λI)^{-1} z)
        # This gives one unbiased sample of tr(K(K + λI)^{-1})
        Kx = K @ x
        estimate = torch.dot(z, Kx)
        trace_estimates.append(estimate.item())

    # Average over probes
    return float(np.mean(trace_estimates))


def _stochastic_leverage_estimator(K: torch.Tensor, lambda_reg: float, num_probes: int = 50,
                                  tol: float = 1e-6, max_iter: int = 100) -> torch.Tensor:
    """
    Estimate leverage scores (diagonal of hat matrix) using stochastic estimation.

    Uses the identity: H_λ = I - λ(K+λI)^{-1}, so diag(H_λ) = 1 - λ * diag((K+λI)^{-1}).

    Args:
        K: (N, N) kernel matrix
        lambda_reg: Regularization parameter λ
        num_probes: Number of random probes for stochastic estimation
        tol, max_iter: CG solver parameters

    Returns:
        Estimated leverage scores (diagonal of H_λ) of shape (N,)
    """
    N = K.shape[0]
    device = K.device
    dtype = K.dtype

    diag_inv_estimates = torch.zeros(N, device=device, dtype=dtype)

    for _ in range(num_probes):
        # Generate random probe (Rademacher distribution)
        z = _rademacher((N,), device, dtype)

        # Solve (K + λI) x = z
        x = _cg_solve(K, lambda_reg, z, tol=tol, max_iter=max_iter)

        # Estimate diagonal of (K+λI)^{-1}: z * x gives unbiased estimate
        diag_inv_estimates += z * x

    # Average over probes to get diag((K+λI)^{-1})
    diag_inv_estimates /= num_probes

    # Transform to leverage scores: diag(H_λ) = 1 - λ * diag((K+λI)^{-1})
    leverage_scores = 1.0 - lambda_reg * diag_inv_estimates

    return leverage_scores


def _cg_solve(K: torch.Tensor, lambda_reg: float, b: torch.Tensor,
              tol: float = 1e-6, max_iter: int = 100) -> torch.Tensor:
    """
    Solve (K + λI) x = b using conjugate gradients.

    Args:
        K: (N, N) kernel matrix
        lambda_reg: Regularization parameter λ
        b: Right-hand side vector
        tol, max_iter: Solver tolerances

    Returns:
        Solution vector x
    """
    # Simple iterative CG implementation for torch tensors
    N = K.shape[0]
    device = K.device
    dtype = K.dtype

    x = torch.zeros_like(b)
    r = b - (K @ x + lambda_reg * x)
    p = r.clone()

    rsold = torch.dot(r, r)

    for _ in range(max_iter):
        Ap = K @ p + lambda_reg * p
        alpha = rsold / torch.dot(p, Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = torch.dot(r, r)

        if torch.sqrt(rsnew) < tol:
            break

        p = r + (rsnew / rsold) * p
        rsold = rsnew

    return x


def _compute_leverage_scores_from_hat(H: torch.Tensor) -> torch.Tensor:
    """Extract leverage scores from hat matrix diagonal."""
    return torch.diag(H)


def _compute_trace_from_hat(H: torch.Tensor) -> float:
    """Compute trace of hat matrix (effective dimension)."""
    return torch.trace(H).item()


def compute_hat_and_leverage(K: torch.Tensor, lambda_reg: float, use_approximate: bool = None,
                           num_probes_trace: int = 10, num_probes_diag: int = 50, **approx_kwargs) -> Dict[str, Union[torch.Tensor, float]]:
    """
    Compute hat matrix, leverage scores, and effective dimension.

    For large N (>2000), uses scalable stochastic approximations:
    - Effective dimension via Hutchinson trace estimation
    - Leverage scores via stochastic diagonal estimation

    Args:
        K: (N, N) kernel matrix
        lambda_reg: Regularization parameter λ
        use_approximate: If None, auto-decide based on N. If True, force stochastic approximation.
        num_probes_trace: Number of probes for trace estimation (Hutchinson)
        num_probes_diag: Number of probes for diagonal estimation
        **approx_kwargs: Passed to CG solver (tol, max_iter)

    Returns:
        Dict with keys:
        - 'H': (N, N) hat matrix (optional, only for small N)
        - 'leverage': (N,) leverage scores m_i
        - 'd_eff': effective dimension (scalar)
    """
    N = K.shape[0]

    # Ensure kernel is symmetric for numerical stability
    K = 0.5 * (K + K.T)

    # Auto-decide approximation based on size
    if use_approximate is None:
        use_approximate = N > 2000  # Threshold for exact vs approximate

    if use_approximate:
        # Scalable stochastic approximations
        leverage = _stochastic_leverage_estimator(K, lambda_reg, num_probes=num_probes_diag, **approx_kwargs)
        d_eff = _hutchinson_trace_estimator(K, lambda_reg, num_probes=num_probes_trace, **approx_kwargs)
        H = None  # Don't compute full matrix
    else:
        # Exact computation
        H = _solve_hat_matrix_exact(K, lambda_reg)
        leverage = _compute_leverage_scores_from_hat(H)
        d_eff = _compute_trace_from_hat(H)

    result = {
        'leverage': leverage,
        'd_eff': d_eff,
    }

    # Only return H if not too large and computed
    if H is not None and N <= 10000:
        result['H'] = H

    return result


def compute_leverage_summary(leverage: torch.Tensor, thresholds: List[float] = [0.9, 0.99]) -> Dict[str, float]:
    """
    Compute summary statistics for leverage scores.

    Args:
        leverage: (N,) leverage scores
        thresholds: List of thresholds for fraction computation

    Returns:
        Dict with mean, std, and fraction above each threshold
    """
    leverage_np = leverage.detach().cpu().numpy()

    summary = {
        'mean': float(np.mean(leverage_np)),
        'std': float(np.std(leverage_np)),
        'min': float(np.min(leverage_np)),
        'max': float(np.max(leverage_np)),
    }

    for thresh in thresholds:
        frac_above = np.mean(leverage_np >= thresh)
        summary[f'frac_above_{thresh}'] = float(frac_above)

    return summary


def compute_dirichlet_energy(W: torch.Tensor, y: Union[torch.Tensor, np.ndarray],
                           classification: bool = True, zero_diagonal: bool = True,
                           kNN: Optional[int] = None, eps: float = 1e-12) -> Dict[str, float]:
    """
    Compute Dirichlet energy (label smoothness) on kernel-induced graph.

    Args:
        W: (N, N) adjacency matrix (kernel matrix) - should be nonnegative for proper interpretation
        y: Labels - for classification: (N,) integer labels or (N, C) one-hot
                  for regression: (N,) real values
        classification: Whether this is a classification task
        zero_diagonal: Whether to set W_ii = 0
        kNN: If not None, sparsify by keeping top-k neighbors per row
        eps: Small epsilon for numerical stability

    Returns:
        Dict with 'E' (Dirichlet energy) and 'E_norm' (normalized energy)
    """
    N = W.shape[0]
    device = W.device
    dtype = W.dtype

    # Convert y to tensor and move to correct device
    if isinstance(y, np.ndarray):
        y = torch.from_numpy(y).to(device)
    elif isinstance(y, torch.Tensor):
        y = y.to(device)  # Critical: always move to W.device
    else:
        raise TypeError(f"y must be torch.Tensor or np.ndarray, got {type(y)}")

    # Process adjacency matrix
    W_processed = W.clone()

    if zero_diagonal:
        W_processed.fill_diagonal_(0)

    if kNN is not None and kNN < N:
        # Sparsify: keep top-k similarities per row
        W_sparse = W_processed.clone()

        # For each row, keep only top-k values
        for i in range(N):
            row = W_sparse[i]
            if kNN < row.numel():
                # Get top-k indices (excluding self if diagonal is zero)
                _, topk_indices = torch.topk(row, k=kNN, largest=True)
                # Zero out everything else
                mask = torch.ones_like(row, dtype=torch.bool)
                mask[topk_indices] = False
                row[mask] = 0

        # Symmetrize
        W_processed = (W_sparse + W_sparse.T) / 2
        W_processed = W_processed

    # Compute degree matrix
    degrees = W_processed.sum(dim=1)
    D = torch.diag(degrees)

    # Compute Laplacian
    L = D - W_processed

    if classification:
        if y.dim() == 1:
            # Convert integer labels to one-hot
            num_classes = int(y.max().item()) + 1
            Y = torch.zeros(N, num_classes, device=device, dtype=dtype)
            Y.scatter_(1, y.long().unsqueeze(1), 1)
        elif y.dim() == 2:
            # Already one-hot
            Y = y
            num_classes = Y.shape[1]
        else:
            raise ValueError(f"Invalid y shape for classification: {y.shape}")

        # Compute energy per class and average
        energies = []
        norms = []
        for c in range(num_classes):
            y_c = Y[:, c]

            # Dirichlet energy: y_c^T L y_c
            E_c = torch.mv(L, y_c) @ y_c

            # Normalization: y_c^T D y_c
            norm_c = torch.mv(D, y_c) @ y_c

            energies.append(E_c.item())
            norms.append(norm_c.item())

        E = np.mean(energies)
        E_norm = E / (np.mean(norms) + eps)

    else:
        # Regression: y is (N,) real values
        y_signal = y.squeeze()

        # Dirichlet energy
        E = torch.mv(L, y_signal) @ y_signal

        # Normalization
        norm_signal = torch.mv(D, y_signal) @ y_signal
        E_norm = E / (norm_signal + eps)

        E = E.item()
        E_norm = E_norm.item()

    return {
        'E': E,
        'E_norm': E_norm,
    }


def sweep_lambda_effective_dimension(K: torch.Tensor, lambda_range: List[float],
                                   use_approximate: bool = None, **approx_kwargs) -> Dict[float, float]:
    """
    Sweep over lambda values and compute effective dimension for each.

    Args:
        K: (N, N) kernel matrix
        lambda_range: List of lambda values to try
        use_approximate: Whether to use approximate methods
        **approx_kwargs: Passed to stochastic estimators

    Returns:
        Dict mapping lambda to d_eff(lambda)
    """
    # Ensure kernel is symmetric once at the beginning
    K = 0.5 * (K + K.T)

    results = {}
    for lambda_reg in lambda_range:
        try:
            result = compute_hat_and_leverage(K, lambda_reg, use_approximate=use_approximate, **approx_kwargs)
            results[lambda_reg] = result['d_eff']
        except Exception as e:
            warnings.warn(f"Failed to compute d_eff for λ={lambda_reg}: {e}")
            results[lambda_reg] = float('nan')

    return results


# Example usage function
def compute_memorization_metrics(model, X: torch.Tensor, y: Union[torch.Tensor, np.ndarray],
                               lambda_range: List[float] = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2],
                               classification: bool = True, kernel_type: str = 'topological',
                               use_approximate: bool = None, kNN: Optional[int] = None) -> Dict:
    """
    Comprehensive memorization vs generalization analysis.

    Args:
        model: ReLU MLP model
        X: Input data (N, d_in)
        y: Labels
        lambda_range: Lambda values for effective dimension sweep
        classification: Whether this is classification
        kernel_type: 'topological', 'input', or 'path'
        use_approximate: Whether to use approximate methods for large N
        kNN: kNN sparsification for Dirichlet energy (None = no sparsification)

    Returns:
        Dict with all computed metrics
    """
    results = {}

    # Compute gates
    gate_list = compute_gates(model, X)

    # Compute kernel based on type
    if kernel_type == 'topological':
        K = compute_Ktilde_top(gate_list)
    elif kernel_type == 'input':
        K = compute_Ktilde_input(X)
    elif kernel_type == 'path':
        K = compute_Ktilde_path(X, gate_list)
    else:
        raise ValueError(f"Unknown kernel_type: {kernel_type}")

    results['kernel_type'] = kernel_type
    results['N'] = K.shape[0]
    results['lambda_range'] = lambda_range

    # Leverage-based memorization (use middle lambda for summary)
    lambda_mid = lambda_range[len(lambda_range) // 2]
    hat_result = compute_hat_and_leverage(K, lambda_mid, use_approximate=use_approximate)

    results['leverage_scores'] = hat_result['leverage']
    results['leverage_summary'] = compute_leverage_summary(hat_result['leverage'])
    results['d_eff_single'] = hat_result['d_eff']

    # Effective dimension sweep
    results['d_eff_sweep'] = sweep_lambda_effective_dimension(K, lambda_range, use_approximate)

    # Dirichlet energy - use topological kernel (guaranteed nonnegative) for proper graph interpretation
    # The path kernel can have negative values, which breaks Laplacian graph assumptions
    W_dirichlet = compute_Ktilde_top(gate_list)  # Always use topological kernel for Dirichlet
    dirichlet_result = compute_dirichlet_energy(W_dirichlet, y, classification=classification, kNN=kNN)
    results['dirichlet'] = dirichlet_result

    # Print summary
    print(f"\n=== Memorization Metrics ({kernel_type} kernel, N={K.shape[0]}) ===")
    print(f"Leverage (λ={lambda_mid:.1e}): mean={results['leverage_summary']['mean']:.4f}, "
          f"std={results['leverage_summary']['std']:.4f}")
    print(f"Fraction leverage ≥0.9: {results['leverage_summary']['frac_above_0.9']:.4f}")
    print(f"Effective dimension: {results['d_eff_single']:.2f}")
    print(f"Dirichlet energy: E={dirichlet_result['E']:.4f}, E_norm={dirichlet_result['E_norm']:.4f}")

    return results
