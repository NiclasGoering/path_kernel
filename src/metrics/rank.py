from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch


@dataclass
class RankConfig:
    tol: float = 1e-6  # relative to max eigenvalue
    eps: float = 1e-12


@torch.no_grad()
def kernel_rank_metrics(K: torch.Tensor, cfg: RankConfig) -> Dict[str, float]:
    """
    Computes:
      - rank: number of eigenvalues > tol * max_eig
      - effective_rank: (sum λ)^2 / sum(λ^2)  (participation ratio)
    
    Robust to ill-conditioned matrices and non-invertible cases.
    """
    # Symmetrize for numerical stability
    Ksym = 0.5 * (K + K.T)
    
    # Add small regularization to handle ill-conditioned matrices
    # This helps with numerical stability without significantly changing eigenvalues
    B = Ksym.shape[0]
    reg = cfg.eps * torch.eye(B, device=Ksym.device, dtype=Ksym.dtype)
    Ksym_reg = Ksym + reg
    
    try:
        # Try eigvalsh first (faster, assumes symmetric)
        evals = torch.linalg.eigvalsh(Ksym_reg)
    except (torch._C._LinAlgError, RuntimeError) as e:
        # Fallback: use SVD which is more robust to ill-conditioning
        # For symmetric matrices, SVD and eigendecomposition are equivalent
        # but SVD is more numerically stable
        try:
            U, s, Vh = torch.linalg.svd(Ksym_reg, full_matrices=False)
            # For symmetric matrix, eigenvalues are the singular values
            # (up to sign, but we clamp to non-negative anyway)
            evals = s
        except (torch._C._LinAlgError, RuntimeError) as e2:
            # Last resort: use diagonal as approximation
            # This is a very rough approximation but better than crashing
            diag = torch.diag(Ksym_reg)
            evals = torch.clamp(diag, min=0.0)
            # Sort descending to match eigvalsh behavior
            evals, _ = torch.sort(evals, descending=True)
    
    # Clamp eigenvalues to non-negative (should be PSD, but numerical errors can occur)
    evals = torch.clamp(evals, min=0.0)
    
    # Sort descending (eigvalsh returns ascending, SVD returns descending)
    if len(evals) > 0 and evals[0] < evals[-1]:
        evals, _ = torch.sort(evals, descending=True)
    
    max_e = torch.max(evals).clamp_min(cfg.eps)
    rank = int(torch.sum(evals > (cfg.tol * max_e)).item())

    s1 = torch.sum(evals)
    s2 = torch.sum(evals * evals).clamp_min(cfg.eps)
    eff = (s1 * s1 / s2).item()

    return {"rank": float(rank), "effective_rank": float(eff), "max_eig": float(max_e.item())}
