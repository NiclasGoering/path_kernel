"""Deep Path Kernel ODE metrics for CNN gate kernels.

We treat the gate-only kernel as an elementwise product of per-layer gate kernels:

  K^G = K_1 ⊙ K_2 ... ⊙ K_L

where each K_l is a (possibly normalized) Gram matrix computed from gates.

This module provides:
  - Per-layer mobility μ_l
  - Context bottleneck β
  - Per-layer contribution c_l
  - Remainder ρ (linearization error)
  - Coherence γ (constructive vs destructive interference)

Notes on normalization
----------------------
If you use raw, unnormalized K_l = G_l G_l^T, then the scale of K^G can become
astronomical (especially for CNNs with many spatial gates), leading to numbers
like 1e12+ in β. That is algebraically fine, but it makes metrics hard to
compare across architectures.

In practice, we recommend using *cosine-normalized* layer kernels with diag=1.
Then K^G also has diag=1, and β, ρ, γ are numerically well behaved.
"""

from __future__ import annotations

from typing import Dict, List

import torch


def _hadamard_product(mats: List[torch.Tensor]) -> torch.Tensor:
    out = mats[0].clone()
    for m in mats[1:]:
        out = out * m
    return out


def _context_products(mats: List[torch.Tensor]) -> List[torch.Tensor]:
    """Compute C_l = ⊙_{j!=l} K_j efficiently."""
    L = len(mats)
    if L == 1:
        return [torch.ones_like(mats[0])]

    # Prefix/suffix products
    prefix = [None] * L
    suffix = [None] * L
    prefix[0] = mats[0]
    for i in range(1, L):
        prefix[i] = prefix[i - 1] * mats[i]
    suffix[L - 1] = mats[L - 1]
    for i in range(L - 2, -1, -1):
        suffix[i] = suffix[i + 1] * mats[i]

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
def compute_ode_metrics_from_layer_kernels(
    K_prev: List[torch.Tensor],
    K_curr: List[torch.Tensor],
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute ODE metrics given per-layer kernels at two checkpoints.

    Args:
        K_prev: list of L (N,N) tensors (previous checkpoint)
        K_curr: list of L (N,N) tensors (current checkpoint)

    Returns:
        Flattened dict: ode_mobility_*, ode_bottleneck, ode_contribution_*,
        ode_remainder, ode_coherence, plus context norms.
    """
    L = len(K_prev)
    assert len(K_curr) == L and L > 0

    delta_K = [K_curr[l] - K_prev[l] for l in range(L)]

    K_G_prev = _hadamard_product(K_prev)
    K_G_curr = _hadamard_product(K_curr)
    delta_K_G = K_G_curr - K_G_prev

    # Context kernels built from K_prev (consistent with forward Euler)
    C = _context_products(K_prev)

    # Linear terms
    T = [C[l] * delta_K[l] for l in range(L)]
    T_sum = T[0].clone()
    for l in range(1, L):
        T_sum = T_sum + T[l]

    # Frobenius norms
    T_norms = [float(torch.linalg.norm(t, ord="fro").item()) for t in T]
    sum_T_norms = float(sum(T_norms))
    T_sum_norm = float(torch.linalg.norm(T_sum, ord="fro").item())

    out: Dict[str, float] = {}

    # Mobility: normalized per-layer kernel velocity
    mobilities = []
    for l in range(L):
        delta_norm = float(torch.linalg.norm(delta_K[l], ord="fro").item())
        prev_norm = float(torch.linalg.norm(K_prev[l], ord="fro").item())
        mu = delta_norm / (prev_norm + eps)
        mobilities.append(mu)
        out[f"ode_mobility_{l}"] = mu
    out["ode_mobility_mean"] = float(sum(mobilities) / L)
    out["ode_mobility_max"] = float(max(mobilities))

    # Bottleneck: weakest context
    context_norms = [float(torch.linalg.norm(c, ord="fro").item()) for c in C]
    for l in range(L):
        out[f"ode_context_norm_{l}"] = context_norms[l]
    out["ode_bottleneck"] = float(min(context_norms))

    # Contribution: which layers explain the linearized update
    for l in range(L):
        if sum_T_norms > eps:
            c_l = T_norms[l] / sum_T_norms
        else:
            c_l = 1.0 / L
        out[f"ode_contribution_{l}"] = float(c_l)

    # Remainder (chaos ratio): how bad is the linear approximation?
    delta_norm = float(torch.linalg.norm(delta_K_G, ord="fro").item())
    remainder = float(torch.linalg.norm(delta_K_G - T_sum, ord="fro").item())
    out["ode_remainder"] = float(remainder / (delta_norm + eps))

    # Coherence: magnitude of sum vs sum of magnitudes
    out["ode_coherence"] = float(T_sum_norm / (sum_T_norms + eps))

    return out
