from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import torch

from src.models.mlp import ReLUMLP


@dataclass
class PathKernelConfig:
    include_input: bool = True
    normalize: bool = True
    eps: float = 1e-12


def center_kernel(K: torch.Tensor) -> torch.Tensor:
    """Double-center a square matrix: Kc = C K C, where C = I - 11^T/n."""
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be square.")
    n = K.shape[0]
    mean_row = K.mean(dim=1, keepdim=True)
    mean_col = K.mean(dim=0, keepdim=True)
    mean_all = K.mean()
    return K - mean_row - mean_col + mean_all


@torch.no_grad()
def compute_gates_and_hidden(model: ReLUMLP, X: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
    logits, gates, hidden, _ = model.forward_with_aux(X)
    return logits, gates, hidden


@torch.no_grad()
def compute_path_kernel_matrix(
    model: ReLUMLP,
    X: torch.Tensor,
    cfg: PathKernelConfig,
) -> Dict[str, torch.Tensor]:
    """
    Compute full path kernel K(X, X).
    Returns dict with:
      - K: unnormalized kernel
      - K_norm: normalized kernel (if cfg.normalize)
      - diag: diagonal of K
      - gates: list of gate matrices
      - hidden: last hidden activation
    """
    # Preserve input dtype (don't force float32)
    # Get dtype from model parameters to ensure consistency
    model_dtype = next(model.parameters()).dtype
    # Ensure X matches model dtype - explicitly convert to avoid dtype mismatches
    X = X.to(dtype=model_dtype)
    _, gates, hidden = compute_gates_and_hidden(model, X)

    # Input Gram
    if cfg.include_input:
        K = X @ X.T
    else:
        K = torch.ones((X.shape[0], X.shape[0]), device=X.device, dtype=model_dtype)

    # Gate Grams (Hadamard product)
    for g in gates:
        K = K * (g @ g.T)

    diag = torch.diag(K)

    if cfg.normalize:
        denom = torch.sqrt(torch.clamp(diag, min=cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag, min=cfg.eps)).unsqueeze(0)
        K_norm = K / torch.clamp(denom, min=cfg.eps)
    else:
        K_norm = K

    return {
        "K": K,
        "K_norm": K_norm,
        "diag": diag,
        "gates": gates,
        "hidden": hidden,
    }


@torch.no_grad()
def compute_pairwise_path_kernel(
    model: ReLUMLP,
    X: torch.Tensor,
    Xp: torch.Tensor,
    cfg: PathKernelConfig,
) -> torch.Tensor:
    """
    Compute normalized path kernel similarity between paired inputs (x_i, x'_i).
    Returns vector s of shape (batch,) with s_i = K_norm(x_i, x'_i).
    """
    # Preserve input dtype (don't force float32)
    # Get dtype from model parameters to ensure consistency
    model_dtype = next(model.parameters()).dtype
    # Ensure X and Xp match model dtype - explicitly convert to avoid dtype mismatches
    X = X.to(dtype=model_dtype)
    Xp = Xp.to(dtype=model_dtype)
    _, g, _, _ = model.forward_with_aux(X)
    _, gp, _, _ = model.forward_with_aux(Xp)

    # input dot for paired vectors
    if cfg.include_input:
        k = (X * Xp).sum(dim=1)
        k_xx = (X * X).sum(dim=1)
        k_pp = (Xp * Xp).sum(dim=1)
    else:
        k = torch.ones(X.shape[0], device=X.device)
        k_xx = torch.ones(X.shape[0], device=X.device)
        k_pp = torch.ones(X.shape[0], device=X.device)

    for gl, gpl in zip(g, gp):
        k = k * (gl * gpl).sum(dim=1)
        k_xx = k_xx * (gl * gl).sum(dim=1)
        k_pp = k_pp * (gpl * gpl).sum(dim=1)

    denom = torch.sqrt(torch.clamp(k_xx, min=cfg.eps) * torch.clamp(k_pp, min=cfg.eps))
    return k / torch.clamp(denom, min=cfg.eps)
