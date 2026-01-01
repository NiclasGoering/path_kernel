from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from src.kernels.path_kernel import center_kernel


@dataclass
class TargetAlignmentConfig:
    eps: float = 1e-12
    use_centering: bool = True
    one_hot: bool = True  # if False, use same-label indicator kernel


def _corr_flat(a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    av = a.reshape(-1)
    bv = b.reshape(-1)
    av = av - av.mean()
    bv = bv - bv.mean()
    denom = (av.norm() * bv.norm()).clamp_min(eps)
    return (av @ bv) / denom


@torch.no_grad()
def kernel_target_alignment(K: torch.Tensor, y: torch.Tensor, cfg: TargetAlignmentConfig) -> float:
    """Centered kernel alignment between a kernel K and a label kernel.

    If `one_hot=True`, uses T = Y Y^T where Y is one-hot.
    If `one_hot=False`, uses T_{ij} = 1[y_i == y_j].
    """
    if y.ndim != 1:
        y = y.view(-1)

    if cfg.one_hot:
        num_classes = int(y.max().item()) + 1
        Y = torch.zeros((y.shape[0], num_classes), device=y.device, dtype=torch.float32)
        Y[torch.arange(y.shape[0], device=y.device), y.long()] = 1.0
        T = Y @ Y.T
    else:
        T = (y.view(-1, 1) == y.view(1, -1)).to(dtype=torch.float32)

    A = K
    B = T
    if cfg.use_centering:
        A = center_kernel(A)
        B = center_kernel(B)

    return float(_corr_flat(A, B, cfg.eps).item())
