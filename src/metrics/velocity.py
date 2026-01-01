from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from src.kernels.path_kernel import center_kernel


@dataclass
class VelocityConfig:
    eps: float = 1e-12
    use_centering: bool = True


def _corr_flat(a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    av = a.reshape(-1)
    bv = b.reshape(-1)
    av = av - av.mean()
    bv = bv - bv.mean()
    denom = (av.norm() * bv.norm()).clamp_min(eps)
    return (av @ bv) / denom


@torch.no_grad()
def kernel_velocity_metrics(
    K_prev: torch.Tensor,
    K_cur: torch.Tensor,
    cfg: VelocityConfig,
) -> Dict[str, float]:
    """
    Returns:
      - V_cka: 1 - corr(vec(Kc_prev), vec(Kc_cur))
      - V_fro: ||K_cur - K_prev||_F / (||K_cur||_F · ||K_prev||_F)
    """
    A = K_prev
    B = K_cur
    if cfg.use_centering:
        A = center_kernel(A)
        B = center_kernel(B)
    corr = _corr_flat(A, B, cfg.eps)
    v_cka = (1.0 - corr).item()

    diff = torch.linalg.norm(K_cur - K_prev, ord="fro")
    denom = (torch.linalg.norm(K_cur, ord="fro") * torch.linalg.norm(K_prev, ord="fro")).clamp_min(cfg.eps)
    v_fro = (diff / denom).item()

    return {"V_cka": v_cka, "V_fro": v_fro}
