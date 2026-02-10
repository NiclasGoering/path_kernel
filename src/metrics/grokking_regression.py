from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch


def flatten_gates(gates: List[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    return torch.cat([g.to(dtype=dtype).flatten(start_dim=1) for g in gates], dim=1)


@torch.no_grad()
def compute_gate_entropy_from_gates(
    gates: List[torch.Tensor],
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Compute average Bernoulli entropy of smooth gates per layer and overall.
    Entropy is in nats.
    """
    result: Dict[str, float] = {}
    entropies = []
    for i, g in enumerate(gates):
        p = g.clamp(min=eps, max=1.0 - eps)
        H = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
        H_mean = float(H.mean().item())
        entropies.append(H_mean)
        result[f"gate_entropy_L{i}"] = H_mean
    if entropies:
        result["gate_entropy_mean"] = float(sum(entropies) / len(entropies))
        result["gate_entropy_max"] = float(max(entropies))
        result["gate_entropy_min"] = float(min(entropies))
    return result


@torch.no_grad()
def compute_gate_distance_metrics(
    gate_flat: torch.Tensor,
    y: torch.Tensor,
    max_samples: int = 512,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Compute within/between-class distances for gate vectors.
    Distances: mean squared error and cosine distance.
    """
    N = gate_flat.shape[0]
    if N > max_samples:
        idx = torch.randperm(N, device=gate_flat.device)[:max_samples]
        gate_flat = gate_flat[idx]
        y = y[idx]
        N = max_samples

    if N < 4:
        return {
            "gate_mse_within": float("nan"),
            "gate_mse_between": float("nan"),
            "gate_mse_gap": float("nan"),
            "gate_cos_within": float("nan"),
            "gate_cos_between": float("nan"),
            "gate_cos_gap": float("nan"),
        }

    gate_flat = gate_flat.to(dtype=gate_flat.dtype)
    D = gate_flat.shape[1]

    # Pairwise MSE
    sq_dist = torch.cdist(gate_flat, gate_flat, p=2.0) ** 2
    mse = sq_dist / max(1, D)

    # Cosine distance
    norms = gate_flat.norm(dim=1, keepdim=True).clamp_min(eps)
    gate_norm = gate_flat / norms
    cos_sim = gate_norm @ gate_norm.T
    cos_dist = 1.0 - cos_sim

    same = (y.unsqueeze(0) == y.unsqueeze(1))
    mask_same = same.clone()
    mask_same.fill_diagonal_(False)
    mask_diff = ~same
    mask_diff.fill_diagonal_(False)

    def masked_mean(mat: torch.Tensor, mask: torch.Tensor) -> float:
        denom = mask.sum().clamp_min(1)
        return float((mat[mask].sum() / denom).item())

    mse_within = masked_mean(mse, mask_same)
    mse_between = masked_mean(mse, mask_diff)
    cos_within = masked_mean(cos_dist, mask_same)
    cos_between = masked_mean(cos_dist, mask_diff)

    return {
        "gate_mse_within": mse_within,
        "gate_mse_between": mse_between,
        "gate_mse_gap": mse_between - mse_within,
        "gate_cos_within": cos_within,
        "gate_cos_between": cos_between,
        "gate_cos_gap": cos_between - cos_within,
    }


@torch.no_grad()
def compute_gate_regression_readout(
    gates_train: List[torch.Tensor],
    y_train: torch.Tensor,
    gates_test: List[torch.Tensor],
    y_test: torch.Tensor,
    regularization: float = 1.0,
    max_samples: int = 1024,
) -> Dict[str, float]:
    """
    Ridge regression probe from gate vectors to scalar targets.
    Returns test MSE and R^2.
    """
    N_train = y_train.shape[0]
    if N_train > max_samples:
        idx = torch.randperm(N_train, device=y_train.device)[:max_samples]
        gates_train = [g[idx] for g in gates_train]
        y_train = y_train[idx]
        N_train = max_samples

    N_test = y_test.shape[0]
    if N_test > max_samples:
        idx = torch.randperm(N_test, device=y_test.device)[:max_samples]
        gates_test = [g[idx] for g in gates_test]
        y_test = y_test[idx]
        N_test = max_samples

    gate_dtype = gates_train[0].dtype
    G_train = flatten_gates(gates_train, gate_dtype)
    G_test = flatten_gates(gates_test, gate_dtype)

    if G_train.shape[0] < 4 or G_test.shape[0] < 4:
        return {"gate_readout_mse": float("nan"), "gate_readout_r2": float("nan")}

    # Ridge: w = (G^T G + λI)^{-1} G^T y
    M = G_train.shape[1]
    reg = regularization * torch.eye(M, device=G_train.device, dtype=gate_dtype)
    G_TG = G_train.T @ G_train
    G_Ty = G_train.T @ y_train.to(dtype=gate_dtype)
    try:
        w = torch.linalg.solve(G_TG + reg, G_Ty)
    except Exception:
        w = torch.linalg.lstsq(G_TG + reg, G_Ty).solution

    pred_test = G_test @ w
    mse = torch.mean((pred_test - y_test.to(dtype=gate_dtype)) ** 2).item()

    y_mean = y_test.float().mean()
    ss_res = torch.sum((pred_test.float() - y_test.float()) ** 2)
    ss_tot = torch.sum((y_test.float() - y_mean) ** 2).clamp_min(1e-12)
    r2 = 1.0 - float((ss_res / ss_tot).item())

    return {"gate_readout_mse": mse, "gate_readout_r2": r2}
