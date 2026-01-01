"""
Training script for μP experiments on FashionMNIST.

Computes all grokking metrics including:
- Path kernel velocity and stability
- Gate kernel metrics
- KTA (Kernel Target Alignment)
- Path Alignment Velocity (PAV)
- Rank Budget Allocation (RBA)
- Shapley decomposition
- Higher-order decomposition
- ODE metrics
- Gate mobility and flips
"""
from __future__ import annotations

import argparse
import time
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from mup.models import MuPMLP, MuPMLPConfig, ParamMode, build_model
from mup.data import (
    load_fashion_mnist, DataSpec, sample_probe_inputs_with_labels,
    sample_probe_base_images, apply_transform_batch,
    get_augmentation_transform, get_eval_transform,
)

# Metrics imports
from src.kernels.path_kernel import PathKernelConfig, compute_path_kernel_matrix, center_kernel
from src.metrics.kta import kernel_target_alignment, compute_path_alignment_velocity, compute_rank_budget_allocation
from src.metrics.rank import RankConfig, kernel_rank_metrics
from src.metrics.velocity import VelocityConfig, kernel_velocity_metrics
from src.metrics.ode import compute_ode_metrics, compute_gram
from src.cnn.metrics.higher_order import (
    compute_higher_order_metrics,
    compute_label_relevance_decomposition,
    compute_top_pair_kta,
    flatten_higher_order_metrics,
)
from src.metrics.grokking import (
    compute_topological_info_ratio,
    capture_model_state,
    compute_shapley_decomposition,
    compute_swap_sensitivity_index,
    compute_gate_readout_score,
    compute_gate_separation,
    SwapState,
    SwapMode,
    BNMode,
)

# Utils
from src.utils.config import load_json, apply_overrides, save_json
from src.utils.device import get_device
from src.utils.logging import CSVLogger
from src.utils.seed import seed_all
from src.utils.plots import plot_run_timeseries

# Plots
from src.cnn.metrics.higher_order_plots import (
    plot_interaction_heatmap,
    plot_alignment_heatmap,
    plot_top_interactions_over_time,
    plot_all_higher_order_timeseries,
)
from src.metrics.grokking_plots import plot_all_grokking_timeseries


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return float((preds == y).float().mean().item())


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """Evaluate model on a data loader."""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        bs = x.shape[0]
        total_loss += loss.item() * bs
        total_acc += _accuracy(logits, y) * bs
        n += bs
    return {"loss": total_loss / max(1, n), "acc": total_acc / max(1, n)}


def compute_gate_kernel(gates: List[torch.Tensor], normalize: bool = True, eps: float = 1e-12) -> torch.Tensor:
    """Compute gate-only kernel from gate tensors."""
    N = gates[0].shape[0]
    K = torch.ones((N, N), device=gates[0].device, dtype=torch.float32)
    for g in gates:
        K = K * (g @ g.T)
    if normalize:
        diag = torch.diag(K)
        denom = torch.sqrt(torch.clamp(diag, min=eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag, min=eps)).unsqueeze(0)
        K = K / torch.clamp(denom, min=eps)
    return K


def compute_path_kernel_from_gates(
    X: torch.Tensor,
    gates: List[torch.Tensor],
    normalize: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute full path kernel (input * gates) from pre-computed gates."""
    N = X.shape[0]
    
    # Input kernel
    X_flat = X.reshape(N, -1).float()
    K_input = X_flat @ X_flat.T
    
    # Gate kernel
    K_gate = torch.ones((N, N), device=X.device, dtype=torch.float32)
    for g in gates:
        K_gate = K_gate * (g @ g.T)
    
    # Full path kernel
    K = K_input * K_gate
    
    if normalize:
        diag = torch.diag(K)
        denom = torch.sqrt(torch.clamp(diag, min=eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag, min=eps)).unsqueeze(0)
        K = K / torch.clamp(denom, min=eps)
    
    return K


@torch.no_grad()
def count_gate_flips(gates_prev: List[torch.Tensor], gates_curr: List[torch.Tensor]) -> Dict[str, float]:
    """Count gate flips between epochs."""
    if len(gates_prev) != len(gates_curr):
        return {"gate_flips_total": float("nan"), "gate_flips_per_sample": float("nan"), "gate_flip_rate": float("nan")}
    
    total_flips = 0
    total_gates = 0
    result = {}
    
    for l, (g_prev, g_curr) in enumerate(zip(gates_prev, gates_curr)):
        flips_l = (g_prev != g_curr).sum().item()
        n_gates_l = g_prev.numel()
        total_flips += flips_l
        total_gates += n_gates_l
        result[f"gate_flips_layer_{l}"] = flips_l
    
    n_samples = gates_curr[0].shape[0] if gates_curr else 1
    result["gate_flips_total"] = float(total_flips)
    result["gate_flips_per_sample"] = float(total_flips) / n_samples
    result["gate_flip_rate"] = float(total_flips) / max(1, total_gates)
    
    return result


def pairwise_cosine(X: torch.Tensor, Xp: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute cosine similarity between paired inputs (x_i, x'_i).
    
    Args:
        X: (N, D) tensor
        Xp: (N, D) tensor
        eps: Small constant for numerical stability
    
    Returns:
        (N,) tensor of cosine similarities
    """
    x = X.reshape(X.shape[0], -1)
    xp = Xp.reshape(Xp.shape[0], -1)
    num = (x * xp).sum(dim=1)
    denom = torch.sqrt((x * x).sum(dim=1) * (xp * xp).sum(dim=1)).clamp_min(eps)
    return num / denom


def compute_pairwise_gate_stability(
    model: nn.Module,
    X1: torch.Tensor,
    X2: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Compute gate stability between two augmented versions of each input.
    
    Gate stability measures how consistent the gate activations are 
    between different augmentations of the same input.
    
    Args:
        model: MuPMLP model
        X1: (N, D) first augmented batch
        X2: (N, D) second augmented batch
        eps: Numerical stability constant
    
    Returns:
        (N,) tensor of per-sample gate stability scores (product of layer cosines)
    """
    _, gates1, _, _ = model.forward_with_aux(X1)
    _, gates2, _, _ = model.forward_with_aux(X2)
    
    N = X1.shape[0]
    stability = torch.ones(N, device=X1.device, dtype=torch.float32)
    
    for g1, g2 in zip(gates1, gates2):
        # g1, g2 are (N, width) binary gate tensors
        g1_flat = g1.float().reshape(N, -1)
        g2_flat = g2.float().reshape(N, -1)
        
        # Cosine similarity per sample
        dot = (g1_flat * g2_flat).sum(dim=1)
        norm1 = torch.sqrt((g1_flat * g1_flat).sum(dim=1)).clamp_min(eps)
        norm2 = torch.sqrt((g2_flat * g2_flat).sum(dim=1)).clamp_min(eps)
        cos_sim = dot / (norm1 * norm2)
        
        # Product over layers
        stability = stability * cos_sim
    
    return stability


def compute_geometric_gate_stability(
    model: nn.Module,
    X1: torch.Tensor,
    X2: torch.Tensor,
    eps: float = 1e-12,
    return_per_layer: bool = False,
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    """
    Compute depth-normalized gate stability using geometric mean.
    
    Uses geometric mean instead of product to avoid shrinkage with depth:
    stability = exp(mean_l log(cos_l + eps))
    or equivalently: mean(cos_l) for simplicity.
    
    Args:
        model: MuPMLP model
        X1: (N, D) first batch
        X2: (N, D) second batch
        eps: Numerical stability constant
        return_per_layer: If True, also return per-layer cosine similarities
    
    Returns:
        (N,) tensor of per-sample gate stability scores (geometric mean)
        Optional list of (N,) tensors, one per layer, with cosine similarities
    """
    with torch.no_grad():
        _, gates1, _, _ = model.forward_with_aux(X1)
        _, gates2, _, _ = model.forward_with_aux(X2)
    
    N = X1.shape[0]
    per_layer_cos = []
    
    for g1, g2 in zip(gates1, gates2):
        # g1, g2 are (N, width) binary gate tensors
        g1_flat = g1.float().reshape(N, -1)
        g2_flat = g2.float().reshape(N, -1)
        
        # Cosine similarity per sample
        dot = (g1_flat * g2_flat).sum(dim=1)
        norm1 = torch.sqrt((g1_flat * g1_flat).sum(dim=1)).clamp_min(eps)
        norm2 = torch.sqrt((g2_flat * g2_flat).sum(dim=1)).clamp_min(eps)
        cos_sim = dot / (norm1 * norm2)
        per_layer_cos.append(cos_sim)
    
    # Geometric mean: exp(mean(log(cos + eps)))
    # More numerically stable than product^(1/L)
    num_layers = len(per_layer_cos)
    if num_layers == 0:
        stability = torch.ones(N, device=X1.device, dtype=torch.float32)
    else:
        # Stack all layer cosines: (L, N)
        cos_stack = torch.stack(per_layer_cos, dim=0)  # (L, N)
        # Add eps and take log
        log_cos = torch.log(cos_stack + eps)
        # Mean over layers
        mean_log_cos = log_cos.mean(dim=0)  # (N,)
        # Exp to get geometric mean
        stability = torch.exp(mean_log_cos)
    
    if return_per_layer:
        return stability, per_layer_cos
    return stability, None


def compute_stability_gap(
    model: nn.Module,
    X_pos1: torch.Tensor,
    X_pos2: torch.Tensor,
    X_neg1: torch.Tensor,
    X_neg2: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """
    Compute stability gap: positive pairs (same sample, different aug) vs negative pairs (different samples).
    
    S_pos = sim(g(x), g(aug(x)))  for same sample
    S_neg = sim(g(x), g(x'))       for different samples
    Gap = S_pos - S_neg
    
    This helps detect if stability rises due to gate collapse (both S_pos and S_neg rise).
    
    Args:
        model: MuPMLP model (should be in eval mode)
        X_pos1: (N, D) first augmentation of positive pairs
        X_pos2: (N, D) second augmentation of positive pairs (same samples as X_pos1)
        X_neg1: (N, D) first batch of negative pairs
        X_neg2: (N, D) second batch of negative pairs (different samples from X_neg1)
        eps: Numerical stability constant
    
    Returns:
        Dict with keys:
            - 'S_pos': (N,) positive pair stability
            - 'S_neg': (N,) negative pair stability  
            - 'gap': (N,) S_pos - S_neg
    """
    with torch.no_grad():
        # Positive pairs: same samples, different augmentations
        S_pos, _ = compute_geometric_gate_stability(model, X_pos1, X_pos2, eps=eps)
        
        # Negative pairs: different samples
        S_neg, _ = compute_geometric_gate_stability(model, X_neg1, X_neg2, eps=eps)
        
        gap = S_pos - S_neg
    
    return {
        'S_pos': S_pos,
        'S_neg': S_neg,
        'gap': gap,
    }


def get_fields(depth: int) -> List[str]:
    """Get all metric field names."""
    fields = [
        "epoch",
        "train_loss", "train_acc",
        "test_loss", "test_acc",
        # Full path kernel metrics
        "V_cka", "V_fro",
        "path_rank", "path_effective_rank",
        # Gate-only kernel metrics
        "G_V_cka", "G_V_fro",
        "gate_rank", "gate_effective_rank",
        # Hidden Gram metrics
        "H_V_cka", "H_V_fro",
        "hidden_rank", "hidden_effective_rank",
        # Stability metrics (computed via augmented pairs)
        "G_S_train", "G_S_test", "G_S_gap",  # Gate-only stability (product)
        "S_train", "S_test", "S_gap",  # Full path stability
        # Geometric mean stability (depth-normalized)
        "G_S_geo_train", "G_S_geo_test", "G_S_geo_gap",  # Geometric mean gate stability
        "G_S_geo_pos_train", "G_S_geo_neg_train", "G_S_geo_gap_train",  # Positive vs negative pairs (train)
        "G_S_geo_pos_test", "G_S_geo_neg_test", "G_S_geo_gap_test",  # Positive vs negative pairs (test)
        # Kernel Target Alignment
        "G_KTA_train", "G_KTA_test",
        "H_KTA_train", "H_KTA_test",
        "P_KTA_train", "P_KTA_test",  # Path kernel KTA
        # Path Alignment Velocity (PAV)
        "pav_path_train", "pav_gate_train",
        "pav_path_test", "pav_gate_test",
        # Rank Budget Allocation (RBA) - Train
        "rba_path_train", "rba_path_train_overlap", "rba_path_train_eff_rank",
        "rba_gate_train", "rba_gate_train_overlap", "rba_gate_train_eff_rank",
        # Rank Budget Allocation (RBA) - Test
        "rba_path_test", "rba_path_test_overlap", "rba_path_test_eff_rank",
        "rba_gate_test", "rba_gate_test_overlap", "rba_gate_test_eff_rank",
        # Gate flip metrics
        "gate_flips_total", "gate_flips_per_sample", "gate_flip_rate",
    ]
    
    # Per-layer gate flip metrics
    for i in range(depth):
        fields.append(f"gate_flips_layer_{i}")
    
    # ODE metrics
    fields.extend([
        "ode_mobility_mean", "ode_mobility_max", "ode_bottleneck",
        "ode_bottleneck_cent", "ode_bottleneck_off", "ode_bottleneck_norm",  # New structured bottlenecks
        "ode_r_PR_min", "ode_r_PR_min_norm",  # Participation ratio minimum (robust bottleneck)
        "ode_E_min", "ode_E_min_off", "ode_E_min_geo",  # Energy minimum across layers (trace, off-diagonal, geometric mean)
        "ode_global_energy", "ode_global_energy_off",  # Global kernel energy (end-to-end collapse state)
        "ode_r_PR_min_global", "ode_r_PR_min_global_norm",  # Global kernel participation ratio
        "ode_remainder", "ode_coherence", "ode_coherence_corr",
        "ode_delta_norm", "ode_second_order_frac",
    ])
    for i in range(depth):
        fields.append(f"ode_mobility_{i}")
        fields.append(f"ode_context_norm_{i}")
        fields.append(f"ode_context_norm_cent_{i}")  # Centered context norm per layer
        fields.append(f"ode_context_norm_off_{i}")  # Off-diagonal context norm per layer
        fields.append(f"ode_context_energy_{i}")  # Energy per layer (for normalized bottleneck)
        fields.append(f"ode_context_energy_off_{i}")  # Off-diagonal energy per layer
        fields.append(f"ode_context_energy_geo_{i}")  # Geometric mean energy per layer
        fields.append(f"ode_context_concentration_{i}")  # Concentration per layer (for normalized bottleneck)
        fields.append(f"ode_bottleneck_norm_{i}")  # Normalized bottleneck per layer (E_ℓ · Q_ℓ)
        fields.append(f"ode_contribution_{i}")
    
    # Higher-order decomposition metrics
    fields.extend([
        "ho_rho_1", "ho_rho_2", "ho_rho_higher",
        "ho_mean_alignment", "ho_frac_neg_alignment",
        "ho_kta_linear", "ho_kta_pairwise", "ho_kta_higher_order",
        "ho_interaction_dominance", "ho_effective_num_pairs",
        "ho_layer_contrib_entropy", "ho_layer_contrib_max", "ho_layer_contrib_max_idx",
    ])
    for i in range(10):
        fields.append(f"ho_top_interaction_{i}_layers")
        fields.append(f"ho_top_interaction_{i}_value")
    for i in range(5):
        fields.append(f"ho_kta_top_pair_{i}")
        fields.append(f"ho_kta_top_pair_{i}_layers")
    
    # Grokking metrics (Shapley, etc.)
    fields.extend(["tau", "tau_signed", "tau_abs", "tau_kta_gate", "tau_kta_path"])
    fields.extend([
        "shap_L_00", "shap_L_t0", "shap_L_0t", "shap_L_tt",
        "shap_acc_00", "shap_acc_t0", "shap_acc_0t", "shap_acc_tt",
        "shap_phi_W", "shap_phi_G", "shap_total_improvement",
        "shap_interaction", "shap_synergy",
        "shap_gate_share", "shap_gate_share_abs",
        "shap_phi_W_acc", "shap_phi_G_acc",
        "shap_interaction_acc", "shap_synergy_acc",
        "shap_gate_share_acc", "shap_gate_share_acc_abs",
    ])
    fields.extend(["swap_E_G", "swap_E_W", "swap_relative_E_G"])
    fields.extend(["gate_readout_acc", "gate_readout_train_acc", "gate_probe_frac_active"])
    fields.extend([
        "gate_hamming_gap", "gate_nn_acc",
        "gate_within_class_hamming", "gate_between_class_hamming",
    ])
    
    return fields


def main() -> None:
    p = argparse.ArgumentParser(description="μP Training on FashionMNIST")
    p.add_argument("--config", type=str, required=True, help="Path to JSON config")
    p.add_argument("--set", action="append", default=[], help="Override like key=value")
    args = p.parse_args()
    
    overrides: List[Tuple[str, str]] = []
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        k, v = item.split("=", 1)
        overrides.append((k.strip(), v.strip()))
    
    cfg = load_json(args.config)
    cfg = apply_overrides(cfg, overrides)
    
    # Extract config sections
    exp = cfg.get("experiment", {})
    exp_name = exp.get("name", "mup_fashionmnist")
    runs_dir = Path(exp.get("runs_dir", "runs"))
    run_tag = exp.get("tag", "")
    
    seed = int(cfg.get("seed", 0))
    seed_all(seed, deterministic=bool(cfg.get("deterministic", False)))
    
    tr_cfg = cfg.get("training", {})
    device_str = str(tr_cfg.get("device", "cuda"))
    device = get_device(device_str)
    # If an explicit CUDA device was requested but is unavailable, fall back to CPU
    if device.type == "cuda":
        cuda_ok = torch.cuda.is_available()
        idx = device.index
        if not cuda_ok or (idx is not None and idx >= torch.cuda.device_count()):
            print(
                f"[warn] Requested device '{device_str}' but CUDA not available "
                f"or GPU index out of range. Falling back to CPU."
            )
            device = torch.device("cpu")
    torch.set_float32_matmul_precision("high")
    
    # Model config
    model_cfg = cfg.get("model", {})
    width = int(model_cfg.get("width", 256))
    depth = int(model_cfg.get("depth", 6))
    base_width = int(model_cfg.get("base_width", 256))
    param_mode_str = str(model_cfg.get("param_mode", "std")).lower()
    use_bn = bool(model_cfg.get("use_bn", False))
    
    # Training config
    lr = float(tr_cfg.get("lr", 0.1))
    weight_decay = float(tr_cfg.get("weight_decay", 5e-4))
    epochs = int(tr_cfg.get("epochs", 50))
    batch_size = int(tr_cfg.get("batch_size", 256))
    use_cosine_schedule = bool(tr_cfg.get("cosine_schedule", True))
    
    # Data
    data_cfg = cfg.get("data", {})
    use_augment = bool(data_cfg.get("augment", False))
    # Support both bool (for backward compatibility) and float label_encoding
    label_encoding_val = data_cfg.get("label_encoding", 0.0)
    if isinstance(label_encoding_val, bool):
        label_encoding_strength = 1.0 if label_encoding_val else 0.0
    else:
        label_encoding_strength = float(label_encoding_val)
    data_spec = DataSpec(
        root=str(data_cfg.get("root", "./data")),
        batch_size=batch_size,
        eval_batch_size=int(tr_cfg.get("eval_batch_size", 512)),
        num_workers=int(tr_cfg.get("num_workers", 4)),
        download=bool(data_cfg.get("download", True)),
        augment=use_augment,
        label_encoding=label_encoding_strength,
    )
    train_loader, test_loader, train_ds, test_ds = load_fashion_mnist(data_spec)
    
    # Build model
    if param_mode_str == "mup":
        param_mode = ParamMode.MUP
    elif param_mode_str == "ntk":
        param_mode = ParamMode.NTK
    else:
        param_mode = ParamMode.STD
    model_config = MuPMLPConfig(
        d_in=784,
        d_out=10,
        width=width,
        depth=depth,
        base_width=base_width,
        param_mode=param_mode,
        use_bn=use_bn,
    )
    model = MuPMLP(model_config).to(device)
    
    # Optimizer with μP-aware param groups
    param_groups = model.get_param_groups(lr, weight_decay)
    opt = torch.optim.SGD(param_groups, momentum=0.9, nesterov=False)
    
    # LR scheduler
    scheduler = None
    if use_cosine_schedule:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    
    # Run directory
    ts = time.strftime("%Y%m%d_%H%M%S")
    m_ratio = width / base_width
    run_id = f"{ts}_seed{seed}_{param_mode_str}_w{width}_lr{lr:g}_wd{weight_decay:g}"
    if label_encoding_strength > 0.0:
        if label_encoding_strength == 1.0:
            run_id += "_rich"  # Rich mode = training with full shortcut
        else:
            run_id += f"_rich{label_encoding_strength:.2f}"  # Partial shortcut strength
    if run_tag:
        run_id = f"{run_tag}_{run_id}"
    run_dir = runs_dir / exp_name / run_id
    plots_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Save resolved config
    cfg_resolved = dict(cfg)
    cfg_resolved["resolved"] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "device": str(device),
        "train_size": len(train_ds),
        "test_size": len(test_ds),
        "m_ratio": m_ratio,
        "mup_readout_scale": model.mup_readout_scale,
    }
    save_json(cfg_resolved, run_dir / "config.resolved.json")
    
    # Probe samples for metrics
    met_cfg = cfg.get("metrics", {})
    metrics_enabled = bool(met_cfg.get("enabled", True))
    every_epochs = int(met_cfg.get("every_epochs", 1))
    
    probe_cfg = met_cfg.get("probe", {})
    n_probe_train = int(probe_cfg.get("train", 512))
    n_probe_test = int(probe_cfg.get("test", 512))
    probe_seed = int(probe_cfg.get("seed", seed + 12345))
    
    X_probe_train, y_probe_train = sample_probe_inputs_with_labels(train_ds, n_probe_train, probe_seed)
    X_probe_train = X_probe_train.to(device)
    y_probe_train = y_probe_train.to(device)
    
    X_probe_test, y_probe_test = sample_probe_inputs_with_labels(test_ds, n_probe_test, probe_seed + 1)
    X_probe_test = X_probe_test.to(device)
    y_probe_test = y_probe_test.to(device)
    
    # Combined kernel probe set
    #X_kernel = torch.cat([X_probe_train, X_probe_test], dim=0)
    X_kernel = X_probe_train
    
    # Base images for stability computation (pre-augmentation)
    data_root = str(data_cfg.get("root", "./data"))
    X_train_base, _ = sample_probe_base_images(data_root, train=True, n=n_probe_train, seed=probe_seed)
    X_test_base, _ = sample_probe_base_images(data_root, train=False, n=n_probe_test, seed=probe_seed + 1)
    
    # Transforms for stability computation
    aug_transform = get_augmentation_transform()
    eval_transform = get_eval_transform()
    
    # Metric configs
    vel_cfg = VelocityConfig(eps=1e-12, use_centering=True)
    rank_cfg = RankConfig(tol=1e-6, eps=1e-12)
    
    # Logger
    fields = get_fields(depth)
    logger = CSVLogger(run_dir / "metrics.csv", fieldnames=fields)
    
    # State tracking
    metrics_rows: List[Dict[str, float]] = []
    prev_K_for_velocity = None
    prev_Kg_for_velocity = None
    prev_G_for_velocity = None
    prev_gates_for_ode = None
    prev_layer_kernels = None
    prev_gates_binary = None
    
    # Previous KTA values for PAV
    prev_kta_path_train = None
    prev_kta_gate_train = None
    prev_kta_path_test = None
    prev_kta_gate_test = None
    
    # Higher-order storage
    ho_top_interactions_over_time: List[List[Tuple[int, int, float]]] = []
    ho_epochs: List[int] = []
    
    # Initial model state for Shapley
    init_model_state: SwapState = capture_model_state(model)
    
    completed_training = False
    try:
        # Training loop
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            total_acc = 0.0
            n = 0
            
            for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False):
                x = x.to(device)
                y = y.to(device)
                opt.zero_grad(set_to_none=True)
                
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                opt.step()
                
                bs = x.shape[0]
                total_loss += loss.item() * bs
                total_acc += _accuracy(logits, y) * bs
                n += bs
            
            if scheduler is not None:
                scheduler.step()
            
            train_loss = total_loss / max(1, n)
            train_acc = total_acc / max(1, n)
            
            # Evaluate
            is_metrics_epoch = metrics_enabled and (epoch % every_epochs == 0 or epoch == 1 or epoch == epochs)
            
            if is_metrics_epoch:
                train_stats = evaluate(model, train_loader, device)
                train_loss = train_stats["loss"]
                train_acc = train_stats["acc"]
            
            test_stats = evaluate(model, test_loader, device)
            test_loss = test_stats["loss"]
            test_acc = test_stats["acc"]
            
            row: Dict[str, float] = {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "test_loss": float(test_loss),
                "test_acc": float(test_acc),
            }
            
            if is_metrics_epoch:
                model.eval()
                
                # Forward pass on probe sets
                _, gates_train, hidden_train, preacts_train = model.forward_with_aux(X_probe_train)
                _, gates_test, hidden_test, _ = model.forward_with_aux(X_probe_test)
                _, gates_kernel, hidden_kernel, _ = model.forward_with_aux(X_kernel)
                
                # Sanity check: Explicitly binarize gates to ensure 0/1 (defensive programming)
                # Even though forward_with_aux returns binary gates, this ensures consistency
                gates_kernel = [(g > 0).to(torch.float32) for g in gates_kernel]
                gates_train = [(g > 0).to(torch.float32) for g in gates_train]
                gates_test = [(g > 0).to(torch.float32) for g in gates_test]
                
                # ===== GATE-ONLY KERNEL =====
                K_gate = compute_gate_kernel(gates_kernel)
                K_gate_centered = center_kernel(K_gate)
                gate_rank_m = kernel_rank_metrics(K_gate_centered, rank_cfg)
                row["gate_rank"] = gate_rank_m["rank"]
                row["gate_effective_rank"] = gate_rank_m["effective_rank"]
                
                # Gate kernel velocity
                if prev_Kg_for_velocity is None:
                    row["G_V_cka"] = float("nan")
                    row["G_V_fro"] = float("nan")
                else:
                    g_vel = kernel_velocity_metrics(prev_Kg_for_velocity, K_gate, vel_cfg)
                    row["G_V_cka"] = g_vel["V_cka"]
                    row["G_V_fro"] = g_vel["V_fro"]
                prev_Kg_for_velocity = K_gate.detach().clone()
                
                # ===== STABILITY (via augmented pairs) =====
                # Generate two random augmentations of each probe image
                Xtr_a1 = apply_transform_batch(aug_transform, X_train_base).to(device)
                Xtr_a2 = apply_transform_batch(aug_transform, X_train_base).to(device)
                Xte_a1 = apply_transform_batch(aug_transform, X_test_base).to(device)
                Xte_a2 = apply_transform_batch(aug_transform, X_test_base).to(device)
                
                # Sanity check: verify augmentations are different
                if epoch == 1:
                    # Check L2 distance between augmentations
                    l2_diff_train = torch.norm(Xtr_a1 - Xtr_a2, dim=1).mean().item()
                    l2_diff_test = torch.norm(Xte_a1 - Xte_a2, dim=1).mean().item()
                    pixel_diff_train = torch.abs(Xtr_a1 - Xtr_a2).mean().item()
                    pixel_diff_test = torch.abs(Xte_a1 - Xte_a2).mean().item()
                    print(f"[Sanity] Augmentation differences - Train L2: {l2_diff_train:.4f}, pixel: {pixel_diff_train:.4f}")
                    print(f"[Sanity] Augmentation differences - Test L2: {l2_diff_test:.4f}, pixel: {pixel_diff_test:.4f}")
                
                # Gate-only stability (product of per-layer cosine similarities)
                G_S_train = compute_pairwise_gate_stability(model, Xtr_a1, Xtr_a2)
                G_S_test = compute_pairwise_gate_stability(model, Xte_a1, Xte_a2)
                row["G_S_train"] = float(G_S_train.mean().item())
                row["G_S_test"] = float(G_S_test.mean().item())
                row["G_S_gap"] = row["G_S_train"] - row["G_S_test"]
                
                # Geometric mean stability (depth-normalized)
                G_S_geo_train, per_layer_cos_train = compute_geometric_gate_stability(
                    model, Xtr_a1, Xtr_a2, return_per_layer=True
                )
                G_S_geo_test, per_layer_cos_test = compute_geometric_gate_stability(
                    model, Xte_a1, Xte_a2, return_per_layer=True
                )
                row["G_S_geo_train"] = float(G_S_geo_train.mean().item())
                row["G_S_geo_test"] = float(G_S_geo_test.mean().item())
                row["G_S_geo_gap"] = row["G_S_geo_train"] - row["G_S_geo_test"]
                
                # Sanity check: per-layer cosine distributions (first epoch only)
                if epoch == 1 and per_layer_cos_train is not None:
                    for i, cos_layer in enumerate(per_layer_cos_train):
                        mean_cos = cos_layer.mean().item()
                        std_cos = cos_layer.std().item()
                        min_cos = cos_layer.min().item()
                        max_cos = cos_layer.max().item()
                        print(f"[Sanity] Layer {i} cosine - mean: {mean_cos:.4f}, std: {std_cos:.4f}, "
                              f"range: [{min_cos:.4f}, {max_cos:.4f}]")
                        if mean_cos > 0.99:
                            print(f"[Sanity] WARNING: Layer {i} has very high cosine similarity (~{mean_cos:.4f}), "
                                  f"gates might be constant or bypassed")
                
                # Positive vs negative pairs for gap computation
                # Positive: same samples, different augmentations (already computed above)
                # Negative: different samples (shuffle indices)
                N_train = Xtr_a1.shape[0]
                N_test = Xte_a1.shape[0]
                
                # Create negative pairs by shuffling
                # For train: use different samples from the same set
                perm_train = torch.randperm(N_train, device=device)
                Xtr_neg1 = Xtr_a1
                Xtr_neg2 = Xtr_a1[perm_train]  # Different samples
                
                # For test: use different samples from the same set
                perm_test = torch.randperm(N_test, device=device)
                Xte_neg1 = Xte_a1
                Xte_neg2 = Xte_a1[perm_test]  # Different samples
                
                # Compute stability gap (positive vs negative)
                stab_gap_train = compute_stability_gap(
                    model, Xtr_a1, Xtr_a2, Xtr_neg1, Xtr_neg2
                )
                stab_gap_test = compute_stability_gap(
                    model, Xte_a1, Xte_a2, Xte_neg1, Xte_neg2
                )
                
                row["G_S_geo_pos_train"] = float(stab_gap_train["S_pos"].mean().item())
                row["G_S_geo_neg_train"] = float(stab_gap_train["S_neg"].mean().item())
                row["G_S_geo_gap_train"] = float(stab_gap_train["gap"].mean().item())
                
                row["G_S_geo_pos_test"] = float(stab_gap_test["S_pos"].mean().item())
                row["G_S_geo_neg_test"] = float(stab_gap_test["S_neg"].mean().item())
                row["G_S_geo_gap_test"] = float(stab_gap_test["gap"].mean().item())
                
                # Full path stability (input cosine × gate stability)
                in_cos_train = pairwise_cosine(Xtr_a1, Xtr_a2)
                in_cos_test = pairwise_cosine(Xte_a1, Xte_a2)
                S_train = in_cos_train * G_S_train
                S_test = in_cos_test * G_S_test
                row["S_train"] = float(S_train.mean().item())
                row["S_test"] = float(S_test.mean().item())
                row["S_gap"] = row["S_train"] - row["S_test"]
                
                # ===== FULL PATH KERNEL =====
                K_full = compute_path_kernel_from_gates(X_kernel, gates_kernel)
                K_full_centered = center_kernel(K_full)
                path_rank_m = kernel_rank_metrics(K_full_centered, rank_cfg)
                row["path_rank"] = path_rank_m["rank"]
                row["path_effective_rank"] = path_rank_m["effective_rank"]
                
                # Path kernel velocity
                if prev_K_for_velocity is None:
                    row["V_cka"] = float("nan")
                    row["V_fro"] = float("nan")
                else:
                    vel = kernel_velocity_metrics(prev_K_for_velocity, K_full, vel_cfg)
                    row["V_cka"] = vel["V_cka"]
                    row["V_fro"] = vel["V_fro"]
                prev_K_for_velocity = K_full.detach().clone()
                
                # ===== HIDDEN GRAM =====
                H_centered = hidden_kernel - hidden_kernel.mean(dim=0, keepdim=True)
                G = H_centered @ H_centered.T
                hidden_rank_m = kernel_rank_metrics(G, rank_cfg)
                row["hidden_rank"] = hidden_rank_m["rank"]
                row["hidden_effective_rank"] = hidden_rank_m["effective_rank"]
                
                if prev_G_for_velocity is None:
                    row["H_V_cka"] = float("nan")
                    row["H_V_fro"] = float("nan")
                else:
                    h_vel = kernel_velocity_metrics(prev_G_for_velocity, G, vel_cfg)
                    row["H_V_cka"] = h_vel["V_cka"]
                    row["H_V_fro"] = h_vel["V_fro"]
                prev_G_for_velocity = G.detach().clone()
                
                # ===== KTA (Kernel Target Alignment) =====
                # Gate KTA
                K_gate_train = compute_gate_kernel(gates_train)
                K_gate_test = compute_gate_kernel(gates_test)
                curr_kta_gate_train = kernel_target_alignment(K_gate_train, y_probe_train)
                curr_kta_gate_test = kernel_target_alignment(K_gate_test, y_probe_test)
                row["G_KTA_train"] = curr_kta_gate_train
                row["G_KTA_test"] = curr_kta_gate_test
                
                # Hidden KTA
                H_train_centered = hidden_train - hidden_train.mean(dim=0, keepdim=True)
                G_train = H_train_centered @ H_train_centered.T
                G_train_diag = torch.diag(G_train)
                G_train_denom = torch.sqrt(torch.clamp(G_train_diag, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(G_train_diag, min=1e-12)).unsqueeze(0)
                G_train_norm = G_train / torch.clamp(G_train_denom, min=1e-12)
                row["H_KTA_train"] = kernel_target_alignment(G_train_norm, y_probe_train)
                
                H_test_centered = hidden_test - hidden_test.mean(dim=0, keepdim=True)
                G_test = H_test_centered @ H_test_centered.T
                G_test_diag = torch.diag(G_test)
                G_test_denom = torch.sqrt(torch.clamp(G_test_diag, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(G_test_diag, min=1e-12)).unsqueeze(0)
                G_test_norm = G_test / torch.clamp(G_test_denom, min=1e-12)
                row["H_KTA_test"] = kernel_target_alignment(G_test_norm, y_probe_test)
                
                # Path kernel KTA
                K_path_train = compute_path_kernel_from_gates(X_probe_train, gates_train)
                K_path_test = compute_path_kernel_from_gates(X_probe_test, gates_test)
                curr_kta_path_train = kernel_target_alignment(K_path_train, y_probe_train)
                curr_kta_path_test = kernel_target_alignment(K_path_test, y_probe_test)
                row["P_KTA_train"] = curr_kta_path_train
                row["P_KTA_test"] = curr_kta_path_test
                
                # ===== PATH ALIGNMENT VELOCITY (PAV) =====
                if prev_kta_path_train is None:
                    row["pav_path_train"] = float("nan")
                    row["pav_gate_train"] = float("nan")
                    row["pav_path_test"] = float("nan")
                    row["pav_gate_test"] = float("nan")
                else:
                    row["pav_path_train"] = compute_path_alignment_velocity(curr_kta_path_train, prev_kta_path_train)
                    row["pav_gate_train"] = compute_path_alignment_velocity(curr_kta_gate_train, prev_kta_gate_train)
                    row["pav_path_test"] = compute_path_alignment_velocity(curr_kta_path_test, prev_kta_path_test)
                    row["pav_gate_test"] = compute_path_alignment_velocity(curr_kta_gate_test, prev_kta_gate_test)
                
                prev_kta_path_train = curr_kta_path_train
                prev_kta_gate_train = curr_kta_gate_train
                prev_kta_path_test = curr_kta_path_test
                prev_kta_gate_test = curr_kta_gate_test
                
                # ===== RANK BUDGET ALLOCATION (RBA) =====
                rba_path_train = compute_rank_budget_allocation(K_path_train, y_probe_train)
                row["rba_path_train"] = rba_path_train["rank_budget_allocation"]
                row["rba_path_train_overlap"] = rba_path_train["top_eig_label_overlap"]
                row["rba_path_train_eff_rank"] = rba_path_train["effective_rank_in_label_subspace"]
                
                rba_gate_train = compute_rank_budget_allocation(K_gate_train, y_probe_train)
                row["rba_gate_train"] = rba_gate_train["rank_budget_allocation"]
                row["rba_gate_train_overlap"] = rba_gate_train["top_eig_label_overlap"]
                row["rba_gate_train_eff_rank"] = rba_gate_train["effective_rank_in_label_subspace"]
                
                rba_path_test = compute_rank_budget_allocation(K_path_test, y_probe_test)
                row["rba_path_test"] = rba_path_test["rank_budget_allocation"]
                row["rba_path_test_overlap"] = rba_path_test["top_eig_label_overlap"]
                row["rba_path_test_eff_rank"] = rba_path_test["effective_rank_in_label_subspace"]
                
                rba_gate_test = compute_rank_budget_allocation(K_gate_test, y_probe_test)
                row["rba_gate_test"] = rba_gate_test["rank_budget_allocation"]
                row["rba_gate_test_overlap"] = rba_gate_test["top_eig_label_overlap"]
                row["rba_gate_test_eff_rank"] = rba_gate_test["effective_rank_in_label_subspace"]
                
                # ===== GATE FLIPS =====
                # Gates are already binarized above, just ensure float32 dtype
                curr_gates_binary = [g.to(torch.float32) for g in gates_kernel]
                if prev_gates_binary is None:
                    row["gate_flips_total"] = float("nan")
                    row["gate_flips_per_sample"] = float("nan")
                    row["gate_flip_rate"] = float("nan")
                    for i in range(depth):
                        row[f"gate_flips_layer_{i}"] = float("nan")
                else:
                    flip_metrics = count_gate_flips(prev_gates_binary, curr_gates_binary)
                    row.update(flip_metrics)
                prev_gates_binary = [g.detach().clone() for g in curr_gates_binary]
                
                # ===== ODE METRICS (Deep Path Kernel ODE) =====
                # Use gates from kernel probe set for ODE metrics (from shared forward pass)
                curr_gates = gates_kernel
                if prev_gates_for_ode is None:
                    # First epoch: no previous gates, set ODE metrics to NaN
                    row["ode_mobility_mean"] = float("nan")
                    row["ode_mobility_max"] = float("nan")
                    row["ode_bottleneck"] = float("nan")
                    row["ode_bottleneck_cent"] = float("nan")
                    row["ode_bottleneck_off"] = float("nan")
                    row["ode_bottleneck_norm"] = float("nan")
                    row["ode_r_PR_min"] = float("nan")
                    row["ode_r_PR_min_norm"] = float("nan")
                    row["ode_E_min"] = float("nan")
                    row["ode_E_min_off"] = float("nan")
                    row["ode_E_min_geo"] = float("nan")
                    row["ode_global_energy"] = float("nan")
                    row["ode_global_energy_off"] = float("nan")
                    row["ode_r_PR_min_global"] = float("nan")
                    row["ode_r_PR_min_global_norm"] = float("nan")
                    row["ode_remainder"] = float("nan")
                    row["ode_coherence"] = float("nan")
                    row["ode_coherence_corr"] = float("nan")
                    row["ode_delta_norm"] = float("nan")
                    row["ode_second_order_frac"] = float("nan")
                    for i in range(depth):
                        row[f"ode_mobility_{i}"] = float("nan")
                        row[f"ode_context_norm_{i}"] = float("nan")
                        row[f"ode_context_norm_cent_{i}"] = float("nan")
                        row[f"ode_context_norm_off_{i}"] = float("nan")
                        row[f"ode_context_energy_{i}"] = float("nan")
                        row[f"ode_context_energy_off_{i}"] = float("nan")
                        row[f"ode_context_energy_geo_{i}"] = float("nan")
                        row[f"ode_context_concentration_{i}"] = float("nan")
                        row[f"ode_bottleneck_norm_{i}"] = float("nan")
                        row[f"ode_contribution_{i}"] = float("nan")
                else:
                    ode_metrics = compute_ode_metrics(prev_gates_for_ode, curr_gates)
                    row.update(ode_metrics)
                # Store current gates for next epoch
                prev_gates_for_ode = [g.detach().clone() for g in curr_gates]
                
                # ===== HIGHER-ORDER METRICS =====
                curr_layer_kernels = compute_gram(curr_gates, eps=1e-12, normalize=True)
                
                if prev_layer_kernels is None:
                    for field in ["ho_rho_1", "ho_rho_2", "ho_rho_higher",
                                  "ho_mean_alignment", "ho_frac_neg_alignment",
                                  "ho_kta_linear", "ho_kta_pairwise", "ho_kta_higher_order",
                                  "ho_interaction_dominance", "ho_effective_num_pairs",
                                  "ho_layer_contrib_entropy", "ho_layer_contrib_max", "ho_layer_contrib_max_idx"]:
                        row[field] = float("nan")
                    for i in range(10):
                        row[f"ho_top_interaction_{i}_layers"] = float("nan")
                        row[f"ho_top_interaction_{i}_value"] = float("nan")
                    for i in range(5):
                        row[f"ho_kta_top_pair_{i}"] = float("nan")
                        row[f"ho_kta_top_pair_{i}_layers"] = float("nan")
                else:
                    ho_metrics = compute_higher_order_metrics(prev_layer_kernels, curr_layer_kernels, eps=1e-12)
                    ho_flat = flatten_higher_order_metrics(ho_metrics)
                    row.update(ho_flat)
                    
                    ho_top_interactions_over_time.append(ho_metrics.top_interactions)
                    ho_epochs.append(epoch)
                    
                    y_kernel_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
                    label_kta = compute_label_relevance_decomposition(ho_metrics, y_kernel_combined, eps=1e-12)
                    row["ho_kta_linear"] = label_kta["kta_linear"]
                    row["ho_kta_pairwise"] = label_kta["kta_pairwise"]
                    row["ho_kta_higher_order"] = label_kta["kta_higher_order"]
                    
                    top_pair_kta = compute_top_pair_kta(ho_metrics, y_kernel_combined, eps=1e-12)
                    for k, v in top_pair_kta.items():
                        if k.startswith("kta_top_pair_"):
                            row[f"ho_{k}"] = v
                
                prev_layer_kernels = [K.detach().clone() for K in curr_layer_kernels]
                
                # ===== GROKKING METRICS (Shapley, etc.) =====
                y_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
                
                # Topological Information Ratio
                tau_metrics = compute_topological_info_ratio(K_gate, K_full, y_combined)
                row.update(tau_metrics)
                
                # Shapley decomposition
                try:
                    shap_metrics = compute_shapley_decomposition(
                        model, init_model_state, X_probe_train, y_probe_train, device,
                        swap_mode=SwapMode.LINEAR_EXTENSION, bn_mode=BNMode.BN_FROM_WEIGHTS,
                    )
                    row.update(shap_metrics)
                    
                    swap_sens = compute_swap_sensitivity_index(
                        shap_metrics["shap_acc_tt"],
                        shap_metrics["shap_acc_t0"],
                        shap_metrics["shap_acc_0t"],
                        shap_metrics["shap_acc_00"],
                    )
                    row.update(swap_sens)
                except Exception:
                    for k in ["shap_L_00", "shap_L_t0", "shap_L_0t", "shap_L_tt",
                              "shap_acc_00", "shap_acc_t0", "shap_acc_0t", "shap_acc_tt",
                              "shap_phi_W", "shap_phi_G", "shap_total_improvement",
                              "shap_interaction", "shap_synergy",
                              "shap_gate_share", "shap_gate_share_abs",
                              "shap_phi_W_acc", "shap_phi_G_acc",
                              "shap_interaction_acc", "shap_synergy_acc",
                              "shap_gate_share_acc", "shap_gate_share_acc_abs",
                              "swap_E_G", "swap_E_W", "swap_relative_E_G"]:
                        row[k] = float("nan")
                
                # Gate readout score
                try:
                    readout_metrics = compute_gate_readout_score(
                        model, X_probe_train, y_probe_train,
                        X_probe_test, y_probe_test, device,
                    )
                    row.update(readout_metrics)
                except Exception:
                    row["gate_readout_acc"] = float("nan")
                    row["gate_readout_train_acc"] = float("nan")
                    row["gate_probe_frac_active"] = float("nan")
                
                # Gate separation
                try:
                    X_combined = torch.cat([X_probe_train, X_probe_test], dim=0)
                    sep_metrics = compute_gate_separation(model, X_combined, y_combined, device)
                    row.update(sep_metrics)
                except Exception:
                    row["gate_hamming_gap"] = float("nan")
                    row["gate_nn_acc"] = float("nan")
                    row["gate_within_class_hamming"] = float("nan")
                    row["gate_between_class_hamming"] = float("nan")
            
            # Fill missing fields
            for k in fields:
                row.setdefault(k, float("nan"))
            
            logger.log(row)
            metrics_rows.append(row)
            
            # Print progress
            if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
                print(
                    f"[{run_id}] epoch={epoch:4d} "
                    f"train_acc={train_acc:.3f} test_acc={test_acc:.3f} "
                    f"G_S_train={row.get('G_S_train', float('nan')):.3f} "
                    f"G_KTA_train={row.get('G_KTA_train', float('nan')):.3f} "
                    f"gate_rank={row.get('gate_rank', float('nan')):.0f}"
                )
        
        completed_training = True
    except KeyboardInterrupt:
        # Ensure we release open file handles so NFS can remove files cleanly.
        print("\nInterrupted by user. Closing logger and exiting early.")
    finally:
        logger.close()
    
    if completed_training:
        # Generate plots
        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_run_timeseries(metrics_rows, plots_dir)
        plot_all_higher_order_timeseries(metrics_rows, plots_dir)
        plot_all_grokking_timeseries(metrics_rows, plots_dir)
        
        if ho_epochs and ho_top_interactions_over_time:
            plot_top_interactions_over_time(
                ho_epochs, ho_top_interactions_over_time,
                plots_dir / "ho_top_interactions_over_time.png"
            )
        
        print(f"\nSaved run to: {run_dir}\n")


if __name__ == "__main__":
    main()

