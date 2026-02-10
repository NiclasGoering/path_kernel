from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Ensure repo root is on sys.path when run as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.fourier_matrix_completion import (
    FourierMatrixCompletionSpec,
    FourierMatrixCompletionDataset,
    make_fourier_matrix_splits,
)
from src.kernels.path_kernel import PathKernelConfig, compute_path_kernel_matrix, center_kernel
from src.metrics.kta import kernel_target_alignment, compute_path_alignment_velocity, compute_rank_budget_allocation
from src.metrics.mobility import compute_distance_to_flip
from src.metrics.ode import compute_ode_metrics, compute_gram
from src.metrics.rank import RankConfig, kernel_rank_metrics
from src.metrics.stability import StabilityConfig, path_stability, path_stability_gaussian
from src.metrics.velocity import VelocityConfig, kernel_velocity_metrics
from src.metrics.grokking import (
    compute_topological_info_ratio,
    compute_gate_pattern_kernel_analysis,
)
from src.metrics.grokking_regression import (
    compute_gate_entropy_from_gates,
    compute_gate_distance_metrics,
    compute_gate_regression_readout,
    flatten_gates,
)
from src.metrics.memorization import (
    compute_gates,
    compute_Ktilde_top,
    compute_Ktilde_path,
    compute_hat_and_leverage,
    compute_leverage_summary,
    compute_dirichlet_energy,
)
from src.utils.config import load_json, apply_overrides, save_json
from src.utils.device import get_device
from src.utils.logging import CSVLogger
from src.utils.plots import plot_run_timeseries
from src.utils.seed import seed_all
from src.cnn.metrics.higher_order import (
    compute_higher_order_metrics,
    compute_label_relevance_decomposition,
    compute_top_pair_kta,
    flatten_higher_order_metrics,
)
from src.cnn.metrics.higher_order_plots import (
    plot_interaction_heatmap,
    plot_alignment_heatmap,
    plot_top_interactions_over_time,
    plot_all_higher_order_timeseries,
)
from src.metrics.grokking_plots import plot_all_grokking_timeseries
from src.models.smooth_gated_factor import SmoothGatedFactorConfig, SmoothGatedFactorModel


@torch.no_grad()
def evaluate_regression(
    model: SmoothGatedFactorModel,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    n = 0
    for x, y_val, _ in loader:
        x = x.to(device).to(dtype)
        y_val = y_val.to(device).to(dtype)
        with torch.cuda.amp.autocast(enabled=amp, dtype=amp_dtype):
            preds = model(x)
            loss = F.mse_loss(preds, y_val)
        bs = x.shape[0]
        total_loss += loss.item() * bs
        n += bs
    return {"loss": total_loss / max(1, n), "acc": float("nan")}


def sample_probe_inputs(dataset: FourierMatrixCompletionDataset, n: int, seed: int) -> torch.Tensor:
    n = min(n, len(dataset))
    g = torch.Generator()
    g.manual_seed(int(seed))
    idx = torch.randperm(len(dataset), generator=g)[:n]
    xs = []
    for i in idx.tolist():
        x, _, _ = dataset[i]
        xs.append(x)
    return torch.stack(xs, dim=0)


def sample_probe_inputs_with_labels(
    dataset: FourierMatrixCompletionDataset, n: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = min(n, len(dataset))
    g = torch.Generator()
    g.manual_seed(int(seed))
    idx = torch.randperm(len(dataset), generator=g)[:n]
    xs = []
    ys = []
    for i in idx.tolist():
        x, _, y_label = dataset[i]
        xs.append(x)
        ys.append(y_label)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def sample_probe_inputs_with_targets(
    dataset: FourierMatrixCompletionDataset, n: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = min(n, len(dataset))
    g = torch.Generator()
    g.manual_seed(int(seed))
    idx = torch.randperm(len(dataset), generator=g)[:n]
    xs = []
    ys = []
    for i in idx.tolist():
        x, y_val, _ = dataset[i]
        xs.append(x)
        ys.append(y_val)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.float32)


def sample_random_inputs(
    d_in: int,
    n: int,
    seed: int,
    target_norm: float = (2.0 ** 0.5),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(int(seed))
    X = torch.randn((n, d_in), generator=g, dtype=dtype)
    norms = torch.linalg.norm(X, dim=1, keepdim=True).clamp_min(1e-12)
    X = X / norms * float(target_norm)
    return X.to(dtype=dtype)


@torch.no_grad()
def compute_geometric_gate_stability(
    model: SmoothGatedFactorModel,
    X1: torch.Tensor,
    X2: torch.Tensor,
    eps: float = 1e-12,
    return_per_layer: bool = False,
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    _, gates1, _, _ = model.forward_with_aux(X1)
    _, gates2, _, _ = model.forward_with_aux(X2)
    N = X1.shape[0]
    per_layer_cos = []
    for g1, g2 in zip(gates1, gates2):
        g1_flat = g1.float().reshape(N, -1)
        g2_flat = g2.float().reshape(N, -1)
        dot = (g1_flat * g2_flat).sum(dim=1)
        denom = torch.sqrt((g1_flat * g1_flat).sum(dim=1) * (g2_flat * g2_flat).sum(dim=1)).clamp_min(eps)
        cos = dot / denom
        per_layer_cos.append(cos)
    log_cos = torch.stack([torch.log(cos.clamp_min(eps)) for cos in per_layer_cos], dim=0)
    stability = torch.exp(log_cos.mean(dim=0))
    if return_per_layer:
        return stability, per_layer_cos
    return stability, None


@torch.no_grad()
def compute_stability_gap(
    model: SmoothGatedFactorModel,
    X_pos1: torch.Tensor,
    X_pos2: torch.Tensor,
    X_neg1: torch.Tensor,
    X_neg2: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    S_pos, _ = compute_geometric_gate_stability(model, X_pos1, X_pos2, eps=eps)
    S_neg, _ = compute_geometric_gate_stability(model, X_neg1, X_neg2, eps=eps)
    gap = S_pos - S_neg
    return {
        "S_pos": S_pos,
        "S_neg": S_neg,
        "gap": gap,
    }


@torch.no_grad()
def compute_gate_mobility_smooth(
    model: SmoothGatedFactorModel,
    optimizer: torch.optim.Optimizer,
    preacts: List[torch.Tensor],
    eps: float = 1e-8,
) -> Dict[str, float]:
    opt_name = type(optimizer).__name__.lower()
    gate_group = None
    for group in optimizer.param_groups:
        if group.get("name", "") == "gate":
            gate_group = group
            break
    if gate_group is None:
        gate_group = optimizer.param_groups[1] if len(optimizer.param_groups) > 1 else optimizer.param_groups[0]
    lr = gate_group["lr"]
    opt_eps = gate_group.get("eps", 1e-8)

    distances = compute_distance_to_flip(preacts)
    mobilities = []
    result: Dict[str, float] = {}

    params_by_layer = model.gate_params_by_layer()

    for layer_idx, (layer_params, d_bar) in enumerate(zip(params_by_layer, distances)):
        update_norm_sq = 0.0
        for param in layer_params:
            if "adam" in opt_name:
                state = optimizer.state.get(param, {})
                if len(state) == 0 or "exp_avg" not in state:
                    update_norm_sq += float(param.numel())
                else:
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    adaptive_step = m / (v.sqrt() + opt_eps)
                    update_norm_sq += float((adaptive_step ** 2).sum().item())
            else:
                state = optimizer.state.get(param, {})
                if "momentum_buffer" in state:
                    update_dir = state["momentum_buffer"]
                else:
                    update_dir = param.grad if param.grad is not None else None
                if update_dir is None:
                    update_norm_sq += 0.0
                else:
                    update_norm_sq += float((update_dir ** 2).sum().item())
        update_norm = update_norm_sq ** 0.5
        if d_bar > eps:
            mobility = (lr * update_norm) / d_bar
        else:
            mobility = float("inf")
        mobilities.append(mobility)
        result[f"M_gate_L{layer_idx}"] = mobility
        result[f"d_flip_L{layer_idx}"] = d_bar

    if mobilities:
        result["M_gate_mean"] = sum(mobilities) / len(mobilities)
        result["M_gate_max"] = max(mobilities)

    return result


def _compute_tau(epoch: int, epochs: int, tau_start: float, tau_end: float, schedule: str) -> float:
    if epochs <= 1:
        return float(tau_end)
    t = (epoch - 1) / max(1, epochs - 1)
    if schedule == "linear":
        return float(tau_start + (tau_end - tau_start) * t)
    if schedule == "cosine":
        return float(tau_end + 0.5 * (tau_start - tau_end) * (1.0 + torch.cos(torch.tensor(t * torch.pi)).item()))
    raise ValueError(f"Unknown tau schedule: {schedule}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to JSON config.")
    p.add_argument("--set", action="append", default=[], help="Override like key=value (dot paths). Can repeat.")
    args = p.parse_args()

    overrides: List[Tuple[str, str]] = []
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        k, v = item.split("=", 1)
        overrides.append((k.strip(), v.strip()))

    cfg = load_json(args.config)
    cfg = apply_overrides(cfg, overrides)

    exp = cfg.get("experiment", {})
    exp_name = exp.get("name", "fourier_matrix_completion")
    runs_dir = Path(exp.get("runs_dir", "runs"))
    run_tag = exp.get("tag", "")

    seed = int(cfg.get("seed", 0))
    seed_all(seed, deterministic=bool(cfg.get("deterministic", False)))

    device = get_device(cfg.get("training", {}).get("device", "cuda"))

    tr_cfg = cfg.get("training", {})
    dtype_str = str(tr_cfg.get("dtype", "float32")).lower()
    if dtype_str == "float64":
        torch.set_default_dtype(torch.float64)
        dtype = torch.float64
    else:
        torch.set_float32_matmul_precision("high")
        dtype = torch.float32

    tf32 = bool(tr_cfg.get("tf32", True))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32

    # Data
    data_cfg = cfg.get("data", {})
    spec = FourierMatrixCompletionSpec(
        p=int(data_cfg.get("p", 97)),
        obs_frac=float(data_cfg.get("obs_frac", 0.4)),
        split_seed=int(data_cfg.get("split_seed", seed)),
        frequencies=list(data_cfg.get("frequencies", [1])),
        amplitudes=list(data_cfg.get("amplitudes", [])) or None,
        phases=list(data_cfg.get("phases", [])) or None,
    )
    train_idx, test_idx = make_fourier_matrix_splits(spec)
    train_ds = FourierMatrixCompletionDataset(spec, train_idx, dtype=dtype)
    test_ds = FourierMatrixCompletionDataset(spec, test_idx, dtype=dtype)
    num_classes = spec.p

    # Pre-load datasets to GPU for speedup
    print("Pre-loading datasets to GPU...")
    train_x = torch.stack([train_ds[i][0] for i in range(len(train_ds))]).to(device).to(dtype)
    train_y = torch.stack([train_ds[i][1] for i in range(len(train_ds))]).to(device).to(dtype)
    train_label = torch.tensor([train_ds[i][2] for i in range(len(train_ds))], dtype=torch.long, device=device)
    test_x = torch.stack([test_ds[i][0] for i in range(len(test_ds))]).to(device).to(dtype)
    test_y = torch.stack([test_ds[i][1] for i in range(len(test_ds))]).to(device).to(dtype)
    test_label = torch.tensor([test_ds[i][2] for i in range(len(test_ds))], dtype=torch.long, device=device)
    print(f"Pre-loaded {len(train_x)} train samples and {len(test_x)} test samples to {device}")

    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg.get("batch_size", 512)),
        shuffle=True,
        drop_last=False,
        num_workers=int(tr_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(tr_cfg.get("persistent_workers", False)),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(tr_cfg.get("eval_batch_size", 4096)),
        shuffle=False,
        drop_last=False,
        num_workers=int(tr_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(tr_cfg.get("persistent_workers", False)),
    )
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg.get("eval_batch_size", 4096)),
        shuffle=False,
        drop_last=False,
        num_workers=int(tr_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(tr_cfg.get("persistent_workers", False)),
    )

    # Model
    model_cfg = cfg.get("model", {})
    factor_cfg = SmoothGatedFactorConfig(
        p=spec.p,
        width=int(model_cfg.get("width", 256)),
        depth=int(model_cfg.get("depth", 3)),
        init_scale=float(model_cfg.get("init_scale", 1.0)),
        init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
        tau_init=float(model_cfg.get("tau_init", 0.1)),
        normalize_embeddings=bool(model_cfg.get("normalize_embeddings", False)),
        normalize_eps=float(model_cfg.get("normalize_eps", 1e-12)),
        scale_output_by_width=bool(model_cfg.get("scale_output_by_width", False)),
    )
    model = SmoothGatedFactorModel(factor_cfg).to(device).to(dtype=dtype)

    if bool(tr_cfg.get("compile", False)) and hasattr(torch, "compile"):
        model = torch.compile(model)

    # Optimizer with two parameter groups
    lr_w = float(tr_cfg.get("lr_w", 1e-3))
    lr_u = float(tr_cfg.get("lr_u", 5e-5))
    wd_w = float(tr_cfg.get("weight_decay_w", 1e-2))
    wd_u = float(tr_cfg.get("weight_decay_u", 0.0))
    opt_name = str(tr_cfg.get("optimizer", "adamw")).lower()
    fast_params, gate_params = model.get_parameter_groups()

    if opt_name == "adamw":
        opt = torch.optim.AdamW(
            [
                {"params": fast_params, "lr": lr_w, "weight_decay": wd_w, "name": "fast"},
                {"params": gate_params, "lr": lr_u, "weight_decay": wd_u, "name": "gate"},
            ],
            eps=float(tr_cfg.get("adam_eps", 1e-8)),
        )
    elif opt_name == "sgd":
        momentum = float(tr_cfg.get("momentum", 0.9))
        opt = torch.optim.SGD(
            [
                {"params": fast_params, "lr": lr_w, "weight_decay": wd_w, "name": "fast"},
                {"params": gate_params, "lr": lr_u, "weight_decay": wd_u, "name": "gate"},
            ],
            momentum=momentum,
        )
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    use_amp = bool(tr_cfg.get("amp", True)) and (device.type == "cuda") and (dtype == torch.float32)
    amp_dtype_str = str(tr_cfg.get("amp_dtype", "bfloat16")).lower()
    amp_dtype = torch.bfloat16 if amp_dtype_str == "bfloat16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))

    epochs = int(tr_cfg.get("epochs", 100000))
    tau_start = float(tr_cfg.get("tau_start", factor_cfg.tau_init))
    tau_end = float(tr_cfg.get("tau_end", 0.01))
    tau_schedule = str(tr_cfg.get("tau_schedule", "linear")).lower()

    # Run dir
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"{ts}_seed{seed}_p{spec.p}_obs{spec.obs_frac:.3f}_d{factor_cfg.width}_L{factor_cfg.depth}_wd{wd_w:g}"
    if run_tag:
        run_id = f"{run_tag}_{run_id}"
    run_dir = runs_dir / exp_name / run_id
    plots_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg_resolved = dict(cfg)
    cfg_resolved["resolved"] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "device": str(device),
        "train_size": len(train_ds),
        "test_size": len(test_ds),
        "d_in": train_ds.d_in,
        "d_out": 1,
        "dtype": dtype_str,
    }
    save_json(cfg_resolved, run_dir / "config.resolved.json")

    # Probes (fixed across training)
    met_cfg = cfg.get("metrics", {})
    metrics_enabled = bool(met_cfg.get("enabled", True))
    every_epochs = int(met_cfg.get("every_epochs", 1))

    probe_cfg = met_cfg.get("probe", {})
    n_probe_train = int(probe_cfg.get("train", 1024))
    n_probe_test = int(probe_cfg.get("test", 1024))
    n_probe_rand = int(probe_cfg.get("rand", 1024))
    probe_seed = int(probe_cfg.get("seed", seed + 12345))

    X_probe_train, y_probe_train = sample_probe_inputs_with_labels(train_ds, n_probe_train, seed=probe_seed)
    X_probe_train = X_probe_train.to(device).to(dtype=dtype)
    y_probe_train = y_probe_train.to(device)
    X_probe_test, y_probe_test = sample_probe_inputs_with_labels(test_ds, n_probe_test, seed=probe_seed + 1)
    X_probe_test = X_probe_test.to(device).to(dtype=dtype)
    y_probe_test = y_probe_test.to(device)
    _, y_probe_train_val = sample_probe_inputs_with_targets(train_ds, n_probe_train, seed=probe_seed)
    _, y_probe_test_val = sample_probe_inputs_with_targets(test_ds, n_probe_test, seed=probe_seed + 1)
    y_probe_train_val = y_probe_train_val.to(device).to(dtype=dtype)
    y_probe_test_val = y_probe_test_val.to(device).to(dtype=dtype)
    X_probe_rand = sample_random_inputs(train_ds.d_in, n_probe_rand, seed=probe_seed + 2, dtype=dtype).to(device)

    kernel_probe = probe_cfg.get("kernel_probe", {"mode": "union"})
    mode = str(kernel_probe.get("mode", "union")).lower()
    if mode == "train":
        X_kernel = X_probe_train.to(dtype=dtype)
    elif mode == "test":
        X_kernel = X_probe_test.to(dtype=dtype)
    elif mode == "rand":
        X_kernel = X_probe_rand.to(dtype=dtype)
    elif mode == "union":
        parts = []
        if bool(kernel_probe.get("include_train", True)):
            parts.append(X_probe_train.to(dtype=dtype))
        if bool(kernel_probe.get("include_test", True)):
            parts.append(X_probe_test.to(dtype=dtype))
        if bool(kernel_probe.get("include_rand", False)):
            parts.append(X_probe_rand.to(dtype=dtype))
        if not parts:
            raise ValueError("kernel_probe union has no parts enabled.")
        X_kernel = torch.cat(parts, dim=0)
    else:
        raise ValueError(f"Unknown kernel_probe.mode: {mode}")

    kernel_cfg = PathKernelConfig(
        include_input=bool(met_cfg.get("kernel", {}).get("include_input", True)),
        normalize=bool(met_cfg.get("kernel", {}).get("normalize", True)),
        eps=float(met_cfg.get("kernel", {}).get("eps", 1e-12)),
    )
    gate_kernel_cfg = PathKernelConfig(
        include_input=False,
        normalize=bool(met_cfg.get("kernel", {}).get("normalize", True)),
        eps=float(met_cfg.get("kernel", {}).get("eps", 1e-12)),
    )
    vel_cfg = VelocityConfig(
        eps=float(met_cfg.get("velocity", {}).get("eps", 1e-12)),
        use_centering=bool(met_cfg.get("velocity", {}).get("use_centering", True)),
    )
    rank_cfg = RankConfig(
        tol=float(met_cfg.get("rank", {}).get("tol", 1e-6)),
        eps=float(met_cfg.get("rank", {}).get("eps", 1e-12)),
    )
    stab_cfg = StabilityConfig(
        neighbor_deltas=list(met_cfg.get("stability", {}).get("neighbor_deltas", [1, 2])),
        eps=float(met_cfg.get("stability", {}).get("eps", 1e-12)),
    )
    rand_noise_sigma = float(met_cfg.get("stability", {}).get("rand_noise_sigma", 0.05))
    rand_noise_samples = int(met_cfg.get("stability", {}).get("rand_noise_samples", 4))

    # Logger fields (mirror train.py)
    fields = [
        "epoch",
        "train_loss", "train_acc",
        "test_loss", "test_acc",
        "nuclear_norm_loss", "nuclear_lambda",
        "ode_bottleneck_loss", "ode_bottleneck_lambda",
        "V_cka", "V_fro",
        "S_train", "S_test", "S_rand", "S_gap",
        "path_rank", "path_effective_rank",
        "G_V_cka", "G_V_fro",
        "G_S_train", "G_S_test", "G_S_gap",
        "gate_rank", "gate_effective_rank",
        "H_V_cka", "H_V_fro",
        "hidden_rank", "hidden_effective_rank",
        "G_KTA_train", "G_KTA_test",
        "H_KTA_train", "H_KTA_test",
        "M_gate_mean", "M_gate_max",
    ]
    for i in range(factor_cfg.depth):
        fields.append(f"M_gate_L{i}")
        fields.append(f"d_flip_L{i}")
    fields.append("gen_error_proxy")

    fields.extend([
        "ode_mobility_mean", "ode_mobility_max", "ode_bottleneck",
        "ode_bottleneck_cent", "ode_bottleneck_off", "ode_bottleneck_norm",
        "ode_r_PR_min", "ode_r_PR_min_norm",
        "ode_E_min",
        "ode_remainder", "ode_coherence", "ode_coherence_corr",
        "ode_delta_norm", "ode_second_order_frac",
    ])
    for i in range(factor_cfg.depth):
        fields.append(f"ode_mobility_{i}")
        fields.append(f"ode_context_norm_{i}")
        fields.append(f"ode_context_norm_cent_{i}")
        fields.append(f"ode_context_norm_off_{i}")
        fields.append(f"ode_context_energy_{i}")
        fields.append(f"ode_context_concentration_{i}")
        fields.append(f"ode_bottleneck_norm_{i}")
        fields.append(f"ode_contribution_{i}")

    fields.extend([
        "G_S_geo_train", "G_S_geo_test", "G_S_geo_gap",
        "G_S_geo_pos_train", "G_S_geo_neg_train", "G_S_geo_gap_train",
        "G_S_geo_pos_test", "G_S_geo_neg_test", "G_S_geo_gap_test",
    ])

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
    fields.extend([
        "gate_entropy_mean", "gate_entropy_min", "gate_entropy_max",
        "gate_mse_within", "gate_mse_between", "gate_mse_gap",
        "gate_cos_within", "gate_cos_between", "gate_cos_gap",
        "gate_readout_mse", "gate_readout_r2",
    ])
    for i in range(factor_cfg.depth):
        fields.append(f"gate_entropy_L{i}")
    fields.extend([
        "jac_kta_W", "jac_kta_G", "jac_gate_share_kernel",
        "jac_K_W_fro", "jac_K_G_fro", "jac_fro_ratio",
        "gate_pattern_kta", "weight_ntk_kta", "gate_pattern_share",
        "gate_pattern_fro", "weight_ntk_fro", "fro_ratio",
    ])

    fields.extend([
        "pav_path_train", "pav_gate_train",
        "rba_path_train", "rba_path_train_overlap", "rba_path_train_eff_rank",
        "rba_gate_train", "rba_gate_train_overlap", "rba_gate_train_eff_rank",
    ])
    fields.extend([
        "pav_path_test", "pav_gate_test",
        "rba_path_test", "rba_path_test_overlap", "rba_path_test_eff_rank",
        "rba_gate_test", "rba_gate_test_overlap", "rba_gate_test_eff_rank",
    ])
    fields.extend([
        "mem_lev_gate_mean", "mem_lev_gate_std", "mem_lev_gate_min", "mem_lev_gate_max",
        "mem_lev_gate_frac_0.9", "mem_lev_gate_frac_0.99",
        "mem_d_eff_gate",
    ])
    fields.extend([
        "mem_lev_path_mean", "mem_lev_path_std", "mem_lev_path_min", "mem_lev_path_max",
        "mem_lev_path_frac_0.9", "mem_lev_path_frac_0.99",
        "mem_d_eff_path",
    ])
    fields.extend(["dirichlet_gate_E", "dirichlet_gate_E_norm"])
    fields.extend(["dirichlet_path_E", "dirichlet_path_E_norm"])

    logger = CSVLogger(run_dir / "metrics.csv", fieldnames=fields)

    metrics_rows: List[Dict[str, float]] = []
    prev_K_for_velocity = None
    prev_Kg_for_velocity = None
    prev_G_for_velocity = None
    prev_gates_for_ode = None
    prev_layer_kernels = None
    prev_kta_path_train = None
    prev_kta_gate_train = None
    prev_kta_path_test = None
    prev_kta_gate_test = None

    ho_top_interactions_over_time: List[List[Tuple[Tuple[int, int], float]]] = []
    ho_epochs: List[int] = []
    heatmap_epochs = set(met_cfg.get("higher_order", {}).get("heatmap_epochs", []))

    grok_cfg = met_cfg.get("grokking", {})
    grokking_enabled = bool(grok_cfg.get("enabled", False))
    grokking_every = int(grok_cfg.get("every_epochs", every_epochs))
    compute_gate_readout = bool(grok_cfg.get("compute_gate_readout", True))
    compute_gate_sep = bool(grok_cfg.get("compute_gate_separation", True))
    compute_jacobian = bool(grok_cfg.get("compute_jacobian", False))
    jacobian_max_samples = int(grok_cfg.get("jacobian_max_samples", 64))

    for epoch in tqdm(range(1, epochs + 1), desc="Training"):
        model.train()
        tau = _compute_tau(epoch, epochs, tau_start, tau_end, tau_schedule)
        model.set_tau(tau)

        total_loss = 0.0
        n = 0
        for x, y_val, _ in train_loader:
            x = x.to(device).to(dtype)
            y_val = y_val.to(device).to(dtype)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.cuda.amp.autocast(enabled=True, dtype=amp_dtype):
                    preds = model(x)
                    loss = F.mse_loss(preds, y_val)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(opt)
                scaler.update()
            else:
                preds = model(x)
                loss = F.mse_loss(preds, y_val)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()

            bs = x.shape[0]
            total_loss += loss.item() * bs
            n += bs

        train_loss = total_loss / max(1, n)

        is_metrics_epoch = metrics_enabled and (epoch % every_epochs == 0 or epoch == 1)
        if is_metrics_epoch:
            train_stats = evaluate_regression(model, train_eval_loader, device, dtype, use_amp, amp_dtype)
            test_stats = evaluate_regression(model, test_loader, device, dtype, use_amp, amp_dtype)
            train_loss = train_stats["loss"]
            test_loss = test_stats["loss"]
        else:
            test_stats = evaluate_regression(model, test_loader, device, dtype, use_amp, amp_dtype)
            test_loss = test_stats["loss"]

        row: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "train_acc": float("nan"),
            "test_loss": float(test_loss),
            "test_acc": float("nan"),
            "nuclear_norm_loss": float("nan"),
            "nuclear_lambda": float("nan"),
            "ode_bottleneck_loss": float("nan"),
            "ode_bottleneck_lambda": float("nan"),
        }

        if is_metrics_epoch:
            model.eval()

            if X_kernel.dtype != dtype:
                X_kernel = X_kernel.to(dtype=dtype)
            out = compute_path_kernel_matrix(model, X_kernel, kernel_cfg)
            gates_kernel = out["gates"]
            hidden_kernel = out["hidden"]

            K_full = out["K_norm"] if kernel_cfg.normalize else out["K"]
            K_full_centered = center_kernel(K_full)
            rank_m = kernel_rank_metrics(K_full_centered, rank_cfg)
            row["path_rank"] = rank_m["rank"]
            row["path_effective_rank"] = rank_m["effective_rank"]

            if prev_K_for_velocity is None:
                row["V_cka"] = float("nan")
                row["V_fro"] = float("nan")
            else:
                vel_m = kernel_velocity_metrics(prev_K_for_velocity, K_full, vel_cfg)
                row["V_cka"] = vel_m["V_cka"]
                row["V_fro"] = vel_m["V_fro"]
            prev_K_for_velocity = K_full.detach().clone()

            X_probe_train_stab = X_probe_train.to(dtype=dtype)
            X_probe_test_stab = X_probe_test.to(dtype=dtype)
            X_probe_rand_stab = X_probe_rand.to(dtype=dtype)
            S_train = path_stability(model, X_probe_train_stab, spec.p, kernel_cfg, stab_cfg)
            S_test = path_stability(model, X_probe_test_stab, spec.p, kernel_cfg, stab_cfg)
            S_rand = path_stability_gaussian(model, X_probe_rand_stab, kernel_cfg, rand_noise_sigma, rand_noise_samples)
            row["S_train"] = float(S_train)
            row["S_test"] = float(S_test)
            row["S_rand"] = float(S_rand)
            row["S_gap"] = float(S_train - S_test)

            K_gate = torch.ones((X_kernel.shape[0], X_kernel.shape[0]), device=X_kernel.device, dtype=dtype)
            for g in gates_kernel:
                K_gate = K_gate * (g @ g.T)
            if gate_kernel_cfg.normalize:
                diag_gate = torch.diag(K_gate)
                denom_gate = torch.sqrt(torch.clamp(diag_gate, min=gate_kernel_cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_gate, min=gate_kernel_cfg.eps)).unsqueeze(0)
                K_gate = K_gate / torch.clamp(denom_gate, min=gate_kernel_cfg.eps)
            K_gate_centered = center_kernel(K_gate)
            gate_rank_m = kernel_rank_metrics(K_gate_centered, rank_cfg)
            row["gate_rank"] = gate_rank_m["rank"]
            row["gate_effective_rank"] = gate_rank_m["effective_rank"]

            if prev_Kg_for_velocity is None:
                row["G_V_cka"] = float("nan")
                row["G_V_fro"] = float("nan")
            else:
                g_vel_m = kernel_velocity_metrics(prev_Kg_for_velocity, K_gate, vel_cfg)
                row["G_V_cka"] = g_vel_m["V_cka"]
                row["G_V_fro"] = g_vel_m["V_fro"]
            prev_Kg_for_velocity = K_gate.detach().clone()

            G_S_train = path_stability(model, X_probe_train_stab, spec.p, gate_kernel_cfg, stab_cfg)
            G_S_test = path_stability(model, X_probe_test_stab, spec.p, gate_kernel_cfg, stab_cfg)
            row["G_S_train"] = float(G_S_train)
            row["G_S_test"] = float(G_S_test)
            row["G_S_gap"] = float(G_S_train - G_S_test)

            from src.metrics.stability import _generate_discrete_neighbors, _onehot_to_ab, _ab_to_onehot

            ab_train = _onehot_to_ab(X_probe_train_stab, spec.p)
            neighbors_train = _generate_discrete_neighbors(ab_train, spec.p, [1])
            X_train_neighbors = _ab_to_onehot(neighbors_train[:, 0, :], spec.p).to(device).to(dtype=dtype)

            G_S_geo_train, _ = compute_geometric_gate_stability(
                model, X_probe_train_stab, X_train_neighbors, return_per_layer=False
            )
            row["G_S_geo_train"] = float(G_S_geo_train.mean().item())

            ab_test = _onehot_to_ab(X_probe_test_stab, spec.p)
            neighbors_test = _generate_discrete_neighbors(ab_test, spec.p, [1])
            X_test_neighbors = _ab_to_onehot(neighbors_test[:, 0, :], spec.p).to(device).to(dtype=dtype)

            G_S_geo_test, _ = compute_geometric_gate_stability(
                model, X_probe_test_stab, X_test_neighbors, return_per_layer=False
            )
            row["G_S_geo_test"] = float(G_S_geo_test.mean().item())
            row["G_S_geo_gap"] = row["G_S_geo_train"] - row["G_S_geo_test"]

            N_train = X_probe_train_stab.shape[0]
            N_test = X_probe_test_stab.shape[0]

            perm_train = torch.randperm(N_train, device=device)
            X_train_neg1 = X_probe_train_stab.to(dtype=dtype)
            X_train_neg2 = X_probe_train_stab[perm_train].to(dtype=dtype)

            perm_test = torch.randperm(N_test, device=device)
            X_test_neg1 = X_probe_test_stab.to(dtype=dtype)
            X_test_neg2 = X_probe_test_stab[perm_test].to(dtype=dtype)

            stab_gap_train = compute_stability_gap(
                model, X_probe_train_stab, X_train_neighbors, X_train_neg1, X_train_neg2
            )
            stab_gap_test = compute_stability_gap(
                model, X_probe_test_stab, X_test_neighbors, X_test_neg1, X_test_neg2
            )

            row["G_S_geo_pos_train"] = float(stab_gap_train["S_pos"].mean().item())
            row["G_S_geo_neg_train"] = float(stab_gap_train["S_neg"].mean().item())
            row["G_S_geo_gap_train"] = float(stab_gap_train["gap"].mean().item())

            row["G_S_geo_pos_test"] = float(stab_gap_test["S_pos"].mean().item())
            row["G_S_geo_neg_test"] = float(stab_gap_test["S_neg"].mean().item())
            row["G_S_geo_gap_test"] = float(stab_gap_test["gap"].mean().item())

            H = hidden_kernel
            H_centered = H - H.mean(dim=0, keepdim=True)
            G = H_centered @ H_centered.T
            hidden_rank_m = kernel_rank_metrics(G, rank_cfg)
            row["hidden_rank"] = hidden_rank_m["rank"]
            row["hidden_effective_rank"] = hidden_rank_m["effective_rank"]

            if prev_G_for_velocity is None:
                row["H_V_cka"] = float("nan")
                row["H_V_fro"] = float("nan")
            else:
                h_vel_m = kernel_velocity_metrics(prev_G_for_velocity, G, vel_cfg)
                row["H_V_cka"] = h_vel_m["V_cka"]
                row["H_V_fro"] = h_vel_m["V_fro"]
            prev_G_for_velocity = G.detach().clone()

            X_probe_train = X_probe_train.to(dtype=dtype)
            X_probe_test = X_probe_test.to(dtype=dtype)
            _, gates_train, hidden_train, preacts_train = model.forward_with_aux(X_probe_train)
            _, gates_test, hidden_test, _ = model.forward_with_aux(X_probe_test)

            K_gate_train = torch.ones((X_probe_train.shape[0], X_probe_train.shape[0]), device=X_probe_train.device, dtype=dtype)
            for g in gates_train:
                K_gate_train = K_gate_train * (g @ g.T)
            if gate_kernel_cfg.normalize:
                diag_tr = torch.diag(K_gate_train)
                denom_tr = torch.sqrt(torch.clamp(diag_tr, min=gate_kernel_cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_tr, min=gate_kernel_cfg.eps)).unsqueeze(0)
                K_gate_train = K_gate_train / torch.clamp(denom_tr, min=gate_kernel_cfg.eps)
            row["G_KTA_train"] = kernel_target_alignment(K_gate_train, y_probe_train)

            K_gate_test = torch.ones((X_probe_test.shape[0], X_probe_test.shape[0]), device=X_probe_test.device, dtype=dtype)
            for g in gates_test:
                K_gate_test = K_gate_test * (g @ g.T)
            if gate_kernel_cfg.normalize:
                diag_te = torch.diag(K_gate_test)
                denom_te = torch.sqrt(torch.clamp(diag_te, min=gate_kernel_cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_te, min=gate_kernel_cfg.eps)).unsqueeze(0)
                K_gate_test = K_gate_test / torch.clamp(denom_te, min=gate_kernel_cfg.eps)
            row["G_KTA_test"] = kernel_target_alignment(K_gate_test, y_probe_test)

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

            K_path_train = torch.ones((X_probe_train.shape[0], X_probe_train.shape[0]), device=device, dtype=dtype)
            for g in gates_train:
                K_path_train = K_path_train * (g @ g.T)
            X_train_flat = X_probe_train.reshape(X_probe_train.shape[0], -1).to(dtype=dtype)
            input_kernel_train = X_train_flat @ X_train_flat.T
            K_path_train = K_path_train * input_kernel_train
            diag_pt = torch.diag(K_path_train)
            denom_pt = torch.sqrt(torch.clamp(diag_pt, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_pt, min=1e-12)).unsqueeze(0)
            K_path_train = K_path_train / torch.clamp(denom_pt, min=1e-12)

            K_path_test = torch.ones((X_probe_test.shape[0], X_probe_test.shape[0]), device=device, dtype=dtype)
            for g in gates_test:
                K_path_test = K_path_test * (g @ g.T)
            X_test_flat = X_probe_test.reshape(X_probe_test.shape[0], -1).to(dtype=dtype)
            input_kernel_test = X_test_flat @ X_test_flat.T
            K_path_test = K_path_test * input_kernel_test
            diag_pte = torch.diag(K_path_test)
            denom_pte = torch.sqrt(torch.clamp(diag_pte, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_pte, min=1e-12)).unsqueeze(0)
            K_path_test = K_path_test / torch.clamp(denom_pte, min=1e-12)

            curr_kta_path_train = kernel_target_alignment(K_path_train, y_probe_train)
            curr_kta_gate_train = row["G_KTA_train"]
            curr_kta_path_test = kernel_target_alignment(K_path_test, y_probe_test)
            curr_kta_gate_test = row["G_KTA_test"]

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

            mobility_metrics = compute_gate_mobility_smooth(model, opt, preacts_train)
            row.update(mobility_metrics)

            curr_gates = gates_kernel
            if prev_gates_for_ode is None:
                row["ode_mobility_mean"] = float("nan")
                row["ode_mobility_max"] = float("nan")
                row["ode_bottleneck"] = float("nan")
                row["ode_bottleneck_cent"] = float("nan")
                row["ode_bottleneck_off"] = float("nan")
                row["ode_bottleneck_norm"] = float("nan")
                row["ode_r_PR_min"] = float("nan")
                row["ode_r_PR_min_norm"] = float("nan")
                row["ode_E_min"] = float("nan")
                row["ode_remainder"] = float("nan")
                row["ode_coherence"] = float("nan")
                row["ode_coherence_corr"] = float("nan")
                row["ode_delta_norm"] = float("nan")
                row["ode_second_order_frac"] = float("nan")
                for i in range(factor_cfg.depth):
                    row[f"ode_mobility_{i}"] = float("nan")
                    row[f"ode_context_norm_{i}"] = float("nan")
                    row[f"ode_context_norm_cent_{i}"] = float("nan")
                    row[f"ode_context_norm_off_{i}"] = float("nan")
                    row[f"ode_context_energy_{i}"] = float("nan")
                    row[f"ode_context_concentration_{i}"] = float("nan")
                    row[f"ode_bottleneck_norm_{i}"] = float("nan")
                    row[f"ode_contribution_{i}"] = float("nan")
            else:
                ode_metrics = compute_ode_metrics(prev_gates_for_ode, curr_gates)
                row.update(ode_metrics)
            prev_gates_for_ode = [g.detach().clone() for g in curr_gates]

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
                if epoch in heatmap_epochs:
                    heatmaps_dir = plots_dir / "higher_order_heatmaps"
                    heatmaps_dir.mkdir(parents=True, exist_ok=True)
                    M_np = ho_metrics.M_lm.cpu().numpy()
                    A_np = ho_metrics.A_lm.cpu().numpy()
                    plot_interaction_heatmap(
                        M_np, epoch,
                        heatmaps_dir / f"interaction_matrix_epoch{epoch:04d}.png"
                    )
                    plot_alignment_heatmap(
                        A_np, epoch,
                        heatmaps_dir / f"alignment_matrix_epoch{epoch:04d}.png"
                    )
            prev_layer_kernels = [K.detach().clone() for K in curr_layer_kernels]

            eps_val = 1e-12
            row["gen_error_proxy"] = float(row["path_rank"] / max(eps_val, row["S_train"]))

            if grokking_enabled and (epoch % grokking_every == 0 or epoch == 1 or epoch == epochs):
                y_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
                tau_metrics = compute_topological_info_ratio(K_gate, K_full, y_combined)
                row.update(tau_metrics)

                if compute_jacobian:
                    try:
                        jac_metrics = compute_gate_pattern_kernel_analysis(
                            model, X_probe_train, y_probe_train, device,
                            max_samples=jacobian_max_samples, compute_weight_ntk=True,
                        )
                        row.update(jac_metrics)
                    except Exception as e:
                        for field in [
                            "jac_kta_W", "jac_kta_G", "jac_gate_share_kernel",
                            "jac_K_W_fro", "jac_K_G_fro", "jac_fro_ratio",
                            "gate_pattern_kta", "weight_ntk_kta", "gate_pattern_share",
                            "gate_pattern_fro", "weight_ntk_fro", "fro_ratio",
                        ]:
                            row[field] = float("nan")
                        print(f"Warning: gate pattern kernel analysis failed: {e}")
            else:
                for field in [
                    "tau", "tau_signed", "tau_abs", "tau_kta_gate", "tau_kta_path",
                    "shap_L_00", "shap_L_t0", "shap_L_0t", "shap_L_tt",
                    "shap_acc_00", "shap_acc_t0", "shap_acc_0t", "shap_acc_tt",
                    "shap_phi_W", "shap_phi_G", "shap_total_improvement",
                    "shap_interaction", "shap_synergy", "shap_gate_share", "shap_gate_share_abs",
                    "shap_phi_W_acc", "shap_phi_G_acc", "shap_interaction_acc", "shap_synergy_acc",
                    "shap_gate_share_acc", "shap_gate_share_acc_abs",
                    "swap_E_G", "swap_E_W", "swap_relative_E_G",
                    "gate_readout_acc", "gate_readout_train_acc", "gate_probe_frac_active",
                    "gate_hamming_gap", "gate_nn_acc", "gate_within_class_hamming", "gate_between_class_hamming",
                    "jac_kta_W", "jac_kta_G", "jac_gate_share_kernel",
                    "jac_K_W_fro", "jac_K_G_fro", "jac_fro_ratio",
                    "gate_pattern_kta", "weight_ntk_kta", "gate_pattern_share",
                    "gate_pattern_fro", "weight_ntk_fro", "fro_ratio",
                ]:
                    row.setdefault(field, float("nan"))

            # Regression-friendly gate metrics
            gate_entropy_metrics = compute_gate_entropy_from_gates(gates_train)
            row.update(gate_entropy_metrics)

            gate_flat = flatten_gates(gates_train, dtype)
            gate_dist_metrics = compute_gate_distance_metrics(gate_flat, y_probe_train)
            row.update(gate_dist_metrics)

            readout_metrics = compute_gate_regression_readout(
                gates_train, y_probe_train_val, gates_test, y_probe_test_val,
                regularization=float(met_cfg.get("gate_regression", {}).get("ridge_lambda", 1.0)),
                max_samples=int(met_cfg.get("gate_regression", {}).get("max_samples", 1024)),
            )
            row.update(readout_metrics)

            X_combined = torch.cat([X_probe_train, X_probe_test], dim=0).to(dtype=dtype)
            y_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
            gates_combined = compute_gates(model, X_combined)

            try:
                K_gate_mem = compute_Ktilde_top(gates_combined)
                hat_gate = compute_hat_and_leverage(K_gate_mem, lambda_reg=1e-2, use_approximate=(K_gate_mem.shape[0] > 1000))
                lev_summary_gate = compute_leverage_summary(hat_gate["leverage"])

                row.update({
                    "mem_lev_gate_mean": lev_summary_gate["mean"],
                    "mem_lev_gate_std": lev_summary_gate["std"],
                    "mem_lev_gate_min": lev_summary_gate["min"],
                    "mem_lev_gate_max": lev_summary_gate["max"],
                    "mem_lev_gate_frac_0.9": lev_summary_gate["frac_above_0.9"],
                    "mem_lev_gate_frac_0.99": lev_summary_gate["frac_above_0.99"],
                    "mem_d_eff_gate": hat_gate["d_eff"],
                })

                dirichlet_gate = compute_dirichlet_energy(K_gate_mem, y_combined, classification=True, kNN=50)
                row.update({
                    "dirichlet_gate_E": dirichlet_gate["E"],
                    "dirichlet_gate_E_norm": dirichlet_gate["E_norm"],
                })
            except Exception as e:
                for field in [
                    "mem_lev_gate_mean", "mem_lev_gate_std", "mem_lev_gate_min", "mem_lev_gate_max",
                    "mem_lev_gate_frac_0.9", "mem_lev_gate_frac_0.99", "mem_d_eff_gate",
                    "dirichlet_gate_E", "dirichlet_gate_E_norm",
                ]:
                    row[field] = float("nan")
                print(f"Warning: Gate kernel memorization metrics failed: {e}")

            try:
                K_path_mem = compute_Ktilde_path(X_combined, gates_combined)
                hat_path = compute_hat_and_leverage(K_path_mem, lambda_reg=1e-2, use_approximate=(K_path_mem.shape[0] > 1000))
                lev_summary_path = compute_leverage_summary(hat_path["leverage"])

                row.update({
                    "mem_lev_path_mean": lev_summary_path["mean"],
                    "mem_lev_path_std": lev_summary_path["std"],
                    "mem_lev_path_min": lev_summary_path["min"],
                    "mem_lev_path_max": lev_summary_path["max"],
                    "mem_lev_path_frac_0.9": lev_summary_path["frac_above_0.9"],
                    "mem_lev_path_frac_0.99": lev_summary_path["frac_above_0.99"],
                    "mem_d_eff_path": hat_path["d_eff"],
                })

                K_topo_for_dirichlet = compute_Ktilde_top(gates_combined)
                dirichlet_path = compute_dirichlet_energy(K_topo_for_dirichlet, y_combined, classification=True, kNN=50)
                row.update({
                    "dirichlet_path_E": dirichlet_path["E"],
                    "dirichlet_path_E_norm": dirichlet_path["E_norm"],
                })
            except Exception as e:
                for field in [
                    "mem_lev_path_mean", "mem_lev_path_std", "mem_lev_path_min", "mem_lev_path_max",
                    "mem_lev_path_frac_0.9", "mem_lev_path_frac_0.99", "mem_d_eff_path",
                    "dirichlet_path_E", "dirichlet_path_E_norm",
                ]:
                    row[field] = float("nan")
                print(f"Warning: Path kernel memorization metrics failed: {e}")

        for k in fields:
            row.setdefault(k, float("nan"))

        logger.log(row)
        metrics_rows.append(row)

        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(
                f"[{run_id}] epoch={epoch:4d} "
                f"train_loss={train_loss:.6f} test_loss={test_loss:.6f} "
                f"S_train={row.get('S_train', float('nan')):.3f} "
                f"V_cka={row.get('V_cka', float('nan')):.4f} "
                f"rank={row.get('path_rank', float('nan')):.0f}"
            )

    logger.close()

    plot_run_timeseries(metrics_rows, plots_dir)
    plot_all_higher_order_timeseries(metrics_rows, plots_dir)
    if ho_epochs and ho_top_interactions_over_time:
        plot_top_interactions_over_time(
            ho_epochs, ho_top_interactions_over_time,
            plots_dir / "ho_top_interactions_over_time.png"
        )
    if grokking_enabled:
        plot_all_grokking_timeseries(metrics_rows, plots_dir)


if __name__ == "__main__":
    main()
