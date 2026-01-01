from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.modular_addition import ModularAdditionSpec, ModularAdditionDataset, make_splits
from src.data.mnist import MNISTSpec, MNISTDataset, make_mnist_splits
from src.kernels.path_kernel import PathKernelConfig, compute_path_kernel_matrix, center_kernel
from src.metrics.kta import kernel_target_alignment, compute_path_alignment_velocity, compute_rank_budget_allocation
from src.metrics.mobility import compute_gate_mobility
from src.metrics.ode import compute_ode_metrics, compute_gram
from src.metrics.rank import RankConfig, kernel_rank_metrics
from src.metrics.stability import StabilityConfig, path_stability, path_stability_gaussian
from src.metrics.velocity import VelocityConfig, kernel_velocity_metrics
from src.models.mlp import MLPConfig, ReLUMLP
from src.utils.config import load_json, apply_overrides, save_json
from src.utils.device import get_device
from src.utils.logging import CSVLogger
from src.utils.plots import plot_run_timeseries
from src.utils.seed import seed_all
# Higher-order metrics (shared with CNN)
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
# Grokking-specific metrics
from src.metrics.grokking import (
    compute_topological_info_ratio,
    capture_model_state,
    compute_shapley_decomposition,
    compute_jacobian_decomposition,  # Legacy alias
    compute_gate_pattern_kernel_analysis,
    compute_swap_matrix,
    compute_swap_sensitivity_index,
    compute_gate_readout_score,
    compute_gate_separation,
    SwapState,
    SwapMode,
    BNMode,
)
from src.metrics.grokking_plots import (
    plot_all_grokking_timeseries,
    plot_swap_matrix,
)
from src.metrics.memorization import (
    compute_gates,
    compute_Ktilde_top,
    compute_Ktilde_input,
    compute_Ktilde_path,
    compute_hat_and_leverage,
    compute_leverage_summary,
    sweep_lambda_effective_dimension,
    compute_dirichlet_energy,
    compute_memorization_metrics,
)
from src.regularization.gate_nuclear_norm import (
    GateNuclearNormConfig,
    GateNuclearNormRegularizer,
)
from src.regularization.ode_bottleneck import (
    OdeBottleneckConfig,
    OdeBottleneckRegularizer,
)
from src.cnn.regularization.schedules import RegularizationSchedule, compute_schedule_weight
from tqdm import tqdm


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return float((preds == y).float().mean().item())


@torch.no_grad()
def evaluate(
    model: ReLUMLP, 
    loader: DataLoader, 
    device: torch.device,
    loss_fn: str = "cross_entropy",
    num_classes: int = 10,
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.
    
    Args:
        model: Model to evaluate
        loader: DataLoader
        device: Device to run on
        loss_fn: "cross_entropy" or "mse"
        num_classes: Number of classes (for MSE: one-hot encoding)
    """
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        
        if loss_fn == "mse":
            # Convert labels to one-hot for MSE
            y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=logits.dtype)
            loss = F.mse_loss(logits, y_onehot)
        else:  # cross_entropy
            loss = F.cross_entropy(logits, y)
        
        bs = x.shape[0]
        total_loss += loss.item() * bs
        total_acc += _accuracy(logits, y) * bs
        n += bs
    return {"loss": total_loss / max(1, n), "acc": total_acc / max(1, n)}


def sample_probe_inputs(dataset: Dataset, n: int, seed: int) -> torch.Tensor:
    n = min(n, len(dataset))
    g = torch.Generator()
    g.manual_seed(int(seed))
    idx = torch.randperm(len(dataset), generator=g)[:n]
    xs = []
    for i in idx.tolist():
        x, _ = dataset[i]
        xs.append(x)
    return torch.stack(xs, dim=0)


def sample_probe_inputs_with_labels(dataset: Dataset, n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample probe inputs along with their labels."""
    n = min(n, len(dataset))
    g = torch.Generator()
    g.manual_seed(int(seed))
    idx = torch.randperm(len(dataset), generator=g)[:n]
    xs = []
    ys = []
    for i in idx.tolist():
        x, y = dataset[i]
        xs.append(x)
        ys.append(y)
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def sample_random_inputs(d_in: int, n: int, seed: int, target_norm: float = (2.0 ** 0.5), dtype: torch.dtype = torch.float32) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(int(seed))
    X = torch.randn((n, d_in), generator=g, dtype=dtype)
    # normalize to roughly match one-hot norms (sqrt(2))
    norms = torch.linalg.norm(X, dim=1, keepdim=True).clamp_min(1e-12)
    X = X / norms * float(target_norm)
    return X.to(dtype=dtype)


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


@torch.no_grad()
def compute_geometric_gate_stability(
    model: ReLUMLP,
    X1: torch.Tensor,
    X2: torch.Tensor,
    eps: float = 1e-12,
    return_per_layer: bool = False,
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    """
    Compute depth-normalized gate stability using geometric mean.
    
    Uses geometric mean instead of product to avoid shrinkage with depth:
    stability = exp(mean_l log(cos_l + eps))
    
    Args:
        model: ReLUMLP model
        X1: (N, D) first batch
        X2: (N, D) second batch
        eps: Numerical stability constant
        return_per_layer: If True, also return per-layer cosine similarities
    
    Returns:
        (N,) tensor of per-sample gate stability scores (geometric mean)
        Optional list of (N,) tensors, one per layer, with cosine similarities
    """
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
    num_layers = len(per_layer_cos)
    if num_layers == 0:
        stability = torch.ones(N, device=X1.device, dtype=X1.dtype)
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


@torch.no_grad()
def compute_stability_gap(
    model: ReLUMLP,
    X_pos1: torch.Tensor,
    X_pos2: torch.Tensor,
    X_neg1: torch.Tensor,
    X_neg2: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """
    Compute stability gap: positive pairs (same sample, different neighbor) vs negative pairs (different samples).
    
    S_pos = sim(g(x), g(neighbor(x)))  for same sample
    S_neg = sim(g(x), g(x'))           for different samples
    Gap = S_pos - S_neg
    
    Args:
        model: ReLUMLP model (should be in eval mode)
        X_pos1: (N, D) first batch of positive pairs
        X_pos2: (N, D) second batch of positive pairs (neighbors of X_pos1)
        X_neg1: (N, D) first batch of negative pairs
        X_neg2: (N, D) second batch of negative pairs (different samples from X_neg1)
        eps: Numerical stability constant
    
    Returns:
        Dict with keys:
            - 'S_pos': (N,) positive pair stability
            - 'S_neg': (N,) negative pair stability  
            - 'gap': (N,) S_pos - S_neg
    """
    # Positive pairs: same samples, different neighbors
    S_pos, _ = compute_geometric_gate_stability(model, X_pos1, X_pos2, eps=eps)
    
    # Negative pairs: different samples
    S_neg, _ = compute_geometric_gate_stability(model, X_neg1, X_neg2, eps=eps)
    
    gap = S_pos - S_neg
    
    return {
        'S_pos': S_pos,
        'S_neg': S_neg,
        'gap': gap,
    }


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

    # Defaults
    exp = cfg.get("experiment", {})
    exp_name = exp.get("name", "modadd_mlp")
    runs_dir = Path(exp.get("runs_dir", "runs"))
    run_tag = exp.get("tag", "")

    seed = int(cfg.get("seed", 0))
    seed_all(seed, deterministic=bool(cfg.get("deterministic", False)))

    device = get_device(cfg.get("training", {}).get("device", "cuda"))
    
    # Data type configuration
    dtype_str = str(cfg.get("training", {}).get("dtype", "float32")).lower()
    if dtype_str == "float64":
        torch.set_default_dtype(torch.float64)
        dtype = torch.float64
    else:
        torch.set_float32_matmul_precision("high")
        dtype = torch.float32
    
    tr_cfg = cfg.get("training", {})

    # Data
    data_cfg = cfg.get("data", {})
    dataset_type = str(data_cfg.get("type", "modular_addition")).lower()
    
    if dataset_type == "mnist":
        # MNIST dataset
        spec = MNISTSpec(
            train_size=int(data_cfg.get("train_size", 1000)),
            split_seed=int(data_cfg.get("split_seed", seed)),
            root=str(data_cfg.get("root", "./data")),
            download=bool(data_cfg.get("download", True)),
        )
        train_idx, test_idx = make_mnist_splits(spec)
        train_ds = MNISTDataset(train_idx, train=True, root=spec.root, download=spec.download)
        test_ds = MNISTDataset(test_idx, train=False, root=spec.root, download=spec.download)
        num_classes = 10
    else:
        # Modular addition (default)
        spec = ModularAdditionSpec(
            p=int(data_cfg.get("p", 97)),
            train_fraction=float(data_cfg.get("train_fraction", 0.2)),
            split_seed=int(data_cfg.get("split_seed", seed)),
        )
        train_idx, test_idx = make_splits(spec)
        train_ds = ModularAdditionDataset(spec.p, train_idx)
        test_ds = ModularAdditionDataset(spec.p, test_idx)
        num_classes = spec.p

    # Pre-load datasets to GPU for speedup (eliminates CPU-GPU transfer bottleneck)
    print("Pre-loading datasets to GPU...")
    train_x = torch.stack([train_ds[i][0] for i in range(len(train_ds))]).to(device).to(dtype)
    train_y = torch.tensor([train_ds[i][1] for i in range(len(train_ds))]).to(device)
    test_x = torch.stack([test_ds[i][0] for i in range(len(test_ds))]).to(device).to(dtype)
    test_y = torch.tensor([test_ds[i][1] for i in range(len(test_ds))]).to(device)
    print(f"Pre-loaded {len(train_x)} train samples and {len(test_x)} test samples to {device}")

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("training", {}).get("batch_size", 256)),
        shuffle=True,
        drop_last=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg.get("training", {}).get("eval_batch_size", 512)),
        shuffle=False,
        drop_last=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    # Full train loader for evaluation (no shuffle, larger batch)
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("training", {}).get("eval_batch_size", 512)),
        shuffle=False,
        drop_last=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    # Model
    model_cfg = cfg.get("model", {})
    mlp_cfg = MLPConfig(
        d_in=train_ds.d_in,
        d_out=num_classes,
        width=int(model_cfg.get("width", 256)),
        depth=int(model_cfg.get("depth", 3)),
        bias=bool(model_cfg.get("bias", True)),
        init_scale=float(model_cfg.get("init_scale", 1.0)),
        init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
        alpha=float(model_cfg.get("alpha", 1.0)),
        use_bn=bool(model_cfg.get("use_bn", False)),
    )
    model = ReLUMLP(mlp_cfg).to(device).to(dtype=dtype)

    # Optional performance knobs
    if bool(tr_cfg.get("compile", False)) and hasattr(torch, "compile"):
        # torch.compile can significantly speed up training on modern GPUs.
        # Keep it off by default for maximum compatibility.
        model = torch.compile(model)

    # ===== REGULARIZATION: Gate Nuclear Norm (Rank-Force Loss) =====
    reg_cfg = cfg.get("regularization", {})
    nuclear_cfg_dict = reg_cfg.get("gate_nuclear_norm", {})
    nuclear_cfg = GateNuclearNormConfig(
        enabled=bool(nuclear_cfg_dict.get("enabled", False)),
        lambda_nuclear=float(nuclear_cfg_dict.get("lambda_nuclear", 0.0)),
        normalize_by_rank=bool(nuclear_cfg_dict.get("normalize_by_rank", False)),
        normalize_by_n=bool(nuclear_cfg_dict.get("normalize_by_n", True)),
        probe_size=int(nuclear_cfg_dict.get("probe_size", 128)),
        temperature=float(nuclear_cfg_dict.get("temperature", 1.0)),
        eps=float(nuclear_cfg_dict.get("eps", 1e-8)),
        ramp_epochs=int(nuclear_cfg_dict.get("ramp_epochs", 0)),
        decay_start_epoch=int(nuclear_cfg_dict.get("decay_start_epoch", 1000000)),
        use_cosine_decay=bool(nuclear_cfg_dict.get("use_cosine_decay", False)),
    )
    nuclear_regularizer = GateNuclearNormRegularizer(model, nuclear_cfg)
    
    # Schedule for nuclear norm regularization
    nuclear_schedule = RegularizationSchedule(
        schedule_type="ramp_cosine_decay" if nuclear_cfg.use_cosine_decay else "ramp_constant",
        lambda_max=nuclear_cfg.lambda_nuclear,
        lambda_min=0.0,
        ramp_epochs=nuclear_cfg.ramp_epochs,
        decay_start_epoch=nuclear_cfg.decay_start_epoch,
        total_epochs=int(tr_cfg.get("epochs", 200)),
    )
    
    if nuclear_cfg.enabled:
        print(f"[Regularization] Gate Nuclear Norm enabled: λ={nuclear_cfg.lambda_nuclear}, "
              f"normalize_by_rank={nuclear_cfg.normalize_by_rank}, normalize_by_n={nuclear_cfg.normalize_by_n}")

    # ===== REGULARIZATION: ODE Bottleneck (-log β) =====
    ode_bn_cfg_dict = reg_cfg.get("ode_bottleneck", {})
    ode_bn_cfg = OdeBottleneckConfig(
        enabled=bool(ode_bn_cfg_dict.get("enabled", False)),
        lambda_ode=float(ode_bn_cfg_dict.get("lambda_ode", 0.0)),
        probe_size=int(ode_bn_cfg_dict.get("probe_size", 128)),
        temperature=float(ode_bn_cfg_dict.get("temperature", 1.0)),
        eps=float(ode_bn_cfg_dict.get("eps", 1e-8)),
        min_beta=float(ode_bn_cfg_dict.get("min_beta", 1e-6)),
        ramp_epochs=int(ode_bn_cfg_dict.get("ramp_epochs", 0)),
        decay_start_epoch=int(ode_bn_cfg_dict.get("decay_start_epoch", 1000000)),
        use_cosine_decay=bool(ode_bn_cfg_dict.get("use_cosine_decay", False)),
    )
    ode_bn_regularizer = OdeBottleneckRegularizer(model, ode_bn_cfg)
    
    # Schedule for ODE bottleneck regularization
    ode_bn_schedule = RegularizationSchedule(
        schedule_type="ramp_cosine_decay" if ode_bn_cfg.use_cosine_decay else "ramp_constant",
        lambda_max=ode_bn_cfg.lambda_ode,
        lambda_min=0.0,
        ramp_epochs=ode_bn_cfg.ramp_epochs,
        decay_start_epoch=ode_bn_cfg.decay_start_epoch,
        total_epochs=int(tr_cfg.get("epochs", 200)),
    )
    
    if ode_bn_cfg.enabled:
        print(f"[Regularization] ODE Bottleneck enabled: λ={ode_bn_cfg.lambda_ode}, min_beta={ode_bn_cfg.min_beta}")

    # Optimizer
    lr = float(tr_cfg.get("lr", 1e-3))
    weight_decay = float(tr_cfg.get("weight_decay", 1e-4))
    opt_name = str(tr_cfg.get("optimizer", "adamw")).lower()
    if opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name == "sgd":
        momentum = float(tr_cfg.get("momentum", 0.9))
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    use_amp = bool(tr_cfg.get("amp", True)) and (device.type == "cuda") and (dtype == torch.float32)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))  # gradient clipping

    # Loss function selection
    loss_fn = str(tr_cfg.get("loss_fn", "cross_entropy")).lower()
    if loss_fn not in ["cross_entropy", "mse"]:
        raise ValueError(f"loss_fn must be 'cross_entropy' or 'mse', got: {loss_fn}")

    # Training duration: support both epochs and steps
    epochs = int(tr_cfg.get("epochs", 200))
    total_steps = tr_cfg.get("total_steps", None)
    if total_steps is not None:
        total_steps = int(total_steps)
        # Calculate epochs from steps
        batch_size = int(cfg.get("training", {}).get("batch_size", 256))
        steps_per_epoch = (len(train_x) + batch_size - 1) // batch_size  # Ceiling division
        epochs = (total_steps + steps_per_epoch - 1) // steps_per_epoch  # Ceiling division
        print(f"[Training] Total steps: {total_steps}, Steps per epoch: {steps_per_epoch}, Epochs: {epochs}")

    # Run dir
    ts = time.strftime("%Y%m%d_%H%M%S")
    if dataset_type == "mnist":
        run_id = f"{ts}_seed{seed}_mnist_ts{spec.train_size}_a{mlp_cfg.alpha:g}_wd{weight_decay:g}"
    else:
        run_id = f"{ts}_seed{seed}_p{spec.p}_tf{spec.train_fraction:.3f}_a{mlp_cfg.alpha:g}_wd{weight_decay:g}"
    # Add nuclear norm params to run_id if enabled
    if nuclear_cfg.enabled:
        norm_suffix = ""
        if nuclear_cfg.normalize_by_rank:
            norm_suffix += "R"
        if nuclear_cfg.normalize_by_n:
            norm_suffix += "N"
        run_id += f"_lnuc{nuclear_cfg.lambda_nuclear:g}{norm_suffix}"
    # Add ODE bottleneck params to run_id if enabled
    if ode_bn_cfg.enabled:
        run_id += f"_lode{ode_bn_cfg.lambda_ode:g}"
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
        "d_in": train_ds.d_in,
        "d_out": num_classes,
        "dataset_type": dataset_type,
        "loss_fn": loss_fn,
        "dtype": dtype_str,
    }
    save_json(cfg_resolved, run_dir / "config.resolved.json")

    # Probes (fixed across training)
    met_cfg = cfg.get("metrics", {})
    metrics_enabled = bool(met_cfg.get("enabled", True))
    every_epochs = int(met_cfg.get("every_epochs", 1))

    probe_cfg = met_cfg.get("probe", {})
    n_probe_train = int(probe_cfg.get("train",1024))
    n_probe_test = int(probe_cfg.get("test", 1024))
    n_probe_rand = int(probe_cfg.get("rand", 1024))

    # We sample different seeds for probes so they don't accidentally coincide with training randomness
    probe_seed = int(probe_cfg.get("seed", seed + 12345))

    X_probe_train, y_probe_train = sample_probe_inputs_with_labels(train_ds, n_probe_train, seed=probe_seed)
    X_probe_train = X_probe_train.to(device).to(dtype=dtype)
    y_probe_train = y_probe_train.to(device)
    X_probe_test, y_probe_test = sample_probe_inputs_with_labels(test_ds, n_probe_test, seed=probe_seed + 1)
    X_probe_test = X_probe_test.to(device).to(dtype=dtype)
    y_probe_test = y_probe_test.to(device)
    X_probe_rand = sample_random_inputs(train_ds.d_in, n_probe_rand, seed=probe_seed + 2, dtype=dtype).to(device)

    # Kernel probe set for velocity/rank (union by default)
    kernel_probe = probe_cfg.get("kernel_probe", {"mode": "union"})
    mode = str(kernel_probe.get("mode", "union")).lower()
    if mode == "train":
        X_kernel = X_probe_train.to(dtype=dtype)
    elif mode == "test":
        X_kernel = X_probe_test.to(dtype=dtype)
    elif mode == "rand":
        X_kernel = X_probe_rand.to(dtype=dtype)
    elif mode == "union":
        # allow sizes to differ; we just concatenate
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

    # Metric configs - full kernel (with input)
    kernel_cfg = PathKernelConfig(
        include_input=bool(met_cfg.get("kernel", {}).get("include_input", True)),
        normalize=bool(met_cfg.get("kernel", {}).get("normalize", True)),
        eps=float(met_cfg.get("kernel", {}).get("eps", 1e-12)),
    )
    # Gate-only kernel (no input, isolates routing/circuit structure)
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
    # For S_rand (random inputs, not discrete), use Gaussian noise
    rand_noise_sigma = float(met_cfg.get("stability", {}).get("rand_noise_sigma", 0.05))
    rand_noise_samples = int(met_cfg.get("stability", {}).get("rand_noise_samples", 4))

    # Logger
    fields = [
        "epoch",
        "train_loss", "train_acc",
        "test_loss", "test_acc",
        # Nuclear norm regularization metrics
        "nuclear_norm_loss", "nuclear_lambda",
        # ODE bottleneck regularization metrics
        "ode_bottleneck_loss", "ode_bottleneck_lambda",
        # Full path kernel metrics
        "V_cka", "V_fro",
        "S_train", "S_test", "S_rand", "S_gap",
        "path_rank", "path_effective_rank",
        # Gate-only kernel metrics (no input, isolates circuit structure)
        "G_V_cka", "G_V_fro",
        "G_S_train", "G_S_test", "G_S_gap",
        "gate_rank", "gate_effective_rank",
        # Hidden Gram metrics
        "H_V_cka", "H_V_fro",
        "hidden_rank", "hidden_effective_rank",
        # Kernel Target Alignment (gate and hidden kernels)
        "G_KTA_train", "G_KTA_test",
        "H_KTA_train", "H_KTA_test",
        # Gate Mobility (per layer)
        "M_gate_mean", "M_gate_max",
    ]
    # Add per-layer mobility fields based on model depth
    for i in range(mlp_cfg.depth):
        fields.append(f"M_gate_L{i}")
        fields.append(f"d_flip_L{i}")
    fields.append("gen_error_proxy")
    
    # ODE metrics (Deep Path Kernel discrete-time decomposition)
    fields.extend(["ode_mobility_mean", "ode_mobility_max", "ode_bottleneck",
                   "ode_bottleneck_cent", "ode_bottleneck_off", "ode_bottleneck_norm",  # New structured bottlenecks
                   "ode_r_PR_min", "ode_r_PR_min_norm",  # Participation ratio minimum (robust bottleneck)
                   "ode_E_min",  # Energy minimum across layers
                   "ode_remainder", "ode_coherence", "ode_coherence_corr",
                   "ode_delta_norm", "ode_second_order_frac"])
    # Per-layer ODE metrics
    for i in range(mlp_cfg.depth):
        fields.append(f"ode_mobility_{i}")
        fields.append(f"ode_context_norm_{i}")
        fields.append(f"ode_context_norm_cent_{i}")  # Centered context norm per layer
        fields.append(f"ode_context_norm_off_{i}")  # Off-diagonal context norm per layer
        fields.append(f"ode_context_energy_{i}")  # Energy per layer (for normalized bottleneck)
        fields.append(f"ode_context_concentration_{i}")  # Concentration per layer (for normalized bottleneck)
        fields.append(f"ode_bottleneck_norm_{i}")  # Normalized bottleneck per layer (E_ℓ · Q_ℓ)
        fields.append(f"ode_contribution_{i}")
    
    # Geometric mean stability (depth-normalized)
    fields.extend([
        "G_S_geo_train", "G_S_geo_test", "G_S_geo_gap",  # Geometric mean gate stability
        "G_S_geo_pos_train", "G_S_geo_neg_train", "G_S_geo_gap_train",  # Positive vs negative pairs (train)
        "G_S_geo_pos_test", "G_S_geo_neg_test", "G_S_geo_gap_test",  # Positive vs negative pairs (test)
    ])
    
    # Higher-order decomposition metrics (exact discrete expansion)
    fields.extend([
        "ho_rho_1", "ho_rho_2", "ho_rho_higher",
        "ho_mean_alignment", "ho_frac_neg_alignment",
        "ho_kta_linear", "ho_kta_pairwise", "ho_kta_higher_order",
        # Interaction dominance (D_max and N_eff)
        "ho_interaction_dominance", "ho_effective_num_pairs",
        # Layer contribution entropy
        "ho_layer_contrib_entropy", "ho_layer_contrib_max", "ho_layer_contrib_max_idx",
    ])
    # Top 10 interactions
    for i in range(10):
        fields.append(f"ho_top_interaction_{i}_layers")
        fields.append(f"ho_top_interaction_{i}_value")
    # Top 5 per-pair KTA
    for i in range(5):
        fields.append(f"ho_kta_top_pair_{i}")
        fields.append(f"ho_kta_top_pair_{i}_layers")
    
    # ===== GROKKING METRICS =====
    # Topological Information Ratio (τ)
    fields.extend(["tau", "tau_signed", "tau_abs", "tau_kta_gate", "tau_kta_path"])
    # Shapley decomposition (with interaction terms)
    fields.extend([
        "shap_L_00", "shap_L_t0", "shap_L_0t", "shap_L_tt",
        "shap_acc_00", "shap_acc_t0", "shap_acc_0t", "shap_acc_tt",
        "shap_phi_W", "shap_phi_G", "shap_total_improvement",
        "shap_interaction", "shap_synergy",  # Interaction and synergy terms
        "shap_gate_share", "shap_gate_share_abs",  # Raw and absolute
        "shap_phi_W_acc", "shap_phi_G_acc",
        "shap_interaction_acc", "shap_synergy_acc",  # Accuracy-based
        "shap_gate_share_acc", "shap_gate_share_acc_abs",
    ])
    # Swap Sensitivity Index
    fields.extend(["swap_E_G", "swap_E_W", "swap_relative_E_G"])
    # Gate Readout Score (probe accuracy)
    fields.extend(["gate_readout_acc", "gate_readout_train_acc", "gate_probe_frac_active"])
    # Gate Separation (Hamming-based)
    fields.extend([
        "gate_hamming_gap", "gate_nn_acc",
        "gate_within_class_hamming", "gate_between_class_hamming",
    ])
    # Gate pattern kernel analysis (optional, expensive)
    # Note: "jac_*" names are legacy aliases for backwards compatibility
    fields.extend([
        "jac_kta_W", "jac_kta_G", "jac_gate_share_kernel",
        "jac_K_W_fro", "jac_K_G_fro", "jac_fro_ratio",
        # New descriptive names
        "gate_pattern_kta", "weight_ntk_kta", "gate_pattern_share",
        "gate_pattern_fro", "weight_ntk_fro", "fro_ratio",
    ])
    
    # Path Alignment Velocity (PAV) and Rank Budget Allocation (RBA) - TRAIN set
    fields.extend([
        "pav_path_train",  # ΔKTA(K_path, Y_train) / Δt
        "pav_gate_train",  # ΔKTA(K_gate, Y_train) / Δt
        "rba_path_train",  # Rank Budget Allocation for path kernel (train)
        "rba_path_train_overlap",  # Top eigenvector overlap with label subspace
        "rba_path_train_eff_rank",  # Effective rank in label subspace
        "rba_gate_train",  # Rank Budget Allocation for gate kernel (train)
        "rba_gate_train_overlap",
        "rba_gate_train_eff_rank",
    ])
    # Path Alignment Velocity (PAV) and Rank Budget Allocation (RBA) - TEST set
    fields.extend([
        "pav_path_test",  # ΔKTA(K_path, Y_test) / Δt
        "pav_gate_test",  # ΔKTA(K_gate, Y_test) / Δt
        "rba_path_test",  # Rank Budget Allocation for path kernel (test)
        "rba_path_test_overlap",
        "rba_path_test_eff_rank",
        "rba_gate_test",  # Rank Budget Allocation for gate kernel (test)
        "rba_gate_test_overlap",
        "rba_gate_test_eff_rank",
    ])

    # ===== MEMORIZATION VS GENERALIZATION METRICS =====
    # Leverage-based memorization (gate kernel)
    fields.extend([
        "mem_lev_gate_mean", "mem_lev_gate_std", "mem_lev_gate_min", "mem_lev_gate_max",
        "mem_lev_gate_frac_0.9", "mem_lev_gate_frac_0.99",
        "mem_d_eff_gate",  # Effective dimension for gate kernel
    ])
    # Leverage-based memorization (path kernel)
    fields.extend([
        "mem_lev_path_mean", "mem_lev_path_std", "mem_lev_path_min", "mem_lev_path_max",
        "mem_lev_path_frac_0.9", "mem_lev_path_frac_0.99",
        "mem_d_eff_path",  # Effective dimension for path kernel
    ])
    # Dirichlet energy (gate kernel)
    fields.extend([
        "dirichlet_gate_E", "dirichlet_gate_E_norm",
    ])
    # Dirichlet energy (path kernel)
    fields.extend([
        "dirichlet_path_E", "dirichlet_path_E_norm",
    ])
    
    logger = CSVLogger(run_dir / "metrics.csv", fieldnames=fields)

    metrics_rows: List[Dict[str, float]] = []
    prev_K_for_velocity = None      # Full path kernel velocity
    prev_Kg_for_velocity = None     # Gate-only kernel velocity
    prev_G_for_velocity = None      # Hidden Gram velocity
    prev_gates_for_ode = None       # Gates for ODE metrics
    prev_layer_kernels = None       # Layer kernels for higher-order metrics
    
    # Previous KTA values for Path Alignment Velocity (PAV) computation
    prev_kta_path_train = None
    prev_kta_gate_train = None
    prev_kta_path_test = None
    prev_kta_gate_test = None
    
    # Higher-order metrics storage for time series plots
    ho_top_interactions_over_time: List[List[Tuple[int, int, float]]] = []
    ho_epochs: List[int] = []
    
    # ===== GROKKING METRICS STORAGE =====
    # Capture initial model state for Shapley swap experiments
    init_model_state: SwapState = capture_model_state(model)
    
    # Storage for swap matrix (checkpoint states at designated epochs)
    grok_cfg = met_cfg.get("grokking", {})
    grokking_enabled = bool(grok_cfg.get("enabled", True))
    grokking_every = int(grok_cfg.get("every_epochs", every_epochs))
    compute_jacobian = bool(grok_cfg.get("compute_jacobian", False))  # Expensive!
    jacobian_max_samples = int(grok_cfg.get("jacobian_max_samples", 64))
    
    # New metric options
    compute_gate_readout = bool(grok_cfg.get("compute_gate_readout", True))
    compute_gate_sep = bool(grok_cfg.get("compute_gate_separation", True))
    
    # Swap mode configuration
    swap_mode_str = grok_cfg.get("swap_mode", "linear_extension")
    if swap_mode_str == "relu_consistent":
        swap_mode = SwapMode.RELU_CONSISTENT
    else:
        swap_mode = SwapMode.LINEAR_EXTENSION
    
    # BN mode configuration
    bn_mode_str = grok_cfg.get("bn_mode", "bn_from_weights")
    if bn_mode_str == "bn_from_gates":
        bn_mode = BNMode.BN_FROM_GATES
    elif bn_mode_str == "bn_recalibrate":
        bn_mode = BNMode.BN_RECALIBRATE
    else:
        bn_mode = BNMode.BN_FROM_WEIGHTS
    
    # Swap matrix: store states at designated checkpoints
    swap_matrix_epochs = grok_cfg.get("swap_matrix_epochs", None)  # None = auto
    if swap_matrix_epochs is None:
        # Auto: 10 evenly spaced epochs
        swap_matrix_epochs = sorted(set([
            1,
            max(1, epochs // 10),
            max(1, 2 * epochs // 10),
            max(1, 3 * epochs // 10),
            max(1, 4 * epochs // 10),
            max(1, 5 * epochs // 10),
            max(1, 6 * epochs // 10),
            max(1, 7 * epochs // 10),
            max(1, 8 * epochs // 10),
            max(1, 9 * epochs // 10),
            epochs,
        ]))
    swap_checkpoint_states: List[Tuple[int, SwapState]] = []
    
    # Determine epochs for heatmap plotting (5 times: start, 25%, 50%, 75%, end)
    heatmap_epochs = sorted(set([
        1,
        max(1, epochs // 4),
        max(1, epochs // 2),
        max(1, 3 * epochs // 4),
        epochs,
    ]))
    heatmaps_dir = plots_dir / "heatmaps"

    # Training loop
    epoch_nuclear_loss = 0.0  # Track nuclear norm loss per epoch
    epoch_ode_bn_loss = 0.0  # Track ODE bottleneck loss per epoch
    global_step = 0  # Track total steps for steps-based training
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_ce_loss = 0.0
        total_nuclear_loss = 0.0
        total_ode_bn_loss = 0.0
        total_acc = 0.0
        n = 0
        
        # Compute current lambda for regularization
        current_nuclear_lambda = compute_schedule_weight(nuclear_schedule, epoch) if nuclear_cfg.enabled else 0.0
        current_ode_bn_lambda = compute_schedule_weight(ode_bn_schedule, epoch) if ode_bn_cfg.enabled else 0.0

        # Shuffle training data for this epoch
        perm = torch.randperm(len(train_x), device=device)
        train_x_shuffled = train_x[perm]
        train_y_shuffled = train_y[perm]

        # Training loop with manual batching
        batch_size = int(cfg.get("training", {}).get("batch_size", 256))
        num_batches = (len(train_x_shuffled) + batch_size - 1) // batch_size

        for batch_idx in tqdm(range(num_batches), desc=f"epoch {epoch}/{epochs}", leave=False):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(train_x_shuffled))
            x = train_x_shuffled[start_idx:end_idx]
            y = train_y_shuffled[start_idx:end_idx]
            opt.zero_grad(set_to_none=True)
            
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(x)
                    if loss_fn == "mse":
                        y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=dtype)
                        ce_loss = F.mse_loss(logits, y_onehot)
                    else:
                        ce_loss = F.cross_entropy(logits, y)
                    loss = ce_loss
                    
                    # Add nuclear norm regularization (compute on batch)
                    if nuclear_cfg.enabled and current_nuclear_lambda > 0:
                        nuclear_loss, _ = nuclear_regularizer.compute_loss(x, current_nuclear_lambda)
                        loss = loss + nuclear_loss
                    else:
                        nuclear_loss = torch.tensor(0.0, device=device, dtype=dtype)
                    
                    # Add ODE bottleneck regularization (-log β)
                    if ode_bn_cfg.enabled and current_ode_bn_lambda > 0:
                        ode_bn_loss, _ = ode_bn_regularizer.compute_loss(x, current_ode_bn_lambda)
                        loss = loss + ode_bn_loss
                    else:
                        ode_bn_loss = torch.tensor(0.0, device=device, dtype=dtype)
                    
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(opt)
                scaler.update()
            else:
                logits = model(x)
                if loss_fn == "mse":
                    y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=dtype)
                    ce_loss = F.mse_loss(logits, y_onehot)
                else:
                    ce_loss = F.cross_entropy(logits, y)
                loss = ce_loss
                
                # Add nuclear norm regularization (compute on batch)
                if nuclear_cfg.enabled and current_nuclear_lambda > 0:
                    nuclear_loss, _ = nuclear_regularizer.compute_loss(x, current_nuclear_lambda)
                    loss = loss + nuclear_loss
                else:
                    nuclear_loss = torch.tensor(0.0, device=device, dtype=dtype)
                
                # Add ODE bottleneck regularization (-log β)
                if ode_bn_cfg.enabled and current_ode_bn_lambda > 0:
                    ode_bn_loss, _ = ode_bn_regularizer.compute_loss(x, current_ode_bn_lambda)
                    loss = loss + ode_bn_loss
                else:
                    ode_bn_loss = torch.tensor(0.0, device=device, dtype=dtype)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()

            bs = x.shape[0]
            total_loss += loss.item() * bs
            total_ce_loss += ce_loss.item() * bs
            total_nuclear_loss += nuclear_loss.item() * bs if isinstance(nuclear_loss, torch.Tensor) else 0.0
            total_ode_bn_loss += ode_bn_loss.item() * bs if isinstance(ode_bn_loss, torch.Tensor) else 0.0
            total_acc += _accuracy(logits, y) * bs
            n += bs
            global_step += 1
            
            # Check if we've reached total_steps
            if total_steps is not None and global_step >= total_steps:
                break

        train_loss = total_loss / max(1, n)
        epoch_nuclear_loss = total_nuclear_loss / max(1, n)
        epoch_ode_bn_loss = total_ode_bn_loss / max(1, n)
        train_acc = total_acc / max(1, n)

        # Full evaluation on train/test sets at metrics epochs
        is_metrics_epoch = metrics_enabled and (epoch % every_epochs == 0 or epoch == 1)
        if is_metrics_epoch:
            # Full dataset evaluation
            train_stats = evaluate(model, train_eval_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            train_loss = train_stats["loss"]
            train_acc = train_stats["acc"]
            test_stats = evaluate(model, test_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            test_loss = test_stats["loss"]
            test_acc = test_stats["acc"]
        else:
            # Quick test eval (still full test set, but skip train eval)
            test_stats = evaluate(model, test_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            test_loss = test_stats["loss"]
            test_acc = test_stats["acc"]
        
        # Break if we've reached total_steps
        if total_steps is not None and global_step >= total_steps:
            break

        row: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
            "nuclear_norm_loss": float(epoch_nuclear_loss),
            "nuclear_lambda": float(current_nuclear_lambda),
            "ode_bottleneck_loss": float(epoch_ode_bn_loss),
            "ode_bottleneck_lambda": float(current_ode_bn_lambda),
        }

        if is_metrics_epoch:
            model.eval()

            # ===== SHARED FORWARD PASS for X_kernel =====
            # Both full and gate-only kernels share the same gates, only differ in input inclusion
            # Ensure X_kernel is in the correct dtype
            if X_kernel.dtype != dtype:
                X_kernel = X_kernel.to(dtype=dtype)
            out = compute_path_kernel_matrix(model, X_kernel, kernel_cfg)
            gates_kernel = out["gates"]
            hidden_kernel = out["hidden"]
            
            # ===== FULL PATH KERNEL (with input) =====
            K_full = out["K_norm"] if kernel_cfg.normalize else out["K"]
            # Center kernel before rank computation for better spectral summary
            K_full_centered = center_kernel(K_full)
            rank_m = kernel_rank_metrics(K_full_centered, rank_cfg)
            row["path_rank"] = rank_m["rank"]
            row["path_effective_rank"] = rank_m["effective_rank"]

            # Full path kernel velocity
            if prev_K_for_velocity is None:
                row["V_cka"] = float("nan")
                row["V_fro"] = float("nan")
            else:
                vel_m = kernel_velocity_metrics(prev_K_for_velocity, K_full, vel_cfg)
                row["V_cka"] = vel_m["V_cka"]
                row["V_fro"] = vel_m["V_fro"]
            prev_K_for_velocity = K_full.detach().clone()

            # Full path kernel stability
            # Ensure probes are in correct dtype
            X_probe_train_stab = X_probe_train.to(dtype=dtype)
            X_probe_test_stab = X_probe_test.to(dtype=dtype)
            X_probe_rand_stab = X_probe_rand.to(dtype=dtype)
            if dataset_type == "mnist":
                # For MNIST, use Gaussian noise stability only (no discrete neighbors)
                S_train = path_stability_gaussian(model, X_probe_train_stab, kernel_cfg, rand_noise_sigma, rand_noise_samples)
                S_test = path_stability_gaussian(model, X_probe_test_stab, kernel_cfg, rand_noise_sigma, rand_noise_samples)
                S_rand = path_stability_gaussian(model, X_probe_rand_stab, kernel_cfg, rand_noise_sigma, rand_noise_samples)
            else:
                # For modular addition, use discrete neighbors
                S_train = path_stability(model, X_probe_train_stab, spec.p, kernel_cfg, stab_cfg)
                S_test = path_stability(model, X_probe_test_stab, spec.p, kernel_cfg, stab_cfg)
                S_rand = path_stability_gaussian(model, X_probe_rand_stab, kernel_cfg, rand_noise_sigma, rand_noise_samples)
            row["S_train"] = float(S_train)
            row["S_test"] = float(S_test)
            row["S_rand"] = float(S_rand)
            row["S_gap"] = float(S_train - S_test)

            # ===== GATE-ONLY KERNEL (no input, reuse gates from shared forward pass) =====
            # Compute gate-only kernel without a new forward pass
            K_gate = torch.ones((X_kernel.shape[0], X_kernel.shape[0]), device=X_kernel.device, dtype=dtype)
            for g in gates_kernel:
                K_gate = K_gate * (g @ g.T)
            if gate_kernel_cfg.normalize:
                diag_gate = torch.diag(K_gate)
                denom_gate = torch.sqrt(torch.clamp(diag_gate, min=gate_kernel_cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_gate, min=gate_kernel_cfg.eps)).unsqueeze(0)
                K_gate = K_gate / torch.clamp(denom_gate, min=gate_kernel_cfg.eps)
            # Center kernel before rank computation
            K_gate_centered = center_kernel(K_gate)
            gate_rank_m = kernel_rank_metrics(K_gate_centered, rank_cfg)
            row["gate_rank"] = gate_rank_m["rank"]
            row["gate_effective_rank"] = gate_rank_m["effective_rank"]

            # Gate-only velocity
            if prev_Kg_for_velocity is None:
                row["G_V_cka"] = float("nan")
                row["G_V_fro"] = float("nan")
            else:
                g_vel_m = kernel_velocity_metrics(prev_Kg_for_velocity, K_gate, vel_cfg)
                row["G_V_cka"] = g_vel_m["V_cka"]
                row["G_V_fro"] = g_vel_m["V_fro"]
            prev_Kg_for_velocity = K_gate.detach().clone()

            # Gate-only stability
            if dataset_type == "mnist":
                # For MNIST, use Gaussian noise stability only
                # Ensure probes are in correct dtype
                X_probe_train_gate = X_probe_train.to(dtype=dtype)
                X_probe_test_gate = X_probe_test.to(dtype=dtype)
                G_S_train = path_stability_gaussian(model, X_probe_train_gate, gate_kernel_cfg, rand_noise_sigma, rand_noise_samples)
                G_S_test = path_stability_gaussian(model, X_probe_test_gate, gate_kernel_cfg, rand_noise_sigma, rand_noise_samples)
                row["G_S_train"] = float(G_S_train)
                row["G_S_test"] = float(G_S_test)
                row["G_S_gap"] = float(G_S_train - G_S_test)
                
                # For MNIST, use Gaussian noise for geometric stability
                # Generate neighbors by adding Gaussian noise (ensure correct dtype)
                noise_train = torch.randn_like(X_probe_train_gate, dtype=dtype) * rand_noise_sigma
                X_train_neighbors = (X_probe_train_gate + noise_train).to(dtype=dtype)
                noise_test = torch.randn_like(X_probe_test_gate, dtype=dtype) * rand_noise_sigma
                X_test_neighbors = (X_probe_test_gate + noise_test).to(dtype=dtype)
                
                G_S_geo_train, _ = compute_geometric_gate_stability(
                    model, X_probe_train_gate, X_train_neighbors, return_per_layer=False
                )
                row["G_S_geo_train"] = float(G_S_geo_train.mean().item())
                
                G_S_geo_test, _ = compute_geometric_gate_stability(
                    model, X_probe_test_gate, X_test_neighbors, return_per_layer=False
                )
                row["G_S_geo_test"] = float(G_S_geo_test.mean().item())
                row["G_S_geo_gap"] = row["G_S_geo_train"] - row["G_S_geo_test"]
                
                # Positive vs negative pairs
                N_train = X_probe_train_gate.shape[0]
                N_test = X_probe_test_gate.shape[0]
                
                perm_train = torch.randperm(N_train, device=device)
                X_train_neg1 = X_probe_train_gate.to(dtype=dtype)
                X_train_neg2 = X_probe_train_gate[perm_train].to(dtype=dtype)
                
                perm_test = torch.randperm(N_test, device=device)
                X_test_neg1 = X_probe_test_gate.to(dtype=dtype)
                X_test_neg2 = X_probe_test_gate[perm_test].to(dtype=dtype)
                
                stab_gap_train = compute_stability_gap(
                    model, X_probe_train_gate, X_train_neighbors, X_train_neg1, X_train_neg2
                )
                stab_gap_test = compute_stability_gap(
                    model, X_probe_test_gate, X_test_neighbors, X_test_neg1, X_test_neg2
                )
                
                row["G_S_geo_pos_train"] = float(stab_gap_train["S_pos"].mean().item())
                row["G_S_geo_neg_train"] = float(stab_gap_train["S_neg"].mean().item())
                row["G_S_geo_gap_train"] = float(stab_gap_train["gap"].mean().item())
                
                row["G_S_geo_pos_test"] = float(stab_gap_test["S_pos"].mean().item())
                row["G_S_geo_neg_test"] = float(stab_gap_test["S_neg"].mean().item())
                row["G_S_geo_gap_test"] = float(stab_gap_test["gap"].mean().item())
            else:
                # For modular addition, use discrete neighbors
                # Ensure probes are in correct dtype
                X_probe_train_mod = X_probe_train.to(dtype=dtype)
                X_probe_test_mod = X_probe_test.to(dtype=dtype)
                G_S_train = path_stability(model, X_probe_train_mod, spec.p, gate_kernel_cfg, stab_cfg)
                G_S_test = path_stability(model, X_probe_test_mod, spec.p, gate_kernel_cfg, stab_cfg)
                row["G_S_train"] = float(G_S_train)
                row["G_S_test"] = float(G_S_test)
                row["G_S_gap"] = float(G_S_train - G_S_test)
                
                # Geometric mean stability (depth-normalized) using discrete neighbors
                from src.metrics.stability import _generate_discrete_neighbors, _onehot_to_ab, _ab_to_onehot
                
                # Train set: positive pairs (same sample, different neighbor)
                ab_train = _onehot_to_ab(X_probe_train_mod, spec.p)  # (N, 2)
                neighbors_train = _generate_discrete_neighbors(ab_train, spec.p, [1])  # (N, 1, 2)
                X_train_neighbors = _ab_to_onehot(neighbors_train[:, 0, :], spec.p).to(device).to(dtype=dtype)  # (N, 2p)
                
                G_S_geo_train, _ = compute_geometric_gate_stability(
                    model, X_probe_train_mod, X_train_neighbors, return_per_layer=False
                )
                row["G_S_geo_train"] = float(G_S_geo_train.mean().item())
                
                # Test set: positive pairs
                ab_test = _onehot_to_ab(X_probe_test_mod, spec.p)
                neighbors_test = _generate_discrete_neighbors(ab_test, spec.p, [1])
                X_test_neighbors = _ab_to_onehot(neighbors_test[:, 0, :], spec.p).to(device).to(dtype=dtype)
                
                G_S_geo_test, _ = compute_geometric_gate_stability(
                    model, X_probe_test_mod, X_test_neighbors, return_per_layer=False
                )
                row["G_S_geo_test"] = float(G_S_geo_test.mean().item())
                row["G_S_geo_gap"] = row["G_S_geo_train"] - row["G_S_geo_test"]
                
                # Positive vs negative pairs for gap computation
                N_train = X_probe_train_mod.shape[0]
                N_test = X_probe_test_mod.shape[0]
                
                perm_train = torch.randperm(N_train, device=device)
                X_train_neg1 = X_probe_train_mod.to(dtype=dtype)
                X_train_neg2 = X_probe_train_mod[perm_train].to(dtype=dtype)
                
                perm_test = torch.randperm(N_test, device=device)
                X_test_neg1 = X_probe_test_mod.to(dtype=dtype)
                X_test_neg2 = X_probe_test_mod[perm_test].to(dtype=dtype)
                
                stab_gap_train = compute_stability_gap(
                    model, X_probe_train_mod, X_train_neighbors, X_train_neg1, X_train_neg2
                )
                stab_gap_test = compute_stability_gap(
                    model, X_probe_test_mod, X_test_neighbors, X_test_neg1, X_test_neg2
                )
                
                row["G_S_geo_pos_train"] = float(stab_gap_train["S_pos"].mean().item())
                row["G_S_geo_neg_train"] = float(stab_gap_train["S_neg"].mean().item())
                row["G_S_geo_gap_train"] = float(stab_gap_train["gap"].mean().item())
                
                row["G_S_geo_pos_test"] = float(stab_gap_test["S_pos"].mean().item())
                row["G_S_geo_neg_test"] = float(stab_gap_test["S_neg"].mean().item())
                row["G_S_geo_gap_test"] = float(stab_gap_test["gap"].mean().item())

            # ===== HIDDEN GRAM (centered activations) =====
            H = out["hidden"]
            H_centered = H - H.mean(dim=0, keepdim=True)  # Center activations
            G = H_centered @ H_centered.T
            hidden_rank_m = kernel_rank_metrics(G, rank_cfg)
            row["hidden_rank"] = hidden_rank_m["rank"]
            row["hidden_effective_rank"] = hidden_rank_m["effective_rank"]

            # Hidden Gram velocity
            if prev_G_for_velocity is None:
                row["H_V_cka"] = float("nan")
                row["H_V_fro"] = float("nan")
            else:
                h_vel_m = kernel_velocity_metrics(prev_G_for_velocity, G, vel_cfg)
                row["H_V_cka"] = h_vel_m["V_cka"]
                row["H_V_fro"] = h_vel_m["V_fro"]
            prev_G_for_velocity = G.detach().clone()

            # ===== SHARED FORWARD PASSES for train/test probes =====
            # Single forward pass for X_probe_train (used for KTA + mobility)
            # Ensure probes are in the correct dtype
            X_probe_train = X_probe_train.to(dtype=dtype)
            X_probe_test = X_probe_test.to(dtype=dtype)
            _, gates_train, hidden_train, preacts_train = model.forward_with_aux(X_probe_train)
            # Single forward pass for X_probe_test (used for KTA)
            _, gates_test, hidden_test, _ = model.forward_with_aux(X_probe_test)

            # ===== KERNEL TARGET ALIGNMENT =====
            # Gate kernel KTA on train set (compute kernel from cached gates)
            K_gate_train = torch.ones((X_probe_train.shape[0], X_probe_train.shape[0]), device=X_probe_train.device, dtype=dtype)
            for g in gates_train:
                K_gate_train = K_gate_train * (g @ g.T)
            if gate_kernel_cfg.normalize:
                diag_tr = torch.diag(K_gate_train)
                denom_tr = torch.sqrt(torch.clamp(diag_tr, min=gate_kernel_cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_tr, min=gate_kernel_cfg.eps)).unsqueeze(0)
                K_gate_train = K_gate_train / torch.clamp(denom_tr, min=gate_kernel_cfg.eps)
            row["G_KTA_train"] = kernel_target_alignment(K_gate_train, y_probe_train)

            # Gate kernel KTA on test set (compute kernel from cached gates)
            K_gate_test = torch.ones((X_probe_test.shape[0], X_probe_test.shape[0]), device=X_probe_test.device, dtype=dtype)
            for g in gates_test:
                K_gate_test = K_gate_test * (g @ g.T)
            if gate_kernel_cfg.normalize:
                diag_te = torch.diag(K_gate_test)
                denom_te = torch.sqrt(torch.clamp(diag_te, min=gate_kernel_cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_te, min=gate_kernel_cfg.eps)).unsqueeze(0)
                K_gate_test = K_gate_test / torch.clamp(denom_te, min=gate_kernel_cfg.eps)
            row["G_KTA_test"] = kernel_target_alignment(K_gate_test, y_probe_test)

            # Hidden Gram KTA on train set (use cached hidden)
            H_train_centered = hidden_train - hidden_train.mean(dim=0, keepdim=True)
            G_train = H_train_centered @ H_train_centered.T
            # Normalize for KTA
            G_train_diag = torch.diag(G_train)
            G_train_denom = torch.sqrt(torch.clamp(G_train_diag, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(G_train_diag, min=1e-12)).unsqueeze(0)
            G_train_norm = G_train / torch.clamp(G_train_denom, min=1e-12)
            row["H_KTA_train"] = kernel_target_alignment(G_train_norm, y_probe_train)

            # Hidden Gram KTA on test set (use cached hidden)
            H_test_centered = hidden_test - hidden_test.mean(dim=0, keepdim=True)
            G_test = H_test_centered @ H_test_centered.T
            # Normalize for KTA
            G_test_diag = torch.diag(G_test)
            G_test_denom = torch.sqrt(torch.clamp(G_test_diag, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(G_test_diag, min=1e-12)).unsqueeze(0)
            G_test_norm = G_test / torch.clamp(G_test_denom, min=1e-12)
            row["H_KTA_test"] = kernel_target_alignment(G_test_norm, y_probe_test)

            # ===== PATH ALIGNMENT VELOCITY (PAV) & RANK BUDGET ALLOCATION (RBA) =====
            # Compute path kernel KTA on train and test sets
            K_path_train = torch.ones((X_probe_train.shape[0], X_probe_train.shape[0]), device=device, dtype=dtype)
            for g in gates_train:
                K_path_train = K_path_train * (g @ g.T)
            # Include input component: multiply by X @ X.T (normalized)
            X_train_flat = X_probe_train.reshape(X_probe_train.shape[0], -1).to(dtype=dtype)
            input_kernel_train = X_train_flat @ X_train_flat.T
            K_path_train = K_path_train * input_kernel_train
            # Normalize
            diag_pt = torch.diag(K_path_train)
            denom_pt = torch.sqrt(torch.clamp(diag_pt, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_pt, min=1e-12)).unsqueeze(0)
            K_path_train = K_path_train / torch.clamp(denom_pt, min=1e-12)
            
            K_path_test = torch.ones((X_probe_test.shape[0], X_probe_test.shape[0]), device=device, dtype=dtype)
            for g in gates_test:
                K_path_test = K_path_test * (g @ g.T)
            # Include input component
            X_test_flat = X_probe_test.reshape(X_probe_test.shape[0], -1).to(dtype=dtype)
            input_kernel_test = X_test_flat @ X_test_flat.T
            K_path_test = K_path_test * input_kernel_test
            # Normalize
            diag_pte = torch.diag(K_path_test)
            denom_pte = torch.sqrt(torch.clamp(diag_pte, min=1e-12)).unsqueeze(1) * torch.sqrt(torch.clamp(diag_pte, min=1e-12)).unsqueeze(0)
            K_path_test = K_path_test / torch.clamp(denom_pte, min=1e-12)
            
            # Current KTA values
            curr_kta_path_train = kernel_target_alignment(K_path_train, y_probe_train)
            curr_kta_gate_train = row["G_KTA_train"]
            curr_kta_path_test = kernel_target_alignment(K_path_test, y_probe_test)
            curr_kta_gate_test = row["G_KTA_test"]
            
            # Path Alignment Velocity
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
            
            # Update previous KTA values
            prev_kta_path_train = curr_kta_path_train
            prev_kta_gate_train = curr_kta_gate_train
            prev_kta_path_test = curr_kta_path_test
            prev_kta_gate_test = curr_kta_gate_test
            
            # Rank Budget Allocation - TRAIN set
            rba_path_train = compute_rank_budget_allocation(K_path_train, y_probe_train)
            row["rba_path_train"] = rba_path_train["rank_budget_allocation"]
            row["rba_path_train_overlap"] = rba_path_train["top_eig_label_overlap"]
            row["rba_path_train_eff_rank"] = rba_path_train["effective_rank_in_label_subspace"]
            
            rba_gate_train = compute_rank_budget_allocation(K_gate_train, y_probe_train)
            row["rba_gate_train"] = rba_gate_train["rank_budget_allocation"]
            row["rba_gate_train_overlap"] = rba_gate_train["top_eig_label_overlap"]
            row["rba_gate_train_eff_rank"] = rba_gate_train["effective_rank_in_label_subspace"]
            
            # Rank Budget Allocation - TEST set
            rba_path_test = compute_rank_budget_allocation(K_path_test, y_probe_test)
            row["rba_path_test"] = rba_path_test["rank_budget_allocation"]
            row["rba_path_test_overlap"] = rba_path_test["top_eig_label_overlap"]
            row["rba_path_test_eff_rank"] = rba_path_test["effective_rank_in_label_subspace"]
            
            rba_gate_test = compute_rank_budget_allocation(K_gate_test, y_probe_test)
            row["rba_gate_test"] = rba_gate_test["rank_budget_allocation"]
            row["rba_gate_test_overlap"] = rba_gate_test["top_eig_label_overlap"]
            row["rba_gate_test_eff_rank"] = rba_gate_test["effective_rank_in_label_subspace"]

            # ===== GATE MOBILITY =====
            # Use preactivations from cached train probe forward pass
            mobility_metrics = compute_gate_mobility(model, opt, preacts_train)
            row.update(mobility_metrics)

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
                row["ode_remainder"] = float("nan")
                row["ode_coherence"] = float("nan")
                row["ode_coherence_corr"] = float("nan")
                row["ode_delta_norm"] = float("nan")
                row["ode_second_order_frac"] = float("nan")
                for i in range(mlp_cfg.depth):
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
            # Store current gates for next epoch
            prev_gates_for_ode = [g.detach().clone() for g in curr_gates]
            
            # ===== HIGHER-ORDER METRICS (Exact Discrete Expansion) =====
            # Compute layer kernels from gates: K_l = G_l @ G_l^T (normalized)
            curr_layer_kernels = compute_gram(curr_gates, eps=1e-12, normalize=True)
            
            if prev_layer_kernels is None:
                # First epoch: no previous kernels, set HO metrics to NaN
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
                # Compute higher-order decomposition metrics
                ho_metrics = compute_higher_order_metrics(prev_layer_kernels, curr_layer_kernels, eps=1e-12)
                ho_flat = flatten_higher_order_metrics(ho_metrics)
                row.update(ho_flat)
                
                # Store top interactions for time series plot
                ho_top_interactions_over_time.append(ho_metrics.top_interactions)
                ho_epochs.append(epoch)
                
                # Label relevance decomposition (KTA for each component)
                # Use combined train+test probe labels for KTA
                y_kernel_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
                label_kta = compute_label_relevance_decomposition(ho_metrics, y_kernel_combined, eps=1e-12)
                row["ho_kta_linear"] = label_kta["kta_linear"]
                row["ho_kta_pairwise"] = label_kta["kta_pairwise"]
                row["ho_kta_higher_order"] = label_kta["kta_higher_order"]
                
                # Per-pair KTA for top interacting pairs
                top_pair_kta = compute_top_pair_kta(ho_metrics, y_kernel_combined, eps=1e-12)
                for k, v in top_pair_kta.items():
                    if k.startswith("kta_top_pair_"):
                        row[f"ho_{k}"] = v
                
                # Plot heatmaps at designated epochs
                if epoch in heatmap_epochs:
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
            
            # Store current layer kernels for next epoch
            prev_layer_kernels = [K.detach().clone() for K in curr_layer_kernels]

            # ===== GENERALIZATION PROXY =====
            # GenError ∝ (1 / AvgPathStability) * KernelRank  => KernelRank / Stability
            eps = 1e-12
            row["gen_error_proxy"] = float(row["path_rank"] / max(eps, row["S_train"]))

            # ===== GROKKING METRICS =====
            if grokking_enabled and (epoch % grokking_every == 0 or epoch == 1 or epoch == epochs):
                # 1. Topological Information Ratio (τ)
                # Use combined labels for KTA (consistent with higher-order metrics)
                y_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
                tau_metrics = compute_topological_info_ratio(K_gate, K_full, y_combined)
                row.update(tau_metrics)
                
                # 2. Shapley decomposition (swap/ablation)
                # Use train probe set for Shapley (most relevant for generalization analysis)
                # Ensure probes are in correct dtype
                X_probe_train_shap = X_probe_train.to(dtype=dtype)
                shap_metrics = compute_shapley_decomposition(
                    model, init_model_state, X_probe_train_shap, y_probe_train, device,
                    swap_mode=swap_mode, bn_mode=bn_mode,
                )
                row.update(shap_metrics)
                
                # 2b. Swap Sensitivity Index (derived from Shapley accuracies)
                swap_sens = compute_swap_sensitivity_index(
                    shap_metrics["shap_acc_tt"],
                    shap_metrics["shap_acc_t0"],
                    shap_metrics["shap_acc_0t"],
                    shap_metrics["shap_acc_00"],
                )
                row.update(swap_sens)
                
                # 3. Gate Readout Score (probe accuracy from gates)
                if compute_gate_readout:
                    X_probe_train_readout = X_probe_train.to(dtype=dtype)
                    X_probe_test_readout = X_probe_test.to(dtype=dtype)
                    readout_metrics = compute_gate_readout_score(
                        model, X_probe_train_readout, y_probe_train,
                        X_probe_test_readout, y_probe_test, device,
                    )
                    row.update(readout_metrics)
                
                # 4. Gate Separation (Hamming-based class separation)
                if compute_gate_sep:
                    X_probe_train_sep = X_probe_train.to(dtype=dtype)
                    X_probe_test_sep = X_probe_test.to(dtype=dtype)
                    X_combined = torch.cat([X_probe_train_sep, X_probe_test_sep], dim=0)
                    sep_metrics = compute_gate_separation(
                        model, X_combined, y_combined, device,
                    )
                    row.update(sep_metrics)
                
                # 5. Jacobian/Gate pattern kernel analysis (optional, expensive)
                if compute_jacobian:
                    X_probe_train_jac = X_probe_train.to(dtype=dtype)
                    jac_metrics = compute_jacobian_decomposition(
                        model, X_probe_train_jac, y_probe_train, device,
                        max_samples=jacobian_max_samples
                    )
                    row.update(jac_metrics)
                
                # Store checkpoint for swap matrix if this is a designated epoch
                if epoch in swap_matrix_epochs:
                    swap_checkpoint_states.append((epoch, capture_model_state(model)))

            # ===== MEMORIZATION VS GENERALIZATION METRICS =====
            # These are computed every metrics epoch (same as other kernel metrics)
            if True:  # Always compute if in metrics_epoch (can be made configurable later)
                # Use combined train+test probe set for memorization analysis
                X_combined = torch.cat([X_probe_train, X_probe_test], dim=0).to(dtype=dtype)
                y_combined = torch.cat([y_probe_train, y_probe_test], dim=0)

                # Compute gates for combined probe set
                gates_combined = compute_gates(model, X_combined)

                # Gate kernel memorization metrics
                try:
                    K_gate_mem = compute_Ktilde_top(gates_combined)
                    hat_gate = compute_hat_and_leverage(K_gate_mem, lambda_reg=1e-2, use_approximate=(K_gate_mem.shape[0] > 1000))
                    lev_summary_gate = compute_leverage_summary(hat_gate['leverage'])

                    row.update({
                        "mem_lev_gate_mean": lev_summary_gate["mean"],
                        "mem_lev_gate_std": lev_summary_gate["std"],
                        "mem_lev_gate_min": lev_summary_gate["min"],
                        "mem_lev_gate_max": lev_summary_gate["max"],
                        "mem_lev_gate_frac_0.9": lev_summary_gate["frac_above_0.9"],
                        "mem_lev_gate_frac_0.99": lev_summary_gate["frac_above_0.99"],
                        "mem_d_eff_gate": hat_gate["d_eff"],
                    })

                    # Dirichlet energy for gate kernel (guaranteed nonnegative)
                    dirichlet_gate = compute_dirichlet_energy(K_gate_mem, y_combined, classification=True, kNN=50)
                    row.update({
                        "dirichlet_gate_E": dirichlet_gate["E"],
                        "dirichlet_gate_E_norm": dirichlet_gate["E_norm"],
                    })
                except Exception as e:
                    # If computation fails, fill with NaN
                    for field in ["mem_lev_gate_mean", "mem_lev_gate_std", "mem_lev_gate_min", "mem_lev_gate_max",
                                  "mem_lev_gate_frac_0.9", "mem_lev_gate_frac_0.99", "mem_d_eff_gate",
                                  "dirichlet_gate_E", "dirichlet_gate_E_norm"]:
                        row[field] = float("nan")
                    print(f"Warning: Gate kernel memorization metrics failed: {e}")

                # Path kernel memorization metrics
                try:
                    K_path_mem = compute_Ktilde_path(X_combined, gates_combined)
                    hat_path = compute_hat_and_leverage(K_path_mem, lambda_reg=1e-2, use_approximate=(K_path_mem.shape[0] > 1000))
                    lev_summary_path = compute_leverage_summary(hat_path['leverage'])

                    row.update({
                        "mem_lev_path_mean": lev_summary_path["mean"],
                        "mem_lev_path_std": lev_summary_path["std"],
                        "mem_lev_path_min": lev_summary_path["min"],
                        "mem_lev_path_max": lev_summary_path["max"],
                        "mem_lev_path_frac_0.9": lev_summary_path["frac_above_0.9"],
                        "mem_lev_path_frac_0.99": lev_summary_path["frac_above_0.99"],
                        "mem_d_eff_path": hat_path["d_eff"],
                    })

                    # Dirichlet energy for path kernel - use topological kernel for proper graph interpretation
                    # (path kernel may have negative values which break Laplacian assumptions)
                    K_topo_for_dirichlet = compute_Ktilde_top(gates_combined)
                    dirichlet_path = compute_dirichlet_energy(K_topo_for_dirichlet, y_combined, classification=True, kNN=50)
                    row.update({
                        "dirichlet_path_E": dirichlet_path["E"],
                        "dirichlet_path_E_norm": dirichlet_path["E_norm"],
                    })
                except Exception as e:
                    # If computation fails, fill with NaN
                    for field in ["mem_lev_path_mean", "mem_lev_path_std", "mem_lev_path_min", "mem_lev_path_max",
                                  "mem_lev_path_frac_0.9", "mem_lev_path_frac_0.99", "mem_d_eff_path",
                                  "dirichlet_path_E", "dirichlet_path_E_norm"]:
                        row[field] = float("nan")
                    print(f"Warning: Path kernel memorization metrics failed: {e}")

        # Fill missing metric columns if metrics disabled early
        for k in fields:
            row.setdefault(k, float("nan"))

        logger.log(row)
        metrics_rows.append(row)

        # Also print a compact line
        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(
                f"[{run_id}] epoch={epoch:4d} "
                f"train_acc={train_acc:.3f} test_acc={test_acc:.3f} "
                f"S_train={row.get('S_train', float('nan')):.3f} "
                f"V_cka={row.get('V_cka', float('nan')):.4f} "
                f"rank={row.get('path_rank', float('nan')):.0f}"
            )

    logger.close()

    # Plots
    plot_run_timeseries(metrics_rows, plots_dir)
    
    # Higher-order plots
    plot_all_higher_order_timeseries(metrics_rows, plots_dir)
    
    # Top interactions over time
    if ho_epochs and ho_top_interactions_over_time:
        plot_top_interactions_over_time(
            ho_epochs, ho_top_interactions_over_time,
            plots_dir / "ho_top_interactions_over_time.png"
        )
    
    # ===== GROKKING PLOTS =====
    if grokking_enabled:
        plot_all_grokking_timeseries(metrics_rows, plots_dir)
        
        # Swap matrix (if we have enough checkpoints)
        if len(swap_checkpoint_states) >= 2:
            acc_matrix, loss_matrix, swap_epochs = compute_swap_matrix(
                model, swap_checkpoint_states, X_probe_train, y_probe_train, device,
                swap_mode=swap_mode, bn_mode=bn_mode,
            )
            # Use existing plot function (imported from grokking_plots)
            plot_swap_matrix(
                acc_matrix.cpu().numpy(), swap_epochs,
                plots_dir / "grok_swap_matrix_acc.png",
                title="Swap Matrix: acc(W_i, G_j)"
            )
            loss_np = loss_matrix.cpu().numpy()
            # Normalize loss to [0, 1] range for visualization (lower loss = higher value)
            loss_norm = 1.0 - loss_np / max(loss_np.max(), 1e-12)
            plot_swap_matrix(
                loss_norm,
                swap_epochs,
                plots_dir / "grok_swap_matrix_loss.png", 
                title="Swap Matrix: normalized 1 - loss(W_i, G_j)"
            )
    
    print(f"\nSaved run to: {run_dir}\n")


if __name__ == "__main__":
    main()
