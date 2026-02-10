from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


def _plot_lines(xs, series: Dict[str, List[float]], title: str, xlabel: str, ylabel: str, outpath: Path, use_colormap: bool = False) -> None:
    """Plot lines, filtering out NaN values for each series independently."""
    plt.figure(figsize=(8, 5))
    
    if use_colormap and len(series) > 1:
        # Use a colormap for better layer distinction
        cmap = plt.cm.viridis
        colors = [cmap(i / max(1, len(series) - 1)) for i in range(len(series))]
    else:
        colors = None
    
    for idx, (name, ys) in enumerate(series.items()):
        # Filter out NaN values
        valid_points = [(x, y) for x, y in zip(xs, ys) if not (math.isnan(y) if isinstance(y, float) else False)]
        if valid_points:
            valid_xs, valid_ys = zip(*valid_points)
            color = colors[idx] if colors else None
            plt.plot(valid_xs, valid_ys, label=name, marker='.' if len(valid_xs) < 100 else None, 
                     markersize=3, color=color, linewidth=1.5)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(loc='best', fontsize=8)
    plt.grid(True, alpha=0.3)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


def plot_run_timeseries(metrics: List[Dict[str, float]], out_dir: Path) -> None:
    """
    metrics: list of dicts with at least 'epoch' plus logged scalars.
    """
    if not metrics:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    xs = [m["epoch"] for m in metrics]

    # Accuracy
    if "train_acc" in metrics[0] and "test_acc" in metrics[0]:
        series = {
            "train_acc": [m.get("train_acc", float("nan")) for m in metrics],
            "test_acc": [m.get("test_acc", float("nan")) for m in metrics],
        }
        if "test_acc_scrambled" in metrics[0]:
            series["test_acc_scrambled"] = [m.get("test_acc_scrambled", float("nan")) for m in metrics]
        _plot_lines(xs, series, "Accuracy vs epoch", "epoch", "accuracy", out_dir / "accuracy_vs_epoch.png")

    # Gate cosine similarity (within/between class)
    if "gate_cos_sim_within" in metrics[0]:
        series = {
            "within": [m.get("gate_cos_sim_within", float("nan")) for m in metrics],
            "between": [m.get("gate_cos_sim_between", float("nan")) for m in metrics],
        }
        if "gate_cos_sim_gap" in metrics[0]:
            series["gap"] = [m.get("gate_cos_sim_gap", float("nan")) for m in metrics]
        _plot_lines(xs, series, "Gate cosine similarity vs epoch", "epoch", "cosine similarity",
                    out_dir / "gate_cosine_similarity_vs_epoch.png")
    if "gate_cos_reg_loss" in metrics[0]:
        _plot_lines(xs, {
            "gate_cos_reg_loss": [m.get("gate_cos_reg_loss", float("nan")) for m in metrics],
            "gate_cos_barrier_loss": [m.get("gate_cos_barrier_loss", float("nan")) for m in metrics],
        }, "Gate cosine regularization vs epoch", "epoch", "loss", out_dir / "gate_cosine_reg_vs_epoch.png")

    # Full Path Kernel Stability (product)
    if "S_train" in metrics[0]:
        _plot_lines(xs, {
            "S_train": [m.get("S_train", float("nan")) for m in metrics],
            "S_test": [m.get("S_test", float("nan")) for m in metrics],
            "S_rand": [m.get("S_rand", float("nan")) for m in metrics],
            "S_gap": [m.get("S_gap", float("nan")) for m in metrics],
        }, "Full path kernel stability vs epoch (product)", "epoch", "stability", out_dir / "stability_vs_epoch.png")

    # Full Path Per-Layer Stability (geometric mean - more interpretable)
    if "S_train_perlayer" in metrics[0]:
        _plot_lines(xs, {
            "S_train_perlayer": [m.get("S_train_perlayer", float("nan")) for m in metrics],
            "S_test_perlayer": [m.get("S_test_perlayer", float("nan")) for m in metrics],
            "S_gap_perlayer": [m.get("S_gap_perlayer", float("nan")) for m in metrics],
        }, "Full path stability vs epoch (per-layer geo mean)", "epoch", "stability^(1/L)", out_dir / "stability_perlayer_vs_epoch.png")

    # Gate-Only Stability (product - tiny for deep nets)
    if "G_S_train" in metrics[0]:
        _plot_lines(xs, {
            "G_S_train": [m.get("G_S_train", float("nan")) for m in metrics],
            "G_S_test": [m.get("G_S_test", float("nan")) for m in metrics],
            "G_S_gap": [m.get("G_S_gap", float("nan")) for m in metrics],
        }, "Gate-only stability vs epoch (product)", "epoch", "stability", out_dir / "gate_stability_vs_epoch.png")

    # Gate-Only Per-Layer Stability (geometric mean - more interpretable)
    if "G_S_train_perlayer" in metrics[0]:
        _plot_lines(xs, {
            "G_S_train_perlayer": [m.get("G_S_train_perlayer", float("nan")) for m in metrics],
            "G_S_test_perlayer": [m.get("G_S_test_perlayer", float("nan")) for m in metrics],
            "G_S_gap_perlayer": [m.get("G_S_gap_perlayer", float("nan")) for m in metrics],
        }, "Gate-only stability vs epoch (per-layer geo mean)", "epoch", "stability^(1/L)", out_dir / "gate_stability_perlayer_vs_epoch.png")

    # Full Path Kernel Velocity
    if "V_cka" in metrics[0]:
        _plot_lines(xs, {
            "V_cka": [m.get("V_cka", float("nan")) for m in metrics],
            "V_fro": [m.get("V_fro", float("nan")) for m in metrics],
        }, "Full path kernel velocity vs epoch", "epoch", "velocity", out_dir / "velocity_vs_epoch.png")

    # Gate-Only Velocity
    if "G_V_cka" in metrics[0]:
        _plot_lines(xs, {
            "G_V_cka": [m.get("G_V_cka", float("nan")) for m in metrics],
            "G_V_fro": [m.get("G_V_fro", float("nan")) for m in metrics],
        }, "Gate-only velocity vs epoch", "epoch", "velocity", out_dir / "gate_velocity_vs_epoch.png")

    # Hidden Gram Velocity
    if "H_V_cka" in metrics[0]:
        _plot_lines(xs, {
            "H_V_cka": [m.get("H_V_cka", float("nan")) for m in metrics],
            "H_V_fro": [m.get("H_V_fro", float("nan")) for m in metrics],
        }, "Hidden Gram velocity vs epoch", "epoch", "velocity", out_dir / "hidden_velocity_vs_epoch.png")

    # Full Kernel Ranks
    if "path_rank" in metrics[0]:
        _plot_lines(xs, {
            "path_rank": [m.get("path_rank", float("nan")) for m in metrics],
            "path_effective_rank": [m.get("path_effective_rank", float("nan")) for m in metrics],
        }, "Full path kernel ranks vs epoch", "epoch", "rank", out_dir / "ranks_vs_epoch.png")

    # Gate-Only Ranks (product kernel - tends to saturate)
    if "gate_rank" in metrics[0]:
        _plot_lines(xs, {
            "gate_rank": [m.get("gate_rank", float("nan")) for m in metrics],
            "gate_effective_rank": [m.get("gate_effective_rank", float("nan")) for m in metrics],
        }, "Gate-only kernel ranks vs epoch", "epoch", "rank", out_dir / "gate_ranks_vs_epoch.png")

    # Geometric Mean Kernel Ranks (more interpretable for deep nets)
    if "gate_geo_rank" in metrics[0]:
        _plot_lines(xs, {
            "gate_geo_rank": [m.get("gate_geo_rank", float("nan")) for m in metrics],
            "gate_geo_effective_rank": [m.get("gate_geo_effective_rank", float("nan")) for m in metrics],
        }, "Geometric mean kernel ranks vs epoch", "epoch", "rank", out_dir / "gate_geo_ranks_vs_epoch.png")

    # Hidden Gram Ranks
    if "hidden_rank" in metrics[0]:
        _plot_lines(xs, {
            "hidden_rank": [m.get("hidden_rank", float("nan")) for m in metrics],
            "hidden_effective_rank": [m.get("hidden_effective_rank", float("nan")) for m in metrics],
        }, "Hidden Gram ranks vs epoch", "epoch", "rank", out_dir / "hidden_ranks_vs_epoch.png")

    # Gate Kernel Target Alignment
    if "G_KTA_train" in metrics[0]:
        _plot_lines(xs, {
            "G_KTA_train": [m.get("G_KTA_train", float("nan")) for m in metrics],
            "G_KTA_test": [m.get("G_KTA_test", float("nan")) for m in metrics],
        }, "Gate kernel target alignment vs epoch", "epoch", "KTA", out_dir / "gate_kta_vs_epoch.png")

    # Hidden Gram Target Alignment
    if "H_KTA_train" in metrics[0]:
        _plot_lines(xs, {
            "H_KTA_train": [m.get("H_KTA_train", float("nan")) for m in metrics],
            "H_KTA_test": [m.get("H_KTA_test", float("nan")) for m in metrics],
        }, "Hidden layer kernel target alignment vs epoch", "epoch", "KTA", out_dir / "hidden_kta_vs_epoch.png")

    # Gate Kernel Class Similarity Signal
    if "G_signal_train" in metrics[0]:
        _plot_lines(xs, {
            "G_signal_train": [m.get("G_signal_train", float("nan")) for m in metrics],
            "G_signal_test": [m.get("G_signal_test", float("nan")) for m in metrics],
        }, "Gate kernel class signal vs epoch", "epoch", "signal", out_dir / "gate_signal_vs_epoch.png")

    # Hidden Kernel Class Similarity Signal
    if "H_signal_train" in metrics[0]:
        _plot_lines(xs, {
            "H_signal_train": [m.get("H_signal_train", float("nan")) for m in metrics],
            "H_signal_test": [m.get("H_signal_test", float("nan")) for m in metrics],
        }, "Hidden kernel class signal vs epoch", "epoch", "signal", out_dir / "hidden_signal_vs_epoch.png")

    # Gate Kernel Class Similarity Ratio (rho)
    if "G_rho_train" in metrics[0]:
        _plot_lines(xs, {
            "G_rho_train": [m.get("G_rho_train", float("nan")) for m in metrics],
            "G_rho_test": [m.get("G_rho_test", float("nan")) for m in metrics],
        }, "Gate kernel class rho vs epoch", "epoch", "rho", out_dir / "gate_rho_vs_epoch.png")

    # Hidden Kernel Class Similarity Ratio (rho)
    if "H_rho_train" in metrics[0]:
        _plot_lines(xs, {
            "H_rho_train": [m.get("H_rho_train", float("nan")) for m in metrics],
            "H_rho_test": [m.get("H_rho_test", float("nan")) for m in metrics],
        }, "Hidden kernel class rho vs epoch", "epoch", "rho", out_dir / "hidden_rho_vs_epoch.png")

    # Two-block fit quality (R^2), gate kernel
    if "G_two_block_r2_raw_train" in metrics[0]:
        _plot_lines(xs, {
            "G_two_block_r2_raw_train": [m.get("G_two_block_r2_raw_train", float("nan")) for m in metrics],
            "G_two_block_r2_raw_test": [m.get("G_two_block_r2_raw_test", float("nan")) for m in metrics],
        }, "Gate two-block R^2 vs epoch (raw)", "epoch", "R^2", out_dir / "gate_two_block_r2_raw_vs_epoch.png")
    if "G_two_block_r2_cent_train" in metrics[0]:
        _plot_lines(xs, {
            "G_two_block_r2_cent_train": [m.get("G_two_block_r2_cent_train", float("nan")) for m in metrics],
            "G_two_block_r2_cent_test": [m.get("G_two_block_r2_cent_test", float("nan")) for m in metrics],
        }, "Gate two-block R^2 vs epoch (centered)", "epoch", "R^2", out_dir / "gate_two_block_r2_cent_vs_epoch.png")

    # Two-block fit quality (R^2), hidden kernel
    if "H_two_block_r2_raw_train" in metrics[0]:
        _plot_lines(xs, {
            "H_two_block_r2_raw_train": [m.get("H_two_block_r2_raw_train", float("nan")) for m in metrics],
            "H_two_block_r2_raw_test": [m.get("H_two_block_r2_raw_test", float("nan")) for m in metrics],
        }, "Hidden two-block R^2 vs epoch (raw)", "epoch", "R^2", out_dir / "hidden_two_block_r2_raw_vs_epoch.png")
    if "H_two_block_r2_cent_train" in metrics[0]:
        _plot_lines(xs, {
            "H_two_block_r2_cent_train": [m.get("H_two_block_r2_cent_train", float("nan")) for m in metrics],
            "H_two_block_r2_cent_test": [m.get("H_two_block_r2_cent_test", float("nan")) for m in metrics],
        }, "Hidden two-block R^2 vs epoch (centered)", "epoch", "R^2", out_dir / "hidden_two_block_r2_cent_vs_epoch.png")

    # Gate Mobility (per layer, color coded)
    # Find all M_gate_L* keys
    mobility_keys = sorted([k for k in metrics[0].keys() if k.startswith("M_gate_L")])
    if mobility_keys:
        mobility_series = {}
        for key in mobility_keys:
            mobility_series[key] = [m.get(key, float("nan")) for m in metrics]
        _plot_lines(xs, mobility_series,
                    "Gate Mobility per layer vs epoch", "epoch", "M_gate",
                    out_dir / "gate_mobility_vs_epoch.png", use_colormap=True)
    
    # Also plot aggregate mobility
    if "M_gate_mean" in metrics[0]:
        _plot_lines(xs, {
            "M_gate_mean": [m.get("M_gate_mean", float("nan")) for m in metrics],
            "M_gate_max": [m.get("M_gate_max", float("nan")) for m in metrics],
        }, "Aggregate Gate Mobility vs epoch", "epoch", "M_gate", out_dir / "gate_mobility_agg_vs_epoch.png")

    # Within-class gradient cosine similarity
    if "grad_within_class_cos" in metrics[0]:
        _plot_lines(xs, {
            "grad_within_class_cos": [m.get("grad_within_class_cos", float("nan")) for m in metrics],
        }, "Within-class gradient cosine similarity vs epoch", "epoch", "cosine", out_dir / "grad_within_class_cos_vs_epoch.png")

    # Distance to flip (per layer, color coded)
    dflip_keys = sorted([k for k in metrics[0].keys() if k.startswith("d_flip_L")])
    if dflip_keys:
        dflip_series = {}
        for key in dflip_keys:
            dflip_series[key] = [m.get(key, float("nan")) for m in metrics]
        _plot_lines(xs, dflip_series,
                    "Distance to flip per layer vs epoch", "epoch", "d_flip",
                    out_dir / "distance_to_flip_vs_epoch.png", use_colormap=True)

    # GenError proxy
    if "gen_error_proxy" in metrics[0]:
        _plot_lines(xs, {
            "gen_error_proxy": [m.get("gen_error_proxy", float("nan")) for m in metrics],
        }, "GenError proxy vs epoch", "epoch", "proxy", out_dir / "gen_error_vs_epoch.png")

    # ===== ODE METRICS (Deep Path Kernel ODE) =====
    
    # ODE Mobility per layer (viridis colormap)
    ode_mobility_keys = sorted([k for k in metrics[0].keys() if k.startswith("ode_mobility_") and k not in ["ode_mobility_mean", "ode_mobility_max"]])
    if ode_mobility_keys:
        ode_mobility_series = {}
        for key in ode_mobility_keys:
            # Extract layer number and create nicer label
            layer_num = key.split("_")[-1]
            ode_mobility_series[f"Layer {layer_num}"] = [m.get(key, float("nan")) for m in metrics]
        _plot_lines(xs, ode_mobility_series,
                    "ODE Mobility (μ) per layer vs epoch", "epoch", "μ_l",
                    out_dir / "ode_mobility_vs_epoch.png", use_colormap=True)
    
    # Aggregate ODE Mobility
    if "ode_mobility_mean" in metrics[0]:
        _plot_lines(xs, {
            "ode_mobility_mean": [m.get("ode_mobility_mean", float("nan")) for m in metrics],
            "ode_mobility_max": [m.get("ode_mobility_max", float("nan")) for m in metrics],
        }, "ODE Mobility aggregate vs epoch", "epoch", "μ", out_dir / "ode_mobility_agg_vs_epoch.png")
    
    # ODE Context Norm per layer (viridis colormap) - for bottleneck analysis
    ode_context_keys = sorted([k for k in metrics[0].keys() if k.startswith("ode_context_norm_")])
    if ode_context_keys:
        ode_context_series = {}
        for key in ode_context_keys:
            layer_num = key.split("_")[-1]
            ode_context_series[f"Layer {layer_num}"] = [m.get(key, float("nan")) for m in metrics]
        _plot_lines(xs, ode_context_series,
                    "ODE Context Norm per layer vs epoch", "epoch", "||C_l||_F",
                    out_dir / "ode_context_norm_vs_epoch.png", use_colormap=True)
    
    # ODE Bottleneck (scalar)
    if "ode_bottleneck" in metrics[0]:
        _plot_lines(xs, {
            "ode_bottleneck": [m.get("ode_bottleneck", float("nan")) for m in metrics],
        }, "ODE Bottleneck (β) vs epoch", "epoch", "β", out_dir / "ode_bottleneck_vs_epoch.png")

    # ODE Bottleneck Normalized (β_norm = E · Q)
    if "ode_bottleneck_norm" in metrics[0]:
        _plot_lines(xs, {
            "ode_bottleneck_norm": [m.get("ode_bottleneck_norm", float("nan")) for m in metrics],
        }, "ODE Bottleneck Normalized (β_norm) vs epoch", "epoch", "β_norm", out_dir / "ode_bottleneck_norm_vs_epoch.png")
    
    # ODE Participation Ratio Minimum (r_PR_min) - robust bottleneck metric
    if "ode_r_PR_min" in metrics[0]:
        _plot_lines(xs, {
            "ode_r_PR_min": [m.get("ode_r_PR_min", float("nan")) for m in metrics],
        }, "ODE Participation Ratio Minimum (r_PR_min) vs epoch", "epoch", "r_PR_min", out_dir / "ode_r_PR_min_vs_epoch.png")
    
    # ODE Participation Ratio Minimum Normalized (r̃_min) - in [0,1]
    if "ode_r_PR_min_norm" in metrics[0]:
        _plot_lines(xs, {
            "ode_r_PR_min_norm": [m.get("ode_r_PR_min_norm", float("nan")) for m in metrics],
        }, "ODE Participation Ratio Minimum Normalized (r̃_min) vs epoch", "epoch", "r̃_min", out_dir / "ode_r_PR_min_norm_vs_epoch.png")
    
    # ODE Energy Minimum (E_min) - minimum energy across layers
    if "ode_E_min" in metrics[0]:
        _plot_lines(xs, {
            "ode_E_min": [m.get("ode_E_min", float("nan")) for m in metrics],
        }, "ODE Energy Minimum (E_min) vs epoch", "epoch", "E_min", out_dir / "ode_E_min_vs_epoch.png")
    
    # ODE Contribution per layer (viridis colormap)
    ode_contribution_keys = sorted([k for k in metrics[0].keys() if k.startswith("ode_contribution_")])
    if ode_contribution_keys:
        ode_contribution_series = {}
        for key in ode_contribution_keys:
            layer_num = key.split("_")[-1]
            ode_contribution_series[f"Layer {layer_num}"] = [m.get(key, float("nan")) for m in metrics]
        _plot_lines(xs, ode_contribution_series,
                    "ODE Layer Contribution (c_l) vs epoch", "epoch", "c_l",
                    out_dir / "ode_contribution_vs_epoch.png", use_colormap=True)
    
    # ODE Remainder (Chaos Ratio)
    if "ode_remainder" in metrics[0]:
        _plot_lines(xs, {
            "ode_remainder": [m.get("ode_remainder", float("nan")) for m in metrics],
        }, "ODE Remainder/Chaos Ratio (ρ) vs epoch", "epoch", "ρ", out_dir / "ode_remainder_vs_epoch.png")
    
    # ODE Coherence
    if "ode_coherence" in metrics[0]:
        _plot_lines(xs, {
            "ode_coherence": [m.get("ode_coherence", float("nan")) for m in metrics],
        }, "ODE Coherence (γ) vs epoch", "epoch", "γ", out_dir / "ode_coherence_vs_epoch.png")
    
    # ODE Coherence Correlation (diagnostic for first-order decomposition)
    if "ode_coherence_corr" in metrics[0]:
        _plot_lines(xs, {
            "ode_coherence_corr": [m.get("ode_coherence_corr", float("nan")) for m in metrics],
        }, "ODE Coherence Correlation (γ_corr) vs epoch", "epoch", "γ_corr", out_dir / "ode_coherence_corr_vs_epoch.png")
    
    # Combined ODE summary: Remainder + Coherence + Coherence Corr
    if "ode_remainder" in metrics[0] and "ode_coherence" in metrics[0]:
        series = {
            "ode_remainder (ρ)": [m.get("ode_remainder", float("nan")) for m in metrics],
            "ode_coherence (γ)": [m.get("ode_coherence", float("nan")) for m in metrics],
        }
        if "ode_coherence_corr" in metrics[0]:
            series["ode_coherence_corr (γ_corr)"] = [m.get("ode_coherence_corr", float("nan")) for m in metrics]
        _plot_lines(xs, series, "ODE Chaos vs Coherence vs epoch", "epoch", "value", out_dir / "ode_chaos_coherence_vs_epoch.png")
    
    # ODE Delta Norm (for filtering small-change steps)
    if "ode_delta_norm" in metrics[0]:
        _plot_lines(xs, {
            "ode_delta_norm": [m.get("ode_delta_norm", float("nan")) for m in metrics],
        }, "ODE Delta Norm ||ΔK^G||_F vs epoch", "epoch", "||ΔK^G||_F", out_dir / "ode_delta_norm_vs_epoch.png")
    
    # ODE Second-Order Fraction (pairwise vs higher-order interference)
    if "ode_second_order_frac" in metrics[0]:
        _plot_lines(xs, {
            "ode_second_order_frac": [m.get("ode_second_order_frac", float("nan")) for m in metrics],
        }, "ODE Second-Order Fraction vs epoch", "epoch", "2nd-order frac", out_dir / "ode_second_order_frac_vs_epoch.png")
    
    # ===== GATE FLIP METRICS =====
    
    # Total gate flips per epoch
    if "gate_flips_total" in metrics[0]:
        _plot_lines(xs, {
            "gate_flips_total": [m.get("gate_flips_total", float("nan")) for m in metrics],
        }, "Total Gate Flips vs epoch", "epoch", "total flips", out_dir / "gate_flips_total_vs_epoch.png")
    
    # Gate flips per sample (normalized by probe set size)
    if "gate_flips_per_sample" in metrics[0]:
        _plot_lines(xs, {
            "gate_flips_per_sample": [m.get("gate_flips_per_sample", float("nan")) for m in metrics],
        }, "Gate Flips per Sample vs epoch", "epoch", "flips/sample", out_dir / "gate_flips_per_sample_vs_epoch.png")
    
    # Gate flip rate (fraction of all gates that flipped)
    if "gate_flip_rate" in metrics[0]:
        _plot_lines(xs, {
            "gate_flip_rate": [m.get("gate_flip_rate", float("nan")) for m in metrics],
        }, "Gate Flip Rate vs epoch", "epoch", "flip rate", out_dir / "gate_flip_rate_vs_epoch.png")
    
    # ===== GROKKING METRICS =====
    
    # Topological Information Ratio (τ)
    if "tau" in metrics[0]:
        _plot_lines(xs, {
            "tau": [m.get("tau", float("nan")) for m in metrics],
        }, "Topological Info Ratio τ vs epoch", "epoch", "τ = KTA(K_G)/KTA(K_path)", out_dir / "grok_tau_vs_epoch.png")
    
    # Gate vs Path KTA components
    if "tau_kta_gate" in metrics[0]:
        _plot_lines(xs, {
            "tau_kta_gate": [m.get("tau_kta_gate", float("nan")) for m in metrics],
            "tau_kta_path": [m.get("tau_kta_path", float("nan")) for m in metrics],
        }, "Gate vs Path KTA vs epoch", "epoch", "KTA", out_dir / "grok_kta_components_vs_epoch.png")
    
    # Shapley gate share
    if "shap_gate_share" in metrics[0]:
        _plot_lines(xs, {
            "shap_gate_share (loss)": [m.get("shap_gate_share", float("nan")) for m in metrics],
            "shap_gate_share (acc)": [m.get("shap_gate_share_acc", float("nan")) for m in metrics],
        }, "Shapley Gate Share vs epoch", "epoch", "s_G", out_dir / "grok_shapley_share_vs_epoch.png")
    
    # Shapley phi values
    if "shap_phi_W" in metrics[0]:
        _plot_lines(xs, {
            "shap_phi_W": [m.get("shap_phi_W", float("nan")) for m in metrics],
            "shap_phi_G": [m.get("shap_phi_G", float("nan")) for m in metrics],
        }, "Shapley φ Values vs epoch", "epoch", "φ (loss reduction)", out_dir / "grok_shapley_phi_vs_epoch.png")
    
    # Jacobian decomposition KTA
    if "jac_kta_W" in metrics[0]:
        _plot_lines(xs, {
            "jac_kta_W": [m.get("jac_kta_W", float("nan")) for m in metrics],
            "jac_kta_G": [m.get("jac_kta_G", float("nan")) for m in metrics],
        }, "Jacobian KTA (Weight vs Gate kernel) vs epoch", "epoch", "KTA", out_dir / "grok_jacobian_kta_vs_epoch.png")
    
    if "jac_gate_share_kernel" in metrics[0]:
        _plot_lines(xs, {
            "jac_gate_share_kernel": [m.get("jac_gate_share_kernel", float("nan")) for m in metrics],
        }, "Jacobian Gate Share in Kernel Space vs epoch", "epoch", "s_G^K", out_dir / "grok_jacobian_share_vs_epoch.png")


def plot_ablation_accuracy(metrics: List[Dict[str, float]], out_dir: Path) -> None:
    if not metrics:
        return
    xs = [m["epoch"] for m in metrics]
    train_acc = [m.get("train_acc", float("nan")) for m in metrics]
    test_acc = [m.get("test_acc", float("nan")) for m in metrics]
    ablation_acc = [m.get("ablation_test_acc", float("nan")) for m in metrics]
    ablation_weights = [m.get("ablation_weights_test_acc", float("nan")) for m in metrics]
    ablation_gates = [m.get("ablation_gates_test_acc", float("nan")) for m in metrics]

    valid_ablation = [(x, y) for x, y in zip(xs, ablation_acc) if not math.isnan(y)]
    valid_weights = [(x, y) for x, y in zip(xs, ablation_weights) if not math.isnan(y)]
    valid_gates = [(x, y) for x, y in zip(xs, ablation_gates) if not math.isnan(y)]

    if not valid_ablation and not valid_weights and not valid_gates:
        return

    plt.figure(figsize=(8, 5))
    plt.plot(xs, train_acc, label="train_acc", linestyle="-", linewidth=1.5)
    plt.plot(xs, test_acc, label="test_acc", linestyle="-", linewidth=1.5)
    if valid_ablation:
        valid_xs, valid_ys = zip(*valid_ablation)
        plt.plot(valid_xs, valid_ys, label="ablation_test_acc", linestyle="--", marker="o", markersize=3, linewidth=1.2)
    if valid_weights:
        valid_xs, valid_ys = zip(*valid_weights)
        plt.plot(valid_xs, valid_ys, label="weights_only_test_acc", linestyle="--", marker="s", markersize=3, linewidth=1.2)
    if valid_gates:
        valid_xs, valid_ys = zip(*valid_gates)
        plt.plot(valid_xs, valid_ys, label="gates_only_test_acc", linestyle=":", marker="^", markersize=3, linewidth=1.2)
    plt.title("Accuracy vs epoch (baseline vs ablation)")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend(loc="best", fontsize=8)
    plt.grid(True, alpha=0.3)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_ablation_vs_epoch.png", dpi=180)
    plt.close()
