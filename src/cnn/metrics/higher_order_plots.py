"""
Plotting functions for higher-order ODE decomposition metrics.

Generates:
1. Heatmaps for M_lm (interaction) and A_lm (alignment) matrices at 5 points during training
2. Top-10 interaction time series with color coding
3. Scalar metrics (ρ₁, ρ₂, ρ_higher) over time
4. Label-relevance decomposition KTA over time
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# Try to import torch, handle gracefully if not available
try:
    import torch
except ImportError:
    torch = None


def plot_interaction_heatmap(
    M_lm: np.ndarray,
    epoch: int,
    out_path: Path,
    title_prefix: str = "Interaction Matrix M_lm",
) -> None:
    """Plot heatmap of layer interaction matrix."""
    L = M_lm.shape[0]
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    # Use log scale for better visibility
    M_plot = np.log10(M_lm + 1e-12)
    
    im = ax.imshow(M_plot, cmap='viridis', aspect='equal')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, label='log₁₀(||C_lm ⊙ ΔK_l ⊙ ΔK_m||_F)')
    
    # Labels
    ax.set_xlabel('Layer m', fontsize=11)
    ax.set_ylabel('Layer l', fontsize=11)
    ax.set_title(f'{title_prefix}\nEpoch {epoch}', fontsize=12, fontweight='bold')
    
    # Tick marks
    if L <= 20:
        ax.set_xticks(range(L))
        ax.set_yticks(range(L))
    else:
        # Sparse ticks for many layers
        tick_spacing = max(1, L // 10)
        ax.set_xticks(range(0, L, tick_spacing))
        ax.set_yticks(range(0, L, tick_spacing))
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_alignment_heatmap(
    A_lm: np.ndarray,
    epoch: int,
    out_path: Path,
    title_prefix: str = "Alignment Matrix A_lm",
) -> None:
    """Plot heatmap of pairwise alignment between linear terms."""
    L = A_lm.shape[0]
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    # Diverging colormap centered at 0
    vmax = max(abs(A_lm.min()), abs(A_lm.max()), 0.5)
    im = ax.imshow(A_lm, cmap='RdBu_r', aspect='equal', vmin=-vmax, vmax=vmax)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, label='⟨T_l, T_m⟩ / (||T_l|| ||T_m||)')
    
    # Labels
    ax.set_xlabel('Layer m', fontsize=11)
    ax.set_ylabel('Layer l', fontsize=11)
    ax.set_title(f'{title_prefix}\nEpoch {epoch}', fontsize=12, fontweight='bold')
    
    # Tick marks
    if L <= 20:
        ax.set_xticks(range(L))
        ax.set_yticks(range(L))
    else:
        tick_spacing = max(1, L // 10)
        ax.set_xticks(range(0, L, tick_spacing))
        ax.set_yticks(range(0, L, tick_spacing))
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_top_interactions_over_time(
    epochs: List[int],
    top_interactions_over_time: List[List[Tuple[int, int, float]]],
    out_path: Path,
    n_top: int = 10,
) -> None:
    """
    Plot top interaction strengths over time with color coding.
    
    Args:
        epochs: List of epoch numbers
        top_interactions_over_time: List of top interactions at each epoch
                                   Each entry is [(l, m, value), ...]
        out_path: Output path for plot
        n_top: Number of top interactions to track
    """
    if not epochs or not top_interactions_over_time:
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Collect all unique layer pairs that appear in top-k at any point
    all_pairs = set()
    for top_list in top_interactions_over_time:
        for l, m, _ in top_list[:n_top]:
            all_pairs.add((min(l, m), max(l, m)))
    
    # Create color map for layer pairs
    pairs_list = sorted(all_pairs)
    n_pairs = len(pairs_list)
    cmap = plt.cm.tab20 if n_pairs <= 20 else plt.cm.viridis
    colors = {pair: cmap(i / max(1, n_pairs - 1)) for i, pair in enumerate(pairs_list)}
    
    # Build time series for each pair
    pair_series: Dict[Tuple[int, int], List[Optional[float]]] = {pair: [] for pair in pairs_list}
    
    for top_list in top_interactions_over_time:
        top_dict = {(min(l, m), max(l, m)): val for l, m, val in top_list}
        for pair in pairs_list:
            pair_series[pair].append(top_dict.get(pair, None))
    
    # Plot each pair
    for pair, values in pair_series.items():
        # Filter out None values
        valid_epochs = []
        valid_values = []
        for e, v in zip(epochs, values):
            if v is not None:
                valid_epochs.append(e)
                valid_values.append(v)
        
        if valid_values:
            label = f'L{pair[0]}-L{pair[1]}'
            ax.plot(valid_epochs, valid_values, 'o-', color=colors[pair], 
                    label=label, markersize=4, linewidth=1.5, alpha=0.8)
    
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Interaction Strength ||C_lm ⊙ ΔK_l ⊙ ΔK_m||_F', fontsize=11)
    ax.set_title('Top Layer-Pair Interactions Over Time', fontsize=12, fontweight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Legend outside plot
    if n_pairs <= 15:
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    else:
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=6, ncol=2)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_decomposition_fractions(
    epochs: List[int],
    rho_1: List[float],
    rho_2: List[float],
    rho_higher: List[float],
    out_path: Path,
) -> None:
    """Plot ρ₁, ρ₂, ρ_higher over time.
    
    Note: These are relative magnitudes, not fractions. They can exceed 1.0
    and don't sum to 1 because the components aren't orthogonal.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    ax.plot(epochs, rho_1, 'o-', label='ρ₁ (linear)', color='#2196F3', 
            markersize=4, linewidth=2)
    ax.plot(epochs, rho_2, 's-', label='ρ₂ (pairwise)', color='#FF9800',
            markersize=4, linewidth=2)
    ax.plot(epochs, rho_higher, '^-', label='ρ_higher (3rd+)', color='#E91E63',
            markersize=4, linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Relative Magnitude (||·||_F / ||ΔK^G||_F)', fontsize=11)
    ax.set_title('Decomposition Magnitudes: Linear vs Pairwise vs Higher-Order\n(can exceed 1.0, not orthogonal)', 
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='||ΔK^G||_F')
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_label_relevance_kta(
    epochs: List[int],
    kta_linear: List[float],
    kta_pairwise: List[float],
    kta_higher: List[float],
    out_path: Path,
) -> None:
    """Plot KTA for each decomposition component over time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    ax.plot(epochs, kta_linear, 'o-', label='KTA(T_sum) - linear', color='#2196F3',
            markersize=4, linewidth=2)
    ax.plot(epochs, kta_pairwise, 's-', label='KTA(Q) - pairwise', color='#FF9800',
            markersize=4, linewidth=2)
    ax.plot(epochs, kta_higher, '^-', label='KTA(R₃) - higher-order', color='#E91E63',
            markersize=4, linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Kernel Target Alignment', fontsize=11)
    ax.set_title('Label Relevance of Each Decomposition Component', 
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_interaction_dominance(
    epochs: List[int],
    D_max: List[float],
    N_eff: List[float],
    out_path: Path,
) -> None:
    """
    Plot interaction dominance metrics over time.
    
    D_max = max(M_lm) / sum(M_lm) → how dominated by a single pair
    N_eff = exp(H(p_lm)) → effective number of interacting pairs
    
    For NoBN, expect low N_eff (dominated by outlier pair).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # D_max (dominance by top pair)
    ax1.plot(epochs, D_max, 'o-', color='#9C27B0', markersize=4, linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('D_max = max(M_lm) / Σ M_lm', fontsize=11)
    ax1.set_title('Interaction Dominance Index\n(higher = more dominated by single pair)', 
                  fontsize=11, fontweight='bold')
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3)
    
    # N_eff (effective number of pairs)
    ax2.plot(epochs, N_eff, 's-', color='#009688', markersize=4, linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('N_eff = exp(H(p_lm))', fontsize=11)
    ax2.set_title('Effective Number of Interacting Pairs\n(lower = more concentrated)', 
                  fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_layer_contribution_entropy(
    epochs: List[int],
    entropy: List[float],
    max_contrib: List[float],
    max_idx: List[int],
    n_layers: int,
    out_path: Path,
) -> None:
    """
    Plot layer contribution entropy metrics over time.
    
    H(p_l) where p_l = ||T_l|| / Σ||T_j|| → how uniform are layer contributions
    max(p_l) → fraction from most dominant layer
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Entropy (uniform participation = high entropy)
    ax1.plot(epochs, entropy, 'o-', color='#3F51B5', markersize=4, linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('H(p_l) = Layer Contribution Entropy', fontsize=11)
    ax1.set_title('Layer Contribution Entropy\n(higher = more uniform depth participation)', 
                  fontsize=11, fontweight='bold')
    ax1.axhline(y=np.log(n_layers) if n_layers > 0 else 0, color='gray', 
                linestyle='--', alpha=0.5, label=f'Max entropy (log {n_layers})')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Max contribution
    ax2.plot(epochs, max_contrib, 's-', color='#FF5722', markersize=4, linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('max(p_l) = Max Layer Contribution', fontsize=11)
    ax2.set_title('Max Layer Contribution Fraction\n(higher = more dominated by single layer)', 
                  fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_top_pair_kta(
    epochs: List[int],
    top_pair_kta_data: List[Dict[str, float]],
    out_path: Path,
    n_top: int = 5,
) -> None:
    """
    Plot KTA for top interacting pairs over time.
    
    This answers: "Is the dominant interaction pair actually label-aligned
    or just an internal feedback loop?"
    """
    if not epochs or not top_pair_kta_data:
        return
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Colors for each top pair
    colors = ['#2196F3', '#FF9800', '#E91E63', '#4CAF50', '#9C27B0']
    
    for i in range(n_top):
        kta_key = f"ho_kta_top_pair_{i}"
        layers_key = f"ho_kta_top_pair_{i}_layers"
        
        kta_vals = []
        layer_labels = []
        for d in top_pair_kta_data:
            kta = d.get(kta_key, float('nan'))
            layers = d.get(layers_key, 0)
            kta_vals.append(kta)
            try:
                if not np.isfinite(layers):
                    raise ValueError("non-finite layer encoding")
                layer_int = int(layers)
            except (TypeError, ValueError):
                layer_labels.append("L?-L?")
            else:
                l = int(layer_int // 100)
                m = int(layer_int % 100)
                layer_labels.append(f"L{l}-L{m}")
        
        # Get dominant label for this pair
        valid_labels = [lb for lb, k in zip(layer_labels, kta_vals) if not np.isnan(k)]
        dominant_label = valid_labels[-1] if valid_labels else f"Pair {i}"
        
        valid_mask = [not np.isnan(k) for k in kta_vals]
        valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
        valid_kta = [k for k, v in zip(kta_vals, valid_mask) if v]
        
        if valid_kta:
            ax.plot(valid_epochs, valid_kta, 'o-', color=colors[i % len(colors)],
                    markersize=4, linewidth=2, alpha=0.8, label=f'Top {i+1}: {dominant_label}')
    
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('KTA(Q_lm) for Top Pairs', fontsize=11)
    ax.set_title('Label Alignment of Top Interacting Pairs\n(positive = label-relevant, negative = internal feedback)', 
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_alignment_statistics(
    epochs: List[int],
    mean_alignment: List[float],
    frac_negative: List[float],
    out_path: Path,
) -> None:
    """Plot alignment statistics over time."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Mean off-diagonal alignment
    ax1.plot(epochs, mean_alignment, 'o-', color='#4CAF50', markersize=4, linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Mean Off-Diagonal Alignment', fontsize=11)
    ax1.set_title('Mean Pairwise Alignment of Linear Terms', fontsize=11, fontweight='bold')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.grid(True, alpha=0.3)
    
    # Fraction of negative pairs
    ax2.plot(epochs, frac_negative, 's-', color='#F44336', markersize=4, linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Fraction of Pairs with A_lm < -0.1', fontsize=11)
    ax2.set_title('Fraction of Strongly Negative Alignments', fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_all_higher_order_timeseries(
    metrics_rows: List[Dict[str, float]],
    out_dir: Path,
) -> None:
    """
    Plot all higher-order time series from logged metrics.
    
    Args:
        metrics_rows: List of metric dictionaries (one per epoch)
        out_dir: Output directory for plots
    """
    if not metrics_rows:
        return
    
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract data
    epochs = [int(m.get('epoch', i+1)) for i, m in enumerate(metrics_rows)]
    
    # Check if higher-order metrics exist
    if 'ho_rho_1' not in metrics_rows[0]:
        return
    
    rho_1 = [m.get('ho_rho_1', float('nan')) for m in metrics_rows]
    rho_2 = [m.get('ho_rho_2', float('nan')) for m in metrics_rows]
    rho_higher = [m.get('ho_rho_higher', float('nan')) for m in metrics_rows]
    
    # Filter NaN epochs for plotting
    valid_mask = [not (np.isnan(r1) or np.isnan(r2)) for r1, r2 in zip(rho_1, rho_2)]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_rho_1 = [r for r, v in zip(rho_1, valid_mask) if v]
    valid_rho_2 = [r for r, v in zip(rho_2, valid_mask) if v]
    valid_rho_higher = [r for r, v in zip(rho_higher, valid_mask) if v]
    
    if valid_epochs:
        plot_decomposition_fractions(
            valid_epochs, valid_rho_1, valid_rho_2, valid_rho_higher,
            out_dir / "ho_decomposition_fractions.png"
        )
    
    # Alignment statistics
    mean_align = [m.get('ho_mean_alignment', float('nan')) for m in metrics_rows]
    frac_neg = [m.get('ho_frac_neg_alignment', float('nan')) for m in metrics_rows]
    
    valid_align_mask = [not np.isnan(ma) for ma in mean_align]
    valid_align_epochs = [e for e, v in zip(epochs, valid_align_mask) if v]
    valid_mean_align = [a for a, v in zip(mean_align, valid_align_mask) if v]
    valid_frac_neg = [f for f, v in zip(frac_neg, valid_align_mask) if v]
    
    if valid_align_epochs:
        plot_alignment_statistics(
            valid_align_epochs, valid_mean_align, valid_frac_neg,
            out_dir / "ho_alignment_statistics.png"
        )
    
    # Label relevance KTA (if available)
    if 'ho_kta_linear' in metrics_rows[0]:
        kta_lin = [m.get('ho_kta_linear', float('nan')) for m in metrics_rows]
        kta_pair = [m.get('ho_kta_pairwise', float('nan')) for m in metrics_rows]
        kta_high = [m.get('ho_kta_higher_order', float('nan')) for m in metrics_rows]
        
        valid_kta_mask = [not np.isnan(k) for k in kta_lin]
        valid_kta_epochs = [e for e, v in zip(epochs, valid_kta_mask) if v]
        valid_kta_lin = [k for k, v in zip(kta_lin, valid_kta_mask) if v]
        valid_kta_pair = [k for k, v in zip(kta_pair, valid_kta_mask) if v]
        valid_kta_high = [k for k, v in zip(kta_high, valid_kta_mask) if v]
        
        if valid_kta_epochs:
            plot_label_relevance_kta(
                valid_kta_epochs, valid_kta_lin, valid_kta_pair, valid_kta_high,
                out_dir / "ho_label_relevance_kta.png"
            )
    
    # ===== NEW: Interaction Dominance Plots =====
    if 'ho_interaction_dominance' in metrics_rows[0]:
        D_max = [m.get('ho_interaction_dominance', float('nan')) for m in metrics_rows]
        N_eff = [m.get('ho_effective_num_pairs', float('nan')) for m in metrics_rows]
        
        valid_dom_mask = [not np.isnan(d) for d in D_max]
        valid_dom_epochs = [e for e, v in zip(epochs, valid_dom_mask) if v]
        valid_D_max = [d for d, v in zip(D_max, valid_dom_mask) if v]
        valid_N_eff = [n for n, v in zip(N_eff, valid_dom_mask) if v]
        
        if valid_dom_epochs:
            plot_interaction_dominance(
                valid_dom_epochs, valid_D_max, valid_N_eff,
                out_dir / "ho_interaction_dominance.png"
            )
    
    # ===== NEW: Layer Contribution Entropy Plots =====
    if 'ho_layer_contrib_entropy' in metrics_rows[0]:
        entropy = [m.get('ho_layer_contrib_entropy', float('nan')) for m in metrics_rows]
        max_contrib = [m.get('ho_layer_contrib_max', float('nan')) for m in metrics_rows]
        # Handle NaN values in max_idx (convert to -1 if NaN)
        max_idx_raw = [m.get('ho_layer_contrib_max_idx', -1) for m in metrics_rows]
        max_idx = [int(x) if not (isinstance(x, float) and np.isnan(x)) else -1 for x in max_idx_raw]
        # Handle NaN in n_layers
        n_layers_raw = metrics_rows[0].get('n_layers', 17)
        n_layers = int(n_layers_raw) if not (isinstance(n_layers_raw, float) and np.isnan(n_layers_raw)) else 17
        
        valid_ent_mask = [not np.isnan(e) for e in entropy]
        valid_ent_epochs = [e for e, v in zip(epochs, valid_ent_mask) if v]
        valid_entropy = [e for e, v in zip(entropy, valid_ent_mask) if v]
        valid_max_contrib = [m for m, v in zip(max_contrib, valid_ent_mask) if v]
        valid_max_idx = [i for i, v in zip(max_idx, valid_ent_mask) if v]
        
        if valid_ent_epochs:
            plot_layer_contribution_entropy(
                valid_ent_epochs, valid_entropy, valid_max_contrib, valid_max_idx, n_layers,
                out_dir / "ho_layer_contribution_entropy.png"
            )
    
    # ===== NEW: Top Pair KTA Plots =====
    if 'ho_kta_top_pair_0' in metrics_rows[0]:
        # Collect top pair KTA data
        top_pair_kta_data = []
        for m in metrics_rows:
            pair_data = {}
            for i in range(5):
                kta_key = f"ho_kta_top_pair_{i}"
                layers_key = f"ho_kta_top_pair_{i}_layers"
                pair_data[kta_key] = m.get(kta_key, float('nan'))
                pair_data[layers_key] = m.get(layers_key, 0)
            top_pair_kta_data.append(pair_data)
        
        valid_pair_mask = [not np.isnan(d.get('ho_kta_top_pair_0', float('nan'))) 
                          for d in top_pair_kta_data]
        valid_pair_epochs = [e for e, v in zip(epochs, valid_pair_mask) if v]
        valid_pair_data = [d for d, v in zip(top_pair_kta_data, valid_pair_mask) if v]
        
        if valid_pair_epochs:
            plot_top_pair_kta(
                valid_pair_epochs, valid_pair_data,
                out_dir / "ho_top_pair_kta.png"
            )
    
    print(f"✓ Higher-order time series plots saved to {out_dir}")
