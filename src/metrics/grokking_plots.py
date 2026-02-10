"""
Plotting functions for grokking-specific metrics.

Generates:
1. Topological Information Ratio (τ) over time
2. Shapley decomposition: gate share and phi values
3. Swap matrix heatmaps
4. Jacobian decomposition: K_W vs K_G KTA
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


def plot_topological_info_ratio(
    epochs: List[int],
    tau: List[float],
    kta_gate: List[float],
    kta_path: List[float],
    out_path: Path,
) -> None:
    """
    Plot Topological Information Ratio τ = KTA(K_G, Y) / KTA(K_path, Y).
    
    Shows both τ and its components (KTA_gate, KTA_path) over time.
    
    τ << 1 → Memorization (relying on input kernel)
    τ → 1 → Grokking (circuit captures task)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Filter NaN values
    valid_mask = [not np.isnan(t) for t in tau]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_tau = [t for t, v in zip(tau, valid_mask) if v]
    valid_kta_gate = [k for k, v in zip(kta_gate, valid_mask) if v]
    valid_kta_path = [k for k, v in zip(kta_path, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    # Left: τ over time
    ax1.plot(valid_epochs, valid_tau, 'o-', color='#673AB7', markersize=4, linewidth=2)
    ax1.axhline(y=1.0, color='gray', linestyle='--', alpha=0.7, label='τ = 1 (full grokking)')
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('τ = KTA(K_G, Y) / KTA(K_path, Y)', fontsize=11)
    ax1.set_title('Topological Information Ratio\n(higher = more info in gates)', 
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)
    
    # Right: Component KTAs
    ax2.plot(valid_epochs, valid_kta_gate, 'o-', color='#E91E63', 
             markersize=4, linewidth=2, label='KTA(K_gate, Y)')
    ax2.plot(valid_epochs, valid_kta_path, 's-', color='#2196F3',
             markersize=4, linewidth=2, label='KTA(K_path, Y)')
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Kernel Target Alignment', fontsize=11)
    ax2.set_title('Gate vs Path Kernel Label Alignment', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_shapley_gate_share(
    epochs: List[int],
    gate_share_loss: List[float],
    gate_share_acc: List[float],
    out_path: Path,
) -> None:
    """
    Plot Shapley gate share s_G over time.
    
    s_G = φ_G / (φ_G + φ_W)
    
    s_G small early → info in weights
    s_G rises late → info migrates to gates (grokking)
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Filter NaN values
    valid_mask = [not np.isnan(s) for s in gate_share_loss]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_loss = [s for s, v in zip(gate_share_loss, valid_mask) if v]
    valid_acc = [s for s, v in zip(gate_share_acc, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    ax.plot(valid_epochs, valid_loss, 'o-', color='#FF5722', 
            markersize=4, linewidth=2, label='Gate share (loss-based)')
    ax.plot(valid_epochs, valid_acc, 's-', color='#4CAF50',
            markersize=4, linewidth=2, label='Gate share (accuracy-based)')
    
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Equal contribution')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('s_G = φ_G / (φ_G + φ_W)', fontsize=11)
    ax.set_title('Shapley Gate Share: Fraction of Learning in Gates\n(rising = info migrates to circuit)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(-0.1, 1.1)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_shapley_phi_values(
    epochs: List[int],
    phi_W: List[float],
    phi_G: List[float],
    total_improvement: List[float],
    out_path: Path,
) -> None:
    """
    Plot Shapley φ values (contributions to loss reduction) over time.
    
    φ_W + φ_G = total improvement = L_00 - L_tt
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Filter NaN values
    valid_mask = [not np.isnan(p) for p in phi_W]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_phi_W = [p for p, v in zip(phi_W, valid_mask) if v]
    valid_phi_G = [p for p, v in zip(phi_G, valid_mask) if v]
    valid_total = [t for t, v in zip(total_improvement, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    # Left: Individual contributions
    ax1.plot(valid_epochs, valid_phi_W, 'o-', color='#2196F3',
             markersize=4, linewidth=2, label='φ_W (weight contribution)')
    ax1.plot(valid_epochs, valid_phi_G, 's-', color='#E91E63',
             markersize=4, linewidth=2, label='φ_G (gate contribution)')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Shapley Value (loss reduction)', fontsize=11)
    ax1.set_title('Weight vs Gate Contributions to Loss Reduction',
                  fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Right: Total improvement and sum check
    ax2.plot(valid_epochs, valid_total, 'o-', color='#673AB7',
             markersize=4, linewidth=2, label='L_00 - L_tt (total improvement)')
    sum_phi = [w + g for w, g in zip(valid_phi_W, valid_phi_G)]
    ax2.plot(valid_epochs, sum_phi, '--', color='gray', linewidth=1.5,
             label='φ_W + φ_G (should match)')
    ax2.axhline(y=0, color='red', linestyle=':', alpha=0.5, label='No improvement')
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Loss Reduction', fontsize=11)
    ax2.set_title('Total Learning Progress', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_shapley_hybrid_losses(
    epochs: List[int],
    L_00: List[float],
    L_t0: List[float],
    L_0t: List[float],
    L_tt: List[float],
    out_path: Path,
) -> None:
    """
    Plot all 4 hybrid configuration losses over time.
    
    L_00: init weights, init gates
    L_t0: trained weights, init gates
    L_0t: init weights, trained gates
    L_tt: trained weights, trained gates (normal model)
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter NaN values
    valid_mask = [not np.isnan(l) for l in L_00]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_L_00 = [l for l, v in zip(L_00, valid_mask) if v]
    valid_L_t0 = [l for l, v in zip(L_t0, valid_mask) if v]
    valid_L_0t = [l for l, v in zip(L_0t, valid_mask) if v]
    valid_L_tt = [l for l, v in zip(L_tt, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    ax.plot(valid_epochs, valid_L_00, 'o-', color='#9E9E9E',
            markersize=4, linewidth=2, label='L(W₀, G₀) - init')
    ax.plot(valid_epochs, valid_L_t0, 's-', color='#2196F3',
            markersize=4, linewidth=2, label='L(W_t, G₀) - trained weights only')
    ax.plot(valid_epochs, valid_L_0t, '^-', color='#E91E63',
            markersize=4, linewidth=2, label='L(W₀, G_t) - trained gates only')
    ax.plot(valid_epochs, valid_L_tt, 'D-', color='#4CAF50',
            markersize=4, linewidth=2, label='L(W_t, G_t) - full trained')
    
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Cross-Entropy Loss', fontsize=11)
    ax.set_title('Hybrid Configuration Losses (Swap Ablation)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_shapley_hybrid_accuracies(
    epochs: List[int],
    acc_00: List[float],
    acc_t0: List[float],
    acc_0t: List[float],
    acc_tt: List[float],
    out_path: Path,
) -> None:
    """
    Plot all 4 hybrid configuration accuracies over time.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter NaN values
    valid_mask = [not np.isnan(a) for a in acc_00]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_acc_00 = [a for a, v in zip(acc_00, valid_mask) if v]
    valid_acc_t0 = [a for a, v in zip(acc_t0, valid_mask) if v]
    valid_acc_0t = [a for a, v in zip(acc_0t, valid_mask) if v]
    valid_acc_tt = [a for a, v in zip(acc_tt, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    ax.plot(valid_epochs, valid_acc_00, 'o-', color='#9E9E9E',
            markersize=4, linewidth=2, label='acc(W₀, G₀) - init')
    ax.plot(valid_epochs, valid_acc_t0, 's-', color='#2196F3',
            markersize=4, linewidth=2, label='acc(W_t, G₀) - trained weights only')
    ax.plot(valid_epochs, valid_acc_0t, '^-', color='#E91E63',
            markersize=4, linewidth=2, label='acc(W₀, G_t) - trained gates only')
    ax.plot(valid_epochs, valid_acc_tt, 'D-', color='#4CAF50',
            markersize=4, linewidth=2, label='acc(W_t, G_t) - full trained')
    
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Accuracy', fontsize=11)
    ax.set_title('Hybrid Configuration Accuracies (Swap Ablation)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_swap_matrix(
    acc_matrix: np.ndarray,
    epochs: List[int],
    out_path: Path,
    title: str = "Swap Matrix: acc(W_i, G_j)",
) -> None:
    """
    Plot the swap matrix heatmap.
    
    A[i,j] = accuracy when using weights from epoch i and gates from epoch j.
    
    If info migrates to gates:
    - Late gates (right columns) work well even with early weights
    - Late weights (bottom rows) don't help with early gates
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    n = len(epochs)
    im = ax.imshow(acc_matrix, cmap='viridis', aspect='auto', vmin=0, vmax=1)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, label='Accuracy')
    
    # Labels
    ax.set_xlabel('Gates from Epoch', fontsize=11)
    ax.set_ylabel('Weights from Epoch', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    # Tick labels
    if n <= 15:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(epochs, fontsize=8)
        ax.set_yticklabels(epochs, fontsize=8)
    else:
        # Sparse ticks for many checkpoints
        tick_spacing = max(1, n // 10)
        tick_positions = list(range(0, n, tick_spacing))
        ax.set_xticks(tick_positions)
        ax.set_yticks(tick_positions)
        ax.set_xticklabels([epochs[i] for i in tick_positions], fontsize=8)
        ax.set_yticklabels([epochs[i] for i in tick_positions], fontsize=8)
    
    # Add diagonal line for reference (same epoch = normal training)
    ax.plot(range(n), range(n), 'r--', linewidth=1.5, alpha=0.7, label='Diagonal (normal)')
    ax.legend(loc='lower right', fontsize=9)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_swap_asymmetry_matrix(
    acc_matrix: np.ndarray,
    epochs: List[int],
    out_path: Path,
    title: str = "Swap Asymmetry: acc(W_i,G_j) - acc(W_j,G_i)",
) -> None:
    """Plot asymmetry heatmap for swap matrix."""
    fig, ax = plt.subplots(figsize=(10, 8))
    asym = acc_matrix - acc_matrix.T
    vmax = float(np.max(np.abs(asym))) if asym.size else 1.0
    im = ax.imshow(asym, cmap='coolwarm', aspect='auto', vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax, label='Asymmetry')
    ax.set_xlabel('Gates from Epoch', fontsize=11)
    ax.set_ylabel('Weights from Epoch', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')

    n = len(epochs)
    if n <= 15:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(epochs, fontsize=8)
        ax.set_yticklabels(epochs, fontsize=8)
    else:
        tick_spacing = max(1, n // 10)
        tick_positions = list(range(0, n, tick_spacing))
        ax.set_xticks(tick_positions)
        ax.set_yticks(tick_positions)
        ax.set_xticklabels([epochs[i] for i in tick_positions], fontsize=8)
        ax.set_yticklabels([epochs[i] for i in tick_positions], fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_jacobian_decomposition(
    epochs: List[int],
    kta_W: List[float],
    kta_G: List[float],
    gate_share_kernel: List[float],
    out_path: Path,
) -> None:
    """
    Plot kernel decomposition: K_W vs K_G label alignment.
    
    K_W = J_W @ J_W^T (weight NTK, true Jacobian-based kernel)
    K_G = G @ G^T (gate pattern similarity kernel, NOT a true Jacobian)
    
    Note: K_G measures "how similarly do inputs activate the network", which is
    a valid approximation that captures circuit structure without requiring
    explicit gate-sensitivity Jacobians.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Filter NaN values
    valid_mask = [not np.isnan(k) for k in kta_W]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_kta_W = [k for k, v in zip(kta_W, valid_mask) if v]
    valid_kta_G = [k for k, v in zip(kta_G, valid_mask) if v]
    valid_share = [s for s, v in zip(gate_share_kernel, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    # Left: KTAs
    ax1.plot(valid_epochs, valid_kta_W, 'o-', color='#2196F3',
             markersize=4, linewidth=2, label='KTA(K_W, Y) - weight kernel')
    ax1.plot(valid_epochs, valid_kta_G, 's-', color='#E91E63',
             markersize=4, linewidth=2, label='KTA(K_G, Y) - gate kernel')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Kernel Target Alignment', fontsize=11)
    ax1.set_title('Kernel Analysis: Weight NTK vs Gate Pattern Kernel',
                  fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Right: Gate share in kernel space
    ax2.plot(valid_epochs, valid_share, 'o-', color='#673AB7',
             markersize=4, linewidth=2)
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Equal share')
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('s_G^K = |KTA_G| / (|KTA_G| + |KTA_W|)', fontsize=11)
    ax2.set_title('Gate Share in Kernel Space',
                  fontsize=12, fontweight='bold')
    ax2.set_ylim(-0.1, 1.1)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_swap_sensitivity(
    epochs: List[int],
    E_G: List[float],
    E_W: List[float],
    relative_E_G: List[float],
    out_path: Path,
) -> None:
    """
    Plot Swap Sensitivity Index: E_G and E_W over time.
    
    E_G = Acc(W_t, G_t) - Acc(W_t, G_0): How much trained gates help
    E_W = Acc(W_t, G_t) - Acc(W_0, G_t): How much trained weights help
    
    If grokking = "circuit becomes essential", E_G should jump at grokking.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Filter NaN values
    valid_mask = [not np.isnan(e) for e in E_G]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_E_G = [e for e, v in zip(E_G, valid_mask) if v]
    valid_E_W = [e for e, v in zip(E_W, valid_mask) if v]
    valid_rel = [r for r, v in zip(relative_E_G, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    # Left: Essentiality values
    ax1.plot(valid_epochs, valid_E_G, 'o-', color='#E91E63',
             markersize=4, linewidth=2, label='E_G (gate essentiality)')
    ax1.plot(valid_epochs, valid_E_W, 's-', color='#2196F3',
             markersize=4, linewidth=2, label='E_W (weight essentiality)')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Essentiality (accuracy gain)', fontsize=11)
    ax1.set_title('Swap Sensitivity: Gate vs Weight Essentiality',
                  fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Right: Relative gate essentiality
    ax2.plot(valid_epochs, valid_rel, 'o-', color='#673AB7',
             markersize=4, linewidth=2)
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Equal')
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Relative E_G = |E_G| / (|E_G| + |E_W|)', fontsize=11)
    ax2.set_title('Relative Gate Essentiality\n(rising = gates become more essential)',
                  fontsize=12, fontweight='bold')
    ax2.set_ylim(-0.1, 1.1)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_gate_readout(
    epochs: List[int],
    readout_acc: List[float],
    readout_train_acc: List[float],
    model_test_acc: List[float],
    out_path: Path,
) -> None:
    """
    Plot Gate Readout Score: probe accuracy from gates over time.
    
    High readout accuracy = labels are linearly decodable from gates.
    Compare to model test accuracy to see if "info is in gates".
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter NaN values
    valid_mask = [not np.isnan(r) for r in readout_acc]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_readout = [r for r, v in zip(readout_acc, valid_mask) if v]
    valid_train = [r for r, v in zip(readout_train_acc, valid_mask) if v]
    valid_model = [m for m, v in zip(model_test_acc, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    ax.plot(valid_epochs, valid_readout, 'o-', color='#E91E63',
            markersize=4, linewidth=2, label='Gate probe (test)')
    ax.plot(valid_epochs, valid_train, 's--', color='#F48FB1',
            markersize=3, linewidth=1.5, label='Gate probe (train)')
    ax.plot(valid_epochs, valid_model, 'D-', color='#4CAF50',
            markersize=3, linewidth=1.5, alpha=0.7, label='Model (test)')
    
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Accuracy', fontsize=11)
    ax.set_title('Gate Readout Score: Label Decodability from Gates\n(high = labels encoded in gating structure)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_gate_separation(
    epochs: List[int],
    hamming_gap: List[float],
    nn_acc: List[float],
    out_path: Path,
) -> None:
    """
    Plot Gate Separation metrics: Hamming gap and NN accuracy over time.
    
    Hamming gap > 0 = different classes have different gate patterns.
    NN accuracy = gates cluster by class in Hamming space.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Filter NaN values
    valid_mask = [not np.isnan(h) for h in hamming_gap]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_gap = [h for h, v in zip(hamming_gap, valid_mask) if v]
    valid_nn = [n for n, v in zip(nn_acc, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    # Left: Hamming gap
    ax1.plot(valid_epochs, valid_gap, 'o-', color='#FF5722',
             markersize=4, linewidth=2)
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5, label='No separation')
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Hamming Gap (between - within)', fontsize=11)
    ax1.set_title('Gate Hamming Gap\n(positive = classes have different gates)',
                  fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Right: NN accuracy
    ax2.plot(valid_epochs, valid_nn, 'o-', color='#9C27B0',
             markersize=4, linewidth=2)
    ax2.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Gate NN Accuracy', fontsize=11)
    ax2.set_title('Gate Nearest-Neighbor Accuracy\n(high = gates cluster by class)',
                  fontsize=12, fontweight='bold')
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_shapley_interaction(
    epochs: List[int],
    interaction_loss: List[float],
    interaction_acc: List[float],
    out_path: Path,
) -> None:
    """
    Plot Shapley Interaction term over time.
    
    I = L_00 - L_t0 - L_0t + L_tt
    
    Large |I| means weights and gates are strongly coupled (non-additive).
    Small |I| means the decomposition is clean.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter NaN values
    valid_mask = [not np.isnan(i) for i in interaction_loss]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_loss = [i for i, v in zip(interaction_loss, valid_mask) if v]
    valid_acc = [i for i, v in zip(interaction_acc, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    ax.plot(valid_epochs, valid_loss, 'o-', color='#FF5722',
            markersize=4, linewidth=2, label='Interaction (loss-based)')
    ax.plot(valid_epochs, valid_acc, 's-', color='#2196F3',
            markersize=4, linewidth=2, label='Interaction (acc-based)')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, label='Additive (I=0)')
    
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Interaction I = L₀₀ - L_t₀ - L₀_t + L_tt', fontsize=11)
    ax.set_title('Shapley Interaction Term\n(large |I| = weights & gates strongly coupled)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_shapley_synergy(
    epochs: List[int],
    synergy_loss: List[float],
    synergy_acc: List[float],
    out_path: Path,
) -> None:
    """
    Plot Shapley Synergy over time.
    
    synergy = V({W,G}) - V({W}) - V({G}) where V(S) = L_00 - L_S
           = -L_tt + L_t0 + L_0t - L_00
    
    Positive synergy = "weights only help with the right gates" (super-additive)
    Negative synergy = "weights and gates interfere" (sub-additive)
    Zero = perfectly additive
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter NaN values
    valid_mask = [not np.isnan(s) for s in synergy_loss]
    valid_epochs = [e for e, v in zip(epochs, valid_mask) if v]
    valid_loss = [s for s, v in zip(synergy_loss, valid_mask) if v]
    valid_acc = [s for s, v in zip(synergy_acc, valid_mask) if v]
    
    if not valid_epochs:
        plt.close()
        return
    
    ax.plot(valid_epochs, valid_loss, 'o-', color='#9C27B0',
            markersize=4, linewidth=2, label='Synergy (loss-based)')
    ax.plot(valid_epochs, valid_acc, 's-', color='#4CAF50',
            markersize=4, linewidth=2, label='Synergy (acc-based)')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, label='Additive (synergy=0)')
    
    # Shade regions
    ax.axhspan(0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1, 
               alpha=0.1, color='green', label='Super-additive')
    ax.axhspan(ax.get_ylim()[0] if ax.get_ylim()[0] < 0 else -1, 0, 
               alpha=0.1, color='red', label='Sub-additive')
    
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Synergy = V({W,G}) - V({W}) - V({G})', fontsize=11)
    ax.set_title('Shapley Synergy\n(positive = weights only help with right gates)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_all_grokking_timeseries(
    metrics_rows: List[Dict[str, float]],
    out_dir: Path,
) -> None:
    """
    Plot all grokking time series from logged metrics.
    
    Args:
        metrics_rows: List of metric dictionaries (one per epoch)
        out_dir: Output directory for plots
    """
    if not metrics_rows:
        return
    
    out_dir.mkdir(parents=True, exist_ok=True)
    
    epochs = [int(m.get('epoch', i+1)) for i, m in enumerate(metrics_rows)]
    
    # 1. Topological Information Ratio
    if 'tau' in metrics_rows[0]:
        tau = [m.get('tau', float('nan')) for m in metrics_rows]
        kta_gate = [m.get('tau_kta_gate', float('nan')) for m in metrics_rows]
        kta_path = [m.get('tau_kta_path', float('nan')) for m in metrics_rows]
        
        plot_topological_info_ratio(
            epochs, tau, kta_gate, kta_path,
            out_dir / "grok_tau.png"
        )
    
    # 2. Shapley decomposition
    if 'shap_gate_share' in metrics_rows[0]:
        gate_share_loss = [m.get('shap_gate_share', float('nan')) for m in metrics_rows]
        gate_share_acc = [m.get('shap_gate_share_acc', float('nan')) for m in metrics_rows]
        
        plot_shapley_gate_share(
            epochs, gate_share_loss, gate_share_acc,
            out_dir / "grok_shapley_gate_share.png"
        )
        
        phi_W = [m.get('shap_phi_W', float('nan')) for m in metrics_rows]
        phi_G = [m.get('shap_phi_G', float('nan')) for m in metrics_rows]
        total_imp = [m.get('shap_total_improvement', float('nan')) for m in metrics_rows]
        
        plot_shapley_phi_values(
            epochs, phi_W, phi_G, total_imp,
            out_dir / "grok_shapley_phi_values.png"
        )
        
        L_00 = [m.get('shap_L_00', float('nan')) for m in metrics_rows]
        L_t0 = [m.get('shap_L_t0', float('nan')) for m in metrics_rows]
        L_0t = [m.get('shap_L_0t', float('nan')) for m in metrics_rows]
        L_tt = [m.get('shap_L_tt', float('nan')) for m in metrics_rows]
        
        plot_shapley_hybrid_losses(
            epochs, L_00, L_t0, L_0t, L_tt,
            out_dir / "grok_shapley_losses.png"
        )
        
        acc_00 = [m.get('shap_acc_00', float('nan')) for m in metrics_rows]
        acc_t0 = [m.get('shap_acc_t0', float('nan')) for m in metrics_rows]
        acc_0t = [m.get('shap_acc_0t', float('nan')) for m in metrics_rows]
        acc_tt = [m.get('shap_acc_tt', float('nan')) for m in metrics_rows]
        
        plot_shapley_hybrid_accuracies(
            epochs, acc_00, acc_t0, acc_0t, acc_tt,
            out_dir / "grok_shapley_accuracies.png"
        )
    
    # 3. Jacobian decomposition
    if 'jac_kta_W' in metrics_rows[0]:
        kta_W = [m.get('jac_kta_W', float('nan')) for m in metrics_rows]
        kta_G = [m.get('jac_kta_G', float('nan')) for m in metrics_rows]
        gate_share = [m.get('jac_gate_share_kernel', float('nan')) for m in metrics_rows]
        
        plot_jacobian_decomposition(
            epochs, kta_W, kta_G, gate_share,
            out_dir / "grok_jacobian_decomposition.png"
        )
    
    # 4. Swap Sensitivity Index (E_G, E_W)
    if 'swap_E_G' in metrics_rows[0]:
        E_G = [m.get('swap_E_G', float('nan')) for m in metrics_rows]
        E_W = [m.get('swap_E_W', float('nan')) for m in metrics_rows]
        relative_E_G = [m.get('swap_relative_E_G', float('nan')) for m in metrics_rows]
        
        plot_swap_sensitivity(
            epochs, E_G, E_W, relative_E_G,
            out_dir / "grok_swap_sensitivity.png"
        )
    
    # 5. Gate Readout Score
    if 'gate_readout_acc' in metrics_rows[0]:
        readout_acc = [m.get('gate_readout_acc', float('nan')) for m in metrics_rows]
        readout_train = [m.get('gate_readout_train_acc', float('nan')) for m in metrics_rows]
        test_acc = [m.get('test_acc', float('nan')) for m in metrics_rows]
        
        plot_gate_readout(
            epochs, readout_acc, readout_train, test_acc,
            out_dir / "grok_gate_readout.png"
        )
    
    # 6. Gate Separation (Hamming gap, NN accuracy)
    if 'gate_hamming_gap' in metrics_rows[0]:
        hamming_gap = [m.get('gate_hamming_gap', float('nan')) for m in metrics_rows]
        nn_acc = [m.get('gate_nn_acc', float('nan')) for m in metrics_rows]
        
        plot_gate_separation(
            epochs, hamming_gap, nn_acc,
            out_dir / "grok_gate_separation.png"
        )
    
    # 7. Interaction term (non-additivity indicator)
    if 'shap_interaction' in metrics_rows[0]:
        interaction_loss = [m.get('shap_interaction', float('nan')) for m in metrics_rows]
        interaction_acc = [m.get('shap_interaction_acc', float('nan')) for m in metrics_rows]
        
        plot_shapley_interaction(
            epochs, interaction_loss, interaction_acc,
            out_dir / "grok_shapley_interaction.png"
        )
    
    # 8. Synergy (positive = super-additive, weights only help with right gates)
    if 'shap_synergy' in metrics_rows[0]:
        synergy_loss = [m.get('shap_synergy', float('nan')) for m in metrics_rows]
        synergy_acc = [m.get('shap_synergy_acc', float('nan')) for m in metrics_rows]
        
        plot_shapley_synergy(
            epochs, synergy_loss, synergy_acc,
            out_dir / "grok_shapley_synergy.png"
        )
    
    print(f"✓ Grokking time series plots saved to {out_dir}")
