#!/usr/bin/env python3
"""
Example usage of the new memorization vs generalization metrics.

This script demonstrates how to use the three new metrics:
1. Leverage-based memorization scores
2. Effective dimension / degrees of freedom
3. Dirichlet energy (label smoothness)
"""

import torch
import numpy as np
from pathlib import Path

# Add src to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from metrics.memorization import (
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


def create_dummy_model_and_data():
    """Create a simple MLP and some dummy data for demonstration."""
    from models.mlp import MLPConfig, ReLUMLP

    # Create a simple 2-layer MLP
    config = MLPConfig(
        d_in=10,
        d_out=5,
        width=32,
        depth=2,
        bias=True,
        init_scale=1.0,
        init_mode="kaiming_normal",
        alpha=1.0,
        use_bn=False,
    )

    model = ReLUMLP(config)

    # Create dummy data
    N = 200
    d_in = 10
    num_classes = 5

    X = torch.randn(N, d_in)
    y = torch.randint(0, num_classes, (N,))

    return model, X, y


def main():
    print("=== Memorization vs Generalization Metrics Example ===\n")

    # Create model and data
    model, X, y = create_dummy_model_and_data()
    print(f"Model: {model.cfg.depth} layers, width {model.cfg.width}")
    print(f"Data: {X.shape[0]} samples, {X.shape[1]} features, {len(torch.unique(y))} classes\n")

    # Compute comprehensive memorization analysis
    results = compute_memorization_metrics(
        model, X, y,
        lambda_range=[1e-4, 1e-3, 1e-2, 1e-1, 1e0],
        classification=True,
        kernel_type='topological',  # Can also try 'path' or 'input'
        kNN=20,  # Use kNN sparsification for Dirichlet energy
    )

    print("\n=== Results Summary ===")
    print(".4f")
    print(".4f")
    print(".4f")
    print(".4f")
    print(".4f")
    print(".4f")

    print("\n=== Effective Dimension Sweep ===")
    for lam, d_eff in results['d_eff_sweep'].items():
        print(".2e")

    print("\n=== Dirichlet Energy ===")
    print(".6f")
    print(".6f")

    print("\n=== Manual Usage Example ===")

    # Manual computation for gate kernel
    gates = compute_gates(model, X)
    K_gate = compute_Ktilde_top(gates)

    # Compute leverage scores
    hat_result = compute_hat_and_leverage(K_gate, lambda_reg=1e-2, use_approximate=(X.shape[0] > 1000))
    lev_summary = compute_leverage_summary(hat_result['leverage'])

    print(f"Manual gate kernel leverage mean: {lev_summary['mean']:.4f}")
    print(f"Manual gate kernel d_eff: {hat_result['d_eff']:.2f}")

    # Dirichlet energy (using topological kernel for guaranteed nonnegativity)
    K_topo = compute_Ktilde_top(gates)  # Always use topological for Dirichlet
    dirichlet = compute_dirichlet_energy(K_topo, y, classification=True, kNN=20)
    print(f"Manual topological kernel Dirichlet E_norm: {dirichlet['E_norm']:.6f}")

    # Example with path kernel (may have negative values - not suitable for Dirichlet)
    K_path = compute_Ktilde_path(X, gates)
    print(f"Path kernel range: [{K_path.min().item():.3f}, {K_path.max().item():.3f}] (may be negative)")
    # For Dirichlet on path kernel, you would need to clamp: compute_dirichlet_energy(K_path.clamp(min=0), y, ...)

    print("\n=== Usage in Training Loop ===")
    print("""
# In your training script, add to metrics computation:

from metrics.memorization import compute_gates, compute_Ktilde_top, compute_hat_and_leverage, compute_dirichlet_energy

# Inside metrics epoch:
gates_combined = compute_gates(model, torch.cat([X_train, X_test], dim=0))
K_gate = compute_Ktilde_top(gates_combined)
y_combined = torch.cat([y_train, y_test], dim=0)

# Leverage scores
hat_result = compute_hat_and_leverage(K_gate, lambda_reg=1e-2)
row['mem_lev_gate_mean'] = hat_result['leverage'].mean().item()
row['mem_d_eff_gate'] = hat_result['d_eff']

# Dirichlet energy
dirichlet = compute_dirichlet_energy(K_gate, y_combined, classification=True, kNN=50)
row['dirichlet_gate_E_norm'] = dirichlet['E_norm']
""")


if __name__ == "__main__":
    main()
