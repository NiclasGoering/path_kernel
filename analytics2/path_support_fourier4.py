#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# === BOILERPLATE ===
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset
from src.models.mlp import MLPConfig, ReLUMLP

def _build_model(cfg: Dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    model_cfg = cfg.get("model", {})
    width = int(model_cfg.get("width", 256))
    mlp_cfg = MLPConfig(
        d_in=d_in, d_out=d_out, width=width, depth=3,
        bias=bool(model_cfg.get("bias", True)),
        init_scale=float(model_cfg.get("init_scale", 1.0)),
        init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
        alpha=float(model_cfg.get("alpha", 1.0)),
        use_bn=bool(model_cfg.get("use_bn", False)),
    )
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)
    model.eval()
    return model

def _load_checkpoint(model: ReLUMLP, ckpt_path: Path, device: torch.device) -> None:
    payload = torch.load(ckpt_path, map_location=device)
    state = payload.get("model_state", payload)
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)

# === FOURIER MATH ===

def _generate_fourier_targets(p: int, device: torch.device) -> torch.Tensor:
    """
    Generates all valid Fourier modes for Modulo P addition.
    Target: cos(k * (a+b)) and sin(k * (a+b))
    Shape: (P*P, 2 * (P-1)/2) -> (Num_Samples, Num_Freqs)
    """
    # Grid of all (a, b) pairs
    a = torch.arange(p, device=device).view(-1, 1).repeat(1, p).view(-1) # 0,0,0.., 1,1,1...
    b = torch.arange(p, device=device).repeat(p)                         # 0,1,2.., 0,1,2...
    sum_mod = (a + b) # (P*P) - No need to mod P inside cos/sin, mathematically equivalent
    
    # Frequencies k = 1 to (P-1)/2
    k_vals = torch.arange(1, (p // 2) + 1, device=device).float()
    
    # Arguments: 2 * pi * k * (a+b) / P
    theta = (2 * torch.pi / p) * sum_mod.unsqueeze(1) * k_vals.unsqueeze(0) # (P*P, Num_K)
    
    # Cos and Sin components
    cos_targets = torch.cos(theta)
    sin_targets = torch.sin(theta)
    
    # Concatenate: (P*P, P-1)
    targets = torch.cat([cos_targets, sin_targets], dim=1)
    
    # Normalize targets to unit length for correlation
    targets = targets / torch.norm(targets, dim=0, keepdim=True)
    return targets

def _compute_path_fourier_stats(model: ReLUMLP, p: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    1. Runs all P*P inputs.
    2. Gets activation of every path (i, j).
    3. Correlates path activation vector with Fourier Targets.
    Returns:
        max_corr: (W, W) -> Highest correlation this path has with ANY frequency.
        best_freq: (W, W) -> Which frequency index (0..P-2) gives that correlation.
        path_weight: (W, W) -> Magnitude of weights for this path.
    """
    # 1. Create full dataset batch
    inputs = torch.zeros((p*p, 2), dtype=torch.long, device=device)
    a = torch.arange(p, device=device).view(-1, 1).repeat(1, p).view(-1)
    b = torch.arange(p, device=device).repeat(p)
    
    # One-hot inputs
    x = torch.zeros((p*p, 2 * p), dtype=torch.float32, device=device)
    x.scatter_(1, a.unsqueeze(1), 1.0)
    x.scatter_(1, b.unsqueeze(1) + p, 1.0)
    
    # 2. Get Targets
    targets = _generate_fourier_targets(p, device) # (N_samples, N_freqs)
    
    # 3. Forward Pass (Batching to avoid OOM if P is large, though P=97 fits)
    # path_acts shape: (N_samples, W, W). For P=97, W=256 -> 9409 * 65536 * 4bytes ~ 2.5GB. Fits on GPU.
    with torch.no_grad():
        _, gates, _, _ = model.forward_with_aux(x)
        g1, g2 = gates[:2] # (N_samples, W)
        
        # Calculate Path Activations: g1[b, i] * g2[b, j]
        # Memory optimization: Do matrix mult directly against targets instead of storing huge tensor
        
        # We want Correlation(Path_ij, Freq_k) = sum_b (g1_bi * g2_bj * T_bk)
        # Reshape T: (B, K)
        # Reshape G1: (B, W, 1)
        # Reshape G2: (B, 1, W)
        
        # This is a massive outer product. Let's iterate over K (Frequencies) to save memory.
        num_freqs = targets.shape[1]
        width = g1.shape[1]
        
        max_corr = torch.zeros((width, width), device=device)
        best_freq = torch.zeros((width, width), device=device, dtype=torch.long)
        
        # Pre-normalize gates? Correlation requires mean subtraction usually.
        # But here we treat activations as vectors. Cosine similarity is effectively uncentered correlation.
        # Let's do cosine similarity.
        
        # To do cosine similarity, we need norm of path vectors.
        # Norm_ij = sqrt(sum_b (g1_bi * g2_bj)^2) = sqrt(sum_b (g1_bi * g2_bj)) since 0/1.
        # Actually acts are not binary if soft, but code uses ReLU so 0/x.
        # Let's just use dot product for now to see "Projection", or normalize.
        # Strict correlation is better.
        
        # Compute Path Norms efficiently
        # path_sq = (g1^2) (outer) (g2^2) -> sum over B
        path_norms_sq = (g1.pow(2).T @ g2.pow(2)) # (W, W)
        path_norms = torch.sqrt(path_norms_sq + 1e-8)
        
        for k in range(num_freqs):
            target_k = targets[:, k] # (B,)
            
            # Weighted Gates by Target
            # We want sum_b (g1_bi * g2_bj * t_bk)
            # = sum_b ( (g1_bi * t_bk) * g2_bj )
            # = (G1 * T).T @ G2
            
            g1_weighted = g1 * target_k.unsqueeze(1) # (B, W)
            dot_prod = g1_weighted.T @ g2 # (W, W)
            
            # Cosine Sim
            corr = (dot_prod / path_norms).abs() # Absolute correlation (phase doesn't matter for magnitude)
            
            # Update Max
            update_mask = corr > max_corr
            max_corr[update_mask] = corr[update_mask]
            best_freq[update_mask] = k
            
    # 4. Get Weights
    w1 = model.hidden[0].weight # (W, d_in)
    w2 = model.hidden[1].weight # (W, W) -> (j, i)
    # Path weight (i, j) = |w1_i| * |w2_ji| (approx global strength)
    w_path = torch.linalg.vector_norm(w1, dim=1).unsqueeze(1) * w2.t().abs()
            
    return max_corr.cpu().numpy(), best_freq.cpu().numpy(), w_path.detach().cpu().numpy()

# === PLOTTING ===

def _plot_fourier_lottery(output_dir: Path, corr_init: np.ndarray, w_final: np.ndarray):
    """
    X: Max Fourier Correlation at Init
    Y: Final Path Weight
    """
    x = corr_init.ravel()
    y = w_final.ravel()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Hexbin for density
    hb = ax.hexbin(x, y, gridsize=50, bins='log', cmap='plasma', mincnt=1)
    cb = fig.colorbar(hb, ax=ax, label='log10(Count)')
    
    # Correlation
    r = np.corrcoef(x, y)[0, 1]
    
    ax.set_xlabel("Init Fourier Correlation (How 'Wavy' is the path?)")
    ax.set_ylabel("Final Path Weight (Did it survive?)")
    ax.set_title(f"The Fourier Lottery Ticket Test\nCorr = {r:.4f}")
    
    fig.tight_layout()
    fig.savefig(output_dir / "plot_fourier_lottery.png", dpi=200)
    plt.close(fig)

def _plot_fourier_shift(output_dir: Path, corr_init: np.ndarray, corr_final: np.ndarray):
    """
    Histogram of correlations. 
    Does the network move from non-Fourier to Fourier?
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.hist(corr_init.ravel(), bins=100, alpha=0.5, label='Init', density=True, color='gray')
    ax.hist(corr_final.ravel(), bins=100, alpha=0.5, label='Final', density=True, color='green')
    
    ax.set_xlabel("Max Correlation with ANY Fourier Mode")
    ax.set_ylabel("Density")
    ax.set_title("Topological Phase Transition: Emergence of Waves")
    ax.legend()
    
    fig.tight_layout()
    fig.savefig(output_dir / "plot_fourier_shift.png", dpi=200)
    plt.close(fig)

def main():
    # === CONFIG ===
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/fourier_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load
    with open(config_path) as f: cfg = json.load(f)
    p = int(cfg['data']['p'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(cfg, p*2, p, device)
    
    # Init Analysis
    print("Analyzing Init...")
    _load_checkpoint(model, base_dir / "checkpoints/model_init.pt", device)
    corr_init, freq_init, w_init = _compute_path_fourier_stats(model, p, device)
    
    # Final Analysis
    print("Analyzing Final...")
    ckpt_final = sorted((base_dir / "analysis/checkpoints").glob("model_epoch_*.pt"), 
                        key=lambda p: int(p.stem.split("_")[-1]))[-1]
    _load_checkpoint(model, ckpt_final, device)
    corr_final, freq_final, w_final = _compute_path_fourier_stats(model, p, device)
    
    # Plotting
    print("Plotting Lottery Test...")
    _plot_fourier_lottery(output_dir, corr_init, w_final)
    
    print("Plotting Shift...")
    _plot_fourier_shift(output_dir, corr_init, corr_final)
    
    # Stats
    print(f"Mean Fourier Corr: Init={corr_init.mean():.4f}, Final={corr_final.mean():.4f}")
    
    # Check for "Super Seeds" (Top 1% of Fourier paths at init)
    thresh = np.percentile(corr_init, 99)
    super_seed_mask = corr_init > thresh
    avg_weight_seeds = w_final[super_seed_mask].mean()
    avg_weight_all = w_final.mean()
    print(f"Top 1% Fourier Seeds (Corr > {thresh:.3f}) Final Weight: {avg_weight_seeds:.4f}")
    print(f"Average Final Weight: {avg_weight_all:.4f}")
    print(f"Ratio: {avg_weight_seeds / avg_weight_all:.2f}x")
    
    print(f"Done. Saved to {output_dir}")

if __name__ == "__main__":
    main()