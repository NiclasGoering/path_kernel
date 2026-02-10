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

# === SPECTRAL ANALYSIS ===

def _compute_path_periodicity(model: ReLUMLP, p: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the Fourier Spectrum of the path activations.
    We look at how the path activates as we vary the input a = 0..P-1 (fixing b=0).
    """
    # Create inputs: (0,0), (1,0), (2,0), ... (P-1, 0)
    # This isolates the periodicity with respect to the first operand.
    inputs = torch.zeros((p, 2), dtype=torch.long, device=device)
    inputs[:, 0] = torch.arange(p, device=device)
    inputs[:, 1] = 0 # Fix second operand
    
    # One-hot encode manually since we aren't using the dataset class for this specific sweep
    x = torch.zeros((p, 2 * p), dtype=torch.float32, device=device)
    x.scatter_(1, inputs[:, 0:1], 1.0)
    x.scatter_(1, inputs[:, 1:2] + p, 1.0)
    
    with torch.no_grad():
        _, gates, _, _ = model.forward_with_aux(x)
        g1, g2 = gates[:2] # (P, W)
        
        # Path Activations: (P, W, W) -> (Input_idx, i, j)
        # We want to see if this signal is periodic over Input_idx
        path_acts = (g1[:, :, None] * g2[:, None, :]).float() # (P, W, W)
        
        # Reshape to (P, N_paths)
        path_acts_flat = path_acts.view(p, -1).T # (N_paths, P)
        
        # Compute FFT over the P dimension
        # rfft returns complex numbers
        fft_vals = torch.fft.rfft(path_acts_flat, dim=1) # (N_paths, P//2 + 1)
        
        # Power Spectrum
        power = fft_vals.abs() ** 2
        
        # Normalize: Divide by total power to get "Sparsity" (0 to 1)
        # If perfect sine wave, ratio is 1.0 at that freq.
        # If random noise, power is spread out.
        total_power = power.sum(dim=1, keepdim=True) + 1e-9
        max_power = power.max(dim=1).values
        
        # Metric: Fourier Sparsity = Max_Power / Total_Power
        sparsity = (max_power / total_power.squeeze()).cpu().numpy()
        
        # Metric: Dominant Frequency
        dominant_freq = power.argmax(dim=1).cpu().numpy()
        
    return sparsity, dominant_freq

def _plot_spectral_evidence(output_dir: Path, sparsity_init: np.ndarray, sparsity_final: np.ndarray):
    """
    Histogram of Fourier Sparsity.
    Hypothesis: 
      - Init: Low sparsity (TV static / random activations).
      - Final: High sparsity (Perfect sine waves).
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.hist(sparsity_init, bins=50, alpha=0.6, label='Init (Random)', density=True, color='gray')
    ax.hist(sparsity_final, bins=50, alpha=0.6, label='Final (Grokking)', density=True, color='green')
    
    ax.set_xlabel("Fourier Sparsity (Max Power / Total Power)")
    ax.set_ylabel("Density of Paths")
    ax.set_title("Proof of Mechanism: Emergence of Periodic Frequencies")
    ax.legend()
    
    # If hypothesis is true, Green should be piled up on the Right (1.0).
    fig.tight_layout()
    fig.savefig(output_dir / "plot_spectral_proof.png", dpi=200)
    plt.close(fig)

def main():
    # Update paths
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/spectral_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_path) as f: cfg = json.load(f)
    p = int(cfg['data']['p'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(cfg, p*2, p, device)
    
    # Init
    print("Analyzing Init...")
    _load_checkpoint(model, base_dir / "checkpoints/model_init.pt", device)
    sp_init, _ = _compute_path_periodicity(model, p, device)
    
    # Final
    print("Analyzing Final...")
    # Find latest
    ckpt_final = sorted((base_dir / "analysis/checkpoints").glob("model_epoch_*.pt"), 
                             key=lambda p: int(p.stem.split("_")[-1]))[-1]
    _load_checkpoint(model, ckpt_final, device)
    sp_final, _ = _compute_path_periodicity(model, p, device)
    
    _plot_spectral_evidence(output_dir, sp_init, sp_final)
    print(f"Done. Proof saved to {output_dir}")

if __name__ == "__main__":
    main()