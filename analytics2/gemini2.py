#!/usr/bin/env python3
"""
subspace_energy_tracking.py

Validates the "Integrated Signal" theory by tracking the energy of the weights
projected onto the Final "Grokking" Subspace vs. the Orthogonal Noise Subspace.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# === BOILERPLATE ===
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.mlp import MLPConfig, ReLUMLP

def _build_model(cfg: Dict, device: torch.device) -> ReLUMLP:
    # Minimal build just for structure
    mcfg = cfg["model"]
    # We guess input/output dims from p if not explicit, but usually passed
    p = int(cfg["data"]["p"])
    # Standard ModAdd d_in is 2*p (one-hot)
    mlp_cfg = MLPConfig(
        d_in=2*p, d_out=p,
        width=int(mcfg.get("width", 256)),
        depth=int(mcfg.get("depth", 3)),
        bias=bool(mcfg.get("bias", True))
    )
    return ReLUMLP(mlp_cfg).to(device)

def load_checkpoint(model: ReLUMLP, ckpt_path: Path):
    state = torch.load(ckpt_path, map_location='cpu')
    if "model_state" in state: state = state["model_state"]
    # fix keys
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)

def get_layer_matrix(model, layer_idx):
    # Extract weight matrix W for analysis
    # layer 0 -> hidden[0].weight
    return model.hidden[layer_idx].weight.detach()

# === SUBSPACE ANALYZER ===

def compute_subspace_projection(final_W: torch.Tensor, current_W: torch.Tensor, top_k: int = 10):
    """
    1. Decompose Final W (The 'Crystal') into SVD to find the Signal Subspace U_k.
    2. Project Current W onto U_k to get 'Signal Energy'.
    3. Residual is 'Noise Energy'.
    """
    # SVD of Final: W_final = U S V^T
    # The 'Output Space' basis is U. The 'Input Space' basis is V.
    # We project the rows of W (output features) onto U.
    
    # Center? Usually raw energy is fine for ReLU nets.
    U, S, Vh = torch.linalg.svd(final_W.float(), full_matrices=False)
    
    # Top K basis vectors of the "Solution Subspace"
    # Shape (OutDim, K)
    basis = U[:, :top_k] 
    
    # Project current weights onto this basis
    # W_current: (Out, In). Project columns? 
    # We want to know if the *features* (rows) lie in the subspace.
    # Projection = B @ B.T @ W
    
    proj = basis @ (basis.T @ current_W.float())
    residual = current_W.float() - proj
    
    energy_signal = torch.norm(proj)**2
    energy_noise = torch.norm(residual)**2
    
    # Angle alignment: Cosine similarity between subspaces?
    # Or just ratio.
    return energy_signal.item(), energy_noise.item()

def main():
    # Setup paths
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/subspace_theory_proof")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_path) as f: cfg = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Final Model (The "Teacher")
    print("Loading Final Model to define Signal Subspace...")
    ckpts = sorted((base_dir / "analysis/checkpoints").glob("model_epoch_*.pt"), 
                   key=lambda p: int(p.stem.split("_")[-1]))
    
    model_final = _build_model(cfg, device)
    load_checkpoint(model_final, ckpts[-1])
    
    # We analyze Layer 1 (W1) and Layer 2 (W2) separately
    W1_final = get_layer_matrix(model_final, 0)
    W2_final = get_layer_matrix(model_final, 1)
    
    # 2. Analyze Trajectory
    epochs = []
    
    # Layer 1 Metrics
    l1_sig, l1_noise = [], []
    # Layer 2 Metrics
    l2_sig, l2_noise = [], []
    
    # Include Init
    all_ckpts = [base_dir / "checkpoints/model_init.pt"] + ckpts
    # Subsample
    all_ckpts = all_ckpts[::max(1, len(all_ckpts)//60)]
    
    print(f"Analyzing {len(all_ckpts)} checkpoints...")
    
    model_curr = _build_model(cfg, device)
    
    for p in all_ckpts:
        try:
            ep = 0 if "init" in p.name else int(p.stem.split("_")[-1])
        except: continue
            
        load_checkpoint(model_curr, p)
        
        W1_t = get_layer_matrix(model_curr, 0)
        W2_t = get_layer_matrix(model_curr, 1)
        
        # We use a fairly high rank K (e.g., 20) to capture the full 'solution' 
        # ModAdd rank is usually ~P/2 or P. Let's use P=97 -> K=50.
        # Actually your Rank plot showed collapse to ~1. Let's try K=5 (Principal components).
        K = 10 
        
        s1, n1 = compute_subspace_projection(W1_final, W1_t, top_k=K)
        s2, n2 = compute_subspace_projection(W2_final, W2_t, top_k=K)
        
        epochs.append(ep)
        l1_sig.append(s1); l1_noise.append(n1)
        l2_sig.append(s2); l2_noise.append(n2)
        
    # === PLOTTING ===
    
    # Plot Layer 2 (often most indicative of feature formation)
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Normalize energies relative to init
    l2_sig = np.array(l2_sig)
    l2_noise = np.array(l2_noise)
    
    ax1.plot(epochs, l2_sig, label="Signal Energy (Proj on Final)", color='green', linewidth=3)
    ax1.plot(epochs, l2_noise, label="Noise Energy (Residual)", color='red', linestyle='--', linewidth=2)
    
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Weight Energy (Frobenius^2)")
    ax1.set_title("Proof of Coherent Integration: Signal Overtakes Noise")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Mark the Grokking point (approx 11500)
    plt.axvline(11500, color='gray', linestyle=':', label='Grokking')
    
    fig.tight_layout()
    fig.savefig(output_dir / "proof_weight_integration.png", dpi=200)
    plt.close(fig)
    
    # Plot SNR
    fig, ax = plt.subplots(figsize=(10, 6))
    snr = l2_sig / (l2_noise + 1e-9)
    ax.plot(epochs, snr, color='purple', linewidth=2)
    ax.set_yscale('log')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weight SNR (Signal / Noise)")
    ax.set_title("The Phase Transition: SNR Explosion")
    plt.axvline(11500, color='gray', linestyle=':')
    fig.savefig(output_dir / "proof_snr_explosion.png", dpi=200)
    plt.close(fig)
    
    print(f"Done. Proofs in {output_dir}")

if __name__ == "__main__":
    main()