#!/usr/bin/env python3
"""
phase_space_barrier.py

Tests the "Noise Barrier" theory by plotting the training trajectory in the 
(Weight Norm, KTA) phase space.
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP

def _build_model(cfg: Dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    model_cfg = cfg.get("model", {})
    width = int(model_cfg.get("width", 256))
    mlp_cfg = MLPConfig(
        d_in=d_in, d_out=d_out, width=width, depth=3,
        bias=bool(model_cfg.get("bias", True))
    )
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)
    return model

def load_checkpoint(model: ReLUMLP, ckpt_path: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location=device)
    if "model_state" in state: state = state["model_state"]
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)

def compute_metrics(model, loader, device, num_classes):
    model.eval()
    
    # 1. Weight Norm (The "Cost" of the current solution)
    # We sum the norms of all weight matrices
    total_norm = 0.0
    for p in model.parameters():
        total_norm += p.norm().item()**2
    total_norm = np.sqrt(total_norm)
    
    # 2. KTA (The "Alignment" of the solution)
    # Re-using the efficient KTA code from before
    MAX_N = 2000
    g1_list, g2_list, y_list = [], [], []
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            _, gates, _, _ = model.forward_with_aux(x)
            g1, g2 = gates[:2]
            g1_list.append(g1.cpu()); g2_list.append(g2.cpu()); y_list.append(y.cpu())
            total += x.size(0)
            if total >= MAX_N: break
            
    g1 = torch.cat(g1_list)[:MAX_N].to(device).float()
    g2 = torch.cat(g2_list)[:MAX_N].to(device).float()
    y = torch.cat(y_list)[:MAX_N].to(device)
    
    g1 = torch.nn.functional.normalize(g1, dim=1)
    g2 = torch.nn.functional.normalize(g2, dim=1)
    K_G = (g1 @ g1.T) * (g2 @ g2.T)
    
    y_oh = torch.nn.functional.one_hot(y, num_classes).float()
    K_Y = y_oh @ y_oh.T
    
    kta = (torch.sum(K_G * K_Y) / (torch.norm(K_G) * torch.norm(K_Y) + 1e-9)).item()
    
    return total_norm, kta

def main():
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/phase_space_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_path) as f: cfg = json.load(f)
    p = int(cfg['data']['p'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    spec = ModularAdditionSpec(p=p, train_fraction=float(cfg["data"]["train_fraction"]))
    train_idx, _ = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    loader = DataLoader(train_ds, batch_size=2048, shuffle=True)
    
    model = _build_model(cfg, train_ds.d_in, p, device)
    
    ckpts = sorted((base_dir / "analysis/checkpoints").glob("model_epoch_*.pt"), 
                   key=lambda x: int(x.stem.split("_")[-1]))
    # Dense sampling early, sparse late
    all_ckpts = [base_dir / "checkpoints/model_init.pt"] + ckpts
    
    epochs, norms, ktas = [], [], []
    
    print("Mapping Phase Space Trajectory...")
    for ckpt in all_ckpts:
        try:
            ep = 0 if "init" in ckpt.name else int(ckpt.stem.split("_")[-1])
        except: continue
        
        # Subsample: every 5th early, every 20th late
        if ep > 2000 and ep % 500 != 0: continue
        if ep <= 2000 and ep % 100 != 0 and ep != 0: continue

        load_checkpoint(model, ckpt, device)
        norm, kta = compute_metrics(model, loader, device, p)
        
        epochs.append(ep)
        norms.append(norm)
        ktas.append(kta)
        print(f"Ep {ep}: Norm={norm:.2f}, KTA={kta:.4f}")

    # === PLOTTING ===
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Color by epoch
    sc = ax.scatter(norms, ktas, c=epochs, cmap='viridis', s=50, zorder=2)
    ax.plot(norms, ktas, color='gray', alpha=0.5, zorder=1)
    
    # Mark Start and End
    ax.text(norms[0], ktas[0], "START", fontsize=12, fontweight='bold')
    ax.text(norms[-1], ktas[-1], "END", fontsize=12, fontweight='bold')
    
    # Mark Grokking Point (approx 11500)
    # Find index closest to 11500
    grok_idx = np.argmin(np.abs(np.array(epochs) - 11500))
    ax.scatter([norms[grok_idx]], [ktas[grok_idx]], color='red', s=100, marker='*', label="Grokking Event", zorder=3)
    
    ax.set_xlabel("Network Weight Norm ||W||")
    ax.set_ylabel("Kernel-Target Alignment (KTA)")
    ax.set_title("The Noise Barrier: Phase Space Trajectory")
    plt.colorbar(sc, label="Epoch")
    plt.legend()
    
    plt.savefig(output_dir / "phase_space_trajectory.png")
    plt.close()
    
    print(f"Results saved to {output_dir}")

if __name__ == "__main__":
    main()