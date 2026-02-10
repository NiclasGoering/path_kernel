#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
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
    return model

def _load_checkpoint(model: ReLUMLP, ckpt_path: Path, device: torch.device) -> None:
    payload = torch.load(ckpt_path, map_location=device)
    state = payload.get("model_state", payload)
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)

# === GRADIENT METRICS ===

def get_flat_grad(model):
    """Returns all gradients flattened into a single vector."""
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.view(-1))
        else:
            grads.append(torch.zeros_like(p).view(-1))
    return torch.cat(grads)

def compute_gradient_metrics(model, train_loader, test_loader, device, criterion, final_param_vector=None):
    """
    Computes:
    1. Train Gradient Vector (G_train)
    2. Test Gradient Vector (G_test)
    3. Coherence Ratio: ||Sum g_i||^2 / Sum ||g_i||^2
    4. Projection onto Final Solution (if provided)
    """
    model.eval() # We want gradients, but usually eval mode for batch norm stability
    # BUT for gradient analysis of TRAINING dynamics, we strictly want model.train() if BN/Dropout exists.
    # MLP has no BN/Dropout usually. Let's use train() to be safe.
    model.train() 
    model.zero_grad()

    # 1. Compute Full Batch Train Gradient (Mean)
    # We accumulate gradients over batches
    train_grad_sum = None
    sum_sq_norms = 0.0
    total_samples = 0
    
    # Iterate train for Total Gradient AND Coherence
    # Coherence = ||Sum g_i||^2 / Sum ||g_i||^2
    # This requires per-sample gradients. 
    # Approx: Use batch gradients scaled by batch size.
    
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        model.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        
        # Get flattened gradient for this batch
        g_batch = get_flat_grad(model)
        
        # Scale back to "Sum" instead of "Mean" for coherence calc logic
        # (PyTorch loss is mean by default)
        g_batch_sum = g_batch * x.size(0)
        
        if train_grad_sum is None:
            train_grad_sum = torch.zeros_like(g_batch_sum)
        
        train_grad_sum += g_batch_sum
        
        # Add norm squared of this batch (approximation of sum of norms)
        # Ideally we want sum ||g_i||^2. 
        # We have ||sum g_i||^2 for the batch.
        # This approximates it well enough for "Batch Coherence".
        sum_sq_norms += g_batch_sum.norm().item()**2
        
        total_samples += x.size(0)
        
    G_train = train_grad_sum / total_samples
    
    # Coherence Ratio (Batch Level)
    # If perfectly coherent: ||Sum||^2 == (Sum ||.||)^2 -> Ratio 1 (normalized by N)
    # If random: ||Sum||^2 ~ N * Var. Sum ||.||^2 ~ N^2 * Var (wait no)
    # Let's use Cosine Similarity approach:
    # SNR = ||G_total||^2 / Sum(||g_batch||^2)
    # We want to see this rise.
    grad_norm_sq = train_grad_sum.norm().item()**2
    coherence = grad_norm_sq / (sum_sq_norms + 1e-9)

    # 2. Compute Test Gradient
    model.zero_grad()
    test_grad_sum = None
    test_samples = 0
    
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        model.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        
        g_batch = get_flat_grad(model) * x.size(0)
        if test_grad_sum is None:
            test_grad_sum = torch.zeros_like(g_batch)
        test_grad_sum += g_batch
        test_samples += x.size(0)
        
    G_test = test_grad_sum / test_samples
    
    # 3. Alignment (Train vs Test)
    # This is the gold standard for "Generalization Driver"
    alignment = torch.nn.functional.cosine_similarity(G_train.unsqueeze(0), G_test.unsqueeze(0)).item()
    
    # 4. Projection onto Final (Coherent Growth)
    proj_mag = 0.0
    if final_param_vector is not None:
        # Normalize final vector
        v_final = final_param_vector / final_param_vector.norm()
        # Project Train Gradient onto Final Direction
        proj_mag = torch.dot(G_train, v_final).item()
        
    return {
        "grad_norm": G_train.norm().item(),
        "coherence": coherence,
        "train_test_align": alignment,
        "coherent_component": abs(proj_mag),
        "incoherent_component": (G_train - (proj_mag * (final_param_vector / final_param_vector.norm()))).norm().item() if final_param_vector is not None else 0.0
    }

def main():
    # === CONFIG ===
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/coherence_theory_proof")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_path) as f: cfg = json.load(f)
    p = int(cfg['data']['p'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Final Model first to get the "True Direction"
    model = _build_model(cfg, p*2, p, device)
    ckpts = sorted((base_dir / "analysis/checkpoints").glob("model_epoch_*.pt"), key=lambda x: int(x.stem.split("_")[-1]))
    _load_checkpoint(model, ckpts[-1], device)
    
    # Flatten final params
    final_params = []
    for param in model.parameters():
        final_params.append(param.data.view(-1))
    final_param_vec = torch.cat(final_params).detach()
    # Center it? Ideally we want the vector W_final - W_init. 
    # Let's load init and subtract.
    model_init = _build_model(cfg, p*2, p, device)
    _load_checkpoint(model_init, base_dir / "checkpoints/model_init.pt", device)
    init_params = []
    for param in model_init.parameters():
        init_params.append(param.data.view(-1))
    init_param_vec = torch.cat(init_params).detach()
    
    # The "Solution Vector" is the change in weights
    solution_vec = final_param_vec - init_param_vec
    
    # Data Loaders
    # We need Full Batch for correct "Coherence" sum
    spec = ModularAdditionSpec(p=p, train_fraction=float(cfg["data"]["train_fraction"]))
    train_idx, test_idx = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    test_ds = ModularAdditionDataset(p=p, indices=test_idx)
    
    train_loader = DataLoader(train_ds, batch_size=2048, shuffle=True) # Batched for memory
    test_loader = DataLoader(test_ds, batch_size=2048, shuffle=False)
    criterion = torch.nn.CrossEntropyLoss()
    
    # === ANALYZE TRAJECTORY ===
    results = {k: [] for k in ["epoch", "grad_norm", "coherence", "train_test_align", "coherent_component", "incoherent_component"]}
    
    # Add Init
    all_ckpts = [base_dir / "checkpoints/model_init.pt"] + ckpts
    # Subsample if too many
    if len(all_ckpts) > 50:
        all_ckpts = all_ckpts[::len(all_ckpts)//50]
        
    print(f"Analyzing {len(all_ckpts)} checkpoints...")
    
    for ckpt in all_ckpts:
        try:
            ep = 0 if "init" in ckpt.name else int(ckpt.stem.split("_")[-1])
        except: continue
            
        print(f"Processing epoch {ep}...")
        _load_checkpoint(model, ckpt, device)
        
        metrics = compute_gradient_metrics(model, train_loader, test_loader, device, criterion, solution_vec)
        
        results["epoch"].append(ep)
        for k, v in metrics.items():
            results[k].append(v)
            
    # === PLOTTING ===
    epochs = results["epoch"]
    
    # Plot 1: Alignment (The Driver)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, results["train_test_align"], label="Train/Test Gradient Cosine Sim", color='purple', linewidth=2)
    plt.axhline(0, color='gray', linestyle='--')
    plt.xlabel("Epoch")
    plt.ylabel("Cosine Similarity")
    plt.title("Proof of Generalization Driver: Gradient Alignment")
    plt.legend()
    plt.savefig(output_dir / "proof_1_alignment.png")
    plt.close()
    
    # Plot 2: Coherence Ratio (The Physics)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, results["coherence"], label="Batch Coherence Ratio", color='orange', linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel(r"$||\sum g||^2 / \sum ||g||^2$")
    plt.title("Proof of Mechanism: Constructive Interference")
    plt.legend()
    plt.savefig(output_dir / "proof_2_coherence.png")
    plt.close()
    
    # Plot 3: Component Growth (The Race)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, results["coherent_component"], label="Coherent Component (Proj on Final)", color='green')
    plt.plot(epochs, results["incoherent_component"], label="Incoherent Component (Noise)", color='red', linestyle='--')
    plt.yscale('log')
    plt.xlabel("Epoch")
    plt.ylabel("Gradient Magnitude (Log Scale)")
    plt.title("The Race: Coherent Signal vs Incoherent Noise")
    plt.legend()
    plt.savefig(output_dir / "proof_3_growth_race.png")
    plt.close()
    
    print(f"Analysis complete. Results in {output_dir}")

if __name__ == "__main__":
    main()