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
    # We need gradients, so train mode initially
    model.train() 
    return model

def _load_checkpoint(model: ReLUMLP, ckpt_path: Path, device: torch.device) -> None:
    payload = torch.load(ckpt_path, map_location=device)
    state = payload.get("model_state", payload)
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)

# === METRICS ===

def _compute_neuron_selectivity(model: ReLUMLP, loader: DataLoader, num_classes: int, device: torch.device) -> torch.Tensor:
    """
    Computes Mutual Information (MI) between each neuron's activation and the class label.
    High MI = The neuron is a "Lucky Detector".
    Returns: (Layer1_MI, Layer2_MI) vectors.
    """
    model.eval()
    
    # Accumulate counts: (Layer, Neuron, Class)
    w = model.cfg.width
    counts_l1 = torch.zeros((w, num_classes), device=device)
    counts_l2 = torch.zeros((w, num_classes), device=device)
    class_counts = torch.zeros(num_classes, device=device)
    total_samples = 0
    
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            _, gates, _, _ = model.forward_with_aux(x)
            g1, g2 = gates[:2] # (B, W)
            
            # One-hot y for aggregation
            y_onehot = torch.nn.functional.one_hot(y, num_classes).float() # (B, C)
            
            # Matmul to aggregate: (W, B) @ (B, C) -> (W, C)
            counts_l1 += g1.T @ y_onehot
            counts_l2 += g2.T @ y_onehot
            class_counts += y_onehot.sum(dim=0)
            total_samples += x.size(0)
            
    # Convert to probabilities
    # P(Neuron=1 | Class=c)
    p_n_given_c_l1 = counts_l1 / class_counts.unsqueeze(0).clamp(min=1)
    p_n_given_c_l2 = counts_l2 / class_counts.unsqueeze(0).clamp(min=1)
    
    # P(Class=c)
    p_c = class_counts / total_samples
    
    # P(Neuron=1) (Marginal)
    p_n_l1 = counts_l1.sum(dim=1) / total_samples
    p_n_l2 = counts_l2.sum(dim=1) / total_samples
    
    # Mutual Information: I(N; C) = sum_c P(c) * [ P(n|c) log(P(n|c)/P(n)) + P(~n|c) log(P(~n|c)/P(~n)) ]
    # We implement binary MI for each neuron
    def binary_entropy(p):
        return -p * torch.log2(p + 1e-8) - (1-p) * torch.log2(1-p + 1e-8)
        
    def conditional_entropy(p_cond, p_c_vec):
        # p_cond is (N, C)
        # H(N|C) = sum_c p(c) * H(N|c)
        h_cond = binary_entropy(p_cond) # (N, C)
        return (h_cond * p_c_vec.unsqueeze(0)).sum(dim=1) # (N,)
        
    h_n_l1 = binary_entropy(p_n_l1)
    h_n_c_l1 = conditional_entropy(p_n_given_c_l1, p_c)
    mi_l1 = h_n_l1 - h_n_c_l1
    
    h_n_l2 = binary_entropy(p_n_l2)
    h_n_c_l2 = conditional_entropy(p_n_given_c_l2, p_c)
    mi_l2 = h_n_l2 - h_n_c_l2
    
    return torch.cat([mi_l1, mi_l2]).cpu().numpy()

def _compute_initial_gradients(model: ReLUMLP, dataset: ModularAdditionDataset, device: torch.device) -> np.ndarray:
    """
    Computes the gradient magnitude for each neuron at Initialization.
    We run one full pass of backprop (summed over dataset) to see "Total Driving Force".
    """
    model.train()
    model.zero_grad()
    
    # Full batch for deterministic gradient
    loader = DataLoader(dataset, batch_size=4096, shuffle=False)
    criterion = torch.nn.CrossEntropyLoss()
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        
    # Aggregate gradients per neuron
    # Neuron j in Layer 1 connects W1[j, :] (Input) and W2[:, j] (Output)
    # We define "Neuron Gradient" as the norm of gradients on its weights.
    
    with torch.no_grad():
        w1_grad = model.hidden[0].weight.grad # (W, In)
        w2_grad = model.hidden[1].weight.grad # (W, W) - Pytorch (Out, In). So Layer 1 output is dim 1.
        w3_grad = model.hidden[2].weight.grad # (W, W)
        
        # Layer 1 Neurons
        # Input grads: row norms of W1.grad
        l1_in_g = w1_grad.norm(dim=1)
        # Output grads: col norms of W2.grad (columns correspond to L1 neurons)
        l1_out_g = w2_grad.norm(dim=0)
        grad_l1 = l1_in_g + l1_out_g # Combine
        
        # Layer 2 Neurons
        # Input grads: row norms of W2.grad
        l2_in_g = w2_grad.norm(dim=1)
        # Output grads: col norms of W3.grad
        l2_out_g = w3_grad.norm(dim=0)
        grad_l2 = l2_in_g + l2_out_g
        
    return torch.cat([grad_l1, grad_l2]).cpu().numpy()

def _compute_final_survival(model: ReLUMLP) -> np.ndarray:
    """
    Metric: Norm of weights connected to the neuron.
    """
    with torch.no_grad():
        w1 = model.hidden[0].weight
        w2 = model.hidden[1].weight
        w3 = model.hidden[2].weight
        
        # Layer 1
        l1_in = w1.norm(dim=1)
        l1_out = w2.norm(dim=0)
        surv_l1 = l1_in * l1_out # Product is better proxy for "path capacity"
        
        # Layer 2
        l2_in = w2.norm(dim=1)
        l2_out = w3.norm(dim=0)
        surv_l2 = l2_in * l2_out
        
    return torch.cat([surv_l1, surv_l2]).cpu().numpy()

# === PLOTTING ===

def _plot_causal_chain(output_dir: Path, selectivity: np.ndarray, gradients: np.ndarray, survival: np.ndarray):
    """
    Three correlations to verify the theory:
    1. Selectivity -> Gradient (Structure drives Update)
    2. Gradient -> Survival (Update drives Final State)
    3. Selectivity -> Survival (The Lottery Ticket)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Structure -> Gradient
    ax = axes[0]
    ax.hexbin(selectivity, gradients, gridsize=40, bins='log', cmap='viridis')
    corr1 = np.corrcoef(selectivity, gradients)[0, 1]
    ax.set_title(f"A. Alignment drives Update?\nCorr={corr1:.4f}")
    ax.set_xlabel("Init Neuron Selectivity (MI)")
    ax.set_ylabel("Init Gradient Magnitude")
    
    # 2. Gradient -> Survival
    ax = axes[1]
    ax.hexbin(gradients, survival, gridsize=40, bins='log', cmap='plasma')
    corr2 = np.corrcoef(gradients, survival)[0, 1]
    ax.set_title(f"B. Early Update drives Survival?\nCorr={corr2:.4f}")
    ax.set_xlabel("Init Gradient Magnitude")
    ax.set_ylabel("Final Weight Norm")
    
    # 3. Structure -> Survival (End to End)
    ax = axes[2]
    ax.hexbin(selectivity, survival, gridsize=40, bins='log', cmap='inferno')
    corr3 = np.corrcoef(selectivity, survival)[0, 1]
    ax.set_title(f"C. The Neuron Lottery Ticket\nCorr={corr3:.4f}")
    ax.set_xlabel("Init Neuron Selectivity (MI)")
    ax.set_ylabel("Final Weight Norm")
    
    fig.tight_layout()
    fig.savefig(output_dir / "plot_neuron_lottery_causal_chain.png", dpi=200)
    plt.close(fig)

def main():
    # === CONFIG ===
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    config_path = base_dir / "config.resolved.json"
    output_dir = Path("/home/goring/path_kernel/neuron_lottery_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_path) as f: cfg = json.load(f)
    p = int(cfg['data']['p'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Data
    #from src.data.modular_addition import _build_full_modadd_dataset
    # Quick re-impl for safety
    indices = torch.arange(p * p, dtype=torch.long)
    dataset = ModularAdditionDataset(p=p, indices=indices)
    #indices = torch.arange(p * p, dtype=torch.long)
    
    loader = DataLoader(dataset, batch_size=4096, shuffle=False)
    
    # === ANALYZE INIT ===
    print("Analyzing Initialization...")
    model_init = _build_model(cfg, p*2, p, device)
    _load_checkpoint(model_init, base_dir / "checkpoints/model_init.pt", device)
    
    # 1. Structure
    selectivity = _compute_neuron_selectivity(model_init, loader, p, device)
    
    # 2. Mechanism (Gradients)
    gradients = _compute_initial_gradients(model_init, dataset, device)
    
    # === ANALYZE FINAL ===
    print("Analyzing Final Model...")
    model_final = _build_model(cfg, p*2, p, device)
    ckpt_final = sorted((base_dir / "analysis/checkpoints").glob("model_epoch_*.pt"), 
                        key=lambda p: int(p.stem.split("_")[-1]))[-1]
    _load_checkpoint(model_final, ckpt_final, device)
    
    # 3. Outcome
    survival = _compute_final_survival(model_final)
    
    # === PLOT ===
    _plot_causal_chain(output_dir, selectivity, gradients, survival)
    print(f"Done. Results in {output_dir}")

if __name__ == "__main__":
    main()