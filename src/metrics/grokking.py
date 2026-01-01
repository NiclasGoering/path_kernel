"""
Grokking-specific metrics for analyzing the transition from memorization to generalization.

Implements:
1. Topological Information Ratio (τ) - gate vs full path kernel alignment
2. Shapley-style swap/ablation decomposition - weight vs gate contributions
3. Gate Pattern Kernel analysis - gate similarity kernel vs weight-induced NTK
4. Gate Readout Score - probe accuracy predicting labels from gate patterns
5. Swap Sensitivity Index - E_G, E_W (essentiality metrics)
6. Gate Separation - Hamming-based class separation metrics

Engineering Notes:
- Gates are cast to float32 to avoid dtype issues
- Two swap modes: 'linear_extension' (z*g) and 'relu_consistent' (relu(z)*g)
- Three BN modes: 'bn_from_weights', 'bn_from_gates', 'bn_recalibrate'
- Raw Shapley values exposed (no clamping); interaction term computed explicitly
- Dead gates (all-zero) handled gracefully
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Tuple, Optional, Any
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mlp import ReLUMLP, MLPConfig
from src.metrics.kta import kernel_target_alignment


# =============================================================================
# Configuration Enums
# =============================================================================

class SwapMode(Enum):
    """How to apply fixed gates during swap experiments."""
    LINEAR_EXTENSION = "linear_extension"  # h = pre * g (can pass negative values)
    RELU_CONSISTENT = "relu_consistent"    # h = relu(pre) * g (ReLU semantics preserved)


class BNMode(Enum):
    """How to handle BatchNorm during swap experiments."""
    BN_FROM_WEIGHTS = "bn_from_weights"   # BN comes from weight-provider checkpoint
    BN_FROM_GATES = "bn_from_gates"       # BN comes from gate-provider checkpoint
    BN_RECALIBRATE = "bn_recalibrate"     # Recalibrate BN stats for each hybrid


# =============================================================================
# 1. Topological Information Ratio (τ)
# =============================================================================

@torch.no_grad()
def compute_topological_info_ratio(
    K_gate: torch.Tensor,
    K_path: torch.Tensor,
    y: torch.Tensor,
    eps: float = 1e-12,
    use_abs: bool = True,
) -> Dict[str, float]:
    """
    Compute the Topological Information Ratio τ.
    
    τ(t) = |KTA(K_G, Y)| / |KTA(K_path, Y)|   (if use_abs=True)
    τ(t) = KTA(K_G, Y) / KTA(K_path, Y)       (if use_abs=False)
    
    Interpretation:
    - τ << 1: Memorization phase. Network relies on input kernel (curve fitting).
    - τ → 1: Grokking phase. Discrete circuit captures task structure.
    
    Note: KTA can be negative, so we use abs() by default for stable phase detection.
    The raw signed values are also returned for diagnostics.
    
    Args:
        K_gate: (N, N) gate-only kernel matrix (normalized)
        K_path: (N, N) full path kernel matrix (normalized)
        y: (N,) integer labels
        eps: Small constant for numerical stability
        use_abs: If True, use absolute values for τ computation (more stable)
    
    Returns:
        Dict with 'tau', 'tau_abs', 'tau_kta_gate', 'tau_kta_path'
    """
    kta_gate = kernel_target_alignment(K_gate, y)
    kta_path = kernel_target_alignment(K_path, y)
    
    # Signed τ (can be negative/unstable near zero)
    if abs(kta_path) < eps:
        tau_signed = float('nan')
    else:
        tau_signed = kta_gate / kta_path
    
    # Absolute τ (more stable for phase detection)
    abs_kta_gate = abs(kta_gate)
    abs_kta_path = abs(kta_path)
    if abs_kta_path < eps:
        tau_abs = float('nan')
    else:
        tau_abs = abs_kta_gate / abs_kta_path
    
    # Return the abs version as default "tau" for stability
    tau = tau_abs if use_abs else tau_signed
    
    return {
        "tau": tau,
        "tau_signed": tau_signed,
        "tau_abs": tau_abs,
        "tau_kta_gate": kta_gate,
        "tau_kta_path": kta_path,
    }


# =============================================================================
# 2. Shapley-style Swap/Ablation Decomposition
# =============================================================================

@dataclass
class SwapState:
    """Stores model state for swap experiments."""
    weights: List[torch.Tensor]  # List of weight tensors (cloned)
    biases: List[Optional[torch.Tensor]]  # List of bias tensors (cloned, or None)
    out_weight: torch.Tensor
    out_bias: torch.Tensor
    # For BN if present
    bn_running_mean: List[Optional[torch.Tensor]] = field(default_factory=list)
    bn_running_var: List[Optional[torch.Tensor]] = field(default_factory=list)
    bn_weight: List[Optional[torch.Tensor]] = field(default_factory=list)
    bn_bias: List[Optional[torch.Tensor]] = field(default_factory=list)


def capture_model_state(model: ReLUMLP) -> SwapState:
    """Capture current model weights/biases for later swapping."""
    weights = []
    biases = []
    for lin in model.hidden:
        weights.append(lin.weight.detach().clone())
        biases.append(lin.bias.detach().clone() if lin.bias is not None else None)
    
    out_weight = model.out.weight.detach().clone()
    out_bias = model.out.bias.detach().clone()
    
    # Handle BatchNorm if present
    bn_running_mean = []
    bn_running_var = []
    bn_weight = []
    bn_bias = []
    
    if model.bn is not None:
        for bn in model.bn:
            if bn is not None:
                bn_running_mean.append(bn.running_mean.detach().clone())
                bn_running_var.append(bn.running_var.detach().clone())
                bn_weight.append(bn.weight.detach().clone() if bn.weight is not None else None)
                bn_bias.append(bn.bias.detach().clone() if bn.bias is not None else None)
            else:
                bn_running_mean.append(None)
                bn_running_var.append(None)
                bn_weight.append(None)
                bn_bias.append(None)
    
    return SwapState(
        weights=weights,
        biases=biases,
        out_weight=out_weight,
        out_bias=out_bias,
        bn_running_mean=bn_running_mean,
        bn_running_var=bn_running_var,
        bn_weight=bn_weight,
        bn_bias=bn_bias,
    )


def apply_state_to_model(
    model: ReLUMLP, 
    state: SwapState,
    apply_bn: bool = True,
) -> None:
    """Apply a captured state to the model (in-place)."""
    for i, lin in enumerate(model.hidden):
        lin.weight.data.copy_(state.weights[i])
        if lin.bias is not None and state.biases[i] is not None:
            lin.bias.data.copy_(state.biases[i])
    
    model.out.weight.data.copy_(state.out_weight)
    model.out.bias.data.copy_(state.out_bias)
    
    if apply_bn and model.bn is not None and state.bn_running_mean:
        for i, bn in enumerate(model.bn):
            if bn is not None and i < len(state.bn_running_mean) and state.bn_running_mean[i] is not None:
                bn.running_mean.data.copy_(state.bn_running_mean[i])
                bn.running_var.data.copy_(state.bn_running_var[i])
                if bn.weight is not None and state.bn_weight[i] is not None:
                    bn.weight.data.copy_(state.bn_weight[i])
                if bn.bias is not None and state.bn_bias[i] is not None:
                    bn.bias.data.copy_(state.bn_bias[i])


def apply_bn_state_only(model: ReLUMLP, state: SwapState) -> None:
    """Apply only BN params from a state to the model."""
    if model.bn is not None and state.bn_running_mean:
        for i, bn in enumerate(model.bn):
            if bn is not None and i < len(state.bn_running_mean) and state.bn_running_mean[i] is not None:
                bn.running_mean.data.copy_(state.bn_running_mean[i])
                bn.running_var.data.copy_(state.bn_running_var[i])
                if bn.weight is not None and state.bn_weight[i] is not None:
                    bn.weight.data.copy_(state.bn_weight[i])
                if bn.bias is not None and state.bn_bias[i] is not None:
                    bn.bias.data.copy_(state.bn_bias[i])


def recalibrate_bn_stats(
    model: ReLUMLP,
    X_calib: torch.Tensor,
    batch_size: int = 256,
) -> None:
    """
    Recalibrate BatchNorm running stats by doing forward passes in train mode.
    
    This is useful when swapping weights/gates creates inconsistent BN statistics.
    """
    if model.bn is None:
        return
    
    # Reset running stats
    for bn in model.bn:
        if bn is not None:
            bn.reset_running_stats()
    
    # Do forward passes in train mode to accumulate stats
    model.train()
    with torch.no_grad():
        N = X_calib.shape[0]
        for i in range(0, N, batch_size):
            batch = X_calib[i:i+batch_size]
            _ = model(batch)
    
    model.eval()


@torch.no_grad()
def forward_with_fixed_gates(
    model: ReLUMLP,
    x: torch.Tensor,
    fixed_gates: List[torch.Tensor],
    swap_mode: SwapMode = SwapMode.LINEAR_EXTENSION,
) -> torch.Tensor:
    """
    Forward pass using current weights but with gates fixed from another state.
    
    Two modes available:
    - LINEAR_EXTENSION: h = pre * g. This evaluates the linear map associated with
      that gating region. Can produce negative activations if pre < 0 and g = 1.
    - RELU_CONSISTENT: h = relu(pre) * g. Preserves ReLU semantics by zeroing
      negative preactivations before applying the gate mask.
    
    Args:
        model: The ReLU MLP model
        x: Input tensor (batch, d_in)
        fixed_gates: List of gate tensors, one per hidden layer (batch, width)
        swap_mode: Which swap semantics to use
    
    Returns:
        logits: (batch, d_out)
    """
    h = x
    for i, lin in enumerate(model.hidden):
        pre = lin(h)
        if model.bn is not None:
            pre = model.bn[i](pre)
        
        # Cast gates to float32 to avoid dtype issues
        g = fixed_gates[i].to(dtype=torch.float32, device=pre.device)
        
        if swap_mode == SwapMode.RELU_CONSISTENT:
            # Apply ReLU first, then mask with gates
            h = F.relu(pre) * g
        else:  # LINEAR_EXTENSION
            # Directly multiply pre-activation by gates
            h = pre * g
    
    logits = model.out(h) * float(model.cfg.alpha)
    return logits


@torch.no_grad()
def compute_shapley_decomposition(
    model: ReLUMLP,
    init_state: SwapState,
    X_eval: torch.Tensor,
    y_eval: torch.Tensor,
    device: torch.device,
    swap_mode: SwapMode = SwapMode.LINEAR_EXTENSION,
    bn_mode: BNMode = BNMode.BN_FROM_WEIGHTS,
    X_calib: Optional[torch.Tensor] = None,
    clip_logits: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute Shapley-style decomposition of weight vs gate contributions.
    
    Evaluates 4 hybrids:
    - L_00 = L(W_0, G_0) - initial weights and gates
    - L_t0 = L(W_t, G_0) - trained weights, initial gates
    - L_0t = L(W_0, G_t) - initial weights, trained gates
    - L_tt = L(W_t, G_t) - trained weights and gates
    
    Then computes Shapley values:
    - φ_W = 0.5 * [(L_00 - L_t0) + (L_0t - L_tt)]
    - φ_G = 0.5 * [(L_00 - L_0t) + (L_t0 - L_tt)]
    
    Also computes interaction term:
    - I = L_00 - L_t0 - L_0t + L_tt
    
    Large |I| indicates strong weight-gate interaction (decomposition not clean).
    
    Args:
        model: Current trained model (represents W_t, G_t)
        init_state: Initial model state (represents W_0, G_0)
        X_eval: Evaluation inputs
        y_eval: Evaluation labels
        device: Device for computation
        swap_mode: LINEAR_EXTENSION or RELU_CONSISTENT
        bn_mode: How to handle BN during swaps
        X_calib: Calibration data for BN recalibration (required if bn_mode=BN_RECALIBRATE)
        clip_logits: If set, clip logit magnitudes to this value for stability
    
    Returns:
        Dict with Shapley values, gate shares (raw and absolute), and interaction term
    """
    model.eval()
    X_eval = X_eval.to(device)
    y_eval = y_eval.to(device)
    if X_calib is not None:
        X_calib = X_calib.to(device)
    
    # Capture current (trained) state
    curr_state = capture_model_state(model)
    
    def compute_loss_acc(logits: torch.Tensor) -> Tuple[float, float]:
        """Compute loss and accuracy from logits."""
        if clip_logits is not None:
            logits = torch.clamp(logits, -clip_logits, clip_logits)
        loss = F.cross_entropy(logits, y_eval).item()
        acc = (logits.argmax(dim=1) == y_eval).float().mean().item()
        return loss, acc
    
    # Get gates from init model (under init BN if applicable)
    apply_state_to_model(model, init_state)
    _, gates_init, _, _ = model.forward_with_aux(X_eval)
    gates_init = [g.to(torch.float32) for g in gates_init]  # Cast to float32
    
    # Get gates from current model (under current BN)
    apply_state_to_model(model, curr_state)
    _, gates_curr, _, _ = model.forward_with_aux(X_eval)
    gates_curr = [g.to(torch.float32) for g in gates_curr]  # Cast to float32
    
    # === L_tt: Full trained model (W_t, G_t) ===
    logits_tt = model(X_eval)
    L_tt, acc_tt = compute_loss_acc(logits_tt)
    
    # === L_t0: Trained weights (W_t), initial gates (G_0) ===
    # BN handling: weights from curr, so BN from curr (default)
    if bn_mode == BNMode.BN_FROM_GATES:
        apply_bn_state_only(model, init_state)
    elif bn_mode == BNMode.BN_RECALIBRATE and X_calib is not None:
        recalibrate_bn_stats(model, X_calib)
    logits_t0 = forward_with_fixed_gates(model, X_eval, gates_init, swap_mode)
    L_t0, acc_t0 = compute_loss_acc(logits_t0)
    # Restore BN if changed
    if bn_mode != BNMode.BN_FROM_WEIGHTS:
        apply_bn_state_only(model, curr_state)
    
    # === L_0t: Initial weights (W_0), trained gates (G_t) ===
    apply_state_to_model(model, init_state, apply_bn=(bn_mode == BNMode.BN_FROM_WEIGHTS))
    if bn_mode == BNMode.BN_FROM_GATES:
        apply_bn_state_only(model, curr_state)  # BN from gate provider (curr)
    elif bn_mode == BNMode.BN_RECALIBRATE and X_calib is not None:
        recalibrate_bn_stats(model, X_calib)
    logits_0t = forward_with_fixed_gates(model, X_eval, gates_curr, swap_mode)
    L_0t, acc_0t = compute_loss_acc(logits_0t)
    
    # === L_00: Initial weights (W_0), initial gates (G_0) ===
    apply_state_to_model(model, init_state)  # Full init state including BN
    logits_00 = model(X_eval)
    L_00, acc_00 = compute_loss_acc(logits_00)
    
    # Restore current state
    apply_state_to_model(model, curr_state)
    
    # === Shapley values (contributions to loss reduction) ===
    phi_W = 0.5 * ((L_00 - L_t0) + (L_0t - L_tt))
    phi_G = 0.5 * ((L_00 - L_0t) + (L_t0 - L_tt))
    
    # Total improvement
    total_improvement = L_00 - L_tt
    
    # Interaction term (measures non-additivity)
    # Large |I| means weights and gates are strongly coupled
    interaction = L_00 - L_t0 - L_0t + L_tt
    
    # Synergy = V({W,G}) - V({W}) - V({G}) where V(S) = L_00 - L_S
    # = (L_00 - L_tt) - (L_00 - L_t0) - (L_00 - L_0t)
    # = -L_tt + L_t0 + L_0t - L_00 = -interaction
    # Positive synergy = "weights only help with the right gates" (super-additive)
    # Negative synergy = "weights and gates interfere" (sub-additive)
    synergy = -interaction
    
    # === Gate share: raw (can be outside [0,1]) ===
    eps = 1e-12
    if abs(phi_W + phi_G) < eps:
        s_G_raw = 0.5  # No improvement, equal share
    else:
        s_G_raw = phi_G / (phi_G + phi_W)
    
    # Absolute share (always in [0,1])
    if abs(abs(phi_W) + abs(phi_G)) < eps:
        s_G_abs = 0.5
    else:
        s_G_abs = abs(phi_G) / (abs(phi_G) + abs(phi_W))
    
    # === Accuracy-based Shapley ===
    phi_W_acc = 0.5 * ((acc_t0 - acc_00) + (acc_tt - acc_0t))
    phi_G_acc = 0.5 * ((acc_0t - acc_00) + (acc_tt - acc_t0))
    interaction_acc = acc_tt - acc_t0 - acc_0t + acc_00
    
    # Synergy (accuracy): V(S) = acc_S - acc_00 (higher is better for accuracy)
    # synergy = V({W,G}) - V({W}) - V({G})
    # = (acc_tt - acc_00) - (acc_t0 - acc_00) - (acc_0t - acc_00)
    # = acc_tt - acc_t0 - acc_0t + acc_00 = interaction_acc
    synergy_acc = interaction_acc  # For accuracy, synergy = interaction (not negative)
    
    if abs(phi_W_acc + phi_G_acc) < eps:
        s_G_acc_raw = 0.5
    else:
        s_G_acc_raw = phi_G_acc / (phi_G_acc + phi_W_acc)
    
    if abs(abs(phi_W_acc) + abs(phi_G_acc)) < eps:
        s_G_acc_abs = 0.5
    else:
        s_G_acc_abs = abs(phi_G_acc) / (abs(phi_G_acc) + abs(phi_W_acc))
    
    return {
        # Raw losses/accuracies for the 4 configurations
        "shap_L_00": L_00,
        "shap_L_t0": L_t0,
        "shap_L_0t": L_0t,
        "shap_L_tt": L_tt,
        "shap_acc_00": acc_00,
        "shap_acc_t0": acc_t0,
        "shap_acc_0t": acc_0t,
        "shap_acc_tt": acc_tt,
        # Shapley values (loss-based)
        "shap_phi_W": phi_W,
        "shap_phi_G": phi_G,
        "shap_total_improvement": total_improvement,
        "shap_interaction": interaction,
        "shap_synergy": synergy,  # = -interaction; positive = super-additive
        "shap_gate_share": s_G_raw,      # Raw (can be outside [0,1])
        "shap_gate_share_abs": s_G_abs,  # Absolute (always [0,1])
        # Shapley values (accuracy-based)
        "shap_phi_W_acc": phi_W_acc,
        "shap_phi_G_acc": phi_G_acc,
        "shap_interaction_acc": interaction_acc,
        "shap_synergy_acc": synergy_acc,  # = interaction for acc; positive = super-additive
        "shap_gate_share_acc": s_G_acc_raw,      # Raw
        "shap_gate_share_acc_abs": s_G_acc_abs,  # Absolute
    }


@torch.no_grad()
def compute_swap_sensitivity_index(
    acc_tt: float,
    acc_t0: float,
    acc_0t: float,
    acc_00: float,
) -> Dict[str, float]:
    """
    Compute Swap Sensitivity Index: how essential are gates vs weights.
    
    - E_G(t) = Acc(W_t, G_t) - Acc(W_t, G_0): How much do trained gates help?
    - E_W(t) = Acc(W_t, G_t) - Acc(W_0, G_t): How much do trained weights help?
    
    If grokking = "routing/circuit becomes essential", E_G should jump at grokking.
    
    Args:
        acc_tt: Accuracy with trained weights and gates
        acc_t0: Accuracy with trained weights, init gates
        acc_0t: Accuracy with init weights, trained gates
        acc_00: Accuracy with init weights and gates
    
    Returns:
        Dict with essentiality metrics
    """
    E_G = acc_tt - acc_t0  # Gate essentiality: how much trained gates add to trained weights
    E_W = acc_tt - acc_0t  # Weight essentiality: how much trained weights add to trained gates
    
    # Relative essentiality (normalized)
    total_E = abs(E_G) + abs(E_W)
    if total_E < 1e-12:
        relative_E_G = 0.5
    else:
        relative_E_G = abs(E_G) / total_E
    
    return {
        "swap_E_G": E_G,
        "swap_E_W": E_W,
        "swap_relative_E_G": relative_E_G,
    }


@torch.no_grad()
def compute_swap_matrix(
    model: ReLUMLP,
    checkpoint_states: List[Tuple[int, SwapState]],
    X_eval: torch.Tensor,
    y_eval: torch.Tensor,
    device: torch.device,
    swap_mode: SwapMode = SwapMode.LINEAR_EXTENSION,
    bn_mode: BNMode = BNMode.BN_FROM_WEIGHTS,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """
    Compute the swap matrix A[i,j] = acc(W_ti, G_tj) for all checkpoint pairs.
    
    This visualization shows where the "function lives":
    - If late gates generalize with early weights → info migrated to gates
    - If late weights don't help with early gates → weights are not the key
    
    Args:
        model: The model (will be temporarily modified)
        checkpoint_states: List of (epoch, SwapState) tuples
        X_eval: Evaluation inputs
        y_eval: Evaluation labels
        device: Device for computation
        swap_mode: LINEAR_EXTENSION or RELU_CONSISTENT
        bn_mode: How to handle BN during swaps
    
    Returns:
        acc_matrix: (n_checkpoints, n_checkpoints) accuracy matrix
        loss_matrix: (n_checkpoints, n_checkpoints) loss matrix
        epochs: List of epoch numbers
    """
    model.eval()
    X_eval = X_eval.to(device)
    y_eval = y_eval.to(device)
    
    n = len(checkpoint_states)
    acc_matrix = torch.zeros((n, n), dtype=torch.float32)
    loss_matrix = torch.zeros((n, n), dtype=torch.float32)
    epochs = [ep for ep, _ in checkpoint_states]
    
    # Pre-compute all gates for each checkpoint
    all_gates = []
    curr_state = capture_model_state(model)
    
    for _, state in checkpoint_states:
        apply_state_to_model(model, state)
        _, gates, _, _ = model.forward_with_aux(X_eval)
        # Cast to float32
        all_gates.append([g.to(torch.float32).clone() for g in gates])
    
    # Compute swap matrix
    for i, (_, state_i) in enumerate(checkpoint_states):
        # Apply weights from checkpoint i
        apply_state_to_model(model, state_i, apply_bn=(bn_mode == BNMode.BN_FROM_WEIGHTS))
        
        for j, (_, state_j) in enumerate(checkpoint_states):
            gates_j = all_gates[j]
            
            # Handle BN mode
            if bn_mode == BNMode.BN_FROM_GATES:
                apply_bn_state_only(model, state_j)
            
            # Use weights from i, gates from j
            logits = forward_with_fixed_gates(model, X_eval, gates_j, swap_mode)
            loss = F.cross_entropy(logits, y_eval).item()
            acc = (logits.argmax(dim=1) == y_eval).float().mean().item()
            
            loss_matrix[i, j] = loss
            acc_matrix[i, j] = acc
    
    # Restore model
    apply_state_to_model(model, curr_state)
    
    return acc_matrix, loss_matrix, epochs


# =============================================================================
# 3. Gate Readout Score
# =============================================================================

@torch.no_grad()
def compute_gate_readout_score(
    model: ReLUMLP,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    device: torch.device,
    regularization: float = 1.0,
    max_samples: int = 1024,
) -> Dict[str, float]:
    """
    Compute Gate Readout Score: how much label info is in the gates.
    
    Trains a simple ridge regression probe to predict labels from gate vectors.
    High probe accuracy = labels are linearly decodable from gating structure.
    
    This directly measures "labels are in gates" without assumptions about
    kernel similarity structure.
    
    Args:
        model: The ReLU MLP model
        X_train: Training inputs for probe
        y_train: Training labels for probe
        X_test: Test inputs for probe evaluation
        y_test: Test labels for probe evaluation
        device: Device for computation
        regularization: Ridge regularization (lambda)
        max_samples: Maximum samples for probe training
    
    Returns:
        Dict with probe accuracy and loss
    """
    model.eval()
    
    # Subsample if needed
    N_train = X_train.shape[0]
    if N_train > max_samples:
        idx = torch.randperm(N_train)[:max_samples]
        X_train = X_train[idx]
        y_train = y_train[idx]
        N_train = max_samples
    
    N_test = X_test.shape[0]
    if N_test > max_samples:
        idx = torch.randperm(N_test)[:max_samples]
        X_test = X_test[idx]
        y_test = y_test[idx]
        N_test = max_samples
    
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)
    
    # Get gate patterns
    _, gates_train, _, _ = model.forward_with_aux(X_train)
    _, gates_test, _, _ = model.forward_with_aux(X_test)
    
    # Flatten gates: (N, total_gates)
    # Use model dtype instead of forcing float32
    model_dtype = next(model.parameters()).dtype
    G_train = torch.cat([g.to(dtype=model_dtype).flatten(start_dim=1) for g in gates_train], dim=1)
    G_test = torch.cat([g.to(dtype=model_dtype).flatten(start_dim=1) for g in gates_test], dim=1)
    
    # Handle dead gates (all-zero rows)
    row_norm_train = G_train.norm(dim=1)
    row_norm_test = G_test.norm(dim=1)
    keep_train = row_norm_train > 1e-8
    keep_test = row_norm_test > 1e-8
    
    if keep_train.sum() < 10 or keep_test.sum() < 5:
        # Too many dead gates, return nan
        return {
            "gate_readout_acc": float('nan'),
            "gate_readout_train_acc": float('nan'),
            "gate_probe_frac_active": keep_train.float().mean().item(),
        }
    
    G_train = G_train[keep_train]
    y_train_active = y_train[keep_train]
    G_test = G_test[keep_test]
    y_test_active = y_test[keep_test]
    
    # Create one-hot labels
    n_classes = int(y_train.max().item()) + 1
    # Use G_train's dtype to ensure consistency (don't force float32)
    gate_dtype = G_train.dtype
    Y_train = F.one_hot(y_train_active, n_classes).to(dtype=gate_dtype)  # (N, C)
    
    # Ridge regression: W = (G^T G + λI)^{-1} G^T Y
    M = G_train.shape[1]  # Number of gate features
    G_TG = G_train.T @ G_train  # (M, M)
    # Ensure reg_matrix has the same dtype as G_train
    reg_matrix = (regularization * torch.eye(M, device=device, dtype=gate_dtype)).to(dtype=gate_dtype)
    
    try:
        # Solve (G^T G + λI) W = G^T Y
        # Ensure G_TY has the same dtype
        G_TY = (G_train.T @ Y_train).to(dtype=gate_dtype)  # (M, C)
        W = torch.linalg.solve(G_TG + reg_matrix, G_TY)  # (M, C)
    except Exception:
        # Fallback to pseudo-inverse if solve fails
        W = torch.linalg.lstsq(G_TG + reg_matrix, G_TY).solution
    
    # Predictions
    pred_train = (G_train @ W).argmax(dim=1)
    pred_test = (G_test @ W).argmax(dim=1)
    
    train_acc = (pred_train == y_train_active).float().mean().item()
    test_acc = (pred_test == y_test_active).float().mean().item()
    
    return {
        "gate_readout_acc": test_acc,
        "gate_readout_train_acc": train_acc,
        "gate_probe_frac_active": keep_train.float().mean().item(),
    }


# =============================================================================
# 4. Gate Separation / Routing Structure
# =============================================================================

@torch.no_grad()
def compute_gate_separation(
    model: ReLUMLP,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    max_samples: int = 512,
    n_neighbors: int = 5,
) -> Dict[str, float]:
    """
    Compute gate separation metrics: do labels correspond to distinct gate regions?
    
    Two metrics:
    1. Hamming Gap: E[d_H(g_i, g_j) | y_i ≠ y_j] - E[d_H(g_i, g_j) | y_i = y_j]
       Positive gap = different classes have different gate patterns.
    
    2. Gate NN Accuracy: For each test point, find nearest neighbor in gate space,
       predict its label. High accuracy = gates cluster by class.
    
    Args:
        model: The ReLU MLP model
        X: Input tensor
        y: Labels
        device: Device for computation
        max_samples: Maximum samples for computation
        n_neighbors: Number of neighbors for NN accuracy
    
    Returns:
        Dict with separation metrics
    """
    model.eval()
    
    N = X.shape[0]
    if N > max_samples:
        idx = torch.randperm(N)[:max_samples]
        X = X[idx]
        y = y[idx]
        N = max_samples
    
    X = X.to(device)
    y = y.to(device)
    
    # Get gate patterns
    _, gates, _, _ = model.forward_with_aux(X)
    
    # Flatten and cast to float32
    G = torch.cat([g.to(torch.float32).flatten(start_dim=1) for g in gates], dim=1)  # (N, M)
    
    # Handle dead gates
    row_norm = G.norm(dim=1)
    keep = row_norm > 1e-8
    if keep.sum() < 10:
        return {
            "gate_hamming_gap": float('nan'),
            "gate_nn_acc": float('nan'),
            "gate_within_class_hamming": float('nan'),
            "gate_between_class_hamming": float('nan'),
        }
    
    G = G[keep]
    y = y[keep]
    N = G.shape[0]
    
    # Binarize gates for Hamming distance
    G_binary = (G > 0.5).float()
    
    # Compute pairwise Hamming distances (normalized by vector length)
    M = G_binary.shape[1]
    # d_H(i,j) = sum(g_i != g_j) / M
    # Using: d_H = (1 - 2*g_i*g_j + g_i + g_j) summed / M for binary
    # Simpler: XOR count
    
    # For efficiency, compute squared L2 which equals Hamming for binary vectors
    # ||g_i - g_j||^2 = sum((g_i - g_j)^2) = Hamming(g_i, g_j) for binary
    G_sq = (G_binary ** 2).sum(dim=1)  # (N,)
    hamming_matrix = G_sq.unsqueeze(0) + G_sq.unsqueeze(1) - 2 * G_binary @ G_binary.T
    hamming_matrix = hamming_matrix / M  # Normalize to [0,1]
    
    # Create same-class and different-class masks
    same_class = (y.unsqueeze(0) == y.unsqueeze(1))  # (N, N)
    diff_class = ~same_class
    
    # Exclude diagonal
    diag_mask = torch.eye(N, device=device, dtype=torch.bool)
    same_class = same_class & ~diag_mask
    diff_class = diff_class & ~diag_mask
    
    # Compute mean Hamming distances
    if same_class.sum() > 0:
        within_class_hamming = hamming_matrix[same_class].mean().item()
    else:
        within_class_hamming = float('nan')
    
    if diff_class.sum() > 0:
        between_class_hamming = hamming_matrix[diff_class].mean().item()
    else:
        between_class_hamming = float('nan')
    
    # Hamming gap
    if not (torch.isnan(torch.tensor(within_class_hamming)) or 
            torch.isnan(torch.tensor(between_class_hamming))):
        hamming_gap = between_class_hamming - within_class_hamming
    else:
        hamming_gap = float('nan')
    
    # Gate NN accuracy (leave-one-out style)
    # For each point, find k nearest neighbors and vote
    nn_correct = 0
    nn_total = 0
    
    for i in range(N):
        # Distances to all other points
        dists = hamming_matrix[i].clone()
        dists[i] = float('inf')  # Exclude self
        
        # Find k nearest neighbors
        k = min(n_neighbors, N - 1)
        _, nn_idx = torch.topk(dists, k, largest=False)
        nn_labels = y[nn_idx]
        
        # Majority vote
        pred_label = nn_labels.mode().values.item()
        if pred_label == y[i].item():
            nn_correct += 1
        nn_total += 1
    
    gate_nn_acc = nn_correct / max(nn_total, 1)
    
    return {
        "gate_hamming_gap": hamming_gap,
        "gate_nn_acc": gate_nn_acc,
        "gate_within_class_hamming": within_class_hamming,
        "gate_between_class_hamming": between_class_hamming,
    }


# =============================================================================
# 5. Gate Pattern Kernel Analysis
# =============================================================================

def compute_gate_pattern_kernel_analysis(
    model: ReLUMLP,
    X_probe: torch.Tensor,
    y_probe: torch.Tensor,
    device: torch.device,
    max_samples: int = 128,
    compute_weight_ntk: bool = True,
    include_bn_in_weights: bool = True,
) -> Dict[str, float]:
    """
    Compute gate pattern kernel analysis.
    
    This computes:
    - K_G: Gate pattern similarity kernel (G @ G^T, normalized)
    - K_W: Weight-induced NTK (J_W @ J_W^T, normalized) [optional, expensive]
    
    NOTE: K_G is NOT a Jacobian-based kernel. It measures gate pattern similarity:
    "Do inputs i and j activate similar pathways?"
    
    K_W is the true weight NTK: sensitivity of output to weight perturbations.
    
    Args:
        model: The ReLU MLP model
        X_probe: Probe inputs (will subsample if too large)
        y_probe: Probe labels
        device: Device for computation
        max_samples: Maximum samples for computation
        compute_weight_ntk: Whether to compute K_W (expensive, requires gradients)
        include_bn_in_weights: If True, include BN affine params in weight NTK
    
    Returns:
        Dict with gate pattern kernel and optional weight NTK statistics
    """
    model.eval()
    
    # Subsample if needed
    N = X_probe.shape[0]
    if N > max_samples:
        idx = torch.randperm(N)[:max_samples]
        X_probe = X_probe[idx]
        y_probe = y_probe[idx]
        N = max_samples
    
    X_probe = X_probe.to(device)
    y_probe = y_probe.to(device)
    
    results = {}
    
    # === Gate Pattern Kernel (K_G) ===
    with torch.no_grad():
        _, gates_base, _, _ = model.forward_with_aux(X_probe)
        
        # Flatten gates across layers: (N, total_gates)
        # Cast to float32 to avoid dtype issues
        gate_flat = torch.cat([g.to(torch.float32).flatten(start_dim=1) for g in gates_base], dim=1)
        
        # Handle dead gates (all-zero rows)
        row_norm = gate_flat.norm(dim=1)
        has_activity = row_norm > 1e-8
        
        if has_activity.sum() < 3:
            results["gate_pattern_kta"] = float('nan')
            results["gate_pattern_fro"] = float('nan')
        else:
            # Filter to active samples
            gate_active = gate_flat[has_activity]
            y_active = y_probe[has_activity]
            
            # K_G = G @ G^T (gate pattern similarity)
            K_G_pattern = gate_active @ gate_active.T
            
            # Normalize for KTA
            diag_G = torch.diag(K_G_pattern)
            diag_G = torch.clamp(diag_G, min=1e-12)
            denom_G = torch.sqrt(diag_G).unsqueeze(1) * torch.sqrt(diag_G).unsqueeze(0)
            K_G_norm = K_G_pattern / torch.clamp(denom_G, min=1e-12)
            
            # KTA for gate pattern kernel
            kta_G = kernel_target_alignment(K_G_norm, y_active)
            K_G_fro = torch.sqrt((K_G_pattern ** 2).sum()).item()
            
            results["gate_pattern_kta"] = kta_G
            results["gate_pattern_fro"] = K_G_fro
    
    kta_G = results.get("gate_pattern_kta", float('nan'))
    
    # === Weight NTK (K_W) === [Optional, expensive]
    if compute_weight_ntk:
        # Save original requires_grad state
        orig_requires_grad = [p.requires_grad for p in model.parameters()]
        
        try:
            # Enable gradients for Jacobian computation
            for p in model.parameters():
                p.requires_grad_(True)
            
            # Get weight parameters
            weight_params = []
            for lin in model.hidden:
                weight_params.append(lin.weight)
                if lin.bias is not None:
                    weight_params.append(lin.bias)
            weight_params.append(model.out.weight)
            weight_params.append(model.out.bias)
            
            # Include BN params if requested
            if include_bn_in_weights and model.bn is not None:
                for bn in model.bn:
                    if bn is not None:
                        if bn.weight is not None:
                            weight_params.append(bn.weight)
                        if bn.bias is not None:
                            weight_params.append(bn.bias)
            
            d_out = model.cfg.d_out
            n_weight_params = sum(p.numel() for p in weight_params)
            
            # Compute J_W: (N, d_out, n_weight_params)
            J_W_flat = torch.zeros((N, d_out, n_weight_params), device=device)
            
            for i in range(N):
                x_i = X_probe[i:i+1]
                logits = model(x_i)  # (1, d_out)
                
                for c in range(d_out):
                    model.zero_grad()
                    logits[0, c].backward(retain_graph=(c < d_out - 1))
                    
                    # Collect gradients
                    grad_flat = []
                    for p in weight_params:
                        if p.grad is not None:
                            grad_flat.append(p.grad.flatten().clone())
                        else:
                            grad_flat.append(torch.zeros(p.numel(), device=device))
                    
                    J_W_flat[i, c, :] = torch.cat(grad_flat)
            
            # K_W = J_W @ J_W^T (aggregate across output dimensions)
            J_W_combined = J_W_flat.reshape(N, -1)
            K_W = J_W_combined @ J_W_combined.T
            
            # Normalize for KTA
            diag_W = torch.diag(K_W)
            diag_W = torch.clamp(diag_W, min=1e-12)
            denom_W = torch.sqrt(diag_W).unsqueeze(1) * torch.sqrt(diag_W).unsqueeze(0)
            K_W_norm = K_W / torch.clamp(denom_W, min=1e-12)
            
            kta_W = kernel_target_alignment(K_W_norm.detach(), y_probe)
            K_W_fro = torch.sqrt((K_W ** 2).sum()).item()
            
            results["weight_ntk_kta"] = kta_W
            results["weight_ntk_fro"] = K_W_fro
            
            # Compute share metrics
            signal_W = abs(kta_W)
            signal_G = abs(kta_G) if not (isinstance(kta_G, float) and kta_G != kta_G) else 0
            
            if signal_W + signal_G < 1e-12:
                gate_share = 0.5
            else:
                gate_share = signal_G / (signal_W + signal_G)
            
            results["gate_pattern_share"] = gate_share
            K_G_fro_val = results.get("gate_pattern_fro", 1.0)
            results["fro_ratio"] = K_G_fro_val / max(K_W_fro, 1e-12)
            
        finally:
            # CRITICAL: Restore original requires_grad state
            for p, r in zip(model.parameters(), orig_requires_grad):
                p.requires_grad_(r)
    
    # Legacy key names for backwards compatibility
    results["jac_kta_W"] = results.get("weight_ntk_kta", float('nan'))
    results["jac_kta_G"] = results.get("gate_pattern_kta", float('nan'))
    results["jac_gate_share_kernel"] = results.get("gate_pattern_share", float('nan'))
    results["jac_K_W_fro"] = results.get("weight_ntk_fro", float('nan'))
    results["jac_K_G_fro"] = results.get("gate_pattern_fro", float('nan'))
    results["jac_fro_ratio"] = results.get("fro_ratio", float('nan'))
    
    return results


# Legacy alias for backwards compatibility
def compute_jacobian_decomposition(
    model: ReLUMLP,
    X_probe: torch.Tensor,
    y_probe: torch.Tensor,
    device: torch.device,
    max_samples: int = 128,
) -> Dict[str, float]:
    """
    DEPRECATED: Use compute_gate_pattern_kernel_analysis instead.
    
    This is kept for backwards compatibility. Note that K_G is gate pattern
    similarity, NOT a true Jacobian-based kernel.
    """
    return compute_gate_pattern_kernel_analysis(
        model, X_probe, y_probe, device,
        max_samples=max_samples,
        compute_weight_ntk=True,
    )


# =============================================================================
# Convenience: All Grokking Metrics
# =============================================================================

def compute_all_grokking_metrics(
    model: ReLUMLP,
    init_state: Optional[SwapState],
    K_gate: torch.Tensor,
    K_path: torch.Tensor,
    X_probe_train: torch.Tensor,
    y_probe_train: torch.Tensor,
    X_probe_test: torch.Tensor,
    y_probe_test: torch.Tensor,
    device: torch.device,
    compute_jacobian: bool = False,
    jacobian_max_samples: int = 64,
    compute_gate_readout: bool = True,
    compute_gate_separation: bool = True,
    swap_mode: SwapMode = SwapMode.LINEAR_EXTENSION,
    bn_mode: BNMode = BNMode.BN_FROM_WEIGHTS,
) -> Dict[str, float]:
    """
    Compute all grokking-related metrics in one call.
    
    NOTE: This function is NOT decorated with @torch.no_grad() because
    the Jacobian/NTK computation requires gradients.
    
    Args:
        model: Current trained model
        init_state: Initial model state (None to skip Shapley)
        K_gate: Gate-only kernel matrix
        K_path: Full path kernel matrix  
        X_probe_train: Training probe inputs
        y_probe_train: Training probe labels
        X_probe_test: Test probe inputs
        y_probe_test: Test probe labels
        device: Device for computation
        compute_jacobian: Whether to compute gate pattern kernel analysis
        jacobian_max_samples: Max samples for analysis (memory intensive)
        compute_gate_readout: Whether to compute gate readout score
        compute_gate_separation: Whether to compute gate separation metrics
        swap_mode: LINEAR_EXTENSION or RELU_CONSISTENT
        bn_mode: How to handle BN during swaps
    
    Returns:
        Dict with all grokking metrics
    """
    results = {}
    
    # Combine labels for τ (use test labels for evaluation)
    y_combined = torch.cat([y_probe_train, y_probe_test], dim=0)
    
    # 1. Topological Information Ratio (uses no_grad internally)
    tau_metrics = compute_topological_info_ratio(K_gate, K_path, y_combined)
    results.update(tau_metrics)
    
    # 2. Shapley decomposition (uses no_grad internally)
    if init_state is not None:
        shap_metrics = compute_shapley_decomposition(
            model, init_state, X_probe_train, y_probe_train, device,
            swap_mode=swap_mode, bn_mode=bn_mode,
        )
        results.update(shap_metrics)
        
        # Also compute swap sensitivity index
        swap_sens = compute_swap_sensitivity_index(
            shap_metrics["shap_acc_tt"],
            shap_metrics["shap_acc_t0"],
            shap_metrics["shap_acc_0t"],
            shap_metrics["shap_acc_00"],
        )
        results.update(swap_sens)
    
    # 3. Gate pattern kernel analysis (needs gradients for weight NTK)
    if compute_jacobian:
        gp_metrics = compute_gate_pattern_kernel_analysis(
            model, X_probe_train, y_probe_train, device,
            max_samples=jacobian_max_samples,
            compute_weight_ntk=True,
        )
        results.update(gp_metrics)
    
    # 4. Gate Readout Score
    if compute_gate_readout:
        readout_metrics = compute_gate_readout_score(
            model, X_probe_train, y_probe_train,
            X_probe_test, y_probe_test, device,
        )
        results.update(readout_metrics)
    
    # 5. Gate Separation
    if compute_gate_separation:
        X_combined = torch.cat([X_probe_train, X_probe_test], dim=0)
        sep_metrics = compute_gate_separation(
            model, X_combined, y_combined, device,
        )
        results.update(sep_metrics)
    
    return results
