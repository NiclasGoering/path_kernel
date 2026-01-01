from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn


@dataclass
class GateKernelConfig:
    include_input: bool = True
    normalize: bool = True
    eps: float = 1e-12
    sketch: Optional[Union[object, dict]] = None
    per_layer_normalize: bool = False
    global_center_for_rank: bool = True


def center_kernel(K: torch.Tensor) -> torch.Tensor:
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be square.")
    mean_row = K.mean(dim=1, keepdim=True)
    mean_col = K.mean(dim=0, keepdim=True)
    mean_all = K.mean()
    return K - mean_row - mean_col + mean_all


def _normalize_kernel(K: torch.Tensor, eps: float) -> torch.Tensor:
    diag = torch.diag(K)
    d = torch.sqrt(torch.clamp(diag, min=eps))
    denom = torch.clamp(d.unsqueeze(1) * d.unsqueeze(0), min=eps)
    return K / denom


def _coerce_sketch_cfg(sketch: Optional[Union[object, dict]]):
    if sketch is None:
        return None
    from src.cnn.hooks.gates import GateSketchConfig
    if isinstance(sketch, GateSketchConfig):
        return sketch
    if isinstance(sketch, dict):
        fields = set(getattr(GateSketchConfig, "__dataclass_fields__", {}).keys())
        filtered = {k: v for k, v in sketch.items() if k in fields}
        return GateSketchConfig(**filtered)
    return sketch


@torch.no_grad()
def _forward_and_capture(
    model: nn.Module,
    gate_hook: Any,
    X: torch.Tensor,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    if gate_hook is None:
        from src.cnn.hooks.gates import GateCapture
        tmp = GateCapture(model)
        logits, preacts = tmp.forward_and_capture(X)
        tmp.remove()
        return logits, preacts

    if hasattr(gate_hook, "forward_and_capture"):
        logits, preacts = gate_hook.forward_and_capture(X)
        return logits, preacts

    if callable(gate_hook):
        logits, preacts = gate_hook(X)
        return logits, preacts

    raise TypeError("gate_hook must be None or provide forward_and_capture(X)->(logits, preacts_list).")


@torch.no_grad()
def _preacts_to_gates(preacts: List[torch.Tensor], sketch_cfg) -> List[torch.Tensor]:
    if sketch_cfg is None:
        gates = []
        for a in preacts:
            if a.ndim == 4:
                g = (a > 0).to(dtype=torch.float32).reshape(a.shape[0], -1)
            elif a.ndim == 2:
                g = (a > 0).to(dtype=torch.float32)
            else:
                raise ValueError(f"Unsupported preact ndim={a.ndim}")
            gates.append(g)
        return gates

    from src.cnn.hooks.gates import preacts_to_gate_vectors
    return preacts_to_gate_vectors(preacts, sketch_cfg)

@torch.no_grad()
def compute_gate_kernel_matrix(model: nn.Module, *args, **kwargs) -> Dict[str, object]:
    gate_hook = kwargs.pop("gate_hook", None)

    if len(args) == 3:
        gate_hook = args[0]
        X = args[1]
        cfg = args[2]
    elif len(args) == 2:
        X = args[0]
        cfg = args[1]
    else:
        raise TypeError("Expected (model, gate_hook, X, cfg) or (model, X, cfg).")

    if kwargs:
        raise TypeError(f"Unexpected kwargs: {list(kwargs.keys())}")
    if not isinstance(cfg, GateKernelConfig):
        raise TypeError("cfg must be GateKernelConfig.")

    X = X.to(dtype=torch.float32)
    sketch_cfg = _coerce_sketch_cfg(cfg.sketch)
    
    # --- BATCHING MODIFICATION START ---
    batch_size = 128  # Safe batch size to prevent OOM
    N = X.shape[0]
    
    all_logits = []
    # We don't know the number of layers/gates yet, so we initialize storage on the first batch
    all_gates_transposed = None 

    for i in range(0, N, batch_size):
        batch = X[i : i + batch_size]
        
        # Forward pass on small batch
        logits_b, preacts_b = _forward_and_capture(model, gate_hook, batch)
        gates_b = _preacts_to_gates(preacts_b, sketch_cfg)
        
        all_logits.append(logits_b.cpu()) # Store logits on CPU to save GPU VRAM
        
        if all_gates_transposed is None:
            all_gates_transposed = [[] for _ in range(len(gates_b))]
        
        for layer_idx, g_tensor in enumerate(gates_b):
            # Keep gates on GPU for kernel calc, or move to CPU if VRAM is extremely tight.
            # Here we keep on GPU because we need to matmul them later.
            all_gates_transposed[layer_idx].append(g_tensor)
            
    # Reassemble
    logits = torch.cat(all_logits, dim=0).to(X.device)
    gates = [torch.cat(g_list, dim=0) for g_list in all_gates_transposed]
    # --- BATCHING MODIFICATION END ---

    # input factor
    if cfg.include_input:
        X_flat = X.reshape(X.shape[0], -1)
        K_global = X_flat @ X_flat.T
    else:
        K_global = torch.ones((X.shape[0], X.shape[0]), device=X.device, dtype=torch.float32)

    layer_kernels: List[torch.Tensor] = []
    for g in gates:
        g = g.to(dtype=torch.float32)
        K_l = g @ g.T
        if cfg.per_layer_normalize:
            K_l = _normalize_kernel(K_l, cfg.eps)
        layer_kernels.append(K_l)
        K_global = K_global * K_l

    K = K_global
    K_norm = _normalize_kernel(K, cfg.eps) if cfg.normalize else K
    K_for_rank = center_kernel(K_norm) if cfg.global_center_for_rank else K_norm

    return {
        "logits": logits,
        "gates": gates,
        "layer_kernels": layer_kernels,
        "K": K,
        "K_norm": K_norm,
        "K_for_rank": K_for_rank,
        "K_gate": K,
        "K_gate_norm": K_norm,
        "diag": torch.diag(K_norm),
    }

@torch.no_grad()
def compute_pairwise_gate_kernel(model: nn.Module, *args, **kwargs) -> torch.Tensor:
    gate_hook = kwargs.pop("gate_hook", None)
    
    # ... (args parsing same as before) ...
    if len(args) == 4:
        gate_hook = args[0]; X = args[1]; Xp = args[2]; cfg = args[3]
    elif len(args) == 3:
        X = args[0]; Xp = args[1]; cfg = args[2]
    else:
        raise TypeError("Expected args")

    # ... (config checks same as before) ...
    
    X = X.to(dtype=torch.float32)
    Xp = Xp.to(dtype=torch.float32)
    sketch_cfg = _coerce_sketch_cfg(cfg.sketch)

    # --- BATCHING MODIFICATION ---
    batch_size = 128
    N = X.shape[0]
    
    gate_sim_list = []
    
    # Process pairwise input cos separately (low memory footprint usually)
    if cfg.include_input:
        Xf = X.reshape(X.shape[0], -1)
        Xpf = Xp.reshape(Xp.shape[0], -1)
        num = (Xf * Xpf).sum(dim=1)
        den = torch.sqrt((Xf * Xf).sum(dim=1) * (Xpf * Xpf).sum(dim=1)).clamp_min(cfg.eps)
        input_cos = num / den
    else:
        input_cos = torch.ones(X.shape[0], device=X.device, dtype=torch.float32)

    for i in range(0, N, batch_size):
        xb = X[i:i+batch_size]
        xpb = Xp[i:i+batch_size]
        
        _, pre1 = _forward_and_capture(model, gate_hook, xb)
        _, pre2 = _forward_and_capture(model, gate_hook, xpb)
        
        g1 = _preacts_to_gates(pre1, sketch_cfg)
        g2 = _preacts_to_gates(pre2, sketch_cfg)
        
        # Compute log sim for this batch
        log_gate_b = torch.zeros(xb.shape[0], device=xb.device, dtype=torch.float32)
        
        for a, b in zip(g1, g2):
            a = a.to(dtype=torch.float32)
            b = b.to(dtype=torch.float32)
            ab = torch.clamp((a * b).sum(dim=1), min=cfg.eps)
            aa = torch.clamp((a * a).sum(dim=1), min=cfg.eps)
            bb = torch.clamp((b * b).sum(dim=1), min=cfg.eps)
            log_gate_b = log_gate_b + torch.log(ab) - 0.5 * (torch.log(aa) + torch.log(bb))
            
        gate_sim_list.append(torch.exp(log_gate_b))

    gate_sim = torch.cat(gate_sim_list, dim=0)
    return input_cos * gate_sim