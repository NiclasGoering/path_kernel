"""
Path kernel computation for Transformer models with tournament gates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from src.kernels.path_kernel import PathKernelConfig, center_kernel
from src.transformer.gates import (
    compute_tournament_gates,
    compute_tournament_gates_from_scores,
    flatten_gates_for_kernel,
    gate_kernel_from_flattened,
)


@dataclass
class TransformerPathKernelConfig:
    include_input: bool = True
    normalize: bool = True
    eps: float = 1e-12
    gate_eps: float = 1e-6  # Threshold for tournament gate sign function
    query_positions: List[int] = None  # None = use [L-1] (EQ position)


@torch.no_grad()
def compute_transformer_gates_and_hidden(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    cfg: TransformerPathKernelConfig,
    all_scores: List[torch.Tensor] = None,
    hidden: torch.Tensor = None,
) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
    """
    Compute gates and hidden representations for transformer.
    
    Args:
        model: TinyTransformer model
        tokens: [B, L] token indices
        cfg: Configuration
        all_scores: Optional pre-computed scores [B, H, L, L] per layer (avoids redundant forward)
        hidden: Optional pre-computed hidden state [B, d_model] (avoids redundant forward)
        
          Returns:
              logits: [B, num_classes] (for modular addition: p classes)
              gates: List of [B, num_pairs] gate matrices (flattened)
              hidden: [B, d_model] hidden representation at last position
    """
    B, L = tokens.shape
    
    # Get query positions and filter to valid range based on actual sequence length
    query_positions = cfg.query_positions
    if query_positions is None:
        query_positions = [L - 1]  # Default: EQ position
    
    # Filter query positions to valid range [0, L-1] based on actual sequence length
    # This handles cases where config specifies positions for longer sequences
    # but tokens have shorter length (e.g., neighbors generated with seq_len=4)
    query_positions = [q for q in query_positions if 0 <= q < L]
    if not query_positions:
        # If no valid positions, use last position as fallback
        query_positions = [L - 1] if L > 0 else []
    
    # Forward pass with scores (only if not provided)
    if all_scores is None:
        logits, all_scores = model(tokens, return_all_scores=True)
        # Clone scores to avoid CUDAGraphs issues if model is compiled
        all_scores = [S.clone() for S in all_scores] if all_scores else None
    else:
        # Still need logits, but can skip score computation
        logits, _ = model(tokens, return_all_scores=False)
    
    # Compute tournament gates from pre-computed scores
    nested_gates = compute_tournament_gates_from_scores(
        all_scores, query_positions=query_positions, eps=cfg.gate_eps
    )
    
    # Flatten gates for kernel computation
    gates = flatten_gates_for_kernel(nested_gates)
    
    # Get hidden representation (only if not provided)
    if hidden is None:
        pos = torch.arange(L, device=tokens.device).view(1, L)
        x = model.tok_emb(tokens) + model.pos_emb(pos)
        
        for blk in model.blocks:
            x, _ = blk(x)
        
        x = model.ln_f(x)
        hidden = x[:, -1, :]  # [B, d_model]
    
    return logits, gates, hidden


@torch.no_grad()
def compute_transformer_path_kernel_matrix(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    cfg: TransformerPathKernelConfig,
) -> Dict[str, torch.Tensor]:
    """
    Compute full path kernel K(tokens, tokens) for transformer.
    
    Args:
        model: TinyTransformer model
        tokens: [B, L] token indices
        cfg: Configuration
        
    Returns:
        Dict with:
            - K: unnormalized kernel
            - K_norm: normalized kernel (if cfg.normalize)
            - diag: diagonal of K
            - gates: list of gate matrices
            - hidden: last hidden activation
    """
    model_dtype = next(model.parameters()).dtype
    tokens = tokens.to(dtype=torch.long)  # Tokens are always long
    
    # Single forward pass to get scores and hidden
    logits, all_scores = model(tokens, return_all_scores=True)
    
    # CRITICAL: Clone scores immediately to avoid CUDAGraphs overwrite issues with torch.compile
    # The scores tensors are reused by subsequent forward passes, so we must clone them
    all_scores_cloned = [S.clone() for S in all_scores] if all_scores else None
    
    B, L = tokens.shape
    pos = torch.arange(L, device=tokens.device).view(1, L)
    x = model.tok_emb(tokens) + model.pos_emb(pos)
    for blk in model.blocks:
        x, _ = blk(x)
    x = model.ln_f(x)
    hidden = x[:, -1, :]  # [B, d_model]
    
    # Compute gates from pre-computed scores (using cloned version)
    _, gates, _ = compute_transformer_gates_and_hidden(model, tokens, cfg, all_scores=all_scores_cloned, hidden=hidden)
    
    # Input kernel: token similarity (one-hot for discrete tokens)
    # For modular addition, tokens are distinct, so we use identity-like kernel
    # Or we can use embedding similarity
    B = tokens.shape[0]
    if cfg.include_input:
        # Use embedding similarity
        pos = torch.arange(tokens.shape[1], device=tokens.device).view(1, -1)
        x_emb = model.tok_emb(tokens) + model.pos_emb(pos)  # [B, L, d]
        x_flat = x_emb.reshape(B, -1)  # [B, L*d]
        K = x_flat @ x_flat.T  # [B, B]
    else:
        K = torch.ones((B, B), device=tokens.device, dtype=model_dtype)
    
    # Gate kernel: average inner product across all gates
    K_gate = gate_kernel_from_flattened(gates, gates)  # [B, B]
    
    # Full path kernel: element-wise product
    K = K * K_gate
    
    diag = torch.diag(K)
    
    if cfg.normalize:
        denom = torch.sqrt(torch.clamp(diag, min=cfg.eps)).unsqueeze(1) * torch.sqrt(torch.clamp(diag, min=cfg.eps)).unsqueeze(0)
        K_norm = K / torch.clamp(denom, min=cfg.eps)
    else:
        K_norm = K
    
    return {
        "K": K,
        "K_norm": K_norm,
        "diag": diag,
        "gates": gates,
        "hidden": hidden,
    }


@torch.no_grad()
def compute_transformer_pairwise_path_kernel(
    model: torch.nn.Module,
    tokens_x: torch.Tensor,
    tokens_y: torch.Tensor,
    cfg: TransformerPathKernelConfig,
) -> torch.Tensor:
    """
    Compute normalized path kernel similarity between paired inputs.
    
    Args:
        model: TinyTransformer model
        tokens_x: [B, L] first batch
        tokens_y: [B, L] second batch (paired with x)
        cfg: Configuration
        
    Returns:
        [B] tensor of kernel similarities
    """
    B = tokens_x.shape[0]
    assert tokens_y.shape[0] == B, "Batches must match"
    
    _, gates_x, _ = compute_transformer_gates_and_hidden(model, tokens_x, cfg)
    _, gates_y, _ = compute_transformer_gates_and_hidden(model, tokens_y, cfg)
    
    # Input similarity
    if cfg.include_input:
        pos_x = torch.arange(tokens_x.shape[1], device=tokens_x.device).view(1, -1)
        pos_y = torch.arange(tokens_y.shape[1], device=tokens_y.device).view(1, -1)
        x_emb = (model.tok_emb(tokens_x) + model.pos_emb(pos_x)).reshape(B, -1)
        y_emb = (model.tok_emb(tokens_y) + model.pos_emb(pos_y)).reshape(B, -1)
        k_input = (x_emb * y_emb).sum(dim=1)  # [B]
        k_xx = (x_emb * x_emb).sum(dim=1)
        k_yy = (y_emb * y_emb).sum(dim=1)
    else:
        k_input = torch.ones(B, device=tokens_x.device)
        k_xx = torch.ones(B, device=tokens_x.device)
        k_yy = torch.ones(B, device=tokens_x.device)
    
    # Gate similarity: AVERAGE dot-product across all gate dimensions (not product!)
    k_gate = torch.zeros(B, device=tokens_x.device, dtype=torch.float32)
    total_comparisons = 0
    
    for gx, gy in zip(gates_x, gates_y):
        # gx, gy: [B, num_pairs]
        # For paired inputs: dot product per sample
        k_layer = (gx.float() * gy.float()).sum(dim=1)  # [B]
        k_gate = k_gate + k_layer
        total_comparisons += gx.shape[1]
    
    # Average over all comparisons (consistent with gate_kernel_from_flattened)
    if total_comparisons > 0:
        k_gate = k_gate / total_comparisons
    
    k = k_input * k_gate
    
    # Normalize
    denom = torch.sqrt(torch.clamp(k_xx, min=cfg.eps) * torch.clamp(k_yy, min=cfg.eps))
    return k / torch.clamp(denom, min=cfg.eps)

