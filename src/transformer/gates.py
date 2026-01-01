"""
Tournament/sign gate computation for Transformer attention.

IMPORTANT: These gates are NOT part of the transformer model architecture.
They are extracted from attention scores (pre-softmax) for analysis and kernel computation only.

The gate is defined by the sign of score differences:
G_{t,(j1,j2)}(x) = sign(s_{j1} - s_{j2})

This defines which combinatorial region of attention-score space the input falls into.

This is an ANALYSIS feature map, not a training component:
- The transformer model itself is standard (dense attention + dense FFN)
- Tournament gates are computed separately for kernel methods / analysis
- They do NOT affect forward/backward passes during training
- They are extracted from pre-softmax attention scores for geometric analysis
"""

from __future__ import annotations

from typing import List, Tuple

import torch


def tournament_gate_from_scores(
    S: torch.Tensor,
    query_t: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute tournament gates from pre-softmax attention scores for a single head.
    
    Args:
        S: [L, L] pre-softmax scores for a SINGLE head and SINGLE example
        query_t: int, query position (e.g., L-1 for EQ position)
        eps: Threshold for tie handling in sign function
        
    Returns:
        Tensor of shape [C(|J_t|,2)] with values in {-1,0,+1}
        where C(n,2) = n*(n-1)/2 is the number of pairs
    """
    # Ensure S is 2D: [L, L]
    if S.ndim != 2:
        raise ValueError(f"Expected S to be 2D [L, L], got shape {S.shape} with {S.ndim} dimensions")
    
    L = S.shape[0]
    if S.shape[1] != L:
        raise ValueError(f"Expected square matrix [L, L], got shape {S.shape}")
    
    J = list(range(query_t + 1))  # allowed keys for causal (j <= t)
    pairs = [(J[i], J[j]) for i in range(len(J)) for j in range(i+1, len(J))]

    s = S[query_t, :]  # [L] scores for this head at query position
    
    vec = []
    for j1, j2 in pairs:
        diff = s[j1] - s[j2]
        # ε-sign function: +1 if diff > eps, -1 if diff < -eps, 0 otherwise
        val = torch.where(
            diff > eps,
            torch.tensor(1, device=S.device, dtype=torch.long),
            torch.where(
                diff < -eps,
                torch.tensor(-1, device=S.device, dtype=torch.long),
                torch.tensor(0, device=S.device, dtype=torch.long),
            )
        )
        vec.append(val)
    
    return torch.stack(vec)  # [num_pairs]


def compute_tournament_gates_from_scores(
    all_scores: List[torch.Tensor],
    query_positions: List[int],
    eps: float = 1e-6,
) -> List[List[List[torch.Tensor]]]:
    """
    Compute tournament gates from pre-computed scores (vectorized, no Python loops over batch).
    
    Args:
        all_scores: List of [B, H, L, L] pre-softmax scores per layer
        query_positions: List of query positions to compute gates for
        eps: Threshold for tie handling
        
    Returns:
        Nested list: [layer][head][batch_idx] -> tensor[num_pairs]
    """
    if not all_scores:
        return []
    
    B, H, L, _ = all_scores[0].shape
    all_gates = []
    
    # Filter query positions to valid range [0, L-1]
    valid_query_positions = [q for q in query_positions if 0 <= q < L]
    if not valid_query_positions:
        # If no valid positions, return empty gates
        return []
    
    # Precompute pair indices for each query position (reused across layers/heads)
    pair_indices_cache = {}
    
    for layer_idx, S_layer in enumerate(all_scores):
        # S_layer: [B, H, L, L]
        layer_gates = []
        
        for query_t in valid_query_positions:
            # Get or compute pair indices for this query_t
            if query_t not in pair_indices_cache:
                J = list(range(query_t + 1))  # allowed keys for causal (j <= t)
                pairs = [(J[i], J[j]) for i in range(len(J)) for j in range(i+1, len(J))]
                idx1 = torch.tensor([p[0] for p in pairs], device=S_layer.device, dtype=torch.long)
                idx2 = torch.tensor([p[1] for p in pairs], device=S_layer.device, dtype=torch.long)
                pair_indices_cache[query_t] = (idx1, idx2)
            
            idx1, idx2 = pair_indices_cache[query_t]
            num_pairs = len(idx1)
            
            # Vectorized computation for all heads and batch items at once
            # S_layer: [B, H, L, L]
            # Extract scores at query_t for all keys: [B, H, query_t+1]
            # query_t is guaranteed to be < L due to filtering above
            s = S_layer[:, :, query_t, :query_t+1]  # [B, H, query_t+1]
            
            # Compute differences for all pairs: [B, H, num_pairs]
            diff = s[:, :, idx1] - s[:, :, idx2]  # [B, H, num_pairs]
            
            # ε-sign function: +1 if diff > eps, -1 if diff < -eps, 0 otherwise
            gates = torch.where(
                diff > eps,
                torch.tensor(1, device=S_layer.device, dtype=torch.long),
                torch.where(
                    diff < -eps,
                    torch.tensor(-1, device=S_layer.device, dtype=torch.long),
                    torch.tensor(0, device=S_layer.device, dtype=torch.long),
                )
            )  # [B, H, num_pairs]
            
            # Split by head and batch
            for h in range(H):
                head_gates = []
                for b in range(B):
                    head_gates.append(gates[b, h, :])  # [num_pairs]
                layer_gates.append(head_gates)
        
        all_gates.append(layer_gates)
    
    return all_gates


def compute_tournament_gates(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    query_positions: List[int] = None,
    eps: float = 1e-6,
) -> List[List[List[torch.Tensor]]]:
    """
    Compute tournament gates for a batch of inputs.
    
    Args:
        model: TinyTransformer model
        tokens: [B, L] token indices
        query_positions: List of query positions to compute gates for (default: [L-1])
        eps: Threshold for tie handling
        
    Returns:
        Nested list: [layer][head][batch_idx] -> tensor[num_pairs]
        For easier kernel computation, we'll flatten this structure.
    """
    B, L = tokens.shape
    if query_positions is None:
        query_positions = [L - 1]  # Default: EQ position
    
    logits, all_scores = model(tokens, return_all_scores=True)
    # all_scores: list of [B, H, L, L] per layer
    
    if all_scores is None:
        raise ValueError("Model returned None for all_scores. Make sure return_all_scores=True.")
    
    return compute_tournament_gates_from_scores(all_scores, query_positions, eps=eps)


def flatten_gates_for_kernel(
    gates: List[List[List[torch.Tensor]]],
) -> List[torch.Tensor]:
    """
    Flatten nested gate structure to list of gate matrices for kernel computation.
    
    Args:
        gates: [layer][head][batch] -> tensor[num_pairs]
        
    Returns:
        List of [B, num_pairs] gate matrices, one per (layer, head, query_pos) combination
    """
    flattened = []
    for layer_gates in gates:
        for head_gates in layer_gates:
            # head_gates is list of B gate vectors
            # Stack them into [B, num_pairs] matrix
            gate_matrix = torch.stack(head_gates, dim=0)  # [B, num_pairs]
            flattened.append(gate_matrix)
    
    return flattened


def gate_kernel_from_flattened(
    gates_x: List[torch.Tensor],
    gates_y: List[torch.Tensor],
) -> torch.Tensor:
    """
    Compute gate kernel from flattened gate matrices.
    
    K_gate(x, x') = (1/N) * sum_{l,h,t} <G^{l,h,t}(x), G^{l,h,t}(x')>
    
    Args:
        gates_x: List of [B, num_pairs] gate matrices for batch x
        gates_y: List of [B, num_pairs] gate matrices for batch y
        
    Returns:
        [B, B] kernel matrix
    """
    B = gates_x[0].shape[0]
    device = gates_x[0].device
    dtype = gates_x[0].dtype
    
    K = torch.zeros((B, B), device=device, dtype=torch.float32)
    total_comparisons = 0
    
    for gx, gy in zip(gates_x, gates_y):
        # Convert to float for dot product (gates are in {-1,0,+1})
        gx_float = gx.float()  # [B, num_pairs]
        gy_float = gy.float()  # [B, num_pairs]
        
        # Compute pairwise inner products: gx @ gy.T
        K_layer = gx_float @ gy_float.T  # [B, B]
        K = K + K_layer
        
        total_comparisons += gx.shape[1]  # num_pairs
    
    # Normalize by total number of comparisons
    if total_comparisons > 0:
        K = K / total_comparisons
    
    return K

