from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(L: int, device: torch.device) -> torch.Tensor:
    """Create causal mask: mask[t, j] = 0 if j <= t else -inf."""
    m = torch.full((L, L), float("-inf"), device=device)
    m = torch.triu(m, diagonal=1)
    return m


@dataclass
class TransformerConfig:
    vocab_size: int  # Input vocabulary size (includes BOS, numbers, EQ, SEP)
    num_classes: int  # Output classes (for modular addition: p, the modulus)
    seq_len: int = 4  # [BOS, a, b, EQ]
    d_model: int = 128
    n_layers: int = 1
    n_heads: int = 4
    d_mlp: int = 512  # 4 * d_model by default
    bias: bool = True
    init_scale: float = 1.0
    init_mode: str = "kaiming_normal"


class TinyDecoderBlock(nn.Module):
    """
    Standard dense Transformer decoder block (NO MoE/expert routing).
    
    Architecture:
    - Pre-LayerNorm
    - Multi-head self-attention (causal)
    - Dense FFN (MLP) with ReLU activation
    
    This is a normal transformer block - no mixture of experts, no routing gates.
    The "tournament gates" mentioned elsewhere are extracted from attention scores
    for analysis/kernel computation only - they are NOT part of the model architecture.
    """
    def __init__(self, d_model: int, n_heads: int, d_mlp: int, bias: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Standard attention components
        self.ln1 = nn.LayerNorm(d_model)
        self.Wq = nn.Linear(d_model, d_model, bias=bias)
        self.Wk = nn.Linear(d_model, d_model, bias=bias)
        self.Wv = nn.Linear(d_model, d_model, bias=bias)
        self.Wo = nn.Linear(d_model, d_model, bias=bias)

        # Standard dense FFN (MLP) - NO experts, NO routing
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_mlp, bias=bias)
        self.fc2 = nn.Linear(d_mlp, d_model, bias=bias)

    def forward(self, x: torch.Tensor, return_scores: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: [B, L, d]
            return_scores: If True, return pre-softmax attention scores
            
        Returns:
            output: [B, L, d]
            scores: Optional [B, H, L, L] pre-softmax scores
        """
        B, L, d = x.shape
        m = causal_mask(L, x.device)  # [L, L]

        # --- Attention (Pre-LN) ---
        x1 = self.ln1(x)
        q = self.Wq(x1)  # [B, L, d]
        k = self.Wk(x1)
        v = self.Wv(x1)

        # Reshape to heads
        q = q.view(B, L, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, L, dh]
        k = k.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        # Scores S: [B, H, L, L]
        S = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        S = S + m.view(1, 1, L, L)

        A = F.softmax(S, dim=-1)
        h = torch.matmul(A, v)  # [B, H, L, dh]
        h = h.transpose(1, 2).contiguous().view(B, L, d)  # [B, L, d]
        attn_out = self.Wo(h)

        x = x + attn_out

        # --- Dense FFN/MLP (Pre-LN) ---
        # Standard dense feedforward network - NO experts, NO routing
        x2 = self.ln2(x)
        mlp = self.fc2(F.relu(self.fc1(x2)))  # Dense: d_model -> d_mlp -> d_model
        x = x + mlp

        if return_scores:
            return x, S  # return pre-softmax scores
        return x, None


class TinyTransformer(nn.Module):
    """
    Standard dense Transformer model (NO MoE/expert routing).
    
    This is a normal decoder-only transformer:
    - Token embeddings + positional embeddings
    - Stack of standard decoder blocks (attention + dense FFN)
    - Final layer norm + unembedding
    
    NOTE: Tournament gates are NOT part of this model. They are extracted separately
    from attention scores (pre-softmax) for analysis and kernel computation only.
    See src/transformer/gates.py for tournament gate extraction.
    """
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.L = cfg.seq_len
        
        # Standard transformer components
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        # Standard dense decoder blocks - NO experts, NO routing
        self.blocks = nn.ModuleList([
            TinyDecoderBlock(cfg.d_model, cfg.n_heads, cfg.d_mlp, cfg.bias)
            for _ in range(cfg.n_layers)
        ])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        # Output head: predict only num_classes (for modular addition: p classes, not full vocab)
        # This ensures logits are over [0..p-1] matching labels c ∈ [0..p-1]
        self.unembed = nn.Linear(cfg.d_model, cfg.num_classes, bias=cfg.bias)
        
        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights according to config."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                if self.cfg.init_mode == "kaiming_normal":
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                elif self.cfg.init_mode == "xavier_uniform":
                    nn.init.xavier_uniform_(module.weight)
                elif self.cfg.init_mode == "normal":
                    nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_scale)
                else:
                    raise ValueError(f"Unknown init_mode: {self.cfg.init_mode}")
                
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # Scale embeddings
        if self.cfg.init_scale != 1.0:
            self.tok_emb.weight.data *= self.cfg.init_scale
            self.pos_emb.weight.data *= self.cfg.init_scale

    def forward(self, tokens: torch.Tensor, return_all_scores: bool = False) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Forward pass.
        
        Args:
            tokens: [B, L] token indices
            return_all_scores: If True, return pre-softmax attention scores for all layers
            
        Returns:
            logits: [B, num_classes] logits for class prediction (e.g., modular addition result)
            all_scores: Optional list of [B, H, L, L] pre-softmax scores per layer
        """
        B, L = tokens.shape
        pos = torch.arange(L, device=tokens.device).view(1, L)
        x = self.tok_emb(tokens) + self.pos_emb(pos)

        all_scores = []
        for blk in self.blocks:
            if return_all_scores:
                x, S = blk(x, return_scores=True)
                all_scores.append(S)  # list of [B, H, L, L]
            else:
                x, _ = blk(x)

        x = self.ln_f(x)
        logits = self.unembed(x[:, -1, :])  # predict after EQ, using last position rep
        if return_all_scores:
            return logits, all_scores
        return logits, None

