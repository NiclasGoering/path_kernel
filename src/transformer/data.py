"""
Data preparation for Transformer modular addition task.

Format options:
  - seq_len=4: [BOS, a, b, EQ] -> predict c = (a+b) mod p
  - seq_len=5: [BOS, a, SEP, b, EQ] -> predict c = (a+b) mod p
  - seq_len=6: [BOS, a, SEP, b, SEP, EQ] -> predict c = (a+b) mod p
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.data import Dataset

from src.data.modular_addition import ModularAdditionSpec, make_splits


class TransformerModularAdditionDataset(Dataset):
    """
    Modular addition dataset for Transformer.
    
    Sequence format (configurable):
      - seq_len=4: [BOS, a, b, EQ]
      - seq_len=5: [BOS, a, SEP, b, EQ]
      - seq_len=6: [BOS, a, SEP, b, SEP, EQ]
    Target: c = (a + b) mod p (predicted at EQ position)
    
    Token mapping:
        - 0: BOS
        - 1 to p: integers 0 to p-1
        - p+1: EQ
        - p+2: SEP (separator, used for seq_len >= 5)
    So vocab_size = p + 2 (seq_len=4) or p + 3 (seq_len >= 5)
    """
    def __init__(self, p: int, indices: torch.Tensor, seq_len: int = 4):
        super().__init__()
        self.p = int(p)
        self.seq_len = int(seq_len)
        self.indices = indices.long()
        
        # Token IDs
        self.BOS_ID = 0
        self.EQ_ID = self.p + 1
        self.SEP_ID = self.p + 2  # Separator token
        # Integers 0..p-1 map to tokens 1..p
        
        # Vocab size depends on sequence length
        if self.seq_len >= 5:
            self.vocab_size = self.p + 3  # BOS, 0..p-1, EQ, SEP
        else:
            self.vocab_size = self.p + 2  # BOS, 0..p-1, EQ
        
    def __len__(self) -> int:
        return int(self.indices.numel())
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Returns:
            tokens: [seq_len] tensor
            label: c = (a+b) mod p
        """
        k = int(self.indices[idx].item())
        a = k // self.p
        b = k % self.p
        c = (a + b) % self.p
        
        # Map to token IDs: a, b -> a+1, b+1 (since 0 is BOS)
        if self.seq_len == 4:
            # [BOS, a, b, EQ]
            tokens = torch.tensor([
                self.BOS_ID,
                a + 1,  # 0..p-1 -> 1..p
                b + 1,
                self.EQ_ID,
            ], dtype=torch.long)
        elif self.seq_len == 5:
            # [BOS, a, SEP, b, EQ]
            tokens = torch.tensor([
                self.BOS_ID,
                a + 1,
                self.SEP_ID,
                b + 1,
                self.EQ_ID,
            ], dtype=torch.long)
        elif self.seq_len == 6:
            # [BOS, a, SEP, b, SEP, EQ]
            tokens = torch.tensor([
                self.BOS_ID,
                a + 1,
                self.SEP_ID,
                b + 1,
                self.SEP_ID,
                self.EQ_ID,
            ], dtype=torch.long)
        else:
            raise ValueError(f"Unsupported seq_len: {self.seq_len}. Supported: 4, 5, 6")
        
        return tokens, c

