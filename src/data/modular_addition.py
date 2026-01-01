from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List

import torch
from torch.utils.data import Dataset


@dataclass
class ModularAdditionSpec:
    p: int  # modulus
    train_fraction: float
    split_seed: int = 0


class ModularAdditionDataset(Dataset):
    """
    Modular addition classification:
      input: (a, b) with a,b in {0,...,p-1}
      label: (a + b) mod p
    We represent input as a fixed one-hot vector of dimension 2p:
      x = [one_hot(a); one_hot(b)]
    """
    def __init__(self, p: int, indices: torch.Tensor):
        super().__init__()
        self.p = int(p)
        self.indices = indices.long()  # indices into full cartesian product
        self.d_in = 2 * self.p

    def __len__(self) -> int:
        return int(self.indices.numel())

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # Map linear index -> (a,b)
        k = int(self.indices[idx].item())
        a = k // self.p
        b = k % self.p
        y = (a + b) % self.p
        x = torch.zeros(self.d_in, dtype=torch.float32)
        x[a] = 1.0
        x[self.p + b] = 1.0
        return x, y


def make_splits(spec: ModularAdditionSpec) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (train_indices, test_indices) where indices are in [0, p^2).
    """
    p = int(spec.p)
    n = p * p
    g = torch.Generator()
    g.manual_seed(int(spec.split_seed))
    perm = torch.randperm(n, generator=g)
    n_train = int(round(float(spec.train_fraction) * n))
    n_train = max(1, min(n - 1, n_train))
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]
    return train_idx, test_idx
