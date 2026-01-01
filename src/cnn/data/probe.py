from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
from torch.utils.data import Dataset


@dataclass
class ProbeSpec:
    n_train: int = 128
    n_test: int = 128
    seed: int = 12345


def sample_indices(n: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(int(seed))
    perm = torch.randperm(n, generator=g)
    return perm[: min(k, n)]


def gather_samples(dataset: Dataset, indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect raw (image, label) pairs from a dataset.

    Expects dataset[i] returns (C,H,W) tensor-like image and int label.
    """
    xs: List[torch.Tensor] = []
    ys: List[int] = []
    for i in indices.tolist():
        x, y = dataset[int(i)]
        xs.append(x)
        ys.append(int(y))
    X = torch.stack(xs, dim=0)
    Y = torch.tensor(ys, dtype=torch.long)
    return X, Y
