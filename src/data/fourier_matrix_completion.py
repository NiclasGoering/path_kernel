from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset


@dataclass
class FourierMatrixCompletionSpec:
    p: int = 97
    obs_frac: float = 0.4
    split_seed: int = 0
    frequencies: Optional[List[int]] = None
    amplitudes: Optional[List[float]] = None
    phases: Optional[List[float]] = None

    def __post_init__(self) -> None:
        if self.frequencies is None:
            self.frequencies = [1]
        if self.amplitudes is None:
            self.amplitudes = [1.0] * len(self.frequencies)
        if self.phases is None:
            self.phases = [0.0] * len(self.frequencies)
        if not (len(self.frequencies) == len(self.amplitudes) == len(self.phases)):
            raise ValueError("frequencies, amplitudes, and phases must have the same length.")


def _generate_fourier_matrix(
    p: int,
    frequencies: List[int],
    amplitudes: List[float],
    phases: List[float],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    a = torch.arange(p)
    b = torch.arange(p)
    aa, bb = torch.meshgrid(a, b, indexing="ij")
    s = (aa + bb) % p
    s = s.to(dtype=dtype)
    two_pi = 2.0 * torch.pi
    M = torch.zeros((p, p), dtype=dtype)
    for k, amp, phase in zip(frequencies, amplitudes, phases):
        angle = two_pi * float(k) * s / float(p) + float(phase)
        M = M + float(amp) * torch.cos(angle)
    return M


def make_fourier_matrix_splits(spec: FourierMatrixCompletionSpec) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator()
    g.manual_seed(int(spec.split_seed))
    mask = torch.rand(spec.p * spec.p, generator=g) < float(spec.obs_frac)
    train_idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
    test_idx = torch.nonzero(~mask, as_tuple=False).squeeze(1)
    return train_idx, test_idx


class FourierMatrixCompletionDataset(Dataset):
    def __init__(
        self,
        spec: FourierMatrixCompletionSpec,
        indices: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.spec = spec
        self.p = int(spec.p)
        self.indices = indices
        self.dtype = dtype

        M = _generate_fourier_matrix(
            self.p,
            spec.frequencies,
            spec.amplitudes,
            spec.phases,
            dtype=self.dtype,
        )
        # Precompute full grid
        a = torch.arange(self.p)
        b = torch.arange(self.p)
        aa, bb = torch.meshgrid(a, b, indexing="ij")
        aa_flat = aa.reshape(-1)
        bb_flat = bb.reshape(-1)

        # Labels based on sum modulo p
        y_label = ((aa_flat + bb_flat) % self.p).to(dtype=torch.long)
        y_value = M.reshape(-1)

        eye = torch.eye(self.p, dtype=self.dtype)
        X_a = eye[aa_flat]
        X_b = eye[bb_flat]
        X_all = torch.cat([X_a, X_b], dim=1)

        self.X_all = X_all
        self.y_value = y_value
        self.y_label = y_label
        self.d_in = 2 * self.p

    def __len__(self) -> int:
        return int(self.indices.numel())

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_idx = int(self.indices[idx].item())
        x = self.X_all[flat_idx]
        y_val = self.y_value[flat_idx]
        y_label = self.y_label[flat_idx]
        return x, y_val, y_label
