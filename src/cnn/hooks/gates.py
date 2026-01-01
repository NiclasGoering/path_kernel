from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Config
# -----------------------------

_DTYPE_ALIASES = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def _resolve_dtype(dtype: Union[str, torch.dtype]) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).strip().lower()
    if key.startswith("torch."):
        key = key.split("torch.", 1)[1]
    if key in _DTYPE_ALIASES:
        return _DTYPE_ALIASES[key]
    raise ValueError(
        f"Unsupported dtype={dtype!r}. Use one of: "
        f"{sorted(_DTYPE_ALIASES.keys())} or a torch.dtype."
    )


@dataclass
class GateSketchConfig:
    """
    How to turn CNN pre-activations into a manageable gate vector.

    We capture the input to every ReLU (pre-activation) and turn it into a
    binary gate sketch.

    If `spatial_pool > 0`, we apply adaptive average pooling to (S, S)
    before thresholding, greatly reducing dimensionality.

    If `channel_only=True`, we pool to (1, 1) and keep only per-channel gates.

    Args:
        spatial_pool: output spatial size S for adaptive avg pooling. If 0/None, no pooling.
        channel_only: if True, override pooling to (1,1) and keep only per-channel gates.
        flatten_order: either "NCHW" (default) or "NHWC" for how to flatten pooled gates.
                       NOTE: For Gram-based metrics, any consistent order yields the same kernel,
                       but we keep this for reproducibility / compatibility.
        dtype: dtype for returned gate vectors (e.g. "float32", "float16", "bfloat16").
               These are 0/1 values; downstream code may cast to float32 for stability.
    """

    spatial_pool: int = 4
    channel_only: bool = False
    flatten_order: str = "NCHW"
    dtype: Union[str, torch.dtype] = "float32"

    def __post_init__(self) -> None:
        fo = str(self.flatten_order).strip().upper()
        if fo not in ("NCHW", "NHWC"):
            raise ValueError(f"flatten_order must be 'NCHW' or 'NHWC', got {self.flatten_order!r}")
        self.flatten_order = fo
        # Validate dtype early
        _ = _resolve_dtype(self.dtype)


# -----------------------------
# Hook / capture
# -----------------------------

class GateCapture:
    """
    Capture pre-activations for every ReLU call in a model.

    Note: torchvision's BasicBlock reuses a single ReLU module twice.
    We intentionally treat each forward invocation as a separate gating event.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self._buf: List[torch.Tensor] = []

        for m in self.model.modules():
            if isinstance(m, nn.ReLU):
                self.handles.append(m.register_forward_pre_hook(self._hook))

    def _hook(self, module: nn.Module, inputs: Tuple[torch.Tensor, ...]):
        x = inputs[0]
        # store detached tensor (keeps device/dtype); conversion happens later
        self._buf.append(x.detach())

    def clear(self) -> None:
        self._buf.clear()

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @torch.no_grad()
    def forward_and_capture(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Run model(x) and return (logits, list_of_preacts)."""
        self.clear()
        logits = self.model(x)
        preacts = list(self._buf)
        return logits, preacts


# -----------------------------
# Preacts -> gate vectors
# -----------------------------

@torch.no_grad()
def preacts_to_gate_vectors(preacts: List[torch.Tensor], cfg: GateSketchConfig) -> List[torch.Tensor]:
    """
    Convert list of pre-activation tensors to gate vectors of shape (N, D_l).

    For conv tensors a: (N,C,H,W)
      - optional adaptive avg pool
      - threshold at 0 to create binary gates
      - flatten (order controlled by cfg.flatten_order)

    For non-conv tensors a: (N,D)
      - threshold and return (N,D)
    """
    out_dtype = _resolve_dtype(cfg.dtype)

    gates: List[torch.Tensor] = []
    for a in preacts:
        if a.ndim == 4:
            # a: (N, C, H, W)
            if cfg.channel_only:
                pooled = F.adaptive_avg_pool2d(a, output_size=(1, 1))
            elif cfg.spatial_pool and int(cfg.spatial_pool) > 0:
                s = int(cfg.spatial_pool)
                pooled = F.adaptive_avg_pool2d(a, output_size=(s, s))
            else:
                pooled = a

            # Binary gates (0/1)
            g4 = (pooled > 0).to(dtype=out_dtype)

            # Flatten deterministically
            if cfg.flatten_order == "NCHW":
                g = g4.reshape(g4.shape[0], -1)
            else:  # "NHWC"
                g = g4.permute(0, 2, 3, 1).contiguous().reshape(g4.shape[0], -1)

        elif a.ndim == 2:
            # a: (N, D)
            g = (a > 0).to(dtype=out_dtype)

        else:
            raise ValueError(f"Unsupported preact ndim={a.ndim}; expected 2 or 4.")

        gates.append(g)

    return gates
