from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn

try:
    from torchvision.models import resnet18
except Exception:  # pragma: no cover
    resnet18 = None


class IdentityNorm(nn.Module):
    """A no-op normalization layer used to disable BatchNorm in torchvision ResNets."""

    def __init__(self, num_features: int, **kwargs):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


@dataclass
class ResNetConfig:
    num_classes: int = 10
    use_bn: bool = True
    pretrained: bool = False
    use_cifar_stem: bool = False  # CIFAR-10 optimized stem (3x3 conv, no maxpool)
    # torchvision ResNet has a final linear layer. We keep it.


def scale_init_(model: nn.Module, alpha: float) -> None:
    """Scale all weight parameters by alpha (for lazy regime initialization)."""
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:  # Only scale weight matrices, not biases
                p.data *= alpha


def build_resnet18(cfg: ResNetConfig) -> nn.Module:
    """Build a torchvision ResNet18 with optional BatchNorm removal and CIFAR stem."""
    if resnet18 is None:
        raise ImportError(
            "torchvision is required for CNN experiments. Install torchvision and try again."
        )

    norm_layer: Optional[Callable[..., nn.Module]]
    if cfg.use_bn:
        norm_layer = None  # default
    else:
        norm_layer = IdentityNorm

    # torchvision's API differs slightly across versions; norm_layer is stable.
    model = resnet18(weights=None, num_classes=int(cfg.num_classes), norm_layer=norm_layer)

    # CIFAR-10 optimized stem: 3x3 conv (stride=1, padding=1) and remove maxpool
    if cfg.use_cifar_stem:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()

    # Ensure ReLUs are not in-place to simplify hook behavior.
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False

    return model
