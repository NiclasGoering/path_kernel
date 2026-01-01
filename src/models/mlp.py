from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MLPConfig:
    d_in: int
    d_out: int
    width: int = 256
    depth: int = 3  # number of hidden layers
    bias: bool = True
    init_scale: float = 1.0
    init_mode: str = "kaiming_normal"  # "kaiming_normal" or "kaiming_uniform"
    alpha: float = 1.0  # output scaling (logit multiplier)
    use_bn: bool = False  # whether to use batch normalization


class ReLUMLP(nn.Module):
    def __init__(self, cfg: MLPConfig):
        super().__init__()
        self.cfg = cfg
        layers: List[nn.Linear] = []
        bn_layers: List[Optional[nn.BatchNorm1d]] = []
        if cfg.depth < 1:
            raise ValueError("depth must be >= 1 (number of hidden layers).")
        # first hidden
        layers.append(nn.Linear(cfg.d_in, cfg.width, bias=cfg.bias if not cfg.use_bn else False))
        bn_layers.append(nn.BatchNorm1d(cfg.width) if cfg.use_bn else None)
        # remaining hidden
        for _ in range(cfg.depth - 1):
            layers.append(nn.Linear(cfg.width, cfg.width, bias=cfg.bias if not cfg.use_bn else False))
            bn_layers.append(nn.BatchNorm1d(cfg.width) if cfg.use_bn else None)
        self.hidden = nn.ModuleList(layers)
        self.bn = nn.ModuleList([bn for bn in bn_layers if bn is not None]) if cfg.use_bn else None
        self.out = nn.Linear(cfg.width, cfg.d_out, bias=True)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Kaiming init for ReLU (normal or uniform)
        init_fn = nn.init.kaiming_uniform_ if self.cfg.init_mode == "kaiming_uniform" else nn.init.kaiming_normal_
        
        for lin in self.hidden:
            init_fn(lin.weight, nonlinearity="relu")
            if lin.bias is not None:
                if self.cfg.init_mode == "kaiming_uniform" and self.cfg.init_scale != 1.0:
                    # Uniform init for biases: sample from uniform and scale
                    fan_in = lin.weight.shape[1]
                    bound = (1.0 / (fan_in ** 0.5)) * self.cfg.init_scale
                    nn.init.uniform_(lin.bias, -bound, bound)
                else:
                    nn.init.zeros_(lin.bias)
                    if self.cfg.init_scale != 1.0:
                        lin.bias.data.mul_(float(self.cfg.init_scale))
            if self.cfg.init_scale != 1.0:
                lin.weight.data.mul_(float(self.cfg.init_scale))

        init_fn(self.out.weight, nonlinearity="linear")
        if self.cfg.init_mode == "kaiming_uniform" and self.cfg.init_scale != 1.0:
            # Uniform init for output bias
            fan_in = self.out.weight.shape[1]
            bound = (1.0 / (fan_in ** 0.5)) * self.cfg.init_scale
            nn.init.uniform_(self.out.bias, -bound, bound)
        else:
            nn.init.zeros_(self.out.bias)
            if self.cfg.init_scale != 1.0:
                self.out.bias.data.mul_(float(self.cfg.init_scale))
        if self.cfg.init_scale != 1.0:
            self.out.weight.data.mul_(float(self.cfg.init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, lin in enumerate(self.hidden):
            h = lin(h)
            if self.bn is not None:
                h = self.bn[i](h)
            h = F.relu(h)
        logits = self.out(h) * float(self.cfg.alpha)
        return logits

    @torch.no_grad()
    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        """
        Returns:
          logits,
          gates: list of (batch, width) binary tensors for each hidden layer
          last_hidden: (batch, width) post-ReLU
          preacts: list of pre-activation tensors (batch, width) for each hidden layer
                   (Note: with BN, preacts are post-BN, pre-ReLU)
        """
        gates: List[torch.Tensor] = []
        preacts: List[torch.Tensor] = []
        h = x
        for i, lin in enumerate(self.hidden):
            pre = lin(h)
            if self.bn is not None:
                pre = self.bn[i](pre)
            g = (pre > 0).to(dtype=torch.float32)
            preacts.append(pre)
            gates.append(g)
            h = F.relu(pre)
        logits = self.out(h) * float(self.cfg.alpha)
        return logits, gates, h, preacts
