from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn


@dataclass
class SmoothGatedMLPConfig:
    d_in: int
    d_out: int
    width: int = 256
    depth: int = 3
    init_scale: float = 1.0
    init_mode: str = "kaiming_normal"  # "kaiming_normal" or "kaiming_uniform"
    alpha: float = 1.0
    tau_init: float = 0.1
    gate_init_scale: float = 0.0
    use_residual: bool = True
    residual_beta: float = 1.0


class SmoothGatedMLP(nn.Module):
    def __init__(self, cfg: SmoothGatedMLPConfig) -> None:
        super().__init__()
        if cfg.depth < 1:
            raise ValueError("depth must be >= 1.")
        self.cfg = cfg
        self.tau = float(cfg.tau_init)

        self.W = nn.ModuleList()
        self.U = nn.ModuleList()
        self.b = nn.ParameterList()

        for layer_idx in range(cfg.depth):
            in_dim = cfg.d_in if layer_idx == 0 else cfg.width
            self.W.append(nn.Linear(in_dim, cfg.width, bias=False))
            self.U.append(nn.Linear(in_dim, cfg.width, bias=False))
            self.b.append(nn.Parameter(torch.zeros(cfg.width)))

        self.hidden = self.W  # for metric compatibility
        self.bn = None
        self.out = nn.Linear(cfg.width, cfg.d_out, bias=True)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        init_fn = nn.init.kaiming_uniform_ if self.cfg.init_mode == "kaiming_uniform" else nn.init.kaiming_normal_
        for lin in self.W:
            init_fn(lin.weight, nonlinearity="linear")
            if self.cfg.init_scale != 1.0:
                lin.weight.data.mul_(float(self.cfg.init_scale))
        for lin in self.U:
            if self.cfg.gate_init_scale == 0.0:
                nn.init.zeros_(lin.weight)
            else:
                init_fn(lin.weight, nonlinearity="linear")
                lin.weight.data.mul_(float(self.cfg.gate_init_scale))
        for b in self.b:
            nn.init.zeros_(b)
            if self.cfg.init_scale != 1.0:
                b.data.mul_(float(self.cfg.init_scale))
        init_fn(self.out.weight, nonlinearity="linear")
        nn.init.zeros_(self.out.bias)

    def set_tau(self, tau: float) -> None:
        self.tau = float(tau)

    def forward(self, x: torch.Tensor, tau: float | None = None) -> torch.Tensor:
        if tau is None:
            tau = self.tau
        h = x
        for layer_idx, (W, U, b) in enumerate(zip(self.W, self.U, self.b)):
            z = W(h)
            pre = U(h) + b
            g = torch.sigmoid(pre / float(tau))
            if self.cfg.use_residual:
                if layer_idx == 0:
                    h = z * g
                else:
                    h = h + float(self.cfg.residual_beta) * (z * g)
            else:
                h = z * g
        logits = self.out(h) * float(self.cfg.alpha)
        return logits

    def forward_with_gates(
        self, x: torch.Tensor, tau: float | None = None
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if tau is None:
            tau = self.tau
        h = x
        gates: List[torch.Tensor] = []
        for layer_idx, (W, U, b) in enumerate(zip(self.W, self.U, self.b)):
            z = W(h)
            pre = U(h) + b
            g = torch.sigmoid(pre / float(tau))
            if self.cfg.use_residual:
                if layer_idx == 0:
                    h = z * g
                else:
                    h = h + float(self.cfg.residual_beta) * (z * g)
            else:
                h = z * g
            gates.append(g)
        logits = self.out(h) * float(self.cfg.alpha)
        return logits, gates

    @torch.no_grad()
    def forward_with_aux(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        h = x
        gates: List[torch.Tensor] = []
        preacts: List[torch.Tensor] = []
        for layer_idx, (W, U, b) in enumerate(zip(self.W, self.U, self.b)):
            z = W(h)
            pre = U(h) + b
            g = torch.sigmoid(pre / float(self.tau))
            if self.cfg.use_residual:
                if layer_idx == 0:
                    h = z * g
                else:
                    h = h + float(self.cfg.residual_beta) * (z * g)
            else:
                h = z * g
            gates.append(g)
            preacts.append(pre)
        logits = self.out(h) * float(self.cfg.alpha)
        return logits, gates, h, preacts

    def get_parameter_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        fast_params: List[nn.Parameter] = []
        gate_params: List[nn.Parameter] = []
        for W in self.W:
            fast_params.extend(W.parameters())
        for U in self.U:
            gate_params.extend(U.parameters())
        gate_params.extend(list(self.b))
        fast_params.extend(self.out.parameters())
        return fast_params, gate_params

    def gate_params_by_layer(self) -> List[List[nn.Parameter]]:
        grouped: List[List[nn.Parameter]] = []
        for layer_idx in range(self.cfg.depth):
            params = [
                self.U[layer_idx].weight,
                self.b[layer_idx],
            ]
            grouped.append(params)
        return grouped
