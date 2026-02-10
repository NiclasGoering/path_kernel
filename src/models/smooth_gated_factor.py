from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn


@dataclass
class SmoothGatedFactorConfig:
    p: int
    width: int = 256
    depth: int = 3
    init_scale: float = 1.0
    init_mode: str = "kaiming_normal"  # "kaiming_normal" or "kaiming_uniform"
    tau_init: float = 0.1
    normalize_embeddings: bool = False
    normalize_eps: float = 1e-12
    scale_output_by_width: bool = False


class SmoothGatedTower(nn.Module):
    def __init__(self, d_in: int, width: int, depth: int, init_scale: float, init_mode: str) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1.")
        self.depth = depth
        self.width = width
        self.init_scale = init_scale
        self.init_mode = init_mode

        self.W = nn.ModuleList()
        self.U = nn.ModuleList()
        self.b = nn.ParameterList()

        for layer_idx in range(depth):
            in_dim = d_in if layer_idx == 0 else width
            self.W.append(nn.Linear(in_dim, width, bias=False))
            self.U.append(nn.Linear(in_dim, width, bias=False))
            self.b.append(nn.Parameter(torch.zeros(width)))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        init_fn = nn.init.kaiming_uniform_ if self.init_mode == "kaiming_uniform" else nn.init.kaiming_normal_
        for lin in self.W:
            init_fn(lin.weight, nonlinearity="linear")
            if self.init_scale != 1.0:
                lin.weight.data.mul_(float(self.init_scale))
        for lin in self.U:
            init_fn(lin.weight, nonlinearity="linear")
            if self.init_scale != 1.0:
                lin.weight.data.mul_(float(self.init_scale))
        for b in self.b:
            nn.init.zeros_(b)
            if self.init_scale != 1.0:
                b.data.mul_(float(self.init_scale))

    def forward_with_aux(
        self,
        x: torch.Tensor,
        tau: float,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        h = x
        gates: List[torch.Tensor] = []
        preacts: List[torch.Tensor] = []
        for W, U, b in zip(self.W, self.U, self.b):
            z = W(h)
            pre = U(h) + b
            g = torch.sigmoid(pre / float(tau))
            h = z * g
            gates.append(g)
            preacts.append(pre)
        return h, gates, preacts

    def forward(self, x: torch.Tensor, tau: float) -> torch.Tensor:
        h, _, _ = self.forward_with_aux(x, tau)
        return h


class SmoothGatedFactorModel(nn.Module):
    def __init__(self, cfg: SmoothGatedFactorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tau = float(cfg.tau_init)
        self.output_scale = nn.Parameter(torch.tensor(1.0))
        self.tower_a = SmoothGatedTower(cfg.p, cfg.width, cfg.depth, cfg.init_scale, cfg.init_mode)
        self.tower_b = SmoothGatedTower(cfg.p, cfg.width, cfg.depth, cfg.init_scale, cfg.init_mode)

    def set_tau(self, tau: float) -> None:
        self.tau = float(tau)

    def forward(self, x: torch.Tensor, tau: float | None = None) -> torch.Tensor:
        if tau is None:
            tau = self.tau
        xa, xb = x.split(self.cfg.p, dim=1)
        u = self.tower_a(xa, tau)
        v = self.tower_b(xb, tau)
        if self.cfg.normalize_embeddings:
            u = u / u.norm(dim=1, keepdim=True).clamp_min(self.cfg.normalize_eps)
            v = v / v.norm(dim=1, keepdim=True).clamp_min(self.cfg.normalize_eps)
            pred = (u * v).sum(dim=1) * self.output_scale
        else:
            pred = (u * v).sum(dim=1)
            if self.cfg.scale_output_by_width:
                pred = pred / float(self.cfg.width)
        return pred

    @torch.no_grad()
    def forward_with_aux(
        self, x: torch.Tensor, tau: float | None = None
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        if tau is None:
            tau = self.tau
        xa, xb = x.split(self.cfg.p, dim=1)
        u, gates_a, preacts_a = self.tower_a.forward_with_aux(xa, tau)
        v, gates_b, preacts_b = self.tower_b.forward_with_aux(xb, tau)
        gates = [torch.cat([ga, gb], dim=1) for ga, gb in zip(gates_a, gates_b)]
        preacts = [torch.cat([pa, pb], dim=1) for pa, pb in zip(preacts_a, preacts_b)]
        hidden = torch.cat([u, v], dim=1)
        if self.cfg.normalize_embeddings:
            u_norm = u / u.norm(dim=1, keepdim=True).clamp_min(self.cfg.normalize_eps)
            v_norm = v / v.norm(dim=1, keepdim=True).clamp_min(self.cfg.normalize_eps)
            pred = (u_norm * v_norm).sum(dim=1) * self.output_scale
        else:
            pred = (u * v).sum(dim=1)
            if self.cfg.scale_output_by_width:
                pred = pred / float(self.cfg.width)
        return pred, gates, hidden, preacts

    def get_parameter_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        fast_params: List[nn.Parameter] = []
        gate_params: List[nn.Parameter] = []
        for tower in (self.tower_a, self.tower_b):
            for W in tower.W:
                fast_params.extend(W.parameters())
            for U in tower.U:
                gate_params.extend(U.parameters())
            gate_params.extend(list(tower.b))
        return fast_params, gate_params

    def gate_params_by_layer(self) -> List[List[nn.Parameter]]:
        grouped: List[List[nn.Parameter]] = []
        for layer_idx in range(self.cfg.depth):
            params = [
                self.tower_a.U[layer_idx].weight,
                self.tower_b.U[layer_idx].weight,
                self.tower_a.b[layer_idx],
                self.tower_b.b[layer_idx],
            ]
            grouped.append(params)
        return grouped
