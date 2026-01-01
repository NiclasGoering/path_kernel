"""
MLP models with Standard, μP (Maximal Update Parameterization), and NTK parametrizations.

Supports:
- STD: Standard PyTorch/Kaiming initialization with fixed LR across widths
- μP: μReadout scaling + param-group LR scaling for width-invariant training dynamics
- NTK: Neural Tangent Kernel parametrization with 1/sqrt(n) scaling in forward pass
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F


class ParamMode(Enum):
    """Parameterization mode for width scaling."""
    STD = "std"  # Standard parameterization (PyTorch default)
    MUP = "mup"  # Maximal Update Parameterization
    NTK = "ntk"  # Neural Tangent Kernel parametrization


@dataclass
class MuPMLPConfig:
    """Configuration for MLP with μP support."""
    d_in: int = 784  # FashionMNIST flattened
    d_out: int = 10  # 10 classes
    width: int = 256
    depth: int = 6  # number of hidden layers
    bias: bool = True
    base_width: int = 256  # W0 for μP scaling
    param_mode: ParamMode = ParamMode.STD
    use_bn: bool = False


class MuPMLP(nn.Module):
    """
    MLP with support for Standard, μP, and NTK parameterizations.
    
    For μP mode:
    - Readout is scaled by 1/m where m = width/base_width
    - Optimizer should use param groups with scaled LR for readout layer
    
    For NTK mode:
    - Forward pass scales by 1/sqrt(n) for hidden layers and output
    - Input layer scales by 1/sqrt(d_in)
    - Weights initialized with unit variance N(0,1)
    - Learning rate kept constant (O(1))
    """
    
    def __init__(self, cfg: MuPMLPConfig):
        super().__init__()
        self.cfg = cfg
        
        # Compute μP scaling factor
        self.m = cfg.width / cfg.base_width  # width multiplier
        if cfg.param_mode == ParamMode.MUP:
            self.mup_readout_scale = 1.0 / self.m
        else:
            self.mup_readout_scale = 1.0
        
        # NTK scaling factors
        if cfg.param_mode == ParamMode.NTK:
            # Input layer: 1/sqrt(d_in)
            self.ntk_input_scale = 1.0 / (cfg.d_in ** 0.5)
            # Hidden layers: 1/sqrt(width)
            self.ntk_hidden_scale = 1.0 / (cfg.width ** 0.5)
            # Output layer: 1/sqrt(width)
            self.ntk_output_scale = 1.0 / (cfg.width ** 0.5)
        else:
            self.ntk_input_scale = 1.0
            self.ntk_hidden_scale = 1.0
            self.ntk_output_scale = 1.0
        
        # Build hidden layers
        layers: List[nn.Linear] = []
        bn_layers: List[Optional[nn.BatchNorm1d]] = []
        
        # First hidden layer
        layers.append(nn.Linear(cfg.d_in, cfg.width, bias=cfg.bias if not cfg.use_bn else False))
        bn_layers.append(nn.BatchNorm1d(cfg.width) if cfg.use_bn else None)
        
        # Remaining hidden layers
        for _ in range(cfg.depth - 1):
            layers.append(nn.Linear(cfg.width, cfg.width, bias=cfg.bias if not cfg.use_bn else False))
            bn_layers.append(nn.BatchNorm1d(cfg.width) if cfg.use_bn else None)
        
        self.hidden = nn.ModuleList(layers)
        self.bn = nn.ModuleList([bn for bn in bn_layers if bn is not None]) if cfg.use_bn else None
        self.out = nn.Linear(cfg.width, cfg.d_out, bias=True)
        
        self.reset_parameters()
    
    def reset_parameters(self) -> None:
        """Initialize parameters based on parametrization mode."""
        if self.cfg.param_mode == ParamMode.NTK:
            # NTK: Unit variance initialization N(0,1)
            for lin in self.hidden:
                nn.init.normal_(lin.weight, mean=0.0, std=1.0)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
            
            nn.init.normal_(self.out.weight, mean=0.0, std=1.0)
            nn.init.zeros_(self.out.bias)
        else:
            # STD and μP: Kaiming initialization
            for lin in self.hidden:
                nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
            
            nn.init.kaiming_normal_(self.out.weight, nonlinearity="linear")
            nn.init.zeros_(self.out.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with parametrization-specific scaling."""
        h = x.view(x.size(0), -1)  # Flatten input
        
        for i, lin in enumerate(self.hidden):
            if self.cfg.param_mode == ParamMode.NTK:
                # NTK: scale by 1/sqrt(n) in forward pass
                if i == 0:
                    # First layer: scale by 1/sqrt(d_in)
                    h = lin(h) * self.ntk_input_scale
                else:
                    # Hidden layers: scale by 1/sqrt(width)
                    h = lin(h) * self.ntk_hidden_scale
            else:
                h = lin(h)
            
            if self.bn is not None:
                h = self.bn[i](h)
            h = F.relu(h)
        
        # Output layer scaling
        if self.cfg.param_mode == ParamMode.NTK:
            logits = self.out(h) * self.ntk_output_scale
        else:
            logits = self.out(h) * self.mup_readout_scale
        return logits
    
    @torch.no_grad()
    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass with auxiliary outputs for metric computation.
        
        Returns:
            logits: (batch, d_out) output logits
            gates: List of (batch, width) binary gate tensors for each hidden layer
            last_hidden: (batch, width) post-ReLU activations from last hidden layer
            preacts: List of (batch, width) pre-activation tensors for each hidden layer
        """
        gates: List[torch.Tensor] = []
        preacts: List[torch.Tensor] = []
        
        h = x.view(x.size(0), -1)  # Flatten input
        
        for i, lin in enumerate(self.hidden):
            if self.cfg.param_mode == ParamMode.NTK:
                # NTK: scale by 1/sqrt(n) in forward pass
                if i == 0:
                    # First layer: scale by 1/sqrt(d_in)
                    pre = lin(h) * self.ntk_input_scale
                else:
                    # Hidden layers: scale by 1/sqrt(width)
                    pre = lin(h) * self.ntk_hidden_scale
            else:
                pre = lin(h)
            
            if self.bn is not None:
                pre = self.bn[i](pre)
            g = (pre > 0).to(dtype=torch.float32)
            preacts.append(pre)
            gates.append(g)
            h = F.relu(pre)
        
        # Output layer scaling
        if self.cfg.param_mode == ParamMode.NTK:
            logits = self.out(h) * self.ntk_output_scale
        else:
            logits = self.out(h) * self.mup_readout_scale
        return logits, gates, h, preacts
    
    def get_param_groups(self, lr: float, weight_decay: float = 0.0) -> List[Dict[str, Any]]:
        """
        Get parameter groups for optimizer with parametrization-aware LR scaling.
        
        For μP mode:
        - Hidden params: lr = lr0
        - Readout params: lr = lr0 * m (compensates for 1/m scaling)
        
        For NTK mode:
        - All params use constant LR (O(1)) - no special scaling needed
        
        For STD mode:
        - All params use the same lr
        """
        hidden_params = []
        for lin in self.hidden:
            hidden_params.extend(list(lin.parameters()))
        if self.bn is not None:
            for bn in self.bn:
                hidden_params.extend(list(bn.parameters()))
        
        readout_params = list(self.out.parameters())
        
        if self.cfg.param_mode == ParamMode.MUP:
            # μP: scale readout LR by width multiplier
            readout_lr = lr * self.m
        else:
            # STD and NTK: same LR for all (NTK uses constant O(1) LR)
            readout_lr = lr
        
        return [
            {"params": hidden_params, "lr": lr, "weight_decay": weight_decay},
            {"params": readout_params, "lr": readout_lr, "weight_decay": weight_decay},
        ]


def build_model(
    width: int,
    depth: int = 6,
    param_mode: str = "std",
    base_width: int = 256,
    use_bn: bool = False,
) -> MuPMLP:
    """Factory function to build MLP with specified parameterization."""
    param_mode_lower = param_mode.lower()
    if param_mode_lower == "mup":
        mode = ParamMode.MUP
    elif param_mode_lower == "ntk":
        mode = ParamMode.NTK
    else:
        mode = ParamMode.STD
    
    cfg = MuPMLPConfig(
        d_in=784,
        d_out=10,
        width=width,
        depth=depth,
        base_width=base_width,
        param_mode=mode,
        use_bn=use_bn,
    )
    
    return MuPMLP(cfg)

