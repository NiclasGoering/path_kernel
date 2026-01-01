"""
μP (Maximal Update Parameterization) experiments on FashionMNIST.

This module provides tools for comparing Standard vs μP parameterizations
with path kernel analysis.
"""
from mup.models import MuPMLP, MuPMLPConfig, ParamMode, build_model
from mup.data import load_fashion_mnist, DataSpec

__all__ = [
    "MuPMLP",
    "MuPMLPConfig", 
    "ParamMode",
    "build_model",
    "load_fashion_mnist",
    "DataSpec",
]

