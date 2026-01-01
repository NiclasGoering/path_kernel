from __future__ import annotations

import torch


def get_device(device_str: str) -> torch.device:
    device_str = device_str.lower()
    if device_str in ("cuda", "gpu"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_str in ("cpu",):
        return torch.device("cpu")
    # allow explicit like "cuda:0"
    return torch.device(device_str)
