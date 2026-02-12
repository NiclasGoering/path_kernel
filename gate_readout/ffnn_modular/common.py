import argparse
import json
import os
import random
from contextlib import nullcontext
from typing import List, Optional

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def enable_speed_flags(device: torch.device, tf32: bool = True):
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda":
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(obj: dict, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _parse_amp_dtype(amp_dtype: str) -> Optional[torch.dtype]:
    s = (amp_dtype or "").lower()
    if s in ["bf16", "bfloat16"]:
        return torch.bfloat16
    if s in ["fp16", "float16"]:
        return torch.float16
    if s in ["none", "off", "no", "fp32", "float32"]:
        return None
    raise ValueError(f"Unknown amp_dtype={amp_dtype}. Use bf16/fp16/none.")


def _autocast_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if amp_dtype is not None and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def _as_long(y, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(y):
        return y.to(device=device, dtype=torch.long, non_blocking=True)
    return torch.tensor(y, device=device, dtype=torch.long)


def str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got: {v}")


def parse_threshold_list(s: str) -> List[float]:
    if s is None:
        return [0.1, 0.25, 0.5, 0.75, 1.0]
    vals: List[float] = []
    for tok in str(s).split(","):
        t = tok.strip()
        if not t:
            continue
        v = float(t)
        if v > 1.0:
            v = v / 100.0
        if v < 0.0 or v > 1.0:
            raise ValueError(f"Threshold out of range [0,1]: {t}")
        vals.append(v)
    if not vals:
        raise ValueError("No valid thresholds parsed")
    return sorted(set(vals))
