#!/usr/bin/env python3
"""
ktr_eval_h100_plus_gates.py

H100-optimized evaluation for KTR / keyed-routing experiments.
Given a list of trained checkpoints, this computes for EACH model:

A) Margins on train/test
   margin(x) = logit_y - max_{j!=y} logit_j

B) Weight-space sharpness / curvature
   - loss/acc under Gaussian weight noise (multiple MC draws)
   - Hessian trace via Hutchinson estimator on a train subset

C) Routing-space sharpness / complexity (no labels needed for routing itself)
   - routing-code entropy H(C) and #unique templates (train + test)
   - template overlap: fraction of test codes seen in train
   - acc/loss on seen vs unseen routing codes
   - routing sharpness: fraction whose routing code changes under tiny input noise
   - routing stability under weight noise: fraction whose routing code changes

D) Gate / bundle proxies (computed per chosen gate layer set)
   For each analyzed layer ℓ, on train and test subsets:
   - gate density (mean active units)
   - per-neuron gate entropy (mean binary entropy across units)
   - pattern entropy (entropy of full gate patterns; hashed via packbits)
   - gate-kernel effective rank (trace^2 / Frobenius^2 of centered kernel)
   - blockiness of gate kernel (within vs between class separation)
   - within-class hamming distance (sampled pairs)
   - between-class hamming distance (sampled pairs)

Checkpoint format (recommended):
  # New (preferred) format – saves exact routing config used at train/inference time
  torch.save({"state_dict": model.state_dict(), "model_config": {...}}, "model.pt")

Legacy checkpoints that only contain a raw state_dict or a different config layout are
still supported, but may require explicit --force_* overrides and will be checked
carefully for mismatches.

Example:
  python ktr_eval_h100_plus_gates.py \
    --dataset svhn --root ./data \
    --ckpts ./modeA.pt ./modeB.pt ./modeAB.pt \
    --names A B AB \
    --device cuda --batch_size 512 --num_workers 8 --amp_dtype bf16 \
    --train_eval_n 20000 --test_eval_n 20000 \
    --route_eval_n_train 50000 --route_eval_n_test 26032 \
    --gate_subset_n_train 4000 --gate_subset_n_test 4000 --gate_pairs 3000 \
    --gate_layers ktr \
    --route_input_eps 0.0039 --route_input_mc 3 \
    --sharp_sigmas 0.0,1e-4,3e-4,1e-3 --sharp_mc 8 \
    --hess_n 2048 --hess_batch 256 --hess_probes 20 \
    --pac_sigma_prior 1.0 --pac_sigma_post 3e-4 --pac_mc 12 --pac_n 8000 \
    --out_json ./eval_A_B_AB_plus_gates.json
"""

import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# -------------------------
# Global perf toggles (H100)
# -------------------------
def configure_torch_for_h100():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class nullcontext:
    def __enter__(self): return None
    def __exit__(self, exc_type, exc, tb): return False


# -------------------------
# Dataset
# -------------------------
def make_dataset(root: str, name: str):
    name = name.lower()
    if name == "mnist":
        tfm = transforms.Compose([transforms.ToTensor()])
        train = datasets.MNIST(root, train=True, download=True, transform=tfm)
        test = datasets.MNIST(root, train=False, download=True, transform=tfm)
        input_dim = 28 * 28
        num_classes = 10
    elif name == "svhn":
        tfm = transforms.Compose([transforms.ToTensor()])
        train = datasets.SVHN(root, split="train", download=True, transform=tfm)
        test = datasets.SVHN(root, split="test", download=True, transform=tfm)
        input_dim = 32 * 32 * 3
        num_classes = 10
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return train, test, input_dim, num_classes


def normalize_svhn_labels(y: torch.Tensor) -> torch.Tensor:
    return (y % 10).long()


# -------------------------
# Model components (must match training)
# -------------------------
class InputHasher(nn.Module):
    """
    key(x) = packbits( (x @ R > 0) )  in [0, 2^bits-1]
    Fixed R. No idx. No labels.
    """
    def __init__(self, input_dim: int, bits: int, scale: float, seed: int):
        super().__init__()
        assert 1 <= bits <= 62
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        R = torch.randn(input_dim, bits, generator=g) * scale
        self.register_buffer("R", R)      # [input_dim, bits]
        bitw = (2 ** torch.arange(bits, dtype=torch.long))
        self.register_buffer("bitw", bitw)  # [bits]
        self.bits = int(bits)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        b = (x_flat @ self.R > 0).to(torch.long)  # [B,bits]
        key = (b * self.bitw).sum(dim=1)          # [B]
        return key


class AffinePermuter(nn.Module):
    """
    perm(j) = (a*j + b) mod width; width must be power-of-two.
    perm depends on key ^ salt.
    """
    def __init__(self, width: int, salt: int, key_shift_a: int, key_shift_b: int):
        super().__init__()
        assert (width & (width - 1)) == 0, "Affine perm requires width power-of-two"
        self.width = int(width)
        self.mask = int(width - 1)
        self.salt = int(salt)
        self.key_shift_a = int(key_shift_a)
        self.key_shift_b = int(key_shift_b)
        self.register_buffer("j", torch.arange(width, dtype=torch.long))  # [width]

    @torch.no_grad()
    def forward(self, key: torch.Tensor) -> torch.Tensor:
        key = key.to(torch.long) ^ torch.tensor(self.salt, device=key.device, dtype=torch.long)
        a = ((key >> self.key_shift_a) | 1) & self.mask
        b = (key >> self.key_shift_b) & self.mask
        perm = (self.j.view(1, -1) * a.view(-1, 1) + b.view(-1, 1)) & self.mask  # [B,width]
        return perm


class BankPermuter(nn.Module):
    def __init__(self, width: int, bank_size: int, seed: int):
        super().__init__()
        assert bank_size >= 1
        self.width = int(width)
        self.bank_size = int(bank_size)
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        perms = []
        for _ in range(bank_size):
            perms.append(torch.randperm(width, generator=g, device="cpu"))
        self.register_buffer("perms", torch.stack(perms, dim=0))  # [M,width]

    @torch.no_grad()
    def forward(self, key: torch.Tensor) -> torch.Tensor:
        idx = (key.to(torch.long) % self.bank_size)
        return self.perms[idx]


@torch.no_grad()
def block_topk_wta(x: torch.Tensor, block_size: int, topk: int) -> torch.Tensor:
    B, d = x.shape
    assert d % block_size == 0
    nb = d // block_size
    xb = x.view(B, nb, block_size)
    k = int(max(1, min(topk, block_size)))
    _, idx = torch.topk(xb, k=k, dim=2, largest=True, sorted=False)  # [B,nb,k]
    mask = torch.zeros_like(xb)
    mask.scatter_(2, idx, 1.0)
    out = xb * mask
    return out.view(B, d)


@torch.no_grad()
def block_top1_indices(x: torch.Tensor, block_size: int) -> torch.Tensor:
    B, d = x.shape
    assert d % block_size == 0
    nb = d // block_size
    xb = x.view(B, nb, block_size)
    winners = torch.argmax(xb, dim=2)  # [B, nb], local index 0..b-1
    return winners.to(torch.int16)


VALID_MODES = {"A", "B", "AB", "D", "AD", "BD", "ABD"}


class KTRLayer(nn.Module):
    """
    Same behavior as your training script.
    Also exposes routing_code_top1() on *pre-KTR* activations.
    """
    def __init__(self, width: int, block_size: int, permuter: nn.Module, use_inverse: bool, mode: str = "AB"):
        super().__init__()
        assert mode in VALID_MODES
        assert width % block_size == 0
        self.width = int(width)
        self.block_size = int(block_size)
        self.permuter = permuter
        self.use_inverse = bool(use_inverse)
        self.mode = mode
        self.base_mode = mode.replace("D", "") or "AB"
        self.register_buffer("j", torch.arange(width, dtype=torch.long))

    @torch.no_grad()
    def forward(self, h: torch.Tensor, key: torch.Tensor, topk: int) -> torch.Tensor:
        B, d = h.shape
        assert d == self.width

        if self.base_mode == "A":
            return block_topk_wta(h, self.block_size, topk)

        if self.base_mode == "B":
            perm = self.permuter(key)
            hp = h.gather(1, perm)
            if not self.use_inverse:
                return hp
            inv = torch.empty_like(perm)
            inv.scatter_(1, perm, self.j.view(1, -1).expand(B, -1))
            return hp.gather(1, inv)

        # AB
        perm = self.permuter(key)
        hp = h.gather(1, perm)
        hp = block_topk_wta(hp, self.block_size, topk)
        if not self.use_inverse:
            return hp
        inv = torch.empty_like(perm)
        inv.scatter_(1, perm, self.j.view(1, -1).expand(B, -1))
        return hp.gather(1, inv)

    @torch.no_grad()
    def routing_code_top1(self, h_pre_ktr: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """
        Routing code from *pre-KTR* activations (after ReLU, before KTR forward).
        - Mode B: return key (long) [B]
        - Mode A: winners on fixed blocks [B, nb]
        - Mode AB: winners after keyed permutation [B, nb]
        """
        if self.base_mode == "B":
            return key.to(torch.long)
        if self.base_mode == "A":
            return block_top1_indices(h_pre_ktr, self.block_size)
        # AB
        perm = self.permuter(key)
        hp = h_pre_ktr.gather(1, perm)
        return block_top1_indices(hp, self.block_size)


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        width: int,
        depth: int,
        num_classes: int,
        hasher: InputHasher,
        ktr_layers: nn.ModuleDict,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.num_classes = int(num_classes)
        self.hasher = hasher
        self.ktr_layers = ktr_layers

        fcs = []
        in_dim = input_dim
        for _ in range(depth):
            fcs.append(nn.Linear(in_dim, width))
            in_dim = width
        self.fcs = nn.ModuleList(fcs)
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor, topk: int) -> torch.Tensor:
        x_flat = x.view(x.size(0), -1)
        key = self.hasher(x_flat)
        h = x_flat
        for li, fc in enumerate(self.fcs, start=1):
            h = F.relu(fc(h))
            k = str(li)
            if k in self.ktr_layers:
                h = self.ktr_layers[k](h, key, topk=topk)  # type: ignore
        return self.head(h)

    @torch.no_grad()
    def forward_with_codes_and_gates(
        self,
        x: torch.Tensor,
        topk: int,
        code_layers: Optional[List[int]] = None,
        gate_layers: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        """
        Returns logits, routing codes (for KTR layers), and gate vectors.
        gates[ℓ] is boolean [B,width] computed as (post_layer_output > 0) at that layer.
        - if ℓ has KTR: gate is on post-KTR activations
        - else: gate is on post-ReLU activations
        """
        x_flat = x.view(x.size(0), -1)
        key = self.hasher(x_flat)

        codes: Dict[int, torch.Tensor] = {}
        gates: Dict[int, torch.Tensor] = {}

        h = x_flat
        for li, fc in enumerate(self.fcs, start=1):
            h_relu = F.relu(fc(h))
            k = str(li)

            # routing codes only make sense if there is KTR at this layer
            if k in self.ktr_layers:
                layer_mod: KTRLayer = self.ktr_layers[k]  # type: ignore
                if code_layers is None or li in code_layers:
                    codes[li] = layer_mod.routing_code_top1(h_relu, key)
                h_post = layer_mod(h_relu, key, topk=topk)
                if gate_layers is None or li in gate_layers:
                    gates[li] = (h_post > 0)
                h = h_post
            else:
                if gate_layers is None or li in gate_layers:
                    gates[li] = (h_relu > 0)
                h = h_relu

        logits = self.head(h)
        return logits, codes, gates


# -------------------------
# Checkpoint loading + reconstruction
# -------------------------
def parse_layers(s: str) -> List[int]:
    s = (s or "").strip()
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _strip_prefix(state_dict: Dict[str, Any], prefixes: Tuple[str, ...] = ("module.", "model.", "net.", "encoder.", "backbone.")) -> Dict[str, Any]:
    """Strip common DDP/Lightning/Accelerate prefixes from state_dict keys."""
    out = {}
    for k, v in state_dict.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p):]
        out[nk] = v
    return out


def _extract_state_dict_and_config(obj: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Extract state_dict and config from various checkpoint formats.
    Supports (in order of preference):
      - {"state_dict": ..., "model_config": ...}  # new preferred format
      - {"state_dict": ..., "config": ...}
      - {"model_state_dict": ..., "hparams": ...}
      - {"model": ...}
      - raw state dict

    For new experiments, ALWAYS save with a dict that includes a dedicated
    config/model_config block rather than relying on inference.
    """
    cfg: Dict[str, Any] = {}

    if isinstance(obj, dict):
        # 1) New preferred format: explicit model_config + state_dict
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            sd = obj["state_dict"]
            if any(isinstance(v, torch.Tensor) for v in sd.values()):
                if "model_config" in obj and isinstance(obj["model_config"], dict):
                    cfg = dict(obj["model_config"])
                elif "config" in obj and isinstance(obj["config"], dict):
                    # Fallback: older training scripts that used "config"
                    cfg = dict(obj["config"])
                return _strip_prefix(sd), cfg

        # 2) Other common wrappers (Lightning, etc.)
        # Try to find config / hparams (including "model_config")
        for ck in ("model_config", "config", "hparams", "args", "hyper_parameters"):
            if ck in obj and isinstance(obj[ck], dict):
                cfg = dict(obj[ck])
                break

        # Try common state dict keys
        for sk in ("state_dict", "model_state_dict", "model", "net", "network", "ema"):
            if sk in obj and isinstance(obj[sk], dict):
                sd = obj[sk]
                # Verify it looks like a state_dict (contains tensors)
                if any(isinstance(v, torch.Tensor) for v in sd.values()):
                    return _strip_prefix(sd), cfg

        # 3) Dict itself might be a state_dict (all values are tensors)
        if all(isinstance(v, torch.Tensor) for v in obj.values()) and len(obj) > 0:
            return _strip_prefix(obj), cfg

        # 4) If dict has tensors mixed with other stuff, try to extract just tensors
        tensor_items = {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}
        if len(tensor_items) > 0:
            return _strip_prefix(tensor_items), cfg

    raise ValueError(
        f"Could not locate a valid state_dict in checkpoint. "
        f"Got type={type(obj)}, keys={list(obj.keys()) if isinstance(obj, dict) else 'N/A'}"
    )


def infer_config_from_state_dict(sd: Dict[str, Any]) -> Dict[str, Any]:
    """
    Infer model config from state_dict keys when no config is saved.
    Can infer: ktr_layers, width, depth, hash_bits, perm_mode
    Cannot infer: mode (A/AB/B), block_size, use_inverse, topk
    """
    cfg: Dict[str, Any] = {}

    # Infer ktr_layers from ktr_layers.X.* keys
    ktr_layer_nums = set()
    for k in sd.keys():
        if k.startswith("ktr_layers."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                ktr_layer_nums.add(int(parts[1]))
    if ktr_layer_nums:
        cfg["ktr_layers"] = ",".join(str(x) for x in sorted(ktr_layer_nums))
        print(f"[infer] Inferred ktr_layers={cfg['ktr_layers']} from state_dict keys")

    # Infer width from head.weight shape (num_classes x width)
    if "head.weight" in sd:
        w = sd["head.weight"]
        if isinstance(w, torch.Tensor) and w.dim() == 2:
            cfg["width"] = int(w.shape[1])
            print(f"[infer] Inferred width={cfg['width']} from head.weight.shape[1]")

    # Infer depth from number of fcs.X.weight keys
    fc_layers = set()
    for k in sd.keys():
        if k.startswith("fcs.") and ".weight" in k:
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                fc_layers.add(int(parts[1]))
    if fc_layers:
        cfg["depth"] = len(fc_layers)
        print(f"[infer] Inferred depth={cfg['depth']} from fcs.*.weight count")

    # Infer hash_bits from hasher.R shape (input_dim x bits)
    if "hasher.R" in sd:
        R = sd["hasher.R"]
        if isinstance(R, torch.Tensor) and R.dim() == 2:
            cfg["hash_bits"] = int(R.shape[1])
            print(f"[infer] Inferred hash_bits={cfg['hash_bits']} from hasher.R.shape[1]")

    # Infer perm_mode: if any key contains ".perms" -> "bank", else "affine"
    has_perms = any(".perms" in k for k in sd.keys())
    cfg["perm_mode"] = "bank" if has_perms else "affine"
    print(f"[infer] Inferred perm_mode={cfg['perm_mode']} ({'found .perms keys' if has_perms else 'no .perms keys'})")

    return cfg


def load_checkpoint(path: str, map_location: str = "cpu") -> Dict[str, Any]:
    """
    Robust checkpoint loader that handles various formats:
      - Strips common key prefixes (module., model., etc.)
      - Extracts config from various locations
      - Infers config from state_dict keys if missing
      - Returns {"state_dict": ..., "config": ...}
    """
    print(f"[load_checkpoint] Loading: {path}")
    obj = torch.load(path, map_location=map_location)

    # Debug: show checkpoint structure
    if isinstance(obj, dict):
        print(f"[load_checkpoint] Checkpoint keys: {list(obj.keys())}")
        for k in ("config", "hparams", "args"):
            if k in obj:
                print(f"[load_checkpoint] Found '{k}': {obj[k]}")

    sd, cfg = _extract_state_dict_and_config(obj)
    print(f"[load_checkpoint] Extracted state_dict with {len(sd)} keys, config with {len(cfg)} keys")

    if cfg:
        print(f"[load_checkpoint] Config: {cfg}")
    else:
        print(f"[load_checkpoint] WARNING: No config found in checkpoint! Attempting to infer from state_dict...")
        cfg = infer_config_from_state_dict(sd)
        if cfg:
            print(f"[load_checkpoint] Inferred config: {cfg}")
        else:
            print(f"[load_checkpoint] Could not infer any config from state_dict!")

    return {"state_dict": sd, "config": cfg}


def build_model_from_config(config: Dict[str, Any], input_dim: int, num_classes: int) -> MLP:
    width = int(config.get("width", 512))    # default 512
    depth = int(config.get("depth", 6))      # default 4
    hash_bits = int(config.get("hash_bits", 22))
    hash_scale = float(config.get("hash_scale", 0.9))
    perm_mode = str(config.get("perm_mode", "affine"))
    block_size = int(config.get("block_size", 8))
    use_inverse = bool(int(config.get("use_inverse", 0)))
    mode = str(config.get("mode", "AB"))
    ktr_layers = parse_layers(str(config.get("ktr_layers", "")))
    bank_size = int(config.get("bank_size", 4096))
    key_shift_a = int(config.get("key_shift_a", 0))
    key_shift_b = int(config.get("key_shift_b", 20))
    seed = int(config.get("seed", 0))

    hasher = InputHasher(input_dim=input_dim, bits=hash_bits, scale=hash_scale, seed=seed + 1234)

    ktr_dict = nn.ModuleDict()
    for li in ktr_layers:
        if perm_mode == "affine":
            salt = (seed + 10007 * li) & 0x7FFFFFFF
            permuter = AffinePermuter(
                width=width,
                salt=salt,
                key_shift_a=key_shift_a + 3 * li,
                key_shift_b=key_shift_b + 5 * li,
            )
        else:
            permuter = BankPermuter(width=width, bank_size=bank_size, seed=seed + 5000 + 97 * li)

        ktr_dict[str(li)] = KTRLayer(
            width=width,
            block_size=block_size,
            permuter=permuter,
            use_inverse=use_inverse,
            mode=mode,
        )

    return MLP(
        input_dim=input_dim,
        width=width,
        depth=depth,
        num_classes=num_classes,
        hasher=hasher,
        ktr_layers=ktr_dict,
    )


# -------------------------
# Loader helpers
# -------------------------
def make_subset_indices(n_total: int, n_take: int, seed: int) -> np.ndarray:
    n_take = min(n_total, n_take)
    rng = np.random.default_rng(seed)
    return rng.choice(np.arange(n_total), size=n_take, replace=False)


def make_loader(ds, indices: Optional[np.ndarray], batch_size: int, num_workers: int) -> DataLoader:
    if indices is not None:
        ds = Subset(ds, indices.tolist())
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )


def amp_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if device.type == "cuda" and amp_dtype is not None:
        return torch.cuda.amp.autocast(dtype=amp_dtype)
    return nullcontext()


# -------------------------
# A) Margins
# -------------------------
@torch.no_grad()
def compute_margins(
    model: MLP,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, Any]:
    model.eval()
    margins = []
    losses = []
    acc_n = 0
    total = 0

    with amp_ctx(device, amp_dtype):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if dataset.lower() == "svhn":
                y = normalize_svhn_labels(y)

            logits = model(x, topk=topk)
            loss = F.cross_entropy(logits, y, reduction="none")
            pred = logits.argmax(dim=1)
            acc_n += (pred == y).sum().item()
            total += y.numel()

            ly = logits.gather(1, y.view(-1, 1)).squeeze(1)
            tmp = logits.clone()
            tmp.scatter_(1, y.view(-1, 1), -1e9)
            lmax = tmp.max(dim=1).values
            m = (ly - lmax).float().detach().cpu().numpy()
            margins.append(m)
            losses.append(loss.float().detach().cpu().numpy())

    margins = np.concatenate(margins, axis=0) if margins else np.zeros((0,), dtype=np.float32)
    losses = np.concatenate(losses, axis=0) if losses else np.zeros((0,), dtype=np.float32)
    out = {
        "acc": float(acc_n / max(1, total)),
        "loss": float(losses.mean()) if losses.size else 0.0,
        "margin_mean": float(margins.mean()) if margins.size else 0.0,
        "margin_median": float(np.median(margins)) if margins.size else 0.0,
        "margin_q10": float(np.quantile(margins, 0.10)) if margins.size else 0.0,
        "margin_q25": float(np.quantile(margins, 0.25)) if margins.size else 0.0,
        "margin_q75": float(np.quantile(margins, 0.75)) if margins.size else 0.0,
        "margin_q90": float(np.quantile(margins, 0.90)) if margins.size else 0.0,
        "margin_neg_frac": float((margins < 0).mean()) if margins.size else 0.0,
        "n": int(margins.size),
    }
    return out


# -------------------------
# Routing codes: entropy H(C)
# -------------------------
def fnv1a_hash_uint16_matrix(codes_u16: np.ndarray) -> np.ndarray:
    fnv_offset = np.uint64(1469598103934665603)
    fnv_prime = np.uint64(1099511628211)
    h = np.full((codes_u16.shape[0],), fnv_offset, dtype=np.uint64)
    for j in range(codes_u16.shape[1]):
        v = codes_u16[:, j].astype(np.uint64) + np.uint64(1)
        h ^= v
        h *= fnv_prime
    return h


def routing_entropy_and_uniques(hashes: np.ndarray) -> Dict[str, Any]:
    if hashes.size == 0:
        return {"n": 0, "unique": 0, "entropy_bits": 0.0, "top_mass": []}
    vals, counts = np.unique(hashes, return_counts=True)
    p = counts.astype(np.float64) / counts.sum()
    H = -np.sum(p * np.log2(p + 1e-12))
    top = np.sort(p)[::-1][:10].tolist()
    return {
        "n": int(hashes.size),
        "unique": int(vals.size),
        "entropy_bits": float(H),
        "top_mass": [float(x) for x in top],
    }


# -------------------------
# Extra metrics: input Jacobian, local Lipschitz, routing flips
# -------------------------
def logits_forward(model: nn.Module, x: torch.Tensor, topk: int) -> torch.Tensor:
    # generic wrapper: supports models that require topk or not
    try:
        return model(x, topk=topk)
    except TypeError:
        return model(x)


@torch.no_grad()
def extract_routing_code(model: nn.Module, x: torch.Tensor, topk: int) -> torch.Tensor:
    """
    Returns routing code C(x) for KTR layers.

    Definition used here:
      For each KTR layer ℓ, for each block j, take the winner index within block (top-1 winner).
      Concatenate across blocks and layers => integer vector per sample.

    Output:
      codes: LongTensor [B, L_total_blocks]
        where L_total_blocks = sum_{ℓ in KTR layers} (width / block_size)
      Each entry is in [0, block_size-1] representing argmax within that block.

    Note:
      If a KTR layer is in Mode B (key-only), we fall back to a 4x uint16 chunk
      representation of the key so routing stability still makes sense.
    """
    if not hasattr(model, "ktr_layers"):
        return torch.zeros((x.size(0), 0), device=x.device, dtype=torch.long)

    code_layers = sorted([int(k) for k in model.ktr_layers.keys()])
    if not code_layers:
        return torch.zeros((x.size(0), 0), device=x.device, dtype=torch.long)

    _, codes, _ = model.forward_with_codes_and_gates(
        x, topk=topk, code_layers=code_layers, gate_layers=[]
    )

    pieces: List[torch.Tensor] = []
    for li in code_layers:
        c = codes.get(li, None)
        if c is None:
            continue
        if c.dim() == 1:
            key64 = c.to(torch.long)
            chunk0 = (key64 & 0xFFFF)
            chunk1 = ((key64 >> 16) & 0xFFFF)
            chunk2 = ((key64 >> 32) & 0xFFFF)
            chunk3 = ((key64 >> 48) & 0xFFFF)
            pieces.append(torch.stack([chunk0, chunk1, chunk2, chunk3], dim=1))
        else:
            pieces.append(c.to(torch.long))

    if not pieces:
        return torch.zeros((x.size(0), 0), device=x.device, dtype=torch.long)
    return torch.cat(pieces, dim=1)


def jacobian_frobenius_norm_per_sample(
    model: nn.Module,
    x: torch.Tensor,
    topk: int,
    max_samples: int,
) -> torch.Tensor:
    """
    Compute || d logits / d x ||_F for up to max_samples from a batch.
    Returns tensor [m] of per-sample Jacobian Frobenius norms.

    Implementation uses torch.autograd.functional.jacobian per sample for correctness.
    This is expensive; we cap per-batch samples with max_samples.
    """
    model.eval()
    B = x.size(0)
    m = min(B, max_samples)

    x_small = x[:m].clone().detach().requires_grad_(True)  # [m,C,H,W] or [m,D]
    norms = []

    for i in range(m):
        xi = x_small[i:i + 1]  # [1,...]

        def f_inp(inp):
            logits = logits_forward(model, inp, topk=topk)  # [1,num_classes]
            return logits.squeeze(0)

        # Jacobian: [num_classes, *x_shape]
        J = torch.autograd.functional.jacobian(f_inp, xi, create_graph=False)
        # Flatten input dims
        Jflat = J.reshape(J.shape[0], -1)  # [C, D]
        frob = torch.linalg.norm(Jflat, ord="fro")
        norms.append(frob.detach())

    return torch.stack(norms, dim=0)  # [m]


@torch.no_grad()
def local_lipschitz_fd(
    model: nn.Module,
    x: torch.Tensor,
    topk: int,
    sigma: float,
    mc: int,
    clamp01: bool = True,
) -> torch.Tensor:
    """
    For each sample in batch:
      estimate E[ ||f(x+η)-f(x)|| / ||η|| ] over mc draws η ~ N(0, sigma^2 I)
    Returns tensor [B] (mean across mc).
    """
    model.eval()
    B = x.size(0)
    fx = logits_forward(model, x, topk=topk)  # [B,C]
    acc = torch.zeros((B,), device=x.device, dtype=torch.float32)

    for _ in range(mc):
        eta = torch.randn_like(x) * sigma
        x2 = x + eta
        if clamp01:
            x2 = x2.clamp(0.0, 1.0)
        fx2 = logits_forward(model, x2, topk=topk)
        num = torch.linalg.norm((fx2 - fx), ord=2, dim=1)  # [B]
        den = torch.linalg.norm(eta.reshape(B, -1), ord=2, dim=1).clamp_min(1e-12)
        acc += (num / den)

    return acc / float(mc)


@torch.no_grad()
def routing_flip_rate(
    model: nn.Module,
    x: torch.Tensor,
    topk: int,
    sigma: float,
    mc: int,
    clamp01: bool = True,
) -> torch.Tensor:
    """
    For each sample in batch:
      estimate Pr[C(x+η) != C(x)] over mc noise draws.
    Returns tensor [B] of flip probabilities.
    """
    model.eval()
    code0 = extract_routing_code(model, x, topk=topk)  # [B, L]
    B = x.size(0)
    flips = torch.zeros((B,), device=x.device, dtype=torch.float32)

    for _ in range(mc):
        eta = torch.randn_like(x) * sigma
        x2 = x + eta
        if clamp01:
            x2 = x2.clamp(0.0, 1.0)
        code2 = extract_routing_code(model, x2, topk=topk)
        diff = (code2 != code0).any(dim=1).float()  # [B] any block/layer differs
        flips += diff

    return flips / float(mc)


def summarize_tensor_stats(x: torch.Tensor) -> Dict[str, float]:
    if x.numel() == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "median": 0.0, "q10": 0.0, "q90": 0.0}
    v = x.detach().cpu().numpy().astype(np.float64)
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=0)),
        "median": float(np.median(v)),
        "q10": float(np.quantile(v, 0.10)),
        "q90": float(np.quantile(v, 0.90)),
    }


def collect_metric_over_loader(
    loader: DataLoader,
    device: torch.device,
    max_samples_total: int,
    fn,
) -> torch.Tensor:
    vals = []
    n = 0
    for x, _ in loader:
        if n >= max_samples_total:
            break
        x = x.to(device, non_blocking=True)
        if x.size(0) + n > max_samples_total:
            x = x[: max_samples_total - n]
        v = fn(x)
        vals.append(v.detach().cpu())
        n += int(v.numel())
    if not vals:
        return torch.zeros((0,), dtype=torch.float32)
    return torch.cat(vals, dim=0)


@torch.no_grad()
def collect_routing_hashes(
    model: MLP,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    amp_dtype: Optional[torch.dtype],
    code_layers: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_hashes, all_y, all_loss, all_pred = [], [], [], []

    with amp_ctx(device, amp_dtype):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if dataset.lower() == "svhn":
                y = normalize_svhn_labels(y)

            logits, codes, _ = model.forward_with_codes_and_gates(
                x, topk=topk, code_layers=code_layers, gate_layers=[]
            )
            loss = F.cross_entropy(logits, y, reduction="none").float().detach().cpu().numpy()
            pred = logits.argmax(dim=1).detach().cpu().numpy().astype(np.int64)

            pieces = []
            for li in code_layers:
                c = codes.get(li, None)
                if c is None:
                    continue
                if c.dim() == 1:
                    key64 = c.to(torch.long).detach().cpu().numpy().astype(np.uint64)
                    chunk0 = (key64 & 0xFFFF).astype(np.uint16)
                    chunk1 = ((key64 >> 16) & 0xFFFF).astype(np.uint16)
                    chunk2 = ((key64 >> 32) & 0xFFFF).astype(np.uint16)
                    chunk3 = ((key64 >> 48) & 0xFFFF).astype(np.uint16)
                    pieces.append(np.stack([chunk0, chunk1, chunk2, chunk3], axis=1))
                else:
                    pieces.append(c.detach().cpu().numpy().astype(np.uint16))

            if not pieces:
                code_mat = np.zeros((y.numel(), 1), dtype=np.uint16)
            else:
                code_mat = np.concatenate(pieces, axis=1).astype(np.uint16)

            h = fnv1a_hash_uint16_matrix(code_mat)
            all_hashes.append(h)
            all_y.append(y.detach().cpu().numpy().astype(np.int64))
            all_loss.append(loss)
            all_pred.append(pred)

    hashes = np.concatenate(all_hashes, axis=0) if all_hashes else np.zeros((0,), dtype=np.uint64)
    ys = np.concatenate(all_y, axis=0) if all_y else np.zeros((0,), dtype=np.int64)
    losses = np.concatenate(all_loss, axis=0) if all_loss else np.zeros((0,), dtype=np.float32)
    preds = np.concatenate(all_pred, axis=0) if all_pred else np.zeros((0,), dtype=np.int64)
    return hashes, ys, losses, preds


def seen_unseen_stats(
    train_hashes: np.ndarray,
    test_hashes: np.ndarray,
    test_labels: np.ndarray,
    test_losses: np.ndarray,
    test_preds: np.ndarray,
) -> Dict[str, Any]:
    train_set = set(train_hashes.tolist())
    seen = np.array([h in train_set for h in test_hashes.tolist()], dtype=bool)
    if test_hashes.size == 0:
        return {"seen_frac": 0.0}

    def agg(mask: np.ndarray) -> Dict[str, float]:
        if mask.sum() == 0:
            return {"n": 0, "acc": 0.0, "loss": 0.0}
        acc = float((test_preds[mask] == test_labels[mask]).mean())
        loss = float(test_losses[mask].mean())
        return {"n": int(mask.sum()), "acc": acc, "loss": loss}

    return {
        "seen_frac": float(seen.mean()),
        "seen": agg(seen),
        "unseen": agg(~seen),
    }


# -------------------------
# Gate / bundle proxies
# -------------------------
def _center_gram(K: torch.Tensor) -> torch.Tensor:
    # K: [n,n]
    n = K.size(0)
    mean_row = K.mean(dim=1, keepdim=True)
    mean_col = K.mean(dim=0, keepdim=True)
    mean_all = K.mean()
    return K - mean_row - mean_col + mean_all


def effective_rank_from_centered(Kc: torch.Tensor, eps: float = 1e-12) -> float:
    # effrank = (tr(Kc)^2) / ||Kc||_F^2
    tr = torch.trace(Kc)
    fro2 = (Kc * Kc).sum()
    return float(((tr * tr) / (fro2 + eps)).detach().cpu().item())


def blockiness_from_kernel(K: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> float:
    # (mean within - mean between) / std(between), excluding diagonal
    device = K.device
    y = y.to(device)
    n = K.size(0)
    yy = y.view(-1, 1)
    same = (yy == yy.t())
    offdiag = ~torch.eye(n, device=device, dtype=torch.bool)
    within = K[same & offdiag]
    between = K[(~same) & offdiag]
    if within.numel() == 0 or between.numel() == 0:
        return 0.0
    mw = within.mean()
    mb = between.mean()
    sb = between.std(unbiased=False) + eps
    return float(((mw - mb) / sb).detach().cpu().item())


def sample_pairs_indices(labels: np.ndarray, m: int, same: bool, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    # returns arrays a,b length <= m
    by_class = {}
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if idx.size > 0:
            by_class[int(c)] = idx

    classes = [c for c, idx in by_class.items() if idx.size >= (2 if same else 1)]
    if len(classes) == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)

    a_list, b_list = [], []
    if same:
        valid = [c for c in classes if by_class[c].size >= 2]
        if not valid:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
        for _ in range(m):
            c = int(rng.choice(valid))
            idx = by_class[c]
            i, j = rng.choice(idx, size=2, replace=False)
            a_list.append(int(i))
            b_list.append(int(j))
    else:
        if len(classes) < 2:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
        for _ in range(m):
            c1, c2 = rng.choice(classes, size=2, replace=False)
            i = int(rng.choice(by_class[int(c1)]))
            j = int(rng.choice(by_class[int(c2)]))
            a_list.append(i)
            b_list.append(j)

    return np.array(a_list, dtype=np.int64), np.array(b_list, dtype=np.int64)


def mean_hamming_pairs(G_bool: torch.Tensor, y: torch.Tensor, pairs: int, same: bool, seed: int) -> float:
    # G_bool: [n,d] bool on device; y: [n] long
    n = G_bool.size(0)
    if n < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    labels = y.detach().cpu().numpy().astype(np.int64)
    a, b = sample_pairs_indices(labels, pairs, same=same, rng=rng)
    if a.size == 0:
        return 0.0

    device = G_bool.device
    a_t = torch.from_numpy(a).to(device=device, dtype=torch.long)
    b_t = torch.from_numpy(b).to(device=device, dtype=torch.long)
    diff = (G_bool[a_t] ^ G_bool[b_t]).float().mean(dim=1)  # [m]
    return float(diff.mean().detach().cpu().item())


def gate_entropy_stats(G_bool: torch.Tensor) -> Dict[str, float]:
    # per-neuron binary entropy averaged
    # G_bool: [n,d]
    G = G_bool.float()
    p = G.mean(dim=0).clamp(1e-6, 1 - 1e-6)
    ent = -(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))
    return {
        "unit_entropy_mean_bits": float(ent.mean().detach().cpu().item()),
        "unit_entropy_median_bits": float(ent.median().detach().cpu().item()),
    }


def gate_pattern_entropy_bits(G_bool: torch.Tensor) -> Dict[str, Any]:
    # entropy over full row patterns; uses packbits on CPU.
    G = G_bool.detach().cpu().numpy().astype(np.uint8)  # [n,d]
    if G.size == 0:
        return {"pattern_entropy_bits": 0.0, "unique_patterns": 0}
    packed = np.packbits(G, axis=1)  # [n, d/8]
    uniq, counts = np.unique(packed, axis=0, return_counts=True)
    p = counts.astype(np.float64) / counts.sum()
    H = -np.sum(p * np.log2(p + 1e-12))
    return {"pattern_entropy_bits": float(H), "unique_patterns": int(uniq.shape[0])}


@torch.no_grad()
def collect_gates_for_layers(
    model: MLP,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    amp_dtype: Optional[torch.dtype],
    gate_layers: List[int],
) -> Tuple[Dict[int, torch.Tensor], torch.Tensor]:
    """
    Returns:
      gates_by_layer: {ℓ: bool tensor [N,width] on device}
      labels: long [N] on device
    """
    model.eval()
    gates_accum: Dict[int, List[torch.Tensor]] = {li: [] for li in gate_layers}
    ys = []

    with amp_ctx(device, amp_dtype):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if dataset.lower() == "svhn":
                y = normalize_svhn_labels(y)

            _, _, gates = model.forward_with_codes_and_gates(
                x, topk=topk, code_layers=[], gate_layers=gate_layers
            )
            ys.append(y)
            for li in gate_layers:
                g = gates.get(li, None)
                if g is not None:
                    gates_accum[li].append(g.to(torch.bool))

    y_all = torch.cat(ys, dim=0) if ys else torch.zeros((0,), device=device, dtype=torch.long)
    out: Dict[int, torch.Tensor] = {}
    for li in gate_layers:
        if gates_accum[li]:
            out[li] = torch.cat(gates_accum[li], dim=0)
        else:
            out[li] = torch.zeros((0, model.width), device=device, dtype=torch.bool)
    return out, y_all


@torch.no_grad()
def gate_bundle_metrics_for_layer(
    G_bool: torch.Tensor,
    y: torch.Tensor,
    pairs: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Compute bundle-ish metrics from gates:
      - density
      - per-neuron entropy + pattern entropy
      - kernel effrank (centered)
      - kernel blockiness
      - within/between hamming (sampled)
    """
    n, d = G_bool.shape
    if n == 0:
        return {"n": 0, "d": int(d)}

    # density
    active_per_sample = G_bool.float().sum(dim=1)
    density = active_per_sample.mean() / float(max(1, d))

    # entropy
    ent_unit = gate_entropy_stats(G_bool)
    ent_pat = gate_pattern_entropy_bits(G_bool)

    # kernel metrics (G G^T)
    G = G_bool.float()
    K = G @ G.t()  # [n,n]
    Kc = _center_gram(K)
    effrank = effective_rank_from_centered(Kc)
    blk = blockiness_from_kernel(K, y)

    # hamming distances
    within_h = mean_hamming_pairs(G_bool, y, pairs=pairs, same=True, seed=seed + 10)
    between_h = mean_hamming_pairs(G_bool, y, pairs=pairs, same=False, seed=seed + 20)

    return {
        "n": int(n),
        "d": int(d),
        "active_mean": float(active_per_sample.mean().detach().cpu().item()),
        "density_mean": float(density.detach().cpu().item()) if torch.is_tensor(density) else float(density),
        **ent_unit,
        **ent_pat,
        "kernel_effrank": float(effrank),
        "kernel_blockiness": float(blk),
        "within_class_hamming": float(within_h),
        "between_class_hamming": float(between_h),
    }


# -------------------------
# Routing sharpness (input noise)
# -------------------------
@torch.no_grad()
def routing_code_change_fraction_input_noise(
    model: MLP,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    amp_dtype: Optional[torch.dtype],
    code_layers: List[int],
    eps: float,
    mc: int,
    seed: int,
) -> Dict[str, Any]:
    model.eval()
    base_hashes, _, _, _ = collect_routing_hashes(model, loader, device, dataset, topk, amp_dtype, code_layers)
    if base_hashes.size == 0:
        return {"eps": float(eps), "mc": int(mc), "change_frac_mean": 0.0, "change_frac_std": 0.0}

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    fracs = []
    for _ in range(mc):
        all_hashes = []
        with amp_ctx(device, amp_dtype):
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=rng) * float(eps)
                xn = torch.clamp(x + noise, 0.0, 1.0)

                logits, codes, _ = model.forward_with_codes_and_gates(
                    xn, topk=topk, code_layers=code_layers, gate_layers=[]
                )

                pieces = []
                for li in code_layers:
                    c = codes.get(li, None)
                    if c is None:
                        continue
                    if c.dim() == 1:
                        key64 = c.to(torch.long).detach().cpu().numpy().astype(np.uint64)
                        chunk0 = (key64 & 0xFFFF).astype(np.uint16)
                        chunk1 = ((key64 >> 16) & 0xFFFF).astype(np.uint16)
                        chunk2 = ((key64 >> 32) & 0xFFFF).astype(np.uint16)
                        chunk3 = ((key64 >> 48) & 0xFFFF).astype(np.uint16)
                        pieces.append(np.stack([chunk0, chunk1, chunk2, chunk3], axis=1))
                    else:
                        pieces.append(c.detach().cpu().numpy().astype(np.uint16))

                if not pieces:
                    code_mat = np.zeros((xn.size(0), 1), dtype=np.uint16)
                else:
                    code_mat = np.concatenate(pieces, axis=1).astype(np.uint16)

                h = fnv1a_hash_uint16_matrix(code_mat)
                all_hashes.append(h)

        noisy_hashes = np.concatenate(all_hashes, axis=0)
        fracs.append(float((noisy_hashes != base_hashes).mean()))

    fracs = np.array(fracs, dtype=np.float64)
    return {
        "eps": float(eps),
        "mc": int(mc),
        "change_frac_mean": float(fracs.mean()),
        "change_frac_std": float(fracs.std(ddof=0)),
    }


# -------------------------
# Weight perturbations: sharpness + routing stability + PAC-Bayes
# -------------------------
def parameters_to_vector_fp32(model: nn.Module) -> torch.Tensor:
    vec = torch.nn.utils.parameters_to_vector([p for p in model.parameters()]).detach()
    return vec.float()


def vector_to_parameters_(model: nn.Module, vec: torch.Tensor):
    torch.nn.utils.vector_to_parameters(vec, [p for p in model.parameters()])


@torch.no_grad()
def eval_loss_acc(
    model: MLP,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    amp_dtype: Optional[torch.dtype],
) -> Tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    with amp_ctx(device, amp_dtype):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if dataset.lower() == "svhn":
                y = normalize_svhn_labels(y)
            logits = model(x, topk=topk)
            loss = F.cross_entropy(logits, y, reduction="sum")
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            loss_sum += float(loss.detach().cpu().item())
            total += y.numel()
    return float(loss_sum / max(1, total)), float(correct / max(1, total))


def parse_float_list(s: str) -> List[float]:
    s = (s or "").strip()
    if not s:
        return []
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def weight_sharpness_gaussian(
    model: MLP,
    base_vec: torch.Tensor,
    sigmas: List[float],
    mc: int,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    amp_dtype: Optional[torch.dtype],
    seed: int,
) -> Dict[str, Any]:
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    out = {}
    vector_to_parameters_(model, base_vec)
    base_loss, base_acc = eval_loss_acc(model, loader, device, dataset, topk, amp_dtype)
    out["baseline"] = {"loss": base_loss, "acc": base_acc}

    d = base_vec.numel()
    for sigma in sigmas:
        sigma = float(sigma)
        if sigma == 0.0:
            out[str(sigma)] = {
                "loss_mean": base_loss, "acc_mean": base_acc,
                "loss_std": 0.0, "acc_std": 0.0,
                "delta_loss": 0.0, "delta_acc": 0.0
            }
            continue

        losses, accs = [], []
        for _ in range(mc):
            noise = torch.randn(d, device=device, generator=rng, dtype=torch.float32) * sigma
            v = base_vec.to(device=device, dtype=torch.float32) + noise
            vector_to_parameters_(model, v)
            l, a = eval_loss_acc(model, loader, device, dataset, topk, amp_dtype)
            losses.append(l)
            accs.append(a)

        losses = np.array(losses, dtype=np.float64)
        accs = np.array(accs, dtype=np.float64)
        out[str(sigma)] = {
            "loss_mean": float(losses.mean()),
            "loss_std": float(losses.std(ddof=0)),
            "acc_mean": float(accs.mean()),
            "acc_std": float(accs.std(ddof=0)),
            "delta_loss": float(losses.mean() - base_loss),
            "delta_acc": float(accs.mean() - base_acc),
        }

    vector_to_parameters_(model, base_vec)
    return out


@torch.no_grad()
def routing_stability_under_weight_noise(
    model: MLP,
    base_vec: torch.Tensor,
    sigma: float,
    mc: int,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    amp_dtype: Optional[torch.dtype],
    code_layers: List[int],
    seed: int,
) -> Dict[str, Any]:
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    d = base_vec.numel()

    vector_to_parameters_(model, base_vec)
    base_hashes, _, _, _ = collect_routing_hashes(model, loader, device, dataset, topk, amp_dtype, code_layers)
    if base_hashes.size == 0:
        return {"sigma": float(sigma), "mc": int(mc), "change_frac_mean": 0.0, "change_frac_std": 0.0}

    fracs = []
    for _ in range(mc):
        noise = torch.randn(d, device=device, generator=rng, dtype=torch.float32) * float(sigma)
        v = base_vec.to(device=device, dtype=torch.float32) + noise
        vector_to_parameters_(model, v)
        h, _, _, _ = collect_routing_hashes(model, loader, device, dataset, topk, amp_dtype, code_layers)
        fracs.append(float((h != base_hashes).mean()))

    fracs = np.array(fracs, dtype=np.float64)
    vector_to_parameters_(model, base_vec)
    return {
        "sigma": float(sigma),
        "mc": int(mc),
        "change_frac_mean": float(fracs.mean()),
        "change_frac_std": float(fracs.std(ddof=0)),
    }


# -------------------------
# Hessian trace (Hutchinson)
# -------------------------
def hessian_trace_hutchinson(
    model: MLP,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    amp_dtype: Optional[torch.dtype],
    probes: int,
    seed: int,
    max_batches: int,
) -> Dict[str, Any]:
    set_seed(seed)
    model.train(False)
    params = [p for p in model.parameters() if p.requires_grad]

    batches = []
    for bi, (x, y) in enumerate(loader):
        if bi >= max_batches:
            break
        batches.append((x, y))
    if not batches:
        return {"trace": 0.0, "probes": probes, "batches": 0}

    def compute_loss():
        total_loss = 0.0
        total_n = 0
        with amp_ctx(device, amp_dtype):
            for x, y in batches:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                if dataset.lower() == "svhn":
                    y = normalize_svhn_labels(y)
                logits = model(x, topk=topk)
                loss = F.cross_entropy(logits, y, reduction="sum")
                total_loss = total_loss + loss
                total_n += y.numel()
        return total_loss / max(1, total_n)

    vals = []
    for _ in range(probes):
        loss = compute_loss()
        # allow_unused=True for params not used in forward (e.g., unused KTR buffers)
        grads = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True, allow_unused=True)

        vs = []
        for p in params:
            v = torch.empty_like(p, device=device).bernoulli_(0.5).mul_(2).sub_(1)
            vs.append(v)

        gv = None
        for g, v in zip(grads, vs):
            if g is not None:  # skip unused params
                term = (g * v).sum()
                gv = term if gv is None else (gv + term)

        if gv is None:
            # No gradients computed (all params unused)
            vals.append(0.0)
            del loss, grads, vs
            continue

        hv = torch.autograd.grad(gv, params, retain_graph=False, allow_unused=True)
        vHv = 0.0
        for h, v in zip(hv, vs):
            if h is not None:  # skip unused params
                vHv += float((h * v).sum().detach().cpu().item())
        vals.append(vHv)

        del loss, grads, hv, vs, gv

    vals = np.array(vals, dtype=np.float64)
    return {
        "trace": float(vals.mean()),
        "trace_std": float(vals.std(ddof=0)),
        "probes": int(probes),
        "batches": int(len(batches)),
    }


# -------------------------
# PAC-Bayes (Seeger-style)
# -------------------------
def kl_gauss_iso(w: torch.Tensor, sigma_p: float, sigma_q: float) -> float:
    d = w.numel()
    sp2 = float(sigma_p) ** 2
    sq2 = float(sigma_q) ** 2
    w2 = float((w.float() ** 2).sum().detach().cpu().item())
    term1 = w2 / (2.0 * sp2)
    term2 = 0.5 * d * (sq2 / sp2 - 1.0 - math.log(max(1e-30, sq2 / sp2)))
    return float(term1 + term2)


def kl_binary(p: float, q: float) -> float:
    eps = 1e-12
    p = min(max(p, eps), 1 - eps)
    q = min(max(q, eps), 1 - eps)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def inv_kl_upper(p_hat: float, c: float, tol: float = 1e-6) -> float:
    lo = p_hat
    hi = 1.0 - 1e-12
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if kl_binary(p_hat, mid) <= c:
            lo = mid      # feasible -> raise lower bound
        else:
            hi = mid      # infeasible -> lower upper bound
        if hi - lo < tol:
            break
    return lo



@torch.no_grad()
def empirical_gibbs_risk(
    model: MLP,
    base_vec: torch.Tensor,
    sigma_post: float,
    mc: int,
    loader: DataLoader,
    device: torch.device,
    dataset: str,
    topk: int,
    amp_dtype: Optional[torch.dtype],
    seed: int,
) -> float:
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    d = base_vec.numel()

    errs = []
    for _ in range(mc):
        noise = torch.randn(d, device=device, generator=rng, dtype=torch.float32) * float(sigma_post)
        v = base_vec.to(device=device, dtype=torch.float32) + noise
        vector_to_parameters_(model, v)

        model.eval()
        total = 0
        wrong = 0
        with amp_ctx(device, amp_dtype):
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                if dataset.lower() == "svhn":
                    y = normalize_svhn_labels(y)
                logits = model(x, topk=topk)
                pred = logits.argmax(dim=1)
                wrong += int((pred != y).sum().item())
                total += y.numel()
        errs.append(wrong / max(1, total))

    vector_to_parameters_(model, base_vec)
    return float(np.mean(errs))


def pac_bayes_seeger_bound(emp_risk: float, kl_qp: float, n: int, delta: float) -> float:
    if n <= 0:
        return 1.0
    c = (kl_qp + math.log((2.0 * math.sqrt(max(1.0, n))) / max(1e-12, delta))) / float(n)
    return inv_kl_upper(emp_risk, c)


# -------------------------
# Router/weights description length proxy
# -------------------------
def parameter_bitcount(model: nn.Module) -> Dict[str, Any]:
    param_bits = 0
    param_count = 0
    for p in model.parameters():
        param_count += p.numel()
        bits = 32
        if p.dtype in (torch.float16, torch.bfloat16):
            bits = 16
        elif p.dtype == torch.float64:
            bits = 64
        param_bits += p.numel() * bits

    router_bits = 0
    router_tensors = []
    for name, buf in model.named_buffers():
        if ("hasher." in name) or ("permuter" in name) or (".perms" in name) or (".R" in name) or (".bitw" in name):
            router_tensors.append((name, buf))
    for name, b in router_tensors:
        bits = 32
        if b.dtype in (torch.float16, torch.bfloat16):
            bits = 16
        elif b.dtype in (torch.float64,):
            bits = 64
        elif b.dtype in (torch.int64, torch.long):
            bits = 64
        elif b.dtype in (torch.int32,):
            bits = 32
        elif b.dtype in (torch.int16,):
            bits = 16
        elif b.dtype in (torch.uint8, torch.bool):
            bits = 8
        router_bits += b.numel() * bits

    return {
        "param_count": int(param_count),
        "param_bits": int(param_bits),
        "param_megabytes": float(param_bits / 8 / 1e6),
        "router_bits": int(router_bits),
        "router_megabytes": float(router_bits / 8 / 1e6),
        "router_tensors": [{"name": n, "shape": list(t.shape), "dtype": str(t.dtype)} for n, t in router_tensors],
    }


# -------------------------
# Gate layer selection
# -------------------------
def choose_gate_layers(gate_layers_arg: str, cfg: Dict[str, Any], depth: int) -> List[int]:
    gate_layers_arg = (gate_layers_arg or "ktr").strip().lower()
    if gate_layers_arg == "ktr":
        return parse_layers(str(cfg.get("ktr_layers", "")))
    if gate_layers_arg == "all":
        return list(range(1, depth + 1))
    # comma list
    return parse_layers(gate_layers_arg)


# -------------------------
# Evaluation for one model
# -------------------------
def get_eval_topk(cfg: Dict[str, Any], override: Optional[int]) -> int:
    """
    Decide which top-k to use at evaluation.
    - If override is provided (per-model eval_topk), always use that.
    - Else, require that the checkpoint/config provides a topk_end field.
      We no longer silently default to 1, since that can radically
      change behavior compared to training-time inference.
    """
    if override is not None:
        return int(override)
    if "topk_end" not in cfg:
        raise RuntimeError(
            "Cannot determine eval top-k: neither eval_topk override nor 'topk_end' "
            "present in checkpoint config. Ensure your training script saves "
            "topk_end in model_config, or set eval_topk explicitly."
        )
    return int(cfg["topk_end"])


def evaluate_one_model(
    name: str,
    ckpt_path: str,
    train_ds,
    test_ds,
    input_dim: int,
    num_classes: int,
    args,
) -> Dict[str, Any]:
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    cfg = ckpt.get("config", {}) or {}

    # allow forcing / overriding config fields
    if getattr(args, 'force_width', None) is not None:
        cfg["width"] = int(args.force_width)
    if getattr(args, 'force_depth', None) is not None:
        cfg["depth"] = int(args.force_depth)
    if getattr(args, 'force_ktr_layers', None) is not None:
        cfg["ktr_layers"] = str(args.force_ktr_layers)
    if getattr(args, 'force_block_size', None) is not None:
        cfg["block_size"] = int(args.force_block_size)
    if getattr(args, 'force_mode', None) is not None:
        cfg["mode"] = str(args.force_mode)
    if getattr(args, 'force_perm_mode', None) is not None:
        cfg["perm_mode"] = str(args.force_perm_mode)
    if getattr(args, 'force_use_inverse', None) is not None:
        cfg["use_inverse"] = int(args.force_use_inverse)

    # Validate critical KTR-related fields BEFORE building model:
    # we do NOT want to silently guess these when KTR layers exist.
    ktr_layers_list = parse_layers(str(cfg.get("ktr_layers", "")))
    critical_missing: List[str] = []
    if ktr_layers_list:
        for key in ["block_size", "use_inverse", "mode", "perm_mode", "key_shift_a", "key_shift_b", "seed", "topk_end"]:
            if key not in cfg:
                critical_missing.append(key)
    if critical_missing:
        raise RuntimeError(
            f"Checkpoint config for '{name}' is missing critical KTR fields {critical_missing}. "
            f"Either (a) train with a script that saves these in model_config, or "
            f"(b) provide them explicitly via per-model overrides / force_*. "
            f"We no longer default or infer these because that can corrupt routing."
        )

    # Print final config being used
    print(f"[config] Final config for model build: {cfg}")

    model = build_model_from_config(cfg, input_dim=input_dim, num_classes=num_classes)

    # Load state_dict with validation
    msg = model.load_state_dict(ckpt["state_dict"], strict=False)

    # Print load stats
    print(f"[load] missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")
    if len(msg.missing_keys) > 0:
        print(f"[load] missing examples: {msg.missing_keys[:20]}")
    if len(msg.unexpected_keys) > 0:
        print(f"[load] unexpected examples: {msg.unexpected_keys[:20]}")

    # Check if checkpoint has KTR layers but model doesn't
    ckpt_has_ktr = any(k.startswith("ktr_layers.") for k in ckpt["state_dict"].keys())
    model_has_ktr = len(model.ktr_layers) > 0

    if ckpt_has_ktr and not model_has_ktr:
        # Find the KTR layers in checkpoint
        ckpt_ktr_layers = set()
        for k in ckpt["state_dict"].keys():
            if k.startswith("ktr_layers."):
                parts = k.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    ckpt_ktr_layers.add(int(parts[1]))
        raise RuntimeError(
            f"CRITICAL: Checkpoint contains KTR layers {sorted(ckpt_ktr_layers)} "
            f"but evaluator built NONE (ktr_layers=[]). "
            f"This will produce garbage results! "
            f"Set force_ktr_layers='{','.join(str(x) for x in sorted(ckpt_ktr_layers))}' "
            f"and also set force_mode, force_block_size."
        )

    if not ckpt_has_ktr and model_has_ktr:
        print(f"[load] WARNING: Evaluator built KTR layers but checkpoint has none. "
              f"This might be a baseline model.")

    # Fail fast if too many missing keys
    if len(msg.missing_keys) > 50:
        raise RuntimeError(
            f"Checkpoint did not load properly: {len(msg.missing_keys)} missing keys. "
            f"Examples: {msg.missing_keys[:10]}. "
            f"This likely means the checkpoint architecture doesn't match. "
            f"Check force_* config options."
        )

    # Warn if unexpected keys (might indicate architecture mismatch)
    if len(msg.unexpected_keys) > 0:
        print(f"[load] WARNING: {len(msg.unexpected_keys)} unexpected keys - possible architecture mismatch")
        print(f"[load] Unexpected: {msg.unexpected_keys}")

    device = torch.device(args.device)
    model = model.to(device)

    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model, mode="max-autotune")

    amp_dtype = None
    if args.amp_dtype == "bf16": amp_dtype = torch.bfloat16
    elif args.amp_dtype == "fp16": amp_dtype = torch.float16
    elif args.amp_dtype == "none": amp_dtype = None
    else: raise ValueError("--amp_dtype bf16|fp16|none")

    # Use model.depth for consistency (not config which may be missing)
    depth = model.depth
    eval_topk = get_eval_topk(cfg, args.eval_topk)

    # subset loaders
    train_idx = make_subset_indices(len(train_ds), args.train_eval_n, seed=args.seed + 1)
    test_idx = make_subset_indices(len(test_ds), args.test_eval_n, seed=args.seed + 2)
    train_loader = make_loader(train_ds, train_idx, args.batch_size, args.num_workers)
    test_loader = make_loader(test_ds, test_idx, args.batch_size, args.num_workers)

    # routing loaders (often bigger)
    rtrain_idx = make_subset_indices(len(train_ds), args.route_eval_n_train, seed=args.seed + 11)
    rtest_idx = make_subset_indices(len(test_ds), args.route_eval_n_test, seed=args.seed + 12)
    rtrain_loader = make_loader(train_ds, rtrain_idx, args.batch_size, args.num_workers)
    rtest_loader = make_loader(test_ds, rtest_idx, args.batch_size, args.num_workers)

    # gate loaders (often medium)
    gtrain_idx = make_subset_indices(len(train_ds), args.gate_subset_n_train, seed=args.seed + 31)
    gtest_idx = make_subset_indices(len(test_ds), args.gate_subset_n_test, seed=args.seed + 32)
    gtrain_loader = make_loader(train_ds, gtrain_idx, args.batch_size, args.num_workers)
    gtest_loader = make_loader(test_ds, gtest_idx, args.batch_size, args.num_workers)

    # extra metrics loader (small)
    metric_idx = make_subset_indices(len(test_ds), args.metric_eval_n, seed=args.seed + 61)
    metric_loader = make_loader(test_ds, metric_idx, args.metric_batch_size, args.num_workers)

    # hessian loader
    h_idx = make_subset_indices(len(train_ds), args.hess_n, seed=args.seed + 21)
    h_loader = make_loader(train_ds, h_idx, args.hess_batch, args.num_workers)

    out: Dict[str, Any] = {
        "name": name,
        "ckpt": ckpt_path,
        "config": cfg,
        "eval_topk": int(eval_topk),
    }

    # A) margins
    out["margins_train"] = compute_margins(model, train_loader, device, args.dataset, eval_topk, amp_dtype)
    out["margins_test"] = compute_margins(model, test_loader, device, args.dataset, eval_topk, amp_dtype)

    # bitcount
    out["bitcount"] = parameter_bitcount(model)

    # base vector for weight perturbations / pac-bayes
    base_vec = parameters_to_vector_fp32(model).to(device)

    # B) weight sharpness
    sigmas = parse_float_list(args.sharp_sigmas)
    if not sigmas:
        sigmas = [0.0, 1e-4, 3e-4, 1e-3]
    out["weight_sharpness"] = weight_sharpness_gaussian(
        model=model,
        base_vec=base_vec,
        sigmas=sigmas,
        mc=args.sharp_mc,
        loader=test_loader if args.sharp_on == "test" else train_loader,
        device=device,
        dataset=args.dataset,
        topk=eval_topk,
        amp_dtype=amp_dtype,
        seed=args.seed + 100,
    )

    # B) Hessian trace
    out["hessian_trace"] = hessian_trace_hutchinson(
        model=model,
        loader=h_loader,
        device=device,
        dataset=args.dataset,
        topk=eval_topk,
        amp_dtype=amp_dtype,
        probes=args.hess_probes,
        seed=args.seed + 200,
        max_batches=max(1, int(math.ceil(args.hess_n / args.hess_batch))),
    )

    # C) routing-code entropy H(C)
    code_layers = parse_layers(str(cfg.get("ktr_layers", "")))
    if code_layers:
        train_hashes, _, _, _ = collect_routing_hashes(model, rtrain_loader, device, args.dataset, eval_topk, amp_dtype, code_layers)
        test_hashes, test_y, test_losses, test_preds = collect_routing_hashes(model, rtest_loader, device, args.dataset, eval_topk, amp_dtype, code_layers)
        out["routing_train"] = routing_entropy_and_uniques(train_hashes)
        out["routing_test"] = routing_entropy_and_uniques(test_hashes)
        out["routing_seen_unseen"] = seen_unseen_stats(train_hashes, test_hashes, test_y, test_losses, test_preds)

        out["routing_sharpness_input"] = routing_code_change_fraction_input_noise(
            model=model,
            loader=rtest_loader,
            device=device,
            dataset=args.dataset,
            topk=eval_topk,
            amp_dtype=amp_dtype,
            code_layers=code_layers,
            eps=args.route_input_eps,
            mc=args.route_input_mc,
            seed=args.seed + 300,
        )

        out["routing_stability_weight"] = routing_stability_under_weight_noise(
            model=model,
            base_vec=base_vec,
            sigma=args.route_weight_sigma,
            mc=args.route_weight_mc,
            loader=rtest_loader,
            device=device,
            dataset=args.dataset,
            topk=eval_topk,
            amp_dtype=amp_dtype,
            code_layers=code_layers,
            seed=args.seed + 400,
        )
    else:
        out["routing_train"] = {"note": "no ktr_layers found; routing metrics skipped"}
        out["routing_test"] = {"note": "no ktr_layers found; routing metrics skipped"}

    # Extra metrics (input Jacobian, local Lipschitz, routing flips)
    if args.jacobian_max_samples_total > 0:
        with torch.enable_grad():
            def _jac_fn(xb: torch.Tensor) -> torch.Tensor:
                return jacobian_frobenius_norm_per_sample(
                    model, xb, topk=eval_topk, max_samples=args.jacobian_max_samples_per_batch
                )
            jac_vals = collect_metric_over_loader(
                metric_loader, device, args.jacobian_max_samples_total, _jac_fn
            )
        out["input_jacobian_frobenius"] = summarize_tensor_stats(jac_vals)
    else:
        out["input_jacobian_frobenius"] = {"note": "skipped (jacobian_max_samples_total <= 0)"}

    if args.local_lipschitz_mc > 0 and args.local_lipschitz_sigma > 0:
        lips_vals = collect_metric_over_loader(
            metric_loader,
            device,
            args.metric_eval_n,
            lambda xb: local_lipschitz_fd(
                model, xb, topk=eval_topk,
                sigma=args.local_lipschitz_sigma,
                mc=args.local_lipschitz_mc,
                clamp01=args.metric_clamp01,
            ),
        )
        out["local_lipschitz_fd"] = summarize_tensor_stats(lips_vals)
    else:
        out["local_lipschitz_fd"] = {"note": "skipped (sigma<=0 or mc<=0)"}

    if code_layers and args.routing_flip_mc > 0 and args.routing_flip_sigma > 0:
        flip_vals = collect_metric_over_loader(
            metric_loader,
            device,
            args.metric_eval_n,
            lambda xb: routing_flip_rate(
                model, xb, topk=eval_topk,
                sigma=args.routing_flip_sigma,
                mc=args.routing_flip_mc,
                clamp01=args.metric_clamp01,
            ),
        )
        out["routing_flip_rate"] = summarize_tensor_stats(flip_vals)
    else:
        out["routing_flip_rate"] = {"note": "skipped (no ktr_layers or sigma/mc<=0)"}

    # D) gate / bundle proxies
    gate_layers = choose_gate_layers(args.gate_layers, cfg, depth=depth)
    out["gate_layers_analyzed"] = [int(x) for x in gate_layers]

    if gate_layers:
        gates_tr, y_tr = collect_gates_for_layers(model, gtrain_loader, device, args.dataset, eval_topk, amp_dtype, gate_layers)
        gates_te, y_te = collect_gates_for_layers(model, gtest_loader, device, args.dataset, eval_topk, amp_dtype, gate_layers)

        gate_metrics_train = {}
        gate_metrics_test = {}
        for li in gate_layers:
            Gtr = gates_tr[li]
            Gte = gates_te[li]
            gate_metrics_train[str(li)] = gate_bundle_metrics_for_layer(Gtr, y_tr, pairs=args.gate_pairs, seed=args.seed + 1000 + li)
            gate_metrics_test[str(li)] = gate_bundle_metrics_for_layer(Gte, y_te, pairs=args.gate_pairs, seed=args.seed + 2000 + li)

        out["gate_bundle_metrics"] = {"train": gate_metrics_train, "test": gate_metrics_test}
    else:
        out["gate_bundle_metrics"] = {"note": "no gate layers selected"}

    # E) PAC-Bayes
    if args.pac_n > 0:
        pac_idx = make_subset_indices(len(train_ds), args.pac_n, seed=args.seed + 51)
        pac_loader = make_loader(train_ds, pac_idx, args.batch_size, args.num_workers)

        emp = empirical_gibbs_risk(
            model=model,
            base_vec=base_vec,
            sigma_post=args.pac_sigma_post,
            mc=args.pac_mc,
            loader=pac_loader,
            device=device,
            dataset=args.dataset,
            topk=eval_topk,
            amp_dtype=amp_dtype,
            seed=args.seed + 500,
        )
        kl = kl_gauss_iso(base_vec.detach().cpu(), args.pac_sigma_prior, args.pac_sigma_post)
        bound = pac_bayes_seeger_bound(emp_risk=emp, kl_qp=kl, n=args.pac_n, delta=args.pac_delta)
        out["pac_bayes"] = {
            "emp_gibbs_risk": float(emp),
            "kl_qp_nats": float(kl),
            "n": int(args.pac_n),
            "delta": float(args.pac_delta),
            "sigma_prior": float(args.pac_sigma_prior),
            "sigma_post": float(args.pac_sigma_post),
            "mc": int(args.pac_mc),
            "seeger_upper_bound": float(bound),
        }

    # restore weights just in case
    vector_to_parameters_(model, base_vec)
    return out


# -------------------------
# Config class (replaces argparse)
# -------------------------
class Config:
    """Simple config holder. Edit values directly in main()."""
    pass


# -------------------------
# Main
# -------------------------
def main():
    configure_torch_for_h100()

    # =========================================================================
    # CONFIGURATION - Edit these values directly
    # =========================================================================
    args = Config()

    # --- Dataset & device ---
    args.dataset = "svhn"                # "svhn" or "mnist"
    args.root = "./data"                 # data directory
    args.device = "cuda"                 # "cuda" or "cpu"
    args.seed = 0

    # =========================================================================
    # PER-MODEL CONFIGURATION
    # Each model can have its own settings for params that can't be inferred.
    # Required fields: "ckpt", "name"
    # Optional override fields (set to None to use inferred/default values):
    #   - mode: "A", "B", "AB", "D", "AD", "BD", "ABD"
    #   - block_size: int (e.g., 8)
    #   - use_inverse: bool (True/False)
    #   - eval_topk: int (e.g., 2)
    #   - ktr_layers: str (e.g., "2,4") - usually auto-inferred from checkpoint
    #   - width, depth, perm_mode: usually auto-inferred
    # =========================================================================
    model_configs = [
        {
            "ckpt": "/home/goring/path_kernel/0402_baseline/model_final_svhn_modeAB_seed0.pt",
            "name": "baseline",
            # Baseline has no KTR layers
            "mode": None,
            "block_size": None,
            "use_inverse": None,
            "eval_topk": 1,
            "ktr_layers": "",            # empty = no KTR
        },
        {
            "ckpt": "/home/goring/path_kernel/0402_AB/model_final_svhn_modeAB_seed0.pt",
            "name": "AB",
            # AB model settings
            "mode": "AB",
            "block_size": 8,
            "use_inverse": False,
            "eval_topk": 2,
            "ktr_layers": "2,4",
        },
        {
            "ckpt": "/home/goring/path_kernel/0402_A/model_final_svhn_modeA_seed0.pt",
            "name": "A",
            # A model settings
            "mode": "A",
            "block_size": 8,
            "use_inverse": False,
            "eval_topk": 2,
            "ktr_layers": "2,4",
        },
         {
            "ckpt": "/home/goring/path_kernel/0402_B/model_final_svhn_modeB_seed0.pt",
            "name": "B",
            # A model settings
            "mode": "B",
            "block_size": 8,
            "use_inverse": False,
            "eval_topk": 2,
            "ktr_layers": "2,4",
        },
    ]

    # --- Global forced config (applied to ALL models, overridden by per-model) ---
    args.force_width = 512               # int or None
    args.force_depth = 6                 # int or None
    args.force_perm_mode = "affine"      # "affine" or "bank"

    # --- Performance settings ---
    args.batch_size = 512
    args.num_workers = 8
    args.amp_dtype = "bf16"              # "bf16", "fp16", or "none"
    args.compile = False                 # whether to torch.compile the model

    # --- Eval subset sizes ---
    args.train_eval_n = 20000
    args.test_eval_n = 20000
    args.route_eval_n_train = 50000
    args.route_eval_n_test = 26032

    # --- Gate metrics ---
    args.gate_layers = "2,4"             # "ktr", "all", or comma list like "2,4"
    args.gate_subset_n_train = 4000
    args.gate_subset_n_test = 4000
    args.gate_pairs = 3000               # pair samples for within/between hamming

    # --- Extra metrics (small subset) ---
    args.metric_eval_n = 512
    args.metric_batch_size = 64
    args.metric_clamp01 = True
    args.jacobian_max_samples_total = 32
    args.jacobian_max_samples_per_batch = 4
    args.local_lipschitz_sigma = 0.01
    args.local_lipschitz_mc = 4
    args.routing_flip_sigma = 0.01
    args.routing_flip_mc = 4

    # --- Sharpness (weight noise) ---
    args.sharp_sigmas = "0.0,1e-4,3e-4,1e-3"
    args.sharp_mc = 8
    args.sharp_on = "test"               # "train" or "test"

    # --- Routing sharpness ---
    args.route_input_eps = 0.0039
    args.route_input_mc = 3
    args.route_weight_sigma = 3e-4
    args.route_weight_mc = 6

    # --- Hessian trace ---
    args.hess_n = 2048
    args.hess_batch = 256
    args.hess_probes = 20

    # --- PAC-Bayes ---
    args.pac_sigma_prior = 1.0
    args.pac_sigma_post = 3e-4
    args.pac_mc = 12
    args.pac_n = 8000
    args.pac_delta = 0.05

    # --- Output ---
    args.out_json = "./ktr_eval_results_plus_gates_0402.json"

    # =========================================================================
    # END CONFIGURATION
    # =========================================================================

    set_seed(args.seed)

    train_ds, test_ds, input_dim, num_classes = make_dataset(args.root, args.dataset)

    results = {
        "meta": {
            "dataset": args.dataset,
            "root": args.root,
            "device": args.device,
            "seed": args.seed,
            "amp_dtype": args.amp_dtype,
        },
        "models": [],
    }

    for mcfg in model_configs:
        nm = mcfg["name"]
        path = mcfg["ckpt"]

        # Build per-model args by copying global args and applying per-model overrides
        model_args = Config()
        for k, v in vars(args).items():
            setattr(model_args, k, v)

        # Apply per-model overrides
        model_args.force_mode = mcfg.get("mode")
        model_args.force_block_size = mcfg.get("block_size")
        model_args.force_use_inverse = mcfg.get("use_inverse")
        model_args.eval_topk = mcfg.get("eval_topk")
        if mcfg.get("ktr_layers") is not None:
            model_args.force_ktr_layers = mcfg.get("ktr_layers")
        if mcfg.get("width") is not None:
            model_args.force_width = mcfg.get("width")
        if mcfg.get("depth") is not None:
            model_args.force_depth = mcfg.get("depth")
        if mcfg.get("perm_mode") is not None:
            model_args.force_perm_mode = mcfg.get("perm_mode")

        print(f"\n{'='*60}")
        print(f"=== Evaluating {nm} ===")
        print(f"  ckpt: {path}")
        print(f"  mode={mcfg.get('mode')}, block_size={mcfg.get('block_size')}, "
              f"use_inverse={mcfg.get('use_inverse')}, eval_topk={mcfg.get('eval_topk')}")
        print(f"  ktr_layers={mcfg.get('ktr_layers')}")
        print(f"{'='*60}")

        res = evaluate_one_model(nm, path, train_ds, test_ds, input_dim, num_classes, model_args)
        results["models"].append(res)

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {args.out_json}")


if __name__ == "__main__":
    main()
