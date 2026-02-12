#!/usr/bin/env python3
"""
Transformer true-gate readout on an induction task.

Port of gate_readout/0702_gatereadout_resnet.py to a deep causal transformer:
- MLP true gates: hook pre-activation input to MLP nonlinearity (ReLU/GELU)
- Attention routing gates: hook pre-softmax attention logits and discretize via top-k keys/query

At accuracy thresholds, fits streaming ridge probes on:
  - gates_cont_*: concatenated MLP pos_frac + attention attn_frac
  - gates_bin_*: per-site topk/tau binarization of gate features
  - mag_posfrac_*: concatenated positive MLP magnitude + attention mean probs
  - penult / linear_penult controls
"""

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def enable_speed_flags(device: torch.device, tf32: bool = True):
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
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
    with open(tmp, "w", encoding="utf-8") as f:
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


def _str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got: {v}")


def _parse_threshold_list(s: str) -> List[float]:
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


def _stable_topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    if scores.dim() != 2:
        raise ValueError(f"Expected scores [B,C], got {tuple(scores.shape)}")
    B, C = scores.shape
    k = int(min(max(0, int(k)), C))
    out = torch.zeros((B, C), dtype=torch.bool, device=scores.device)
    if k == 0:
        return out
    eps = 1e-12
    ch = torch.arange(C, device=scores.device, dtype=torch.float32)[None, :]
    adj = scores.to(torch.float32) + eps * ch
    _, idx = torch.topk(adj, k=k, dim=1, largest=True, sorted=True)
    out.scatter_(1, idx, True)
    return out


def _effective_ridge_lambda(
    base_lambda: float,
    D: int,
    feature_mode: str,
    dim_scale: str,
    dim_ref: int,
    full_mult: float,
) -> float:
    lam = float(base_lambda)
    mode = str(feature_mode).lower()
    if mode.endswith("_full"):
        lam *= float(full_mult)

    ref = max(1.0, float(dim_ref))
    ratio = max(1e-12, float(D) / ref)
    ds = str(dim_scale).lower()
    if ds == "none":
        pass
    elif ds == "sqrt":
        lam *= math.sqrt(ratio)
    elif ds == "linear":
        lam *= ratio
    else:
        raise ValueError(f"Unknown ridge_dim_scale={dim_scale}")
    return float(max(lam, 1e-12))


class InductionDataset(Dataset):
    """Each sample: [k1,v1,...,kM,vM,q], label is value paired with q."""

    def __init__(self, n_samples: int, seq_len: int, vocab_size: int, seed: int, offset: int = 0):
        if seq_len < 5 or seq_len % 2 == 0:
            raise ValueError("seq_len must be odd and >=5")
        if vocab_size < 8:
            raise ValueError("vocab_size must be >=8")
        self.n_samples = int(n_samples)
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self.offset = int(offset)
        self._x = torch.zeros((self.n_samples, self.seq_len), dtype=torch.long)
        self._y = torch.zeros((self.n_samples,), dtype=torch.long)

        g = torch.Generator().manual_seed(int(seed))
        num_pairs = (self.seq_len - 1) // 2
        for i in range(self.n_samples):
            keys = torch.randint(low=1, high=self.vocab_size, size=(num_pairs,), generator=g)
            vals = torch.randint(low=0, high=self.vocab_size, size=(num_pairs,), generator=g)
            q_idx = int(torch.randint(low=0, high=num_pairs, size=(1,), generator=g).item())
            q = keys[q_idx]
            y = vals[q_idx]

            seq = torch.empty((self.seq_len,), dtype=torch.long)
            seq[0::2][:num_pairs] = keys
            seq[1::2][:num_pairs] = vals
            seq[-1] = q

            self._x[i] = seq
            self._y[i] = y

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return self._x[idx], int(self._y[idx]), idx + self.offset


class LMChunkDataset(Dataset):
    """
    Next-token LM windows from a contiguous token stream.
    Returns:
      x: [T]
      y: [T] where y[t] is next token after x[t]
      idx: global row index
    """

    def __init__(self, tokens: np.ndarray, seq_len: int, stride: int, offset: int = 0):
        if tokens.ndim != 1:
            raise ValueError("tokens must be 1D")
        if len(tokens) < seq_len + 1:
            raise ValueError("Not enough tokens for requested seq_len")
        self.tokens = tokens.astype(np.int64, copy=False)
        self.seq_len = int(seq_len)
        self.stride = int(max(1, stride))
        self.offset = int(offset)
        self.starts = np.arange(0, len(self.tokens) - self.seq_len, self.stride, dtype=np.int64)

    def __len__(self):
        return int(self.starts.shape[0])

    def __getitem__(self, idx):
        s = int(self.starts[idx])
        x = torch.from_numpy(self.tokens[s : s + self.seq_len].copy()).long()
        y = torch.from_numpy(self.tokens[s + 1 : s + 1 + self.seq_len].copy()).long()
        return x, y, idx + self.offset


def _encode_text_byte_level(text: str) -> np.ndarray:
    b = text.encode("utf-8", errors="ignore")
    arr = np.frombuffer(b, dtype=np.uint8)
    return arr.astype(np.int64, copy=False)


def load_wikitext103_byte_tokens(cache_dir: Optional[str], train_char_limit: int, val_char_limit: int, test_char_limit: int):
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError(
            "wikitext103 requires the HuggingFace 'datasets' package. "
            "Install with: pip install datasets"
        ) from e

    ds = load_dataset("wikitext", "wikitext-103-raw-v1", cache_dir=cache_dir)

    def join_split(split_name: str, char_limit: int) -> str:
        lines = [t for t in ds[split_name]["text"] if isinstance(t, str) and len(t.strip()) > 0]
        txt = "\n".join(lines)
        if char_limit and char_limit > 0:
            txt = txt[: int(char_limit)]
        return txt

    tr_txt = join_split("train", int(train_char_limit))
    va_txt = join_split("validation", int(val_char_limit))
    te_txt = join_split("test", int(test_char_limit))

    tr = _encode_text_byte_level(tr_txt)
    va = _encode_text_byte_level(va_txt)
    te = _encode_text_byte_level(te_txt)
    return tr, va, te


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, max_seq_len: int):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.d_head = self.d_model // self.n_head

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.route_gate = nn.Identity()
        self.force_uniform = False

        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, max_seq_len, max_seq_len), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = self.causal_mask[:, :, :T, :T]
        scores = scores.masked_fill(~mask, float("-inf"))
        scores = self.route_gate(scores)

        if self.force_uniform:
            alpha = mask.to(dtype=x.dtype)
            alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1.0)
        else:
            alpha = torch.softmax(scores, dim=-1)

        out = torch.matmul(alpha, v)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, max_seq_len: int, act: str):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model=d_model, n_head=n_head, max_seq_len=max_seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        if act == "relu":
            self.act = nn.ReLU()
        elif act == "gelu":
            self.act = nn.GELU()
        else:
            raise ValueError(f"Unknown act={act}")
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        h = self.ln2(x)
        h = self.fc2(self.act(self.fc1(h)))
        x = x + h
        return x


class InductionTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int,
        n_head: int,
        d_ff: int,
        depth: int,
        act: str,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.d_ff = int(d_ff)
        self.depth = int(depth)

        self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.seq_len, self.d_model))
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model=self.d_model, n_head=self.n_head, d_ff=self.d_ff, max_seq_len=self.seq_len, act=act)
            for _ in range(self.depth)
        ])
        self.ln_f = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.vocab_size)

        nn.init.normal_(self.pos_emb, std=0.02)

    def forward_features(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        if T > self.seq_len:
            raise ValueError(f"Input T={T} exceeds model seq_len={self.seq_len}")
        x = self.tok_emb(tokens) + self.pos_emb[:, :T, :]
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x)

    def forward(self, tokens: torch.Tensor, return_all_logits: bool = False) -> torch.Tensor:
        h = self.forward_features(tokens)
        if return_all_logits:
            return self.head(h)
        return self.head(h[:, -1, :])


def get_module_by_name(model: nn.Module, dotted: str) -> nn.Module:
    obj = model
    for part in dotted.split("."):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def default_gate_sites_all(model: InductionTransformer) -> List[str]:
    sites: List[str] = []
    for i in range(model.depth):
        sites.append(f"blocks.{i}.act")
        sites.append(f"blocks.{i}.attn.route_gate")
    return sites


class ActivationPatcher:
    """No-MLP-gates control: replaces GELU/ReLU by identity."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.backups: List[Tuple[nn.Module, Any]] = []

    def __enter__(self):
        for m in self.model.modules():
            if isinstance(m, (nn.ReLU, nn.GELU)):
                orig = m.forward
                self.backups.append((m, orig))

                def _id(x, _orig=orig):
                    return x

                m.forward = _id
        return self

    def __exit__(self, exc_type, exc, tb):
        for m, orig in self.backups:
            m.forward = orig
        self.backups.clear()


class UniformAttentionPatcher:
    """No-attention-routing control: force uniform causal mixing."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.mods: List[CausalSelfAttention] = []

    def __enter__(self):
        self.mods = [m for m in self.model.modules() if isinstance(m, CausalSelfAttention)]
        for m in self.mods:
            m.force_uniform = True
        return self

    def __exit__(self, exc_type, exc, tb):
        for m in self.mods:
            m.force_uniform = False
        self.mods = []


class TrueGateHookExtractor:
    """
    MLP site: pre-hook on act input u [B,T,d_ff]
      gate feature = mean_t 1[u>0]                => [B,d_ff]
      mag feature  = mean_t relu(u) or l2_t relu(u)

    Attention site: pre-hook on route logits s [B,H,T,T]
      route gate via top-k keys per query on logits:
      g[b,h,t,j] = 1[j in TopK_k(s[b,h,t,:])]
      gate feature = mean_{t in query set} g      => [B,H*T]
      mag feature  = mean_{t in query set} softmax(s) => [B,H*T]
    """

    def __init__(
        self,
        model: nn.Module,
        sites: List[str],
        mag_stat: str = "mean",
        mlp_token_mode: str = "last",
        attn_topk: int = 4,
        attn_query_mode: str = "all",
        mag_scramble_mode: str = "off",
    ):
        self.model = model
        self.sites = list(sites)
        self.mag_stat = str(mag_stat).lower()
        self.mlp_token_mode = str(mlp_token_mode).lower()
        self.attn_topk = int(attn_topk)
        self.attn_query_mode = str(attn_query_mode).lower()
        self.mag_scramble_mode = str(mag_scramble_mode).lower()
        self.scramble_enabled = False
        if self.mag_stat not in {"mean", "l2"}:
            raise ValueError("mag_stat must be mean or l2")
        if self.mlp_token_mode not in {"all", "last"}:
            raise ValueError("mlp_token_mode must be all or last")
        if self.attn_query_mode not in {"all", "last"}:
            raise ValueError("attn_query_mode must be all or last")
        if self.mag_scramble_mode not in {"off", "permute_pos"}:
            raise ValueError("mag_scramble_mode must be off or permute_pos")

        self._posfrac: Dict[str, torch.Tensor] = {}
        self._magfeat: Dict[str, torch.Tensor] = {}
        self._handles = []
        self._site_kind: Dict[str, str] = {}

        for s in self.sites:
            mod = get_module_by_name(self.model, s)
            if isinstance(mod, (nn.GELU, nn.ReLU)):
                self._site_kind[s] = "mlp"
                try:
                    h = mod.register_forward_pre_hook(self._make_mlp_hook(s), prepend=True)
                except TypeError:
                    h = mod.register_forward_pre_hook(self._make_mlp_hook(s))
            elif isinstance(mod, nn.Identity) and s.endswith(".attn.route_gate"):
                self._site_kind[s] = "attn"
                try:
                    h = mod.register_forward_pre_hook(self._make_attn_hook(s), prepend=True)
                except TypeError:
                    h = mod.register_forward_pre_hook(self._make_attn_hook(s))
            else:
                raise ValueError(f"Unsupported gate site {s}: module={type(mod).__name__}")
            self._handles.append(h)

    def _make_mlp_hook(self, site_name: str):
        def pre_hook(module, inputs):
            u = inputs[0]
            if u.dim() != 3:
                raise RuntimeError(f"Expected MLP pre-act [B,T,D], got {tuple(u.shape)} at {site_name}")
            u_eff = u
            if self.scramble_enabled and self.mag_scramble_mode == "permute_pos":
                flat = u.reshape(-1)
                pos_mask = flat > 0
                n_pos = int(pos_mask.sum().item())
                if n_pos > 1:
                    pos_vals = flat[pos_mask]
                    perm = torch.randperm(n_pos, device=u.device)
                    flat_scr = flat.clone()
                    flat_scr[pos_mask] = pos_vals[perm]
                    u_eff = flat_scr.view_as(u)

            if self.mlp_token_mode == "last":
                u_use = u_eff[:, -1:, :]
            else:
                u_use = u_eff

            pos = (u_use > 0).to(torch.float32).mean(dim=1)
            up = torch.relu(u_use)
            if self.mag_stat == "mean":
                mag = up.mean(dim=1)
            else:
                mag = torch.sqrt((up * up).mean(dim=1) + 1e-12)
            self._posfrac[site_name] = pos.detach()
            self._magfeat[site_name] = mag.detach()
            if u_eff is u:
                return None
            return (u_eff,) + tuple(inputs[1:])

        return pre_hook

    def _make_attn_hook(self, site_name: str):
        def pre_hook(module, inputs):
            s = inputs[0]
            if s.dim() != 4:
                raise RuntimeError(f"Expected attn scores [B,H,T,T], got {tuple(s.shape)} at {site_name}")
            B, H, Tq, Tk = s.shape
            if self.attn_query_mode == "last":
                s_use = s[:, :, Tq - 1 : Tq, :]
            else:
                s_use = s

            flat = s_use.reshape(-1, Tk)
            g_flat = _stable_topk_mask(flat, k=self.attn_topk)
            g = g_flat.view(B, H, s_use.shape[2], Tk)
            attn_frac = g.to(torch.float32).mean(dim=2).reshape(B, H * Tk)

            probs = torch.softmax(s_use, dim=-1)
            attn_mag = probs.mean(dim=2).reshape(B, H * Tk)

            self._posfrac[site_name] = attn_frac.detach()
            self._magfeat[site_name] = attn_mag.detach()
            return None

        return pre_hook

    def reset(self):
        self._posfrac.clear()
        self._magfeat.clear()

    def set_scramble_runtime(self, enabled: bool):
        self.scramble_enabled = bool(enabled)

    def concat_posfrac(self) -> torch.Tensor:
        xs = [self._posfrac[s] for s in self.sites if s in self._posfrac]
        if not xs:
            raise RuntimeError("No gate features captured; check sites or forward pass")
        return torch.cat(xs, dim=1)

    def concat_magfeat(self) -> torch.Tensor:
        xs = [self._magfeat[s] for s in self.sites if s in self._magfeat]
        if not xs:
            raise RuntimeError("No mag features captured; check sites or forward pass")
        return torch.cat(xs, dim=1)

    def close(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []


class RandomProjector:
    def __init__(self, D: int, d_proj: int, device: torch.device, seed: int = 0, dtype=torch.float32):
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
        W = torch.empty((D, d_proj), dtype=torch.float32)
        W.bernoulli_(0.5, generator=g)
        W = W.mul_(2.0).add_(-1.0) / math.sqrt(float(d_proj))
        self.W = W.to(device=device, dtype=dtype, non_blocking=True)

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        return X.to(self.W.dtype) @ self.W


@torch.no_grad()
def penult_features(model: InductionTransformer, x: torch.Tensor) -> torch.Tensor:
    return model.forward_features(x)[:, -1, :]


def _probe_targets(y: torch.Tensor) -> torch.Tensor:
    """
    Probe targets are aligned to readout position:
      - induction: scalar class
      - LM windows: last next-token target
    """
    if torch.is_tensor(y) and y.dim() == 2:
        return y[:, -1]
    return y


@torch.no_grad()
def eval_model_acc(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_items: int = 0,
    amp_dtype: str = "bf16",
    task_type: str = "induction",
    gate_extractor: Optional[TrueGateHookExtractor] = None,
    scramble_enabled: bool = False,
) -> float:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    correct = 0
    total = 0
    if gate_extractor is not None:
        gate_extractor.set_scramble_runtime(scramble_enabled)
    try:
        for x, y, _ in loader:
            x = x.to(device=device, non_blocking=True)
            y = _as_long(y, device)
            with _autocast_ctx(device, amp):
                if task_type == "wikitext103":
                    logits = model(x, return_all_logits=True)
                    pred = logits.argmax(dim=-1)
                    correct += (pred == y).sum().item()
                    total += y.numel()
                else:
                    logits = model(x)
                    pred = logits.argmax(dim=1)
                    correct += (pred == y).sum().item()
                    total += y.numel()
            if max_items and total >= max_items:
                break
    finally:
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(False)
    return correct / max(1, total)


@dataclass
class RidgeProbeResult:
    name: str
    ridge_lambda: float
    W_shape: Tuple[int, int]
    train_acc: float
    test_acc: float
    cm_test: Optional[torch.Tensor] = None


@torch.no_grad()
def extract_features(
    model: InductionTransformer,
    x: torch.Tensor,
    feature_mode: str,
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    use_no_gates: bool,
) -> torch.Tensor:
    mode = feature_mode.lower()
    proj = projectors or {}

    if mode.startswith("gates_") or mode.startswith("mag_"):
        if gate_extractor is None:
            raise RuntimeError("gate_extractor required for gates_* / mag_* modes")
        gate_extractor.reset()
        _ = model.forward_features(x)
        gates = gate_extractor.concat_posfrac()
        mag = gate_extractor.concat_magfeat()

        if mode in {"gates_cont_full", "gates_cont_rp512"}:
            X = gates
        elif mode in {"mag_posfrac_full", "mag_posfrac_rp512"}:
            X = mag
        elif mode in {"gates_bin_full", "gates_bin_rp512"}:
            bins = []
            for s in gate_extractor.sites:
                ps = gate_extractor._posfrac[s]
                if gate_mode == "topk":
                    g = _stable_topk_mask(ps, k=int(topk))
                elif gate_mode == "tau":
                    g = ps > float(tau)
                else:
                    raise ValueError("gate_mode must be topk or tau")
                bins.append(g.to(torch.float32))
            X = torch.cat(bins, dim=1)
        elif mode == "gates_plus_mag_full":
            X = torch.cat([gates, mag], dim=1)
        elif mode == "gates_plus_mag_rp512":
            X = torch.cat([proj["gates_cont_rp512"](gates), proj["mag_posfrac_rp512"](mag)], dim=1)
        elif mode == "gates_plus_mag_joint_rp512":
            X = proj["gates_plus_mag_joint_rp512"](torch.cat([gates, mag], dim=1))
        else:
            raise ValueError(f"Unknown gates/mag mode: {feature_mode}")

        if mode == "gates_cont_rp512":
            X = proj["gates_cont_rp512"](X)
        elif mode == "gates_bin_rp512":
            X = proj["gates_bin_rp512"](X)
        elif mode == "mag_posfrac_rp512":
            X = proj["mag_posfrac_rp512"](X)
        return X

    if mode in {"penult", "linear_penult"}:
        return penult_features(model, x)

    raise ValueError("feature_mode must be penult/linear_penult/gates_*/mag_*")


@torch.no_grad()
def fit_ridge_probe_streaming(
    model: InductionTransformer,
    train_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    ridge_lambda: float,
    train_max_items: int,
    amp_dtype: str,
    accum_dtype: str,
    ridge_lambda_bias: Optional[float],
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    scramble_enabled: bool,
    ridge_dim_scale: str,
    ridge_dim_ref: int,
    ridge_full_mult: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    if ridge_lambda_bias is None:
        ridge_lambda_bias = max(float(ridge_lambda) * 1e-3, 1e-6)

    A_dtype = torch.float64 if accum_dtype.lower() == "fp64" else torch.float32
    use_no_gates = feature_mode.lower() == "linear_penult"

    x0, _, _ = next(iter(train_loader))
    x0 = x0.to(device, non_blocking=True)

    mlp_ctx = ActivationPatcher(model) if use_no_gates else nullcontext()
    attn_ctx = UniformAttentionPatcher(model) if use_no_gates else nullcontext()
    if gate_extractor is not None:
        gate_extractor.set_scramble_runtime(scramble_enabled)
    with mlp_ctx, attn_ctx:
        with _autocast_ctx(device, amp):
            X0 = extract_features(model, x0, feature_mode, gate_extractor, gate_mode, tau, topk, projectors, use_no_gates)

    if X0.dim() > 2:
        X0 = X0.view(X0.size(0), -1)
    D = int(X0.size(1))
    C = int(num_classes)
    Daug = D + 1

    ridge_lambda_eff = _effective_ridge_lambda(
        base_lambda=ridge_lambda,
        D=D,
        feature_mode=feature_mode,
        dim_scale=ridge_dim_scale,
        dim_ref=ridge_dim_ref,
        full_mult=ridge_full_mult,
    )
    # Keep bias penalty tiny and stable.
    # If bias is over-regularized in high-D full modes, logits can collapse to ties and argmax -> class 0.
    ridge_lambda_bias_eff = max(float(ridge_lambda_bias), 1e-8)

    A = torch.zeros((Daug, Daug), device=device, dtype=A_dtype)
    B = torch.zeros((Daug, C), device=device, dtype=A_dtype)
    diag = torch.full((Daug,), float(ridge_lambda_eff), device=device, dtype=A_dtype)
    diag[-1] = float(ridge_lambda_bias_eff)
    A.diagonal().add_(diag)

    seen = 0
    try:
        with mlp_ctx, attn_ctx:
            for x, y, _ in train_loader:
                if train_max_items and seen >= train_max_items:
                    break
                x = x.to(device, non_blocking=True)
                y = _as_long(_probe_targets(y), device)

                with _autocast_ctx(device, amp):
                    X = extract_features(model, x, feature_mode, gate_extractor, gate_mode, tau, topk, projectors, use_no_gates)
                if X.dim() > 2:
                    X = X.view(X.size(0), -1)

                if train_max_items:
                    take = min(X.size(0), train_max_items - seen)
                    X = X[:take]
                    y = y[:take]

                X = X.to(A_dtype)
                ones = torch.ones((X.size(0), 1), device=device, dtype=A_dtype)
                Xaug = torch.cat([X, ones], dim=1)
                Y = F.one_hot(y, num_classes=C).to(A_dtype)

                A.add_(Xaug.transpose(0, 1) @ Xaug)
                B.add_(Xaug.transpose(0, 1) @ Y)
                seen += X.size(0)
    finally:
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(False)

    A = 0.5 * (A + A.transpose(0, 1))
    I = torch.eye(Daug, device=device, dtype=A_dtype)
    jitters = [0.0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
    Waug = None
    last_err = None
    for j in jitters:
        try:
            L = torch.linalg.cholesky(A + j * I)
            Waug = torch.cholesky_solve(B, L)
            break
        except RuntimeError as e:
            last_err = e
    if Waug is None:
        Waug = torch.linalg.lstsq(A, B).solution
        if Waug is None:
            raise RuntimeError(f"Ridge solve failed; last Cholesky error: {last_err}")

    W = Waug[:D, :].to(torch.float32).contiguous()
    b = Waug[D, :].to(torch.float32).contiguous()
    return W, b


@torch.no_grad()
def eval_ridge_probe(
    model: InductionTransformer,
    loader: DataLoader,
    W: torch.Tensor,
    b: torch.Tensor,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    max_items: int,
    amp_dtype: str,
    save_confusion: bool,
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    scramble_enabled: bool,
) -> Tuple[float, Optional[torch.Tensor]]:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    W = W.to(device)
    b = b.to(device)
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64) if save_confusion else None

    use_no_gates = feature_mode.lower() == "linear_penult"
    mlp_ctx = ActivationPatcher(model) if use_no_gates else nullcontext()
    attn_ctx = UniformAttentionPatcher(model) if use_no_gates else nullcontext()

    correct = 0
    total = 0
    if gate_extractor is not None:
        gate_extractor.set_scramble_runtime(scramble_enabled)
    try:
        with mlp_ctx, attn_ctx:
            for x, y, _ in loader:
                if max_items and total >= max_items:
                    break
                x = x.to(device, non_blocking=True)
                y = _as_long(_probe_targets(y), device)
                with _autocast_ctx(device, amp):
                    X = extract_features(model, x, feature_mode, gate_extractor, gate_mode, tau, topk, projectors, use_no_gates)
                if X.dim() > 2:
                    X = X.view(X.size(0), -1)

                if max_items:
                    take = min(X.size(0), max_items - total)
                    X = X[:take]
                    y = y[:take]

                pred = (X.to(W.dtype) @ W + b).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.numel()

                if cm is not None:
                    yt = y.detach().cpu()
                    yp = pred.detach().cpu()
                    for t, p in zip(yt.view(-1), yp.view(-1)):
                        cm[int(t), int(p)] += 1
    finally:
        if gate_extractor is not None:
            gate_extractor.set_scramble_runtime(False)

    return correct / max(1, total), cm


def run_probe(
    model: InductionTransformer,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    feature_mode: str,
    ridge_lambda: float,
    probe_train_max: int,
    probe_test_max: int,
    amp_dtype: str,
    save_confusion: bool,
    accum_dtype: str,
    gate_extractor: Optional[TrueGateHookExtractor],
    gate_mode: str,
    tau: float,
    topk: int,
    projectors: Optional[Dict[str, RandomProjector]],
    scramble_enabled: bool,
    ridge_dim_scale: str,
    ridge_dim_ref: int,
    ridge_full_mult: float,
) -> RidgeProbeResult:
    W, b = fit_ridge_probe_streaming(
        model=model,
        train_loader=train_loader,
        num_classes=num_classes,
        device=device,
        feature_mode=feature_mode,
        ridge_lambda=ridge_lambda,
        train_max_items=probe_train_max,
        amp_dtype=amp_dtype,
        accum_dtype=accum_dtype,
        ridge_lambda_bias=max(ridge_lambda * 1e-3, 1e-6),
        gate_extractor=gate_extractor,
        gate_mode=gate_mode,
        tau=tau,
        topk=topk,
        projectors=projectors,
        scramble_enabled=scramble_enabled,
        ridge_dim_scale=ridge_dim_scale,
        ridge_dim_ref=ridge_dim_ref,
        ridge_full_mult=ridge_full_mult,
    )

    train_acc, _ = eval_ridge_probe(
        model=model,
        loader=train_loader,
        W=W,
        b=b,
        num_classes=num_classes,
        device=device,
        feature_mode=feature_mode,
        max_items=probe_train_max,
        amp_dtype=amp_dtype,
        save_confusion=False,
        gate_extractor=gate_extractor,
        gate_mode=gate_mode,
        tau=tau,
        topk=topk,
        projectors=projectors,
        scramble_enabled=scramble_enabled,
    )
    test_acc, cm_test = eval_ridge_probe(
        model=model,
        loader=test_loader,
        W=W,
        b=b,
        num_classes=num_classes,
        device=device,
        feature_mode=feature_mode,
        max_items=probe_test_max,
        amp_dtype=amp_dtype,
        save_confusion=save_confusion,
        gate_extractor=gate_extractor,
        gate_mode=gate_mode,
        tau=tau,
        topk=topk,
        projectors=projectors,
        scramble_enabled=scramble_enabled,
    )

    return RidgeProbeResult(
        name=feature_mode,
        ridge_lambda=ridge_lambda,
        W_shape=tuple(W.shape),
        train_acc=float(train_acc),
        test_acc=float(test_acc),
        cm_test=cm_test,
    )


def compute_conditional_predictability_block(probes_dict: Dict[str, dict]) -> Dict[str, dict]:
    out = {}
    if all(k in probes_dict for k in ["gates_cont_full", "mag_posfrac_full", "gates_plus_mag_full"]):
        g = float(probes_dict["gates_cont_full"]["test_acc"])
        m = float(probes_dict["mag_posfrac_full"]["test_acc"])
        b = float(probes_dict["gates_plus_mag_full"]["test_acc"])
        best = max(g, m)
        out["full"] = {"delta": float(b - best), "best_single": float(best), "gates": g, "mag": m, "both": b}

    if all(k in probes_dict for k in ["gates_cont_rp512", "mag_posfrac_rp512", "gates_plus_mag_rp512"]):
        g = float(probes_dict["gates_cont_rp512"]["test_acc"])
        m = float(probes_dict["mag_posfrac_rp512"]["test_acc"])
        b = float(probes_dict["gates_plus_mag_rp512"]["test_acc"])
        best = max(g, m)
        out["rp512"] = {"delta": float(b - best), "best_single": float(best), "gates": g, "mag": m, "both": b}
    return out


def train_and_probe(args):
    ensure_dir(args.outdir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    enable_speed_flags(device, tf32=args.tf32)
    task_type = str(args.dataset).lower()
    if task_type == "wikitext103" and args.overfit_preset:
        # Practical preset to make 100% train accuracy feasible by memorization.
        args.wikitext_train_char_limit = int(max(1, args.wikitext_train_char_limit or 300_000))
        args.wikitext_train_stride = int(max(1, min(args.wikitext_train_stride, max(1, args.seq_len // 4))))
        args.wd = float(min(args.wd, 1e-4))
        args.lr = float(max(args.lr, 8e-4))
        args.depth = int(max(args.depth, 10))
        args.d_model = int(max(args.d_model, 512))
        args.d_ff = int(max(args.d_ff, 4 * args.d_model))
    if task_type == "induction":
        train_ds = InductionDataset(
            n_samples=args.n_train,
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
            seed=args.seed + 1,
            offset=0,
        )
        test_ds = InductionDataset(
            n_samples=args.n_test,
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
            seed=args.seed + 2,
            offset=len(train_ds),
        )
        num_classes = int(args.vocab_size)
    elif task_type == "wikitext103":
        tr_tok, va_tok, te_tok = load_wikitext103_byte_tokens(
            cache_dir=args.wikitext_cache_dir,
            train_char_limit=args.wikitext_train_char_limit,
            val_char_limit=args.wikitext_val_char_limit,
            test_char_limit=args.wikitext_test_char_limit,
        )
        train_ds = LMChunkDataset(
            tokens=tr_tok,
            seq_len=args.seq_len,
            stride=args.wikitext_train_stride,
            offset=0,
        )
        # evaluate on validation by default; test is optional and usually held out
        eval_tokens = te_tok if args.wikitext_eval_split == "test" else va_tok
        test_ds = LMChunkDataset(
            tokens=eval_tokens,
            seq_len=args.seq_len,
            stride=args.wikitext_eval_stride,
            offset=len(train_ds),
        )
        num_classes = 256  # byte-level tokenizer
    else:
        raise ValueError(f"Unknown dataset={args.dataset}. Use induction or wikitext103.")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )

    model = InductionTransformer(
        vocab_size=num_classes,
        seq_len=args.seq_len,
        d_model=args.d_model,
        n_head=args.n_head,
        d_ff=args.d_ff,
        depth=args.depth,
        act=args.act,
    ).to(device)

    if args.opt.lower() == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    elif args.opt.lower() == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    else:
        raise ValueError("--opt must be sgd or adamw")

    if args.lr_schedule.lower() == "none":
        sched = None
    elif args.lr_schedule.lower() == "cosine":
        t_max = int(args.cosine_t_max) if int(args.cosine_t_max) > 0 else int(args.epochs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, t_max), eta_min=float(args.cosine_eta_min))
    else:
        raise ValueError("--lr_schedule must be none or cosine")

    amp = _parse_amp_dtype(args.amp_dtype)
    use_amp = (amp is not None) and (device.type == "cuda")
    scaler_enabled = bool(use_amp and amp == torch.float16)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    sites = default_gate_sites_all(model) if args.use_all_sites else args.sites
    if (args.do_gate_cont or args.do_gate_bin or args.do_mag or args.do_gates_plus_mag) and len(sites) == 0:
        raise ValueError("Gate/magnitude probes requested but no gate sites selected. Set --use_all_sites true or pass --sites.")
    gate_extractor = TrueGateHookExtractor(
        model=model,
        sites=sites,
        mag_stat=args.mag_stat,
        mlp_token_mode=args.mlp_token_mode,
        attn_topk=args.attn_topk,
        attn_query_mode=args.attn_query_mode,
        mag_scramble_mode=args.mag_scramble_mode,
    )
    scramble_probe_enabled = (args.mag_scramble_mode != "off") and (args.mag_scramble_apply_to in ["probe_only", "both"])
    scramble_eval_enabled = (args.mag_scramble_mode != "off") and (args.mag_scramble_apply_to in ["eval_only", "both"])

    thresholds = _parse_threshold_list(args.trigger_thresholds)
    trigger_metric = str(args.trigger_metric).lower()
    if trigger_metric not in {"train", "test"}:
        raise ValueError("trigger_metric must be train or test")
    next_thr_i = 0

    results = {
        "config": vars(args),
        "dataset": task_type,
        "num_classes": int(num_classes),
        "sites_used": sites,
        "notes": {
            "mlp_true_gate": "For each block MLP act input u[B,T,d_ff], gate feature pos_frac=mean_t 1[u>0] (or GELU sign-proxy).",
            "mlp_token_mode": "MLP gates/magnitudes can aggregate over all tokens or only the readout token (last).",
            "attn_true_gate": "For each block attention score tensor s[B,H,T,T], route gate uses TopK keys/query on pre-softmax logits.",
            "attn_feature": "attn_frac=mean_query gate_indicator; default query aggregate is all tokens, optional last-token only.",
            "gate_bin": "Per-site topk or tau on gate features; concatenated over all sites.",
            "linear_penult": "No-gates control: MLP activations replaced with identity and attention replaced by uniform causal mixing.",
            "mag_scramble": "If enabled, each MLP layer pre-activation tensor has all positive entries globally permuted (mask preserved).",
            "task_metric": "For wikitext103, accuracy is next-token accuracy over all positions in each LM window.",
            "ridge_regularization": "Effective ridge can be scaled by feature dim and boosted for *_full probes via ridge_dim_scale/ridge_full_mult.",
        },
        "checkpoints": {},
        "trigger_metric": trigger_metric,
        "trigger_thresholds": thresholds,
    }
    out_json = os.path.join(args.outdir, "results.json")
    save_json(results, out_json)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = _as_long(y, device)
            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(device, amp):
                if task_type == "wikitext103":
                    logits = model(x, return_all_logits=True)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                else:
                    logits = model(x)
                    loss = F.cross_entropy(logits, y)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

        train_acc = eval_model_acc(
            model, train_eval_loader, device, max_items=args.trigger_eval_max, amp_dtype=args.amp_dtype,
            task_type=task_type,
            gate_extractor=gate_extractor, scramble_enabled=False
        )
        test_acc = eval_model_acc(
            model, test_loader, device, max_items=args.trigger_eval_max, amp_dtype=args.amp_dtype,
            task_type=task_type,
            gate_extractor=gate_extractor, scramble_enabled=False
        )
        if sched is not None:
            sched.step()
        dt = time.time() - t0
        cur_lr = float(opt.param_groups[0]["lr"])
        print(f"[ep {epoch:04d}] lr={cur_lr:.6g} train_acc={train_acc*100:.2f}% test_acc={test_acc*100:.2f}% (dt={dt:.2f}s)")

        trigger_acc = train_acc if trigger_metric == "train" else test_acc
        while next_thr_i < len(thresholds) and trigger_acc >= thresholds[next_thr_i]:
            thr = float(thresholds[next_thr_i])
            thr_pct = int(round(thr * 100.0))
            thr_tag = f"{thr_pct:03d}"
            print(f"  -> crossed {thr:.3f} ({thr_pct}%) {trigger_metric}_acc at epoch {epoch}, running probes...")

            base_train = eval_model_acc(
                model, train_eval_loader, device, max_items=args.base_eval_max, amp_dtype=args.amp_dtype,
                task_type=task_type,
                gate_extractor=gate_extractor, scramble_enabled=False
            )
            base_test = eval_model_acc(
                model, test_loader, device, max_items=args.base_eval_max, amp_dtype=args.amp_dtype,
                task_type=task_type,
                gate_extractor=gate_extractor, scramble_enabled=False
            )
            scramble_eval_train = None
            scramble_eval_test = None
            if scramble_eval_enabled:
                scramble_eval_train = eval_model_acc(
                    model, train_eval_loader, device, max_items=args.base_eval_max, amp_dtype=args.amp_dtype,
                    task_type=task_type,
                    gate_extractor=gate_extractor, scramble_enabled=True
                )
                scramble_eval_test = eval_model_acc(
                    model, test_loader, device, max_items=args.base_eval_max, amp_dtype=args.amp_dtype,
                    task_type=task_type,
                    gate_extractor=gate_extractor, scramble_enabled=True
                )

            ckpt_key = f"{trigger_metric}acc_{thr_tag}"
            ckpt_info = {
                "epoch": epoch,
                "train_acc_trigger": float(train_acc),
                "test_acc_trigger": float(test_acc),
                "trigger_metric": trigger_metric,
                "trigger_threshold": float(thr),
                "baseline": {"train_acc": float(base_train), "test_acc": float(base_test)},
                "mag_scrambled_eval": None if scramble_eval_train is None else {
                    "mode": args.mag_scramble_mode,
                    "train_acc": float(scramble_eval_train),
                    "test_acc": float(scramble_eval_test),
                },
                "probes": {},
                "probes_scrambled": {},
                "conditional_predictability": {},
            }

            projectors: Dict[str, RandomProjector] = {}
            if args.do_gate_rp:
                model.eval()
                x0, _, _ = next(iter(train_eval_loader))
                x0 = x0.to(device, non_blocking=True)
                gate_extractor.reset()
                _ = model.forward_features(x0)
                D_total = int(gate_extractor.concat_posfrac().size(1))
                projectors["gates_cont_rp512"] = RandomProjector(D_total, int(args.rp_dim), device=device, seed=args.rp_seed)
                projectors["gates_bin_rp512"] = projectors["gates_cont_rp512"]
                projectors["mag_posfrac_rp512"] = RandomProjector(D_total, int(args.rp_dim), device=device, seed=args.rp_seed + 1)
                projectors["gates_plus_mag_joint_rp512"] = RandomProjector(2 * D_total, int(args.rp_dim), device=device, seed=args.rp_seed + 2)

            modes = ["penult", "linear_penult"]
            if args.do_gate_cont:
                modes += ["gates_cont_full"]
                if args.do_gate_rp:
                    modes += ["gates_cont_rp512"]
            if args.do_gate_bin:
                modes += ["gates_bin_full"]
                if args.do_gate_rp:
                    modes += ["gates_bin_rp512"]
            if args.do_mag:
                modes += ["mag_posfrac_full"]
                if args.do_gate_rp:
                    modes += ["mag_posfrac_rp512"]
            if args.do_gates_plus_mag:
                modes += ["gates_plus_mag_full"]
                if args.do_gate_rp:
                    modes += ["gates_plus_mag_rp512"]
                    if args.do_gates_plus_mag_joint_rp512:
                        modes += ["gates_plus_mag_joint_rp512"]

            for mode in modes:
                pr = run_probe(
                    model=model,
                    train_loader=train_eval_loader,
                    test_loader=test_loader,
                    num_classes=num_classes,
                    device=device,
                    feature_mode=mode,
                    ridge_lambda=args.ridge_lambda,
                    probe_train_max=args.probe_train_max,
                    probe_test_max=args.probe_test_max,
                    amp_dtype=args.amp_dtype,
                    save_confusion=args.save_confusion,
                    accum_dtype=args.accum_dtype,
                    gate_extractor=gate_extractor,
                    gate_mode=args.gate_mode,
                    tau=args.tau,
                    topk=args.topk,
                    projectors=projectors,
                    scramble_enabled=False,
                    ridge_dim_scale=args.ridge_dim_scale,
                    ridge_dim_ref=args.ridge_dim_ref,
                    ridge_full_mult=args.ridge_full_mult,
                )
                ckpt_info["probes"][mode] = {
                    "train_acc": float(pr.train_acc),
                    "test_acc": float(pr.test_acc),
                    "W_shape": list(pr.W_shape),
                }
                if args.save_confusion and pr.cm_test is not None:
                    ckpt_info["probes"][mode]["cm_test"] = pr.cm_test.tolist()
                print(f"     probe[{mode:24s}] train={pr.train_acc*100:.2f}% test={pr.test_acc*100:.2f}% W={pr.W_shape}")
                if scramble_probe_enabled:
                    pr_s = run_probe(
                        model=model,
                        train_loader=train_eval_loader,
                        test_loader=test_loader,
                        num_classes=num_classes,
                        device=device,
                        feature_mode=mode,
                        ridge_lambda=args.ridge_lambda,
                        probe_train_max=args.probe_train_max,
                        probe_test_max=args.probe_test_max,
                        amp_dtype=args.amp_dtype,
                        save_confusion=args.save_confusion,
                        accum_dtype=args.accum_dtype,
                        gate_extractor=gate_extractor,
                        gate_mode=args.gate_mode,
                        tau=args.tau,
                        topk=args.topk,
                        projectors=projectors,
                        scramble_enabled=True,
                        ridge_dim_scale=args.ridge_dim_scale,
                        ridge_dim_ref=args.ridge_dim_ref,
                        ridge_full_mult=args.ridge_full_mult,
                    )
                    ckpt_info["probes_scrambled"][mode] = {
                        "train_acc": float(pr_s.train_acc),
                        "test_acc": float(pr_s.test_acc),
                        "W_shape": list(pr_s.W_shape),
                    }
                    if args.save_confusion and pr_s.cm_test is not None:
                        ckpt_info["probes_scrambled"][mode]["cm_test"] = pr_s.cm_test.tolist()
                    print(f"     probe_scr[{mode:20s}] train={pr_s.train_acc*100:.2f}% test={pr_s.test_acc*100:.2f}% W={pr_s.W_shape}")

            ckpt_info["conditional_predictability"] = compute_conditional_predictability_block(ckpt_info["probes"])
            if scramble_probe_enabled:
                ckpt_info["conditional_predictability_scrambled"] = compute_conditional_predictability_block(
                    ckpt_info["probes_scrambled"]
                )
            results["checkpoints"][ckpt_key] = ckpt_info
            save_json(results, out_json)
            print(f"  -> saved: {out_json}")
            next_thr_i += 1

        if next_thr_i >= len(thresholds) and args.stop_after_100:
            break

    gate_extractor.close()
    print(f"\nDone. Results written to: {out_json}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--outdir", type=str, default="./runs/transformer_truegates_induction")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", type=str, default="induction", choices=["induction", "wikitext103"])

    # Induction task
    ap.add_argument("--vocab_size", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=33, help="Odd length: [k,v,...,k,v,q]")
    ap.add_argument("--n_train", type=int, default=120000)
    ap.add_argument("--n_test", type=int, default=20000)

    # WikiText-103 (byte-level tokenizer over raw text)
    ap.add_argument("--wikitext_cache_dir", type=str, default=None)
    ap.add_argument("--wikitext_eval_split", type=str, default="validation", choices=["validation", "test"])
    ap.add_argument("--wikitext_train_stride", type=int, default=16)
    ap.add_argument("--wikitext_eval_stride", type=int, default=64)
    ap.add_argument("--wikitext_train_char_limit", type=int, default=0,
                    help="Optional cap for train characters (0 means full split). Use small values to overfit/memorize.")
    ap.add_argument("--wikitext_val_char_limit", type=int, default=0)
    ap.add_argument("--wikitext_test_char_limit", type=int, default=0)
    ap.add_argument("--overfit_preset", type=_str2bool, default=False,
                    help="For wikitext103: apply a high-capacity low-regularization preset aimed at ~100% train acc.")

    # Transformer
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--d_ff", type=int, default=1024)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--act", type=str, default="relu", choices=["gelu", "relu"])

    # Train
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--eval_batch_size", type=int, default=4096)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--opt", type=str, default="adamw", choices=["sgd", "adamw"])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--lr_schedule", type=str, default="cosine", choices=["none", "cosine"])
    ap.add_argument("--cosine_t_max", type=int, default=0)
    ap.add_argument("--cosine_eta_min", type=float, default=0.0)

    ap.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--tf32", type=_str2bool, default=True)

    # Gate sites
    ap.add_argument("--use_all_sites", type=_str2bool, default=True)
    ap.add_argument("--sites", type=str, nargs="+", default=[])

    # Gate defs
    ap.add_argument("--attn_topk", type=int, default=4, help="Top-k keys/query for attention routing gate")
    ap.add_argument("--mlp_token_mode", type=str, default="last", choices=["all", "last"],
                    help="Aggregate MLP gate/magnitude features over all tokens or only last readout token.")
    ap.add_argument("--attn_query_mode", type=str, default="last", choices=["all", "last"])
    ap.add_argument("--gate_mode", type=str, default="topk", choices=["topk", "tau"])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--topk", type=int, default=64)

    # Which probes
    ap.add_argument("--do_gate_cont", type=_str2bool, default=True)
    ap.add_argument("--do_gate_bin", type=_str2bool, default=True)
    ap.add_argument("--do_gate_rp", "--do_gate_rp512", dest="do_gate_rp", type=_str2bool, default=True)
    ap.add_argument("--rp_dim", type=int, default=1024, help="Random projection dimension (e.g., 512, 1024).")
    ap.add_argument("--do_mag", type=_str2bool, default=True)
    ap.add_argument("--do_gates_plus_mag", type=_str2bool, default=False)
    ap.add_argument("--do_gates_plus_mag_joint_rp512", action="store_true", default=False)
    ap.add_argument("--mag_stat", type=str, default="mean", choices=["mean", "l2"])
    ap.add_argument("--mag_scramble_mode", type=str, default="permute_pos", choices=["off", "permute_pos"])
    ap.add_argument("--mag_scramble_apply_to", type=str, default="both", choices=["probe_only", "eval_only", "both"])
    ap.add_argument("--rp_seed", type=int, default=123)

    # Trigger eval caps
    ap.add_argument("--trigger_metric", type=str, default="train", choices=["train", "test"])
    ap.add_argument("--trigger_thresholds", type=str, default="0.5,0.75,1.0")
    ap.add_argument("--trigger_eval_max", type=int, default=0)
    ap.add_argument("--base_eval_max", type=int, default=0)

    # Ridge
    ap.add_argument("--ridge_lambda", type=float, default=1e-2)
    ap.add_argument("--ridge_dim_scale", type=str, default="sqrt", choices=["none", "sqrt", "linear"],
                    help="Scale ridge by feature dimension D/ref.")
    ap.add_argument("--ridge_dim_ref", type=int, default=1024,
                    help="Reference dimension for ridge scaling.")
    ap.add_argument("--ridge_full_mult", type=float, default=1.0,
                    help="Extra multiplier for *_full probe modes.")
    ap.add_argument("--probe_train_max", type=int, default=50000)
    ap.add_argument("--probe_test_max", type=int, default=10000)
    ap.add_argument("--save_confusion", action="store_true")
    ap.add_argument("--accum_dtype", type=str, default="fp32", choices=["fp32", "fp64"])

    ap.add_argument("--stop_after_100", type=_str2bool, default=True)

    args = ap.parse_args()
    train_and_probe(args)


if __name__ == "__main__":
    main()
