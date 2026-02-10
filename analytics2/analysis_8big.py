#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# --- repo imports (same style as your other scripts) ---
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.modular_addition import ModularAdditionDataset, ModularAdditionSpec, make_splits
from src.models.mlp import MLPConfig, ReLUMLP


# ---------------------------
# utilities
# ---------------------------
def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_checkpoint(model: ReLUMLP, ckpt_path: Path, device: torch.device) -> None:
    payload = torch.load(ckpt_path, map_location=device)
    state = payload.get("model_state", payload)
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def build_model(cfg: Dict, d_in: int, d_out: int, device: torch.device) -> ReLUMLP:
    model_cfg = cfg.get("model", {})
    mlp_cfg = MLPConfig(
        d_in=d_in,
        d_out=d_out,
        width=int(model_cfg.get("width", 256)),
        depth=int(model_cfg.get("depth", 3)),
        bias=bool(model_cfg.get("bias", True)),
        init_scale=float(model_cfg.get("init_scale", 1.0)),
        init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
        alpha=float(model_cfg.get("alpha", 1.0)),
        use_bn=bool(model_cfg.get("use_bn", False)),
    )
    if mlp_cfg.depth != 3:
        raise ValueError(f"Expected depth=3 for gate/path analyses, got depth={mlp_cfg.depth}")
    model = ReLUMLP(mlp_cfg).to(device=device, dtype=torch.float32)
    model.eval()
    return model


def evaluate_accuracy(model: ReLUMLP, loader: DataLoader, device: torch.device) -> float:
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device, dtype=torch.float32, non_blocking=True)
            y = y.to(device=device, non_blocking=True)
            logits = model(x)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.numel()
    return float(correct) / max(1, total)


def _rankdata(x: np.ndarray) -> np.ndarray:
    sorter = np.argsort(x, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(sorter.size)
    x_sorted = x[sorter]
    obs = np.concatenate(([True], x_sorted[1:] != x_sorted[:-1], [True]))
    idx = np.flatnonzero(obs)
    ranks = np.empty_like(x_sorted, dtype=np.float64)
    for start, end in zip(idx[:-1], idx[1:]):
        ranks[start:end] = 0.5 * (start + end - 1) + 1
    return ranks[inv]


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = _rankdata(x)
    ry = _rankdata(y)
    c = np.corrcoef(rx, ry)[0, 1]
    return float(c)


def make_bins(max_k: int) -> np.ndarray:
    if max_k <= 200:
        return np.arange(0, max_k + 2)
    edges = np.array([0, 1, 2, 5, 10, 20, 40, 50, 100, 200, 500, 1000, 2000, 5000, max_k + 1])
    edges = np.unique(np.clip(edges, 0, max_k + 1))
    return edges


def bin_stats(x: np.ndarray, y: np.ndarray, bins: np.ndarray):
    bin_ids = np.digitize(x, bins) - 1
    centers = 0.5 * (bins[:-1] + bins[1:])
    mean = np.full_like(centers, np.nan, dtype=np.float64)
    p10 = np.full_like(centers, np.nan, dtype=np.float64)
    p90 = np.full_like(centers, np.nan, dtype=np.float64)
    counts = np.zeros_like(centers, dtype=np.int64)
    for i in range(len(centers)):
        m = bin_ids == i
        if not np.any(m):
            continue
        vals = y[m]
        counts[i] = vals.size
        mean[i] = vals.mean()
        p10[i] = np.percentile(vals, 10)
        p90[i] = np.percentile(vals, 90)
    return centers, mean, p10, p90, counts


# ---------------------------
# gate code hashing (fixes B/C/G/H degeneracy)
# ---------------------------
@dataclass
class CodeHasher:
    idx1: np.ndarray
    idx2: np.ndarray
    idx3: np.ndarray

    @staticmethod
    def create(width: int, bits_per_layer: int, seed: int) -> "CodeHasher":
        rng = np.random.default_rng(seed)
        idx1 = rng.choice(width, size=bits_per_layer, replace=False)
        idx2 = rng.choice(width, size=bits_per_layer, replace=False)
        idx3 = rng.choice(width, size=bits_per_layer, replace=False)
        return CodeHasher(idx1=idx1, idx2=idx2, idx3=idx3)

    def hash_batch(self, g1: torch.Tensor, g2: torch.Tensor, g3: torch.Tensor) -> np.ndarray:
        # g* are float/bool tensors [B, W] on device
        b1 = g1[:, self.idx1].to(dtype=torch.uint8).cpu().numpy()
        b2 = g2[:, self.idx2].to(dtype=torch.uint8).cpu().numpy()
        b3 = g3[:, self.idx3].to(dtype=torch.uint8).cpu().numpy()
        bits = np.concatenate([b1, b2, b3], axis=1)  # [B, 3*K]
        packed = np.packbits(bits, axis=1)  # [B, ceil(3K/8)]
        # view each row as a single opaque token for np.unique
        return packed.view(np.dtype((np.void, packed.shape[1])))


def code_stats(codes: np.ndarray, labels: np.ndarray, num_classes: int) -> Dict[str, float]:
    # codes: np.ndarray dtype=void, shape [N]
    # labels: int64 shape [N]
    N = int(labels.size)
    uniq, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)
    n_codes = int(uniq.size)

    p = counts.astype(np.float64) / max(1.0, N)
    H_code = -(p * np.log(p + 1e-12)).sum()
    perplexity = float(np.exp(H_code))

    # label entropy
    y_counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    py = y_counts / max(1.0, N)
    Hy = float(-(py * np.log(py + 1e-12)).sum())

    # H(y|code) and purity
    # build joint counts (code_id, y)
    joint = np.zeros((n_codes, num_classes), dtype=np.int64)
    np.add.at(joint, (inv, labels), 1)

    # p(code) * H(y|code)
    Hy_given_code = 0.0
    purity = 0.0
    for i in range(n_codes):
        n_i = counts[i]
        if n_i <= 0:
            continue
        p_i = n_i / N
        py_i = joint[i].astype(np.float64) / n_i
        Hy_i = -(py_i * np.log(py_i + 1e-12)).sum()
        Hy_given_code += p_i * Hy_i
        purity += p_i * float(py_i.max())

    mi = float((Hy - Hy_given_code) / math.log(2.0))  # bits
    return {
        "n_codes": float(n_codes),
        "perplexity": float(perplexity),
        "purity": float(purity),
        "Hy": float(Hy / math.log(2.0)),
        "Hy_given_code": float(Hy_given_code / math.log(2.0)),
        "I_code_y": float(mi),
    }


# ---------------------------
# edge supports (gate-space analogue of path supports)
# ---------------------------
@torch.no_grad()
def edge_supports_all(model: ReLUMLP, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      dead_frac: [3] fractions of dead units in layers 1/2/3
      s12: [W,W] edge co-activation counts for layer1->layer2
      s23: [W,W] edge co-activation counts for layer2->layer3
    """
    W = model.cfg.width
    sum_g = [torch.zeros(W, device=device), torch.zeros(W, device=device), torch.zeros(W, device=device)]
    n_total = 0

    s12 = torch.zeros((W, W), device=device, dtype=torch.float32)
    s23 = torch.zeros((W, W), device=device, dtype=torch.float32)

    model.eval()
    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        _, gates, _, _ = model.forward_with_aux(x)
        g1, g2, g3 = gates[:3]
        g1 = g1.to(dtype=torch.float32)
        g2 = g2.to(dtype=torch.float32)
        g3 = g3.to(dtype=torch.float32)

        sum_g[0] += g1.sum(dim=0)
        sum_g[1] += g2.sum(dim=0)
        sum_g[2] += g3.sum(dim=0)
        n_total += x.shape[0]

        s12 += g1.transpose(0, 1) @ g2
        s23 += g2.transpose(0, 1) @ g3

    dead = torch.stack([(sg == 0).to(torch.float32).mean() for sg in sum_g]).cpu().numpy()
    return dead, s12.round().to(torch.int64).cpu().numpy(), s23.round().to(torch.int64).cpu().numpy()


@torch.no_grad()
def edge_supports_by_class(model: ReLUMLP, loader: DataLoader, num_classes: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      s12_c: [C,W,W], s23_c: [C,W,W] integer supports
    """
    W = model.cfg.width
    s12 = torch.zeros((num_classes, W, W), device=device, dtype=torch.float32)
    s23 = torch.zeros((num_classes, W, W), device=device, dtype=torch.float32)
    model.eval()
    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        y = y.to(device=device, non_blocking=True)
        _, gates, _, _ = model.forward_with_aux(x)
        g1, g2, g3 = gates[:3]
        g1 = g1.to(dtype=torch.float32)
        g2 = g2.to(dtype=torch.float32)
        g3 = g3.to(dtype=torch.float32)

        for cls in y.unique().tolist():
            c = int(cls)
            m = (y == c)
            if not m.any():
                continue
            g1c, g2c, g3c = g1[m], g2[m], g3[m]
            s12[c] += g1c.transpose(0, 1) @ g2c
            s23[c] += g2c.transpose(0, 1) @ g3c

    return s12.round().to(torch.int64).cpu().numpy(), s23.round().to(torch.int64).cpu().numpy()


def dominant_label_and_seed(s_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    s_c: [C, ...]
    Returns:
      c_dom: [...] argmax over C
      s_dom: [...] max over C
      s_tot: [...] sum over C
    """
    c_dom = s_c.argmax(axis=0)
    s_dom = s_c.max(axis=0)
    s_tot = s_c.sum(axis=0)
    return c_dom, s_dom, s_tot


# ---------------------------
# gradients for H (edge-level “aligned gets gradient”)
# ---------------------------
def edge_grad_abs(model: ReLUMLP, loader: DataLoader, device: torch.device, max_batches: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns mean |grad| for w2 and w3 over up to max_batches.
    """
    model.train()  # grads enabled
    w2 = model.hidden[1].weight
    w3 = model.hidden[2].weight
    g2_acc = torch.zeros_like(w2)
    g3_acc = torch.zeros_like(w3)
    n = 0

    for b, (x, y) in enumerate(loader):
        if b >= max_batches:
            break
        model.zero_grad(set_to_none=True)
        x = x.to(device=device, dtype=torch.float32, non_blocking=True)
        y = y.to(device=device, non_blocking=True)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()

        g2_acc += w2.grad.detach().abs()
        g3_acc += w3.grad.detach().abs()
        n += 1

    if n == 0:
        raise RuntimeError("No batches for gradient computation.")
    g2 = (g2_acc / n).cpu().numpy()
    g3 = (g3_acc / n).cpu().numpy()
    model.eval()
    return g2, g3


# ---------------------------
# plotting
# ---------------------------
def plot_timeseries(out: Path, epochs: np.ndarray, series: Dict[str, np.ndarray], title: str, ylab: str, fname: str):
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, v in series.items():
        ax.plot(epochs, v, label=k)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / fname, dpi=200)
    plt.close(fig)


def main() -> None:
    # ---------------------------
    # USER CONFIG
    # ---------------------------
    base_dir = Path("/home/goring/path_kernel/runs/modadd_mlp_depth3_width256_analysis_1201/20260112_122623_seed1_p97_tf0.500_a1_wd0.05")
    out_dir = Path("/home/goring/path_kernel/gate_space_AH_fixed")
    out_dir.mkdir(parents=True, exist_ok=True)

    bits_per_layer = 24        # <-- key: coarsen code; 16-64 works well
    code_hash_seed = 0

    eval_bs = 4096
    num_workers = 0

    # for gradient metric H:
    grad_bs = 1024
    grad_batches = 6           # compute grad over ~6 batches

    # top-support edges for F:
    top_edge_frac = 0.01       # fixed top 1% avoids spike artifacts

    # ---------------------------
    # load config + data splits
    # ---------------------------
    cfg = load_json(base_dir / "config.resolved.json")
    p = int(cfg["data"]["p"])
    spec = ModularAdditionSpec(
        p=p,
        train_fraction=float(cfg["data"]["train_fraction"]),
        split_seed=int(cfg["data"].get("split_seed", 0)),
    )
    train_idx, test_idx = make_splits(spec)
    train_ds = ModularAdditionDataset(p=p, indices=train_idx)
    test_ds = ModularAdditionDataset(p=p, indices=test_idx)

    train_loader = DataLoader(train_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True)

    grad_loader = DataLoader(train_ds, batch_size=grad_bs, shuffle=True, num_workers=0, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, d_in=train_ds.d_in, d_out=p, device=device)

    # discover checkpoints
    ckpts: List[Tuple[str, Path, int]] = []
    if (base_dir / "checkpoints/model_init.pt").exists():
        ckpts.append(("init", base_dir / "checkpoints/model_init.pt", 0))
    ckpt_dir = base_dir / "analysis/checkpoints"
    for pt in sorted(ckpt_dir.glob("model_epoch_*.pt")):
        try:
            ep = int(pt.stem.split("_")[-1])
            ckpts.append((pt.stem, pt, ep))
        except Exception:
            pass
    ckpts.sort(key=lambda t: t[2])
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found under {base_dir}")

    # code hasher
    hasher = CodeHasher.create(width=model.cfg.width, bits_per_layer=bits_per_layer, seed=code_hash_seed)

    # storage for timeseries
    epochs = []
    acc_train = []
    acc_test = []

    ncode_train = []
    ncode_test = []
    perp_train = []
    perp_test = []

    purity_train = []
    purity_test = []
    mi_train = []
    mi_test = []

    dead_L1_tr, dead_L2_tr, dead_L3_tr = [], [], []
    dead_L1_te, dead_L2_te, dead_L3_te = [], [], []

    z12_tr, z23_tr = [], []
    z12_te, z23_te = [], []

    sp_w2_tr, sp_w3_tr = [], []
    mass_top_w2_tr, mass_top_w3_tr = [], []

    # init caches for G/H (edge class supports)
    init_s12_c_tr = None
    init_s23_c_tr = None
    init_dom12 = init_seed12 = init_purity12 = None
    init_dom23 = init_seed23 = init_purity23 = None

    # we’ll treat last checkpoint as “final” for G/H/H
    final_label, final_path, final_epoch = ckpts[-1]

    # ---------------------------
    # main loop over checkpoints
    # ---------------------------
    for name, path, ep in ckpts:
        print(f"[{name}] loading {path}")
        load_checkpoint(model, path, device)
        epochs.append(ep)

        # A) accuracy
        at = evaluate_accuracy(model, train_loader, device)
        ae = evaluate_accuracy(model, test_loader, device)
        acc_train.append(at)
        acc_test.append(ae)

        # B/C) code stats on train/test using hashed codes
        def collect_codes(loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
            all_codes = []
            all_y = []
            with torch.no_grad():
                for x, y in loader:
                    x = x.to(device=device, dtype=torch.float32, non_blocking=True)
                    _, gates, _, _ = model.forward_with_aux(x)
                    g1, g2, g3 = gates[:3]
                    c = hasher.hash_batch(g1, g2, g3)
                    all_codes.append(c)
                    all_y.append(y.cpu().numpy())
            return np.concatenate(all_codes, axis=0), np.concatenate(all_y, axis=0)

        codes_tr, y_tr = collect_codes(train_loader)
        codes_te, y_te = collect_codes(test_loader)

        st_tr = code_stats(codes_tr, y_tr.astype(np.int64), num_classes=p)
        st_te = code_stats(codes_te, y_te.astype(np.int64), num_classes=p)

        ncode_train.append(st_tr["n_codes"])
        ncode_test.append(st_te["n_codes"])
        perp_train.append(st_tr["perplexity"])
        perp_test.append(st_te["perplexity"])

        purity_train.append(st_tr["purity"])
        purity_test.append(st_te["purity"])
        mi_train.append(st_tr["I_code_y"])
        mi_test.append(st_te["I_code_y"])

        # E) dead units + zero-support edges
        dead_tr, s12_tr, s23_tr = edge_supports_all(model, train_loader, device)
        dead_te, s12_te, s23_te = edge_supports_all(model, test_loader, device)

        dead_L1_tr.append(dead_tr[0]); dead_L2_tr.append(dead_tr[1]); dead_L3_tr.append(dead_tr[2])
        dead_L1_te.append(dead_te[0]); dead_L2_te.append(dead_te[1]); dead_L3_te.append(dead_te[2])

        z12_tr.append(float((s12_tr == 0).mean()))
        z23_tr.append(float((s23_tr == 0).mean()))
        z12_te.append(float((s12_te == 0).mean()))
        z23_te.append(float((s23_te == 0).mean()))

        # F) support <-> weight alignment (train supports)
        w2 = model.hidden[1].weight.detach().abs().cpu().numpy()
        w3 = model.hidden[2].weight.detach().abs().cpu().numpy()

        sp_w2_tr.append(spearman_corr(s12_tr.ravel().astype(np.float64), w2.ravel().astype(np.float64)))
        sp_w3_tr.append(spearman_corr(s23_tr.ravel().astype(np.float64), w3.ravel().astype(np.float64)))

        # fixed top-fraction by support avoids pathological quantile behavior
        def top_mass(s: np.ndarray, w: np.ndarray, frac: float) -> float:
            flat_s = s.ravel()
            flat_w = w.ravel()
            k = max(1, int(frac * flat_s.size))
            idx = np.argpartition(flat_s, -k)[-k:]
            return float(flat_w[idx].sum() / (flat_w.sum() + 1e-12))

        mass_top_w2_tr.append(top_mass(s12_tr, w2, top_edge_frac))
        mass_top_w3_tr.append(top_mass(s23_tr, w3, top_edge_frac))

        # cache init edge-by-class supports for G/H
        if name == "init":
            init_s12_c_tr, init_s23_c_tr = edge_supports_by_class(model, train_loader, num_classes=p, device=device)
            dom12, seed12, tot12 = dominant_label_and_seed(init_s12_c_tr)
            dom23, seed23, tot23 = dominant_label_and_seed(init_s23_c_tr)
            init_dom12, init_seed12 = dom12, seed12
            init_dom23, init_seed23 = dom23, seed23
            init_purity12 = (seed12 / np.maximum(1, tot12)).astype(np.float64)
            init_purity23 = (seed23 / np.maximum(1, tot23)).astype(np.float64)

    # convert to arrays
    epochs = np.array(epochs, dtype=np.int64)
    order = np.argsort(epochs)
    epochs = epochs[order]

    def arr(x): return np.array(x, dtype=np.float64)[order]

    # A) accuracy
    plot_timeseries(
        out_dir, epochs,
        {"train acc": arr(acc_train), "test acc": arr(acc_test)},
        "A) Accuracy over training", "accuracy", "plot_A_accuracy.png"
    )

    # B) code diversity (hashed)
    plot_timeseries(
        out_dir, epochs,
        {"#codes (train)": arr(ncode_train), "#codes (test)": arr(ncode_test),
         "perplexity (train)": arr(perp_train), "perplexity (test)": arr(perp_test)},
        "B) Code diversity (hashed gate codes)", "count / effective #codes", "plot_B_code_diversity.png"
    )

    # C) code-label alignment (hashed)
    plot_timeseries(
        out_dir, epochs,
        {"avg purity (train)": arr(purity_train), "avg purity (test)": arr(purity_test),
         "I(code;label) bits (train)": arr(mi_train), "I(code;label) bits (test)": arr(mi_test)},
        "C) Code↔label alignment (hashed)", "purity / MI(bits)", "plot_C_code_label_alignment.png"
    )

    # E) pruning/inactivity
    plot_timeseries(
        out_dir, epochs,
        {"dead frac L1 (train)": arr(dead_L1_tr),
         "dead frac L2 (train)": arr(dead_L2_tr),
         "dead frac L3 (train)": arr(dead_L3_tr),
         "dead frac L1 (test)": arr(dead_L1_te),
         "dead frac L2 (test)": arr(dead_L2_te),
         "dead frac L3 (test)": arr(dead_L3_te),
         "zero-support edges 1→2 (train)": arr(z12_tr),
         "zero-support edges 2→3 (train)": arr(z23_tr)},
        "E) Pruning / inactivity", "fraction", "plot_E_pruning.png"
    )

    # F) edge-space alignment
    plot_timeseries(
        out_dir, epochs,
        {"Spearman(support,|w2|)": arr(sp_w2_tr),
         "Spearman(support,|w3|)": arr(sp_w3_tr),
         "mass on top-support edges (w2)": arr(mass_top_w2_tr),
         "mass on top-support edges (w3)": arr(mass_top_w3_tr)},
        "F) Edge-space: support↔weight alignment (train supports)", "corr / mass fraction", "plot_F_edge_alignment.png"
    )

    # ---------------------------
    # G/H computed init -> final in edge-space
    # ---------------------------
    print(f"[final] computing G/H against {final_label} ({final_path})")
    load_checkpoint(model, final_path, device)
    final_s12_c_tr, final_s23_c_tr = edge_supports_by_class(model, train_loader, num_classes=p, device=device)
    dom12_1, seed12_1, tot12_1 = dominant_label_and_seed(final_s12_c_tr)
    dom23_1, seed23_1, tot23_1 = dominant_label_and_seed(final_s23_c_tr)

    # G1) dominant-label retention vs seed size (edges 1->2 and 2->3)
    k_list = np.array([1, 2, 5, 10, 20, 40, 80, 120, 160], dtype=np.int64)
    def retention_curve(init_dom, init_seed, final_dom):
        ret = []
        cnt = []
        for k in k_list:
            m = init_seed.ravel() >= k
            cnt.append(int(m.sum()))
            ret.append(float((final_dom.ravel()[m] == init_dom.ravel()[m]).mean()) if m.any() else float("nan"))
        return np.array(ret), np.array(cnt)

    ret12, cnt12 = retention_curve(init_dom12, init_seed12, dom12_1)
    ret23, cnt23 = retention_curve(init_dom23, init_seed23, dom23_1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_list, ret12, marker="o", label="retention 1→2")
    ax.plot(k_list, ret23, marker="o", label="retention 2→3")
    ax.set_xlabel("k (init dominant support threshold)")
    ax.set_ylabel("P(dom_label(t1)=dom_label(t0))")
    ax.set_title("G) Dominant-label retention vs seed size (edges, train)")
    ax2 = ax.twinx()
    ax2.plot(k_list, cnt12, linestyle="--", label="#edges (1→2)")
    ax2.plot(k_list, cnt23, linestyle="--", label="#edges (2→3)")
    ax2.set_ylabel("count")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "plot_G_edge_dom_retention.png", dpi=200)
    plt.close(fig)

    # G2) same-class support transfer (edges): E[s1_same | s0_same=s]
    def same_class_transfer(init_dom, init_s_c, final_s_c):
        c0 = init_dom
        # s0_same = max over class at init
        s0_same = init_s_c.max(axis=0)
        # s1_same = support at final for the *same init dominant class*
        # gather final_s_c[c0, i, j]
        flat_c0 = c0.ravel()
        flat_s1 = final_s_c.reshape(final_s_c.shape[0], -1)
        idx = np.arange(flat_c0.size)
        s1_same = flat_s1[flat_c0, idx].reshape(c0.shape)
        return s0_same.astype(np.int64), s1_same.astype(np.int64)

    s0_12, s1_12 = same_class_transfer(init_dom12, init_s12_c_tr, final_s12_c_tr)
    bins = make_bins(int(s0_12.max()))
    centers, mean, p10, p90, counts = bin_stats(s0_12.ravel(), s1_12.ravel(), bins)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(centers, mean, label="E[s1_same | s0_same bin]")
    ax.fill_between(centers, p10, p90, alpha=0.2, label="10/90 pct")
    ax.set_xlabel("s0_same (init dominant support, binned)")
    ax.set_ylabel("s1_same (support in same init class at final)")
    ax.set_title("G) Same-class support transfer (edges 1→2, train)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "plot_G_same_class_transfer_edges12.png", dpi=200)
    plt.close(fig)

    # H) do init-pure edges get more gradient later?
    # compute final gradients on train minibatches
    g2, g3 = edge_grad_abs(model, grad_loader, device, max_batches=grad_batches)

    # bin mean grad by init purity
    def plot_grad_vs_purity(init_purity: np.ndarray, grad_abs: np.ndarray, title: str, fname: str):
        x = init_purity.ravel().astype(np.float64)
        y = grad_abs.ravel().astype(np.float64)
        bins = np.linspace(0.0, 1.0, 21)
        centers, mean, p10, p90, counts = bin_stats(x, y, bins)
        corr = spearman_corr(x, y)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(centers, mean, label=f"mean |grad| (Spearman={corr:.3f})")
        ax.fill_between(centers, p10, p90, alpha=0.2, label="10/90 pct")
        ax.set_xlabel("init purity(edge) = s_dom / s_total")
        ax.set_ylabel("final mean |grad(edge)|")
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=200)
        plt.close(fig)

    plot_grad_vs_purity(init_purity12, g2, "H) Init purity vs later gradient (w2 edges, train)", "plot_H_grad_vs_init_purity_w2.png")
    plot_grad_vs_purity(init_purity23, g3, "H) Init purity vs later gradient (w3 edges, train)", "plot_H_grad_vs_init_purity_w3.png")

    # save metrics CSV-ish npz
    np.savez(
        out_dir / "metrics_AH.npz",
        epochs=epochs,
        acc_train=arr(acc_train),
        acc_test=arr(acc_test),
        n_codes_train=arr(ncode_train),
        n_codes_test=arr(ncode_test),
        perplexity_train=arr(perp_train),
        perplexity_test=arr(perp_test),
        purity_train=arr(purity_train),
        purity_test=arr(purity_test),
        mi_train=arr(mi_train),
        mi_test=arr(mi_test),
        dead_L1_tr=arr(dead_L1_tr),
        dead_L2_tr=arr(dead_L2_tr),
        dead_L3_tr=arr(dead_L3_tr),
        z12_tr=arr(z12_tr),
        z23_tr=arr(z23_tr),
        spearman_w2=arr(sp_w2_tr),
        spearman_w3=arr(sp_w3_tr),
        mass_top_w2=arr(mass_top_w2_tr),
        mass_top_w3=arr(mass_top_w3_tr),
        k_list=k_list,
        ret12=ret12,
        ret23=ret23,
        cnt12=cnt12,
        cnt23=cnt23,
    )

    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
