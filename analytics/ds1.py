"""
Deep Gate Path-Kernel Mean-Field Tracking (Two-Block Approximation + Per-Layer State Variables)

What this script adds (per your request):

(1) Two-block best-fit approximation K_hat(d,w,b) for:
    - each per-layer gate kernel K_l
    - the deep path kernel K_deep = ⊙_l K_l

    and diagnostics:
      - residual_ratio = ||K - K_hat||_F / ||K||_F
      - R2_fit = 1 - ||K-K_hat||_F^2 / ||K||_F^2
      - energy_ratio = ||K_hat||_F^2 / ||K||_F^2

(2) Per-layer MF “state variables”:
      d_l(t), w_l(t), b_l(t)
    plus signal ratio:
      s_l(t) = (w_l - b_l)/(d_l - w_l)
    and deep multiplicative signal:
      log_s_path(t) = Σ_l log(max(s_l, eps))

(3) Predicted PR using the fitted two-block kernel:
      PR_pred = PR(K_hat)
    compared to actual:
      PR_actual = PR(K)

(4) Plots saved to disk (headless-safe):
      analysis.png

Notes:
- Gate kernels are cosine kernels of normalized gates: K_l = g_norm g_norm^T (PSD).
- Path kernel is Schur product: K_deep = ⊙_l K_l (PSD by Schur product theorem).
- Two-block fit is least-squares optimal under Frobenius metric by category means.

Run:
  python script.py

Outputs:
  - analysis.png
  - results.pt
"""

import os
import math
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Headless-safe plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -----------------------------
# Reproducibility
# -----------------------------
torch.manual_seed(42)
np.random.seed(42)


# -----------------------------
# CONFIGURATION
# -----------------------------
class Config:
    # Dataset
    p = 97
    train_fraction = 0.5
    seed = 42

    # Model
    depth = 4
    width = 512
    use_residual = False  # keep False for clean path kernel

    # Training

    epochs = 25000
    batch_size = 256
    lr_u = 1e-4
    lr_w = 1e-3
    weight_decay_u = 0.005
    weight_decay_w = 0.05
    grad_clip = 1.0

    # Gate temperature schedule
    tau_start = 0.5
    tau_end = 0.05
    tau_hold_epochs = 2000

    # Metrics
    metrics_every = 100
    probe_size = 128
    hamming_pairs = 1500

    # Plot/save
    save_plot_path = "analysis.png"
    save_results_path = "results.pt"

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def __init__(self):
        print(f"Using device: {self.device}")
        if self.device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")


config = Config()


# -----------------------------
# DATASET: MODULAR ADDITION
# -----------------------------
class ModularAdditionDataset:
    def __init__(self, p, train_fraction=0.5, seed=42):
        self.p = p
        self.train_fraction = train_fraction

        all_pairs = torch.cartesian_prod(torch.arange(p), torch.arange(p))
        n_total = len(all_pairs)

        rng = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_total, generator=rng)
        n_train = int(n_total * train_fraction)

        train_idx = perm[:n_train]
        test_idx = perm[n_train:]

        self.train_pairs = all_pairs[train_idx]
        self.test_pairs = all_pairs[test_idx]

        self.train_data = self._to_onehot(self.train_pairs)
        self.test_data = self._to_onehot(self.test_pairs)

        self.train_labels = (self.train_pairs[:, 0] + self.train_pairs[:, 1]) % p
        self.test_labels = (self.test_pairs[:, 0] + self.test_pairs[:, 1]) % p

        print(f"Dataset created: p={p}, train={len(self.train_pairs)}, test={len(self.test_pairs)}")

    def _to_onehot(self, pairs):
        a = F.one_hot(pairs[:, 0], num_classes=self.p).float()
        b = F.one_hot(pairs[:, 1], num_classes=self.p).float()
        return torch.cat([a, b], dim=1)

    def get_dataloaders(self, batch_size):
        train_ds = torch.utils.data.TensorDataset(self.train_data, self.train_labels)
        test_ds = torch.utils.data.TensorDataset(self.test_data, self.test_labels)

        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        return train_loader, test_loader

    def get_probe_subset(self, size):
        all_data = torch.cat([self.train_data, self.test_data], dim=0)
        all_labels = torch.cat([self.train_labels, self.test_labels], dim=0)
        all_pairs = torch.cat([self.train_pairs, self.test_pairs], dim=0)

        # Balanced by sum class (as much as possible)
        unique = torch.unique(all_labels)
        per_class = max(1, size // len(unique))

        idxs = []
        for s in unique:
            class_idx = torch.where(all_labels == s)[0]
            take = min(len(class_idx), per_class)
            idxs.append(class_idx[:take])
        idxs = torch.cat(idxs)

        # Top up randomly if needed
        if len(idxs) < size:
            remaining = size - len(idxs)
            all_idx = torch.arange(len(all_data))
            mask = torch.ones(len(all_data), dtype=torch.bool)
            mask[idxs] = False
            avail = all_idx[mask]
            if len(avail) > 0:
                extra = avail[torch.randperm(len(avail))[:remaining]]
                idxs = torch.cat([idxs, extra])

        return all_data[idxs], all_labels[idxs], all_pairs[idxs]


# -----------------------------
# MODEL: SMOOTH GATED MLP
# -----------------------------
class SmoothGatedMLP(nn.Module):
    def __init__(self, d_in, d_out, width, depth, tau=0.5, use_residual=False):
        super().__init__()
        self.depth = depth
        self.width = width
        self.tau = tau
        self.use_residual = use_residual

        self.W_in = nn.Linear(d_in, width, bias=False)
        self.U_in = nn.Linear(d_in, width, bias=True)

        self.W_layers = nn.ModuleList([nn.Linear(width, width, bias=False) for _ in range(depth - 1)])
        self.U_layers = nn.ModuleList([nn.Linear(width, width, bias=True) for _ in range(depth - 1)])

        self.W_out = nn.Linear(width, d_out, bias=False)
        self._init_weights()

    def _init_weights(self):
        for layer in [self.W_in] + list(self.W_layers) + [self.W_out]:
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="linear")
        for layer in [self.U_in] + list(self.U_layers):
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="linear")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x, return_gates=False):
        gates = []

        z0 = self.W_in(x)
        u0 = self.U_in(x)
        g0 = torch.sigmoid(u0 / self.tau)
        h = z0 * g0
        gates.append(g0)

        for i in range(self.depth - 1):
            z = self.W_layers[i](h)
            u = self.U_layers[i](h)
            g = torch.sigmoid(u / self.tau)
            if self.use_residual:
                h = z * g + h
            else:
                h = z * g
            gates.append(g)

        out = self.W_out(h)
        if return_gates:
            return out, gates
        return out

    @torch.no_grad()
    def compute_gates(self, x):
        gates = []
        u0 = self.U_in(x)
        g0 = torch.sigmoid(u0 / self.tau)
        gates.append(g0)
        h = self.W_in(x) * g0

        for i in range(self.depth - 1):
            u = self.U_layers[i](h)
            g = torch.sigmoid(u / self.tau)
            gates.append(g)
            z = self.W_layers[i](h)
            if self.use_residual:
                h = z * g + h
            else:
                h = z * g
        return gates


# -----------------------------
# MEAN-FIELD / TWO-BLOCK HELPERS
# -----------------------------
def participation_ratio(K: torch.Tensor, eps: float = 1e-12) -> float:
    """PR(K) = (tr K)^2 / tr(K^2)."""
    tr = torch.trace(K)
    tr2 = torch.trace(K @ K)
    pr = (tr * tr) / (tr2 + eps)
    return float(min(pr, K.shape[0]))


def two_block_fit(K: torch.Tensor, cls: torch.Tensor, eps: float = 1e-12):
    """
    Best-fit two-block kernel (3 parameters):
      diag = d
      within-class offdiag = w
      between-class = b

    Returns:
      d,w,b, K_hat, residual_ratio, R2_fit, energy_ratio
    """
    n = K.shape[0]
    device = K.device
    I = torch.eye(n, device=device, dtype=torch.bool)
    same = (cls.view(-1, 1) == cls.view(1, -1))  # includes diagonal

    diag_mask = I
    within_mask = same & (~I)
    between_mask = (~same)

    d = K[diag_mask].mean()

    if within_mask.any():
        w = K[within_mask].mean()
    else:
        w = d.clone()

    if between_mask.any():
        b = K[between_mask].mean()
    else:
        b = torch.zeros_like(d)

    # Construct K_hat: b*J + (w-b)*same + (d-w)*I
    J = torch.ones((n, n), device=device, dtype=K.dtype)
    K_hat = b * J + (w - b) * same.to(K.dtype) + (d - w) * I.to(K.dtype)

    # Diagnostics
    froK = torch.norm(K, p="fro") + eps
    res = K - K_hat
    froRes = torch.norm(res, p="fro")

    residual_ratio = float(froRes / froK)
    R2_fit = float(1.0 - (froRes * froRes) / (froK * froK))
    energy_ratio = float((torch.norm(K_hat, p="fro") ** 2) / (torch.norm(K, p="fro") ** 2 + eps))

    return float(d), float(w), float(b), K_hat, residual_ratio, R2_fit, energy_ratio


def signal_ratio(d: float, w: float, b: float, eps: float = 1e-12) -> float:
    """
    s = (w-b)/(d-w)  (within-vs-between contrast over diagonal-vs-within “noise”)
    """
    num = (w - b)
    den = (d - w)
    return float(num / (den + eps))


# -----------------------------
# METRICS TRACKER
# -----------------------------
class MetricsTracker:
    def __init__(self, depth: int):
        self.depth = depth
        self.h = {
            "epoch": [],
            "train_loss": [], "train_acc": [],
            "test_loss": [], "test_acc": [],
            "tau": [],

            # Path kernel
            "pr_path": [],
            "pr_path_pred": [],
            "resid_ratio_path": [],
            "r2_path": [],
            "energy_ratio_path": [],
            "d_path": [], "w_path": [], "b_path": [],
            "s_path": [],
            "log_s_path": [],

            # Per-layer
            "pr_layer_mean": [],
            "d_layers": [], "w_layers": [], "b_layers": [],
            "s_layers": [],
            "log_s_layers": [],
            "resid_ratio_layers_mean": [],
            "r2_layers_mean": [],

            # Other dynamics metrics you already use
            "bottleneck_off": [],
            "hamming_within": [], "hamming_between": [],
            "gate_stability": [],
            "ode_mobility": [],
        }

    @torch.no_grad()
    def compute_metrics(self, model, probe_x, probe_pairs, tau):
        device = probe_x.device
        n = probe_x.shape[0]

        # sums define classes
        sums = (probe_pairs[:, 0] + probe_pairs[:, 1]) % config.p
        sums = sums.to(device)

        gates = model.compute_gates(probe_x)

        # 1) Per-layer gate kernels
        gate_kernels = []
        for l in range(self.depth):
            g = gates[l]  # (n, width)
            g = g / (g.norm(dim=1, keepdim=True) + 1e-8)
            K = g @ g.T
            gate_kernels.append(K)

        # 2) Deep path kernel
        K_path = torch.ones((n, n), device=device)
        for K in gate_kernels:
            K_path = K_path * K

        # 3) Per-layer two-block fits + per-layer PR
        d_layers, w_layers, b_layers = [], [], []
        s_layers, log_s_layers = [], []
        pr_layers = []
        resid_ratio_layers, r2_layers = [], []

        eps = 1e-12
        for l in range(self.depth):
            K = gate_kernels[l]
            pr_layers.append(participation_ratio(K))

            d, w, b, Khat, resid_ratio, r2, energy_ratio = two_block_fit(K, sums, eps=eps)
            d_layers.append(d); w_layers.append(w); b_layers.append(b)
            resid_ratio_layers.append(resid_ratio)
            r2_layers.append(r2)

            s = signal_ratio(d, w, b, eps=eps)
            s_layers.append(s)
            log_s_layers.append(math.log(max(s, 1e-12)))

        # 4) Path kernel two-block fit + predicted PR
        pr_path = participation_ratio(K_path)
        d, w, b, Khat_path, resid_ratio_path, r2_path, energy_ratio_path = two_block_fit(K_path, sums, eps=eps)
        pr_path_pred = participation_ratio(Khat_path)

        s_path = signal_ratio(d, w, b, eps=eps)
        log_s_path = float(np.sum(np.log(np.maximum(np.array(s_layers), 1e-12))))

        # 5) Bottleneck / context off-diagonal ratio (as before)
        bottleneck_off = self._bottleneck_off(gate_kernels)

        # 6) Hamming distances (threshold 0.5)
        h_within, h_between = self._hamming_distances(gates, sums, n_pairs=config.hamming_pairs)

        # 7) ODE mobility proxy
        ode_mobility = self._ode_mobility(gate_kernels)

        metrics = {
            "tau": float(tau),

            "pr_path": pr_path,
            "pr_path_pred": pr_path_pred,
            "resid_ratio_path": resid_ratio_path,
            "r2_path": r2_path,
            "energy_ratio_path": energy_ratio_path,
            "d_path": d, "w_path": w, "b_path": b,
            "s_path": s_path,
            "log_s_path": log_s_path,

            "pr_layer_mean": float(np.mean(pr_layers)),
            "d_layers": d_layers,
            "w_layers": w_layers,
            "b_layers": b_layers,
            "s_layers": s_layers,
            "log_s_layers": log_s_layers,
            "resid_ratio_layers_mean": float(np.mean(resid_ratio_layers)),
            "r2_layers_mean": float(np.mean(r2_layers)),

            "bottleneck_off": float(bottleneck_off),
            "hamming_within": float(h_within),
            "hamming_between": float(h_between),
            "ode_mobility": float(ode_mobility),
        }
        return metrics

    def update(self, epoch, train_loss, train_acc, test_loss, test_acc, metrics):
        self.h["epoch"].append(int(epoch))
        self.h["train_loss"].append(float(train_loss))
        self.h["train_acc"].append(float(train_acc))
        self.h["test_loss"].append(float(test_loss))
        self.h["test_acc"].append(float(test_acc))

        for k, v in metrics.items():
            if k in self.h:
                self.h[k].append(v)

    def set_gate_stability(self, stability: float):
        self.h["gate_stability"].append(float(stability))

    @staticmethod
    def _bottleneck_off(gate_kernels):
        L = len(gate_kernels)
        n = gate_kernels[0].shape[0]
        device = gate_kernels[0].device
        I = torch.eye(n, device=device)

        measures = []
        for k in range(L):
            ctx = torch.ones((n, n), device=device)
            for m in range(L):
                if m != k:
                    ctx = ctx * gate_kernels[m]
            off = ctx * (1 - I)
            denom = torch.norm(ctx, p="fro") + 1e-12
            measures.append(float(torch.norm(off, p="fro") / denom))
        return float(np.mean(measures))

    @staticmethod
    def _ode_mobility(gate_kernels):
        L = len(gate_kernels)
        n = gate_kernels[0].shape[0]
        mob = 0.0
        for K in gate_kernels:
            mob += float(torch.norm(K - K.mean(), p="fro") / (n * n))
        return mob / L

    @staticmethod
    @torch.no_grad()
    def _hamming_distances(gates, sums, n_pairs=1500):
        device = sums.device
        n = sums.shape[0]

        # binarize per-layer gates at 0.5
        bins = [(g > 0.5).to(torch.int32) for g in gates]

        # sample random pairs
        n_pairs = min(n_pairs, n * (n - 1) // 2)
        i_idx = torch.randint(0, n, (n_pairs,), device=device)
        j_idx = torch.randint(0, n, (n_pairs,), device=device)

        within = []
        between = []

        for t in range(n_pairs):
            i = int(i_idx[t]); j = int(j_idx[t])
            if i == j:
                continue
            same = bool(sums[i] == sums[j])

            diff = 0
            total = 0
            for B in bins:
                diff += int((B[i] != B[j]).sum().item())
                total += B.shape[1]
            h = diff / max(total, 1)

            if same:
                within.append(h)
            else:
                between.append(h)

        return (float(np.mean(within)) if within else 0.0,
                float(np.mean(between)) if between else 0.0)

    def plot(self, save_path="analysis.png"):
        e = np.array(self.h["epoch"])
        if len(e) == 0:
            print("No metrics to plot.")
            return

        # grok epoch (first time test acc > 0.9)
        test_acc = np.array(self.h["test_acc"])
        grok_idx = np.where(test_acc > 0.9)[0]
        grok_epoch = int(e[grok_idx[0]]) if len(grok_idx) > 0 else None

        fig = plt.figure(figsize=(22, 14))

        # 1) Loss
        ax = plt.subplot(3, 4, 1)
        ax.semilogx(e, self.h["train_loss"], label="Train")
        ax.semilogx(e, self.h["test_loss"], label="Test")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 2) Accuracy
        ax = plt.subplot(3, 4, 2)
        ax.semilogx(e, self.h["train_acc"], label="Train")
        ax.semilogx(e, self.h["test_acc"], label="Test")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Accuracy")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 3) PR path: actual vs pred
        ax = plt.subplot(3, 4, 3)
        ax.semilogx(e, self.h["pr_path"], label="PR_actual (K_path)", linewidth=2)
        ax.semilogx(e, self.h["pr_path_pred"], label="PR_pred (two-block K_hat)", linestyle="--", linewidth=2)
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Path Kernel Effective Rank (PR): actual vs predicted")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 4) Two-block fit quality for path kernel
        ax = plt.subplot(3, 4, 4)
        ax.semilogx(e, self.h["r2_path"], label="R2_fit (path)")
        ax.semilogx(e, self.h["resid_ratio_path"], label="residual_ratio (path)")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Two-block fit quality (path)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 5) Mean per-layer PR
        ax = plt.subplot(3, 4, 5)
        ax.semilogx(e, self.h["pr_layer_mean"], label="mean PR(K_l)")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Per-layer PR (mean)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 6) Mean per-layer fit quality
        ax = plt.subplot(3, 4, 6)
        ax.semilogx(e, self.h["r2_layers_mean"], label="mean R2_fit (layers)")
        ax.semilogx(e, self.h["resid_ratio_layers_mean"], label="mean residual_ratio (layers)")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Two-block fit quality (per-layer mean)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 7) Signal ratios: s_path and log_s_path
        ax = plt.subplot(3, 4, 7)
        ax.semilogx(e, self.h["s_path"], label="s_path = (w-b)/(d-w)")
        ax2 = ax.twinx()
        ax2.semilogx(e, self.h["log_s_path"], label="log_s_path = Σ log s_l", linestyle="--")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Signal ratios: s_path and Σ log s_l")
        ax.grid(True, alpha=0.3)
        # merge legends
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(lines + lines2, labels + labels2, loc="best")

        # 8) Bottleneck
        ax = plt.subplot(3, 4, 8)
        ax.semilogx(e, self.h["bottleneck_off"])
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Bottleneck opening (context off/total)")
        ax.grid(True, alpha=0.3)

        # 9) Hamming within/between
        ax = plt.subplot(3, 4, 9)
        ax.semilogx(e, self.h["hamming_within"], label="within")
        ax.semilogx(e, self.h["hamming_between"], label="between")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Gate Hamming distance (thr=0.5)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 10) Gate stability
        ax = plt.subplot(3, 4, 10)
        if len(self.h["gate_stability"]) > 0:
            ax.semilogx(e, self.h["gate_stability"])
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Gate stability (relative change)")
        ax.grid(True, alpha=0.3)

        # 11) ODE mobility proxy
        ax = plt.subplot(3, 4, 11)
        ax.semilogx(e, self.h["ode_mobility"])
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("ODE mobility proxy")
        ax.grid(True, alpha=0.3)

        # 12) Temperature schedule + summary
        ax = plt.subplot(3, 4, 12)
        ax.semilogx(e, self.h["tau"])
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Gate temperature τ")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        print(f"[saved plot] {save_path}")
        if grok_epoch is not None:
            print(f"[grokking] first epoch with test_acc > 0.9: {grok_epoch}")


# -----------------------------
# TRAINING LOOP
# -----------------------------
def tau_schedule(epoch: int) -> float:
    if epoch < config.tau_hold_epochs:
        return config.tau_start
    # cosine decay
    progress = (epoch - config.tau_hold_epochs) / max(1, (config.epochs - config.tau_hold_epochs))
    return config.tau_end + 0.5 * (config.tau_start - config.tau_end) * (1 + np.cos(np.pi * progress))


def main():
    print("=" * 80)
    print("Deep Gated Modular Addition — Two-Block MF Tracking")
    print("=" * 80)

    # Dataset
    dataset = ModularAdditionDataset(config.p, config.train_fraction, seed=config.seed)
    train_loader, test_loader = dataset.get_dataloaders(config.batch_size)

    # Probe
    probe_x, probe_y, probe_pairs = dataset.get_probe_subset(config.probe_size)
    probe_x = probe_x.to(config.device)
    probe_pairs = probe_pairs.to(config.device)

    # Model
    d_in = 2 * config.p
    d_out = config.p
    model = SmoothGatedMLP(d_in, d_out, config.width, config.depth, tau=config.tau_start, use_residual=config.use_residual)
    model = model.to(config.device)

    # Optimizers
    gate_params = [{"params": model.U_in.parameters(), "lr": config.lr_u}]
    for U in model.U_layers:
        gate_params.append({"params": U.parameters(), "lr": config.lr_u})

    weight_params = [{"params": model.W_in.parameters(), "lr": config.lr_w}]
    for W in model.W_layers:
        weight_params.append({"params": W.parameters(), "lr": config.lr_w})
    weight_params.append({"params": model.W_out.parameters(), "lr": config.lr_w})

    opt_gate = torch.optim.AdamW(gate_params, weight_decay=config.weight_decay_u)
    opt_w = torch.optim.AdamW(weight_params, weight_decay=config.weight_decay_w)

    tracker = MetricsTracker(depth=config.depth)
    prev_gates = None

    for epoch in range(config.epochs):
        # temperature
        tau = tau_schedule(epoch)
        model.tau = tau

        # -------- train --------
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for x, y in train_loader:
            x = x.to(config.device)
            y = y.to(config.device)

            out = model(x)
            loss = F.cross_entropy(out, y)

            opt_gate.zero_grad(set_to_none=True)
            opt_w.zero_grad(set_to_none=True)
            loss.backward()

            if config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

            opt_gate.step()
            opt_w.step()

            train_loss += float(loss.item())
            pred = out.argmax(dim=1)
            train_total += y.numel()
            train_correct += int((pred == y).sum().item())

        train_loss /= max(1, len(train_loader))
        train_acc = train_correct / max(1, train_total)

        # -------- eval --------
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(config.device)
                y = y.to(config.device)
                out = model(x)
                loss = F.cross_entropy(out, y)
                test_loss += float(loss.item())
                pred = out.argmax(dim=1)
                test_total += y.numel()
                test_correct += int((pred == y).sum().item())
        test_loss /= max(1, len(test_loader))
        test_acc = test_correct / max(1, test_total)

        # -------- metrics --------
        if epoch % config.metrics_every == 0:
            metrics = tracker.compute_metrics(model, probe_x, probe_pairs, tau=tau)

            # gate stability
            with torch.no_grad():
                cur_gates = model.compute_gates(probe_x)
                if prev_gates is None:
                    stability = 0.0
                else:
                    st = 0.0
                    for g_prev, g_cur in zip(prev_gates, cur_gates):
                        num = torch.norm(g_cur - g_prev, p=2)
                        den = torch.norm(g_prev, p=2) + 1e-12
                        st += float(num / den)
                    stability = st / config.depth
                prev_gates = cur_gates
            tracker.set_gate_stability(stability)

            tracker.update(epoch, train_loss, train_acc, test_loss, test_acc, metrics)

            print(
                f"ep {epoch:5d} | "
                f"train {train_loss:.3f}/{train_acc:.3f} | "
                f"test {test_loss:.3f}/{test_acc:.3f} | "
                f"PR {metrics['pr_path']:.2f} (pred {metrics['pr_path_pred']:.2f}) | "
                f"R2 {metrics['r2_path']:.3f} | "
                f"log_s_path {metrics['log_s_path']:.3f} | "
                f"τ {tau:.3f}"
            )

        # stop if near-perfect generalization late
        if (test_acc > 0.99) and (epoch > config.tau_hold_epochs) and (epoch > 50000):
            print("\nEarly stop: near-perfect generalization.")
            break

    # plots + save
    tracker.plot(config.save_plot_path)

    results = {
        "config": vars(config),
        "history": tracker.h,
        "model_state": model.state_dict(),
    }
    torch.save(results, config.save_results_path)
    print(f"[saved results] {config.save_results_path}")


if __name__ == "__main__":
    main()
