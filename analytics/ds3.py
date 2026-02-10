"""
Deep Gate Path-Kernel Mean-Field Tracking
(Two-Block Approximation + Per-Layer State Variables + TRUE MF Forward Prediction)
+ Tied-gate (ReLU-like) model
+ Sanity PR curves: unnormalized gate kernel + activation kernel

What this script implements (your requested upgrades):

A) Tied-gate model (Option 1):
   Gates are computed from the SAME preactivations used for the layer features.
   For each layer:
      a_l(x) = Linear_l(h_{l-1}(x))
      g_l(x) = sigmoid(a_l(x)/tau)
      h_l(x) = a_l(x) ⊙ g_l(x)          (and optional residual)

   As tau -> 0, g_l approximates a hard indicator 1[a_l>0], i.e. ReLU-like gating.

B) Three kernel “views” (measurement sanity):
   (1) Normalized gate cosine kernel:
        K_l^g = <g_norm(x_i), g_norm(x_j)>,  g_norm = g/||g||
   (2) UNnormalized gate dot kernel:
        K_l^{g,raw} = (1/W) <g(x_i), g(x_j)>
   (3) Activation cosine kernel (post-gate activations):
        K_l^h = <h_norm(x_i), h_norm(x_j)>,  h_norm = h/||h||

   For each view, the path kernel is the Schur product:
        K_path = ⊙_l K_l

   We track:
     - PR(K_path^g)  (main)
     - PR(K_path^{g,raw})   (sanity curve)
     - PR(K_path^h)         (sanity curve)

C) Two-block best-fit approximation K_hat(d,w,b) and fit quality:
   Given classes y_i (here modular sum):
     d = mean(diagonal)
     w = mean(within-class off-diagonal)
     b = mean(between-class)

   Construct:
     K_hat(d,w,b) = b*J + (w-b)*S + (d-w)*I
   where S_ij=1[y_i=y_j], J=11^T.

   Fit diagnostics:
     residual_ratio = ||K - K_hat||_F / ||K||_F
     R2_fit         = 1 - ||K-K_hat||_F^2 / ||K||_F^2
     energy_ratio   = ||K_hat||_F^2 / ||K||_F^2

D) PR prediction (two variants):
   1) “Fit-on-path” prediction (validation):
        PR_pred_fit = PR(K_hat(d_path, w_path, b_path))  where (d_path,w_path,b_path) fitted on K_path
   2) TRUE MF forward prediction from per-layer state variables:
        Fit (d_l,w_l,b_l) per-layer on K_l^g
        Then MF closure (two-block Schur product preserves two-block form):
          d_path^MF = Π_l d_l
          w_path^MF = Π_l w_l
          b_path^MF = Π_l b_l
        Define:
          PR_pred_MF = PR(K_hat(d_path^MF, w_path^MF, b_path^MF))

   This (2) is the mean-field predictive version (not fitting on the path kernel each epoch).

E) Per-layer signal ratio (your MF “state variables”):
      s_l(t) = (w_l - b_l)/(d_l - w_l)
   and deep multiplicative signal:
      log_s_path = Σ_l log(max(s_l, eps))

Outputs:
  - analysis.png
  - results.pt

Run:
  python script.py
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
    use_residual = False  # keep False for clean path-kernel interpretation

    # Training
    epochs = 25000
    batch_size = 256
    lr_bias = 1e-4          # "gate-like" params (biases) — optional but useful
    lr_weight = 1e-3        # weights
    weight_decay_bias = 0.0 # usually 0 for biases
    weight_decay_weight = 0.03
    grad_clip = 1.0

    # Gate temperature schedule
    tau_start = 0.005
    tau_end = 0.0005
    tau_hold_epochs = 500

    # Metrics
    metrics_every = 10
    probe_size = 256
    hamming_pairs = 2500

    # Plot/save
    save_plot_path = "analytics/analysis_4.png"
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

        # Balanced by sum class as much as possible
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
# MODEL: TIED-GATE GATED MLP (Option 1)
# -----------------------------
class TiedGatedMLP(nn.Module):
    """
    Tied-gate model:
      a = Linear(h)
      g = sigmoid(a/tau)
      h = a ⊙ g   (optionally + residual)
    """
    def __init__(self, d_in, d_out, width, depth, tau=0.5, use_residual=False):
        super().__init__()
        self.depth = depth
        self.width = width
        self.tau = tau
        self.use_residual = use_residual

        # Each layer produces preactivation a (with bias)
        self.A_in = nn.Linear(d_in, width, bias=True)
        self.A_layers = nn.ModuleList([nn.Linear(width, width, bias=True) for _ in range(depth - 1)])

        # Output projection
        self.W_out = nn.Linear(width, d_out, bias=False)

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.A_in.weight, mode="fan_in", nonlinearity="linear")
        nn.init.zeros_(self.A_in.bias)
        for L in self.A_layers:
            nn.init.kaiming_normal_(L.weight, mode="fan_in", nonlinearity="linear")
            nn.init.zeros_(L.bias)
        nn.init.kaiming_normal_(self.W_out.weight, mode="fan_in", nonlinearity="linear")

    def forward(self, x, return_states=False):
        gates = []
        acts = []

        a0 = self.A_in(x)
        g0 = torch.sigmoid(a0 / self.tau)
        h = a0 * g0
        gates.append(g0)
        acts.append(h)

        for i in range(self.depth - 1):
            a = self.A_layers[i](h)
            g = torch.sigmoid(a / self.tau)
            h_new = a * g
            if self.use_residual:
                h = h_new + h
            else:
                h = h_new
            gates.append(g)
            acts.append(h)

        out = self.W_out(h)
        if return_states:
            return out, gates, acts
        return out

    @torch.no_grad()
    def compute_states(self, x):
        """
        Returns lists of:
          gates[l] = g_l(x)      shape (n, width)
          acts[l]  = h_l(x)      shape (n, width)   post-gate activations
        """
        gates = []
        acts = []

        a0 = self.A_in(x)
        g0 = torch.sigmoid(a0 / self.tau)
        h = a0 * g0
        gates.append(g0)
        acts.append(h)

        for i in range(self.depth - 1):
            a = self.A_layers[i](h)
            g = torch.sigmoid(a / self.tau)
            h_new = a * g
            if self.use_residual:
                h = h_new + h
            else:
                h = h_new
            gates.append(g)
            acts.append(h)

        return gates, acts


# -----------------------------
# MF / TWO-BLOCK HELPERS
# -----------------------------
def participation_ratio(K: torch.Tensor, eps: float = 1e-12) -> float:
    """PR(K) = (tr K)^2 / tr(K^2). Scale-invariant."""
    tr = torch.trace(K)
    tr2 = torch.trace(K @ K)
    pr = (tr * tr) / (tr2 + eps)
    return float(min(pr, K.shape[0]))


def build_two_block_kernel(d: float, w: float, b: float, cls: torch.Tensor) -> torch.Tensor:
    """
    K_hat(d,w,b) = b*J + (w-b)*S + (d-w)*I
    where S_ij = 1[class_i == class_j]
    """
    device = cls.device
    n = cls.shape[0]
    I = torch.eye(n, device=device, dtype=torch.float32)
    S = (cls.view(-1, 1) == cls.view(1, -1)).to(torch.float32)
    J = torch.ones((n, n), device=device, dtype=torch.float32)
    K_hat = b * J + (w - b) * S + (d - w) * I
    return K_hat


def two_block_fit(K: torch.Tensor, cls: torch.Tensor, eps: float = 1e-12):
    """
    Best-fit two-block kernel by category means:
      diag mean -> d
      within-class offdiag mean -> w
      between-class mean -> b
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

    d_t = K[diag_mask].mean()

    if within_mask.any():
        w_t = K[within_mask].mean()
    else:
        w_t = d_t.clone()

    if between_mask.any():
        b_t = K[between_mask].mean()
    else:
        b_t = torch.zeros_like(d_t)

    d = float(d_t)
    w = float(w_t)
    b = float(b_t)

    K_hat = build_two_block_kernel(d, w, b, cls).to(K.dtype)

    froK = torch.norm(K, p="fro") + eps
    res = K - K_hat
    froRes = torch.norm(res, p="fro")

    residual_ratio = float(froRes / froK)
    R2_fit = float(1.0 - (froRes * froRes) / (froK * froK))
    energy_ratio = float((torch.norm(K_hat, p="fro") ** 2) / (torch.norm(K, p="fro") ** 2 + eps))

    return d, w, b, K_hat, residual_ratio, R2_fit, energy_ratio


def signal_ratio(d: float, w: float, b: float, eps: float = 1e-12) -> float:
    """
    s = (w-b)/(d-w)
    (within-vs-between contrast over diagonal-vs-within “noise”)
    """
    return float((w - b) / ((d - w) + eps))


# -----------------------------
# KERNEL BUILDERS (3 views)
# -----------------------------
@torch.no_grad()
def cosine_kernel_from_vectors(V: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """K = <v_i/||v_i||, v_j/||v_j||>."""
    Vn = V / (V.norm(dim=1, keepdim=True) + eps)
    return Vn @ Vn.T


@torch.no_grad()
def raw_dot_kernel_from_vectors(V: torch.Tensor) -> torch.Tensor:
    """K = (1/d) <v_i, v_j> (scaling doesn't affect PR, but keeps values reasonable)."""
    d = V.shape[1]
    return (V @ V.T) / max(1, d)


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

            # --- Main path kernel (normalized gate cosine) ---
            "pr_path": [],                 # PR(K_path^g)
            "pr_path_pred_fit": [],        # PR(K_hat fitted on K_path^g)
            "pr_path_pred_mf": [],         # PR(K_hat(d_path^MF,w_path^MF,b_path^MF))
            "resid_ratio_path": [],
            "r2_path": [],
            "energy_ratio_path": [],
            "d_path": [], "w_path": [], "b_path": [],

            # --- Sanity curves (path kernels) ---
            "pr_path_gate_raw": [],        # PR(K_path^{g,raw})
            "pr_path_act": [],             # PR(K_path^h)

            # --- Per-layer (from normalized gate kernels) ---
            "pr_layer_mean": [],
            "d_layers": [], "w_layers": [], "b_layers": [],
            "s_layers": [],
            "log_s_layers": [],
            "d_path_mf": [], "w_path_mf": [], "b_path_mf": [],
            "s_path_mf": [],               # from MF d_path^MF etc
            "log_s_path": [],              # Σ log s_l

            "resid_ratio_layers_mean": [],
            "r2_layers_mean": [],

            # Other dynamics diagnostics
            "bottleneck_off": [],
            "hamming_within": [], "hamming_between": [],
            "gate_stability": [],
            "ode_mobility": [],
        }

    @torch.no_grad()
    def compute_metrics(self, model, probe_x, probe_pairs, tau):
        device = probe_x.device
        n = probe_x.shape[0]
        eps = 1e-12

        # classes: modular sums
        cls = (probe_pairs[:, 0] + probe_pairs[:, 1]) % config.p
        cls = cls.to(device)

        gates, acts = model.compute_states(probe_x)

        # Per-layer kernels for 3 views
        K_layers_gate = []      # normalized gate cosine
        K_layers_gate_raw = []  # unnormalized gate dot
        K_layers_act = []       # activation cosine

        for l in range(self.depth):
            g = gates[l]
            h = acts[l]
            K_layers_gate.append(cosine_kernel_from_vectors(g))
            K_layers_gate_raw.append(raw_dot_kernel_from_vectors(g))
            K_layers_act.append(cosine_kernel_from_vectors(h))

        # Path kernels
        K_path = torch.ones((n, n), device=device)
        K_path_gate_raw = torch.ones((n, n), device=device)
        K_path_act = torch.ones((n, n), device=device)
        for l in range(self.depth):
            K_path = K_path * K_layers_gate[l]
            K_path_gate_raw = K_path_gate_raw * K_layers_gate_raw[l]
            K_path_act = K_path_act * K_layers_act[l]

        # --- Per-layer two-block fit (on normalized gate kernel) ---
        d_layers, w_layers, b_layers = [], [], []
        s_layers, log_s_layers = [], []
        pr_layers = []
        resid_ratio_layers, r2_layers = [], []

        for l in range(self.depth):
            K = K_layers_gate[l]
            pr_layers.append(participation_ratio(K))

            d, w, b, Khat, resid_ratio, r2, energy_ratio = two_block_fit(K, cls, eps=eps)
            d_layers.append(d); w_layers.append(w); b_layers.append(b)
            resid_ratio_layers.append(resid_ratio)
            r2_layers.append(r2)

            s = signal_ratio(d, w, b, eps=eps)
            s_layers.append(s)
            log_s_layers.append(math.log(max(s, 1e-12)))

        # MF product closure
        d_path_mf = float(np.prod(np.array(d_layers, dtype=np.float64)))
        w_path_mf = float(np.prod(np.array(w_layers, dtype=np.float64)))
        b_path_mf = float(np.prod(np.array(b_layers, dtype=np.float64)))
        K_hat_mf = build_two_block_kernel(d_path_mf, w_path_mf, b_path_mf, cls)
        pr_path_pred_mf = participation_ratio(K_hat_mf)

        s_path_mf = signal_ratio(d_path_mf, w_path_mf, b_path_mf, eps=eps)
        log_s_path = float(np.sum(np.log(np.maximum(np.array(s_layers, dtype=np.float64), 1e-12))))

        # --- Path kernel: actual PR + two-block fit prediction (fit-on-path) ---
        pr_path = participation_ratio(K_path)
        d_path, w_path, b_path, Khat_path, resid_ratio_path, r2_path, energy_ratio_path = two_block_fit(K_path, cls, eps=eps)
        pr_path_pred_fit = participation_ratio(Khat_path)

        # --- Sanity PR curves ---
        pr_path_gate_raw = participation_ratio(K_path_gate_raw)
        pr_path_act = participation_ratio(K_path_act)

        # --- Bottleneck / context off-diagonal ratio ---
        bottleneck_off = self._bottleneck_off(K_layers_gate)

        # --- Hamming distances on gates (thr=0.5) ---
        h_within, h_between = self._hamming_distances(gates, cls, n_pairs=config.hamming_pairs)

        # --- ODE mobility proxy ---
        ode_mobility = self._ode_mobility(K_layers_gate)

        metrics = {
            "tau": float(tau),

            "pr_path": pr_path,
            "pr_path_pred_fit": pr_path_pred_fit,
            "pr_path_pred_mf": pr_path_pred_mf,
            "resid_ratio_path": resid_ratio_path,
            "r2_path": r2_path,
            "energy_ratio_path": energy_ratio_path,
            "d_path": d_path, "w_path": w_path, "b_path": b_path,

            "pr_path_gate_raw": pr_path_gate_raw,
            "pr_path_act": pr_path_act,

            "pr_layer_mean": float(np.mean(pr_layers)),
            "d_layers": d_layers, "w_layers": w_layers, "b_layers": b_layers,
            "s_layers": s_layers,
            "log_s_layers": log_s_layers,
            "d_path_mf": d_path_mf, "w_path_mf": w_path_mf, "b_path_mf": b_path_mf,
            "s_path_mf": s_path_mf,
            "log_s_path": log_s_path,

            "resid_ratio_layers_mean": float(np.mean(resid_ratio_layers)),
            "r2_layers_mean": float(np.mean(r2_layers)),

            "bottleneck_off": float(bottleneck_off),
            "hamming_within": float(h_within),
            "hamming_between": float(h_between),
            "ode_mobility": float(ode_mobility),
        }
        return metrics

    def update(self, epoch, train_loss, train_acc, test_loss, test_acc, metrics, gate_stability):
        self.h["epoch"].append(int(epoch))
        self.h["train_loss"].append(float(train_loss))
        self.h["train_acc"].append(float(train_acc))
        self.h["test_loss"].append(float(test_loss))
        self.h["test_acc"].append(float(test_acc))
        self.h["gate_stability"].append(float(gate_stability))

        for k, v in metrics.items():
            if k in self.h:
                self.h[k].append(v)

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
    def _hamming_distances(gates, cls, n_pairs=1500):
        device = cls.device
        n = cls.shape[0]
        bins = [(g > 0.5).to(torch.int32) for g in gates]

        n_pairs = min(n_pairs, n * (n - 1) // 2)
        i_idx = torch.randint(0, n, (n_pairs,), device=device)
        j_idx = torch.randint(0, n, (n_pairs,), device=device)

        within, between = [], []
        for t in range(n_pairs):
            i = int(i_idx[t]); j = int(j_idx[t])
            if i == j:
                continue
            same = bool(cls[i] == cls[j])

            diff = 0
            total = 0
            for B in bins:
                diff += int((B[i] != B[j]).sum().item())
                total += B.shape[1]
            h = diff / max(total, 1)

            (within if same else between).append(h)

        return (float(np.mean(within)) if within else 0.0,
                float(np.mean(between)) if between else 0.0)

    def plot(self, save_path="analysis.png"):
        e = np.array(self.h["epoch"])
        if len(e) == 0:
            print("No metrics to plot.")
            return

        test_acc = np.array(self.h["test_acc"])
        grok_idx = np.where(test_acc > 0.9)[0]
        grok_epoch = int(e[grok_idx[0]]) if len(grok_idx) > 0 else None

        fig = plt.figure(figsize=(24, 14))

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

        # 3) PR path: actual vs pred_fit vs pred_MF
        ax = plt.subplot(3, 4, 3)
        ax.semilogx(e, self.h["pr_path"], label="PR_actual (K_path^g)", linewidth=2)
        ax.semilogx(e, self.h["pr_path_pred_fit"], label="PR_pred_fit (fit two-block on K_path^g)", linestyle="--", linewidth=2)
        ax.semilogx(e, self.h["pr_path_pred_mf"], label="PR_pred_MF (Π per-layer params)", linestyle=":", linewidth=2)
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Path PR (normalized gate kernel): actual vs predicted")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 4) Two-block fit quality for path kernel (normalized gate)
        ax = plt.subplot(3, 4, 4)
        ax.semilogx(e, self.h["r2_path"], label="R2_fit (path)")
        ax.semilogx(e, self.h["resid_ratio_path"], label="residual_ratio (path)")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Two-block fit quality (K_path^g)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 5) Sanity PR curves: unnormalized gate path + activation path
        ax = plt.subplot(3, 4, 5)
        ax.semilogx(e, self.h["pr_path"], label="PR(K_path^g) [normalized gate]")
        ax.semilogx(e, self.h["pr_path_gate_raw"], label="PR(K_path^{g,raw}) [unnormalized gate]")
        ax.semilogx(e, self.h["pr_path_act"], label="PR(K_path^h) [activation]")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Sanity: PR under different kernels")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 6) Mean per-layer PR (normalized gate kernels)
        ax = plt.subplot(3, 4, 6)
        ax.semilogx(e, self.h["pr_layer_mean"], label="mean PR(K_l^g)")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Per-layer PR (mean, normalized gate kernels)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 7) Per-layer fit quality mean
        ax = plt.subplot(3, 4, 7)
        ax.semilogx(e, self.h["r2_layers_mean"], label="mean R2_fit (layers)")
        ax.semilogx(e, self.h["resid_ratio_layers_mean"], label="mean residual_ratio (layers)")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Two-block fit quality (per-layer mean)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 8) Signal: log_s_path and s_path_MF
        ax = plt.subplot(3, 4, 8)
        ax.semilogx(e, self.h["log_s_path"], label="log_s_path = Σ log s_l", linewidth=2)
        ax2 = ax.twinx()
        ax2.semilogx(e, self.h["s_path_mf"], label="s_path_MF from (d_path^MF,w_path^MF,b_path^MF)", linestyle="--")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Signal summary")
        ax.grid(True, alpha=0.3)
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(lines + lines2, labels + labels2, loc="best")

        # 9) Bottleneck
        ax = plt.subplot(3, 4, 9)
        ax.semilogx(e, self.h["bottleneck_off"])
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Bottleneck opening (context off/total)")
        ax.grid(True, alpha=0.3)

        # 10) Hamming within/between
        ax = plt.subplot(3, 4, 10)
        ax.semilogx(e, self.h["hamming_within"], label="within")
        ax.semilogx(e, self.h["hamming_between"], label="between")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Gate Hamming distance (thr=0.5)")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 11) Gate stability
        ax = plt.subplot(3, 4, 11)
        ax.semilogx(e, self.h["gate_stability"])
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Gate stability (relative change)")
        ax.grid(True, alpha=0.3)

        # 12) ODE mobility + tau
        ax = plt.subplot(3, 4, 12)
        ax.semilogx(e, self.h["ode_mobility"], label="ODE mobility")
        ax2 = ax.twinx()
        ax2.semilogx(e, self.h["tau"], label="tau", linestyle="--")
        if grok_epoch is not None:
            ax.axvline(grok_epoch, color="r", linestyle="--", alpha=0.7)
        ax.set_title("Dynamics + temperature")
        ax.grid(True, alpha=0.3)
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(lines + lines2, labels + labels2, loc="best")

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


def split_params_for_optimizer(model: nn.Module):
    """
    Minimal, pragmatic split:
      - biases: lr_bias, wd_bias
      - weights: lr_weight, wd_weight
    This keeps a “gate-like” knob (biases shift thresholds) while gates are tied.
    """
    bias_params = []
    weight_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".bias"):
            bias_params.append(p)
        else:
            weight_params.append(p)
    return bias_params, weight_params


def main():
    print("=" * 80)
    print("Deep Gated Modular Addition — Two-Block MF Tracking (Tied Gates)")
    print("=" * 80)

    # Ensure plot directory exists
    plot_dir = os.path.dirname(config.save_plot_path)
    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)

    # Dataset
    dataset = ModularAdditionDataset(config.p, config.train_fraction, seed=config.seed)
    train_loader, test_loader = dataset.get_dataloaders(config.batch_size)

    # Probe
    probe_x, _, probe_pairs = dataset.get_probe_subset(config.probe_size)
    probe_x = probe_x.to(config.device)
    probe_pairs = probe_pairs.to(config.device)

    # Model (tied-gate)
    d_in = 2 * config.p
    d_out = config.p
    model = TiedGatedMLP(
        d_in=d_in,
        d_out=d_out,
        width=config.width,
        depth=config.depth,
        tau=config.tau_start,
        use_residual=config.use_residual,
    ).to(config.device)

    # Optimizer with two param groups (bias vs weights)
    bias_params, weight_params = split_params_for_optimizer(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": bias_params, "lr": config.lr_bias, "weight_decay": config.weight_decay_bias},
            {"params": weight_params, "lr": config.lr_weight, "weight_decay": config.weight_decay_weight},
        ]
    )

    tracker = MetricsTracker(depth=config.depth)
    prev_gates = None

    for epoch in range(config.epochs):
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

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            if config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

            optimizer.step()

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

            # gate stability on probe
            with torch.no_grad():
                cur_gates, _ = model.compute_states(probe_x)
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

            tracker.update(epoch, train_loss, train_acc, test_loss, test_acc, metrics, gate_stability=stability)

            print(
                f"ep {epoch:5d} | "
                f"train {train_loss:.3f}/{train_acc:.3f} | "
                f"test {test_loss:.3f}/{test_acc:.3f} | "
                f"PR {metrics['pr_path']:.2f} "
                f"(pred_fit {metrics['pr_path_pred_fit']:.2f}, pred_MF {metrics['pr_path_pred_mf']:.2f}) | "
                f"R2 {metrics['r2_path']:.3f} | "
                f"PR_raw {metrics['pr_path_gate_raw']:.2f} | "
                f"PR_act {metrics['pr_path_act']:.2f} | "
                f"τ {tau:.3f}"
            )

        # Early stop if very high generalization
        if (test_acc > 0.999):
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
