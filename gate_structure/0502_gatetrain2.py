# gate_optimizer_svhn_mlp_multilayer_bundles_v2.py
# No argparse. Edit hyperparams in main().
#
# Fixes your observed failure mode:
# - If you use target effective bundles, DO NOT use Sinkhorn balancing (it pins mean_assign to uniform).
# - Use softmax assignments + (small) balance + target entropy to control Neff.
# - Entropy penalty is now PER-EXAMPLE gate entropy (pushes away from 0.5 coin-flip).
#
# Supports:
# - warmup weights
# - alternating W/G
# - weights-only / gates-only / both
# - train only last-k gate offsets (slow topology) and/or all gates

import time, random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as T


# -----------------------------
# Utilities
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def acc_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(1) == y).float().mean().item()


def one_hot(y: torch.Tensor, C: int) -> torch.Tensor:
    return F.one_hot(y, num_classes=C).float()


def binary_entropy_elem(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # elementwise Bernoulli entropy
    p = p.clamp(eps, 1 - eps)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))


def kl_to_uniform(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    K = p.numel()
    u = torch.full_like(p, 1.0 / K)
    p = p.clamp_min(eps)
    return (p * (p.log() - u.log())).sum()


def symmetric_kl(p_log: torch.Tensor, q_log: torch.Tensor) -> torch.Tensor:
    p = p_log.exp()
    q = q_log.exp()
    kl_pq = (p * (p_log - q_log)).sum(dim=1).mean()
    kl_qp = (q * (q_log - p_log)).sum(dim=1).mean()
    return 0.5 * (kl_pq + kl_qp)


def random_translate(x_img: torch.Tensor, max_shift: int = 2) -> torch.Tensor:
    B, C, H, W = x_img.shape
    pad = max_shift
    x_pad = F.pad(x_img, (pad, pad, pad, pad), mode="reflect")
    dh = torch.randint(0, 2 * pad + 1, (B,), device=x_img.device)
    dw = torch.randint(0, 2 * pad + 1, (B,), device=x_img.device)
    out = torch.empty((B, C, H, W), device=x_img.device, dtype=x_img.dtype)
    for i in range(B):
        out[i] = x_pad[i, :, dh[i]:dh[i] + H, dw[i]:dw[i] + W]
    return out


# -----------------------------
# Data
# -----------------------------
def make_svhn_loaders(batch_size: int, num_workers: int, root: str = "./data"):
    mean = (0.4377, 0.4438, 0.4728)
    std  = (0.1980, 0.2010, 0.1970)

    transform = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train_set = torchvision.datasets.SVHN(root=root, split="train", download=True, transform=transform)
    test_set  = torchvision.datasets.SVHN(root=root, split="test", download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True, drop_last=False)
    return train_loader, test_loader


# -----------------------------
# Model
# -----------------------------
class GateMLP(nn.Module):
    """
    zhat^(ℓ) = W h + b + u^(ℓ)
    h = ReLU(zhat)
    Return zhats so we can build multi-layer routing codes.
    """
    def __init__(self, in_dim: int, hidden_dims: List[int], out_dim: int, gate_init_std: float = 0.0):
        super().__init__()
        dims = [in_dim] + hidden_dims + [out_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.u = nn.ParameterList([
            nn.Parameter(torch.empty(hidden_dims[i]).normal_(mean=0.0, std=gate_init_std))
            for i in range(len(hidden_dims))
        ])
        self.hidden_dims = hidden_dims

    def weight_parameters(self):
        return self.layers.parameters()

    def gate_parameters(self):
        return self.u.parameters()

    def gate_parameters_last_k(self, k: int):
        assert 1 <= k <= len(self.u)
        return list(self.u[-k:])

    def freeze_weights(self, freeze: bool = True):
        for p in self.layers.parameters():
            p.requires_grad_(not freeze)

    def freeze_gates(self, freeze: bool = True):
        for p in self.u.parameters():
            p.requires_grad_(not freeze)

    def freeze_gates_except_last_k(self, k: int):
        n = len(self.u)
        for i, p in enumerate(self.u):
            p.requires_grad_(i >= (n - k))

    def forward(self, x_flat: torch.Tensor, return_zhats: bool = False):
        h = x_flat
        zhats: List[torch.Tensor] = []
        for ell, layer in enumerate(self.layers[:-1]):
            z = layer(h)
            zhat = z + self.u[ell].unsqueeze(0)
            zhats.append(zhat)
            h = F.relu(zhat)
        logits = self.layers[-1](h)
        if not return_zhats:
            return logits
        return logits, zhats


# -----------------------------
# Routing code + prototypes
# -----------------------------
class Prototypes(nn.Module):
    def __init__(self, K: int, D: int, init_std: float = 0.02):
        super().__init__()
        self.P = nn.Parameter(torch.randn(K, D) * init_std)

    def prototypes(self) -> torch.Tensor:
        return self.P


def pick_layers(zhats: List[torch.Tensor], layer_ids: List[int]) -> List[torch.Tensor]:
    out = []
    L = len(zhats)
    for lid in layer_ids:
        idx = lid if lid >= 0 else (L + lid)
        if not (0 <= idx < L):
            raise ValueError(f"Bad layer id {lid} for {L} hidden layers")
        out.append(zhats[idx])
    return out


def build_routing_code(
    zhats: List[torch.Tensor],
    layer_ids: List[int],
    mode: str,
    tau: float,
    normalize: bool,
) -> torch.Tensor:
    chunks = pick_layers(zhats, layer_ids)
    if mode == "zhat":
        code = torch.cat(chunks, dim=1)
    elif mode == "sigmoid":
        code = torch.cat([torch.sigmoid(z / tau) for z in chunks], dim=1)
    else:
        raise ValueError(mode)

    if normalize:
        code = F.normalize(code, dim=1)
    return code


def batch_centroid_sep(code: torch.Tensor, y: torch.Tensor, temp: float, num_classes: int = 10) -> torch.Tensor:
    # within-class attraction + between-class repulsion via centroid classification
    centroids = []
    valid = []
    for c in range(num_classes):
        m = (y == c)
        if m.any():
            centroids.append(code[m].mean(dim=0))
            valid.append(c)
    if len(centroids) <= 1:
        return code.new_tensor(0.0)
    mu = F.normalize(torch.stack(centroids, dim=0), dim=1)
    c_map = {c: i for i, c in enumerate(valid)}
    y2 = torch.tensor([c_map[int(v)] for v in y.tolist()], device=y.device, dtype=torch.long)
    logits = (code @ mu.t()) / temp
    return F.cross_entropy(logits, y2)


def bundle_objective_softmax(
    code: torch.Tensor,            # [B,D], ideally normalized
    P: torch.Tensor,               # [K,D]
    temp: float,
    # weights
    w_pull: float,
    w_hard: float,
    w_balance: float,
    w_div: float,
    w_cons_assign: float,
    # target complexity
    w_target: float,
    target_bundles: float,
    code_view2: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, dict]:
    """
    Softmax assignments (NO Sinkhorn). This allows mean_assign entropy to move,
    so target effective bundles works.

    - pull: maximize similarity to assigned prototype
    - hard: minimize assignment entropy (confident assignment)
    - balance: discourage collapse to 1 proto (small)
    - div: prototype orthogonality
    - cons_assign: assignment consistency across views
    - target: match entropy(mean_assign) to log(target_bundles)
    """
    B, D = code.shape
    K = P.shape[0]
    p_n = F.normalize(P, dim=1)

    sim = code @ p_n.t()                    # [B,K]
    assign = F.softmax(sim / temp, dim=1)   # [B,K]

    pull = -(assign * sim).sum(dim=1).mean()

    ent = -(assign * (assign.clamp_min(1e-8)).log()).sum(dim=1).mean()

    mean_assign = assign.mean(dim=0)
    bal = kl_to_uniform(mean_assign)

    gram = p_n @ p_n.t()
    I = torch.eye(K, device=gram.device, dtype=gram.dtype)
    div = ((gram - I) ** 2).mean()

    if (code_view2 is not None) and (w_cons_assign != 0.0):
        sim2 = code_view2 @ p_n.t()
        assign2 = F.softmax(sim2 / temp, dim=1)
        cons = 0.5 * (
            (assign * (assign.clamp_min(1e-8).log() - assign2.clamp_min(1e-8).log())).sum(dim=1).mean()
            + (assign2 * (assign2.clamp_min(1e-8).log() - assign.clamp_min(1e-8).log())).sum(dim=1).mean()
        )
    else:
        cons = code.new_tensor(0.0)

    Hm = -(mean_assign * (mean_assign.clamp_min(1e-8)).log()).sum()
    H_target = float(np.log(max(1e-6, target_bundles)))
    target_term = (Hm - H_target) ** 2

    total = (
        w_pull * pull
        + w_hard * ent
        + w_balance * bal
        + w_div * div
        + w_cons_assign * cons
        + w_target * target_term
    )

    stats = {
        "bundle_pull": pull.detach(),
        "bundle_ent": ent.detach(),
        "bundle_bal": bal.detach(),
        "bundle_div": div.detach(),
        "bundle_cons_assign": cons.detach(),
        "bundle_Hmean": Hm.detach(),
        "bundle_target": target_term.detach(),
        "assign_max": assign.max(dim=1).values.mean().detach(),
        "assign_mean_min": mean_assign.min().detach(),
        "assign_mean_max": mean_assign.max().detach(),
    }
    return total, stats


# -----------------------------
# Loss config
# -----------------------------
@dataclass
class GateCfg:
    # routing code
    code_layers: List[int] = None
    code_mode: str = "zhat"           # "zhat" or "sigmoid"
    code_tau: float = 1.0
    code_normalize: bool = True

    # view2
    noise_kind: str = "augment_cached"    # "augment_cached"|"gaussian"|"uniform"
    aug_max_shift: int = 2
    noise_std: float = 0.02
    noise_eps: float = 0.01

    # semantic terms for gates
    task_loss_kind: str = "ce"        # "ce" or "mse"
    w_task_x: float = 1.0
    w_task_aug: float = 1.0
    w_logit_cons: float = 0.3

    # supervised routing alignment (within attract / between repel)
    w_sep: float = 0.1
    sep_temp: float = 0.2

    # stability on routing code
    w_code_stab: float = 0.05

    # bundle/prototypes
    w_bundle: float = 0.2
    proto_K: int = 64
    proto_temp: float = 0.08

    proto_w_pull: float = 1.0
    proto_w_hard: float = 0.2
    proto_w_balance: float = 0.2      # important now (prevents collapse)
    proto_w_div: float = 0.2
    proto_w_cons_assign: float = 0.1

    proto_w_target: float = 0.5
    proto_target_bundles: float = 20.0

    # gate usage regularizers
    usage_layers: List[int] = None
    usage_tau: float = 0.7

    # PER-EXAMPLE gate entropy (push away from 0.5)
    w_usage_ent_ex: float = 0.05

    # usage stats on mean-per-unit to avoid dead/collapse
    w_usage_mean: float = 0.10
    w_usage_var: float = 0.10
    target_mean_gate: float = 0.5

    # L2 on gate offsets
    w_u_l2: float = 1e-4

    # train which gates
    train_last_k_gates: int = 1


# -----------------------------
# Task loss
# -----------------------------
def task_loss_fn(logits: torch.Tensor, y: torch.Tensor, kind: str, C: int) -> torch.Tensor:
    if kind.lower() == "ce":
        return F.cross_entropy(logits, y)
    elif kind.lower() == "mse":
        probs = F.softmax(logits, dim=1)
        return F.mse_loss(probs, one_hot(y, C).to(probs.dtype))
    else:
        raise ValueError(kind)


# -----------------------------
# Train / Eval
# -----------------------------
@torch.no_grad()
def evaluate(model: GateMLP, loader: DataLoader, device, use_amp: bool):
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for x_img, y in loader:
        y = (y % 10).to(device, non_blocking=True)
        x_img = x_img.to(device, non_blocking=True)
        x = x_img.view(x_img.size(0), -1)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += acc_from_logits(logits.float(), y) * bs
        n += bs
    return total_loss / n, total_acc / n


def train_weights_epoch(
    model: GateMLP,
    loader: DataLoader,
    device,
    opt_w,
    use_amp: bool,
    grad_clip_w: Optional[float],
    augment_in_weights: bool,
    aug_max_shift: int,
):
    model.train()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for x_img, y in loader:
        y = (y % 10).to(device, non_blocking=True)
        x_img = x_img.to(device, non_blocking=True)
        if augment_in_weights:
            x_img = random_translate(x_img, max_shift=aug_max_shift)
        x = x_img.view(x_img.size(0), -1)

        opt_w.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            loss.backward()
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()

        if grad_clip_w is not None:
            torch.nn.utils.clip_grad_norm_(model.weight_parameters(), grad_clip_w)
        opt_w.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += acc_from_logits(logits.float().detach(), y) * bs
        n += bs

    return total_loss / n, total_acc / n


def train_gates_epoch(
    model: GateMLP,
    protos: Prototypes,
    loader: DataLoader,
    device,
    opt_g,
    cfg: GateCfg,
    use_amp: bool,
    grad_clip_g: Optional[float],
):
    model.train()
    protos.train()

    stats_sum = {k: 0.0 for k in [
        "Ltot",
        "task_x", "task_aug", "logit_cons",
        "sep",
        "code_stab",
        "bundle_total",
        "usage_ent_ex", "usage_mean", "usage_var",
        "u_l2",
        "bundle_pull", "bundle_ent", "bundle_bal", "bundle_div",
        "bundle_cons_assign", "bundle_Hmean", "bundle_target",
        "assign_max", "assign_mean_min", "assign_mean_max",
        "train_acc"
    ]}
    n = 0

    for x_img, y in loader:
        y = (y % 10).to(device, non_blocking=True)
        x_img = x_img.to(device, non_blocking=True)

        # view2
        if cfg.noise_kind == "augment_cached":
            x2_img = random_translate(x_img, max_shift=cfg.aug_max_shift)
        elif cfg.noise_kind == "gaussian":
            x2_img = x_img + torch.randn_like(x_img) * cfg.noise_std
        elif cfg.noise_kind == "uniform":
            x2_img = x_img + (torch.rand_like(x_img) * 2 - 1.0) * cfg.noise_eps
        else:
            raise ValueError(cfg.noise_kind)

        x = x_img.view(x_img.size(0), -1)
        x2 = x2_img.view(x2_img.size(0), -1)
        bs = x.size(0)

        opt_g.zero_grad(set_to_none=True)

        if use_amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits1, zhats1 = model(x, return_zhats=True)
                logits2, zhats2 = model(x2, return_zhats=True)
        else:
            logits1, zhats1 = model(x, return_zhats=True)
            logits2, zhats2 = model(x2, return_zhats=True)

        logits1_f = logits1.float()
        logits2_f = logits2.float()

        # routing codes (multi-layer)
        code1 = build_routing_code(zhats1, cfg.code_layers, cfg.code_mode, cfg.code_tau, cfg.code_normalize).float()
        code2 = build_routing_code(zhats2, cfg.code_layers, cfg.code_mode, cfg.code_tau, cfg.code_normalize).float()

        # semantic terms
        L_task_x = task_loss_fn(logits1_f, y, cfg.task_loss_kind, 10)
        L_task_aug = task_loss_fn(logits2_f, y, cfg.task_loss_kind, 10)

        if cfg.w_logit_cons != 0.0:
            p1 = F.log_softmax(logits1_f, dim=1)
            p2 = F.log_softmax(logits2_f, dim=1)
            L_logit_cons = symmetric_kl(p1, p2)
        else:
            L_logit_cons = logits1_f.new_tensor(0.0)

        # supervised routing alignment
        L_sep = batch_centroid_sep(code1, y, cfg.sep_temp, num_classes=10) if cfg.w_sep != 0.0 else code1.new_tensor(0.0)

        # routing code stability
        L_code_stab = (code1 - code2).abs().mean() if cfg.w_code_stab != 0.0 else code1.new_tensor(0.0)

        # bundle objective on multi-layer code (NO sinkhorn)
        if cfg.w_bundle != 0.0:
            P = protos.prototypes().float()
            L_bundle, bstats = bundle_objective_softmax(
                code=code1,
                P=P,
                temp=cfg.proto_temp,
                w_pull=cfg.proto_w_pull,
                w_hard=cfg.proto_w_hard,
                w_balance=cfg.proto_w_balance,
                w_div=cfg.proto_w_div,
                w_cons_assign=cfg.proto_w_cons_assign,
                w_target=cfg.proto_w_target,
                target_bundles=cfg.proto_target_bundles,
                code_view2=code2,
            )
        else:
            L_bundle = code1.new_tensor(0.0)
            bstats = {k: L_bundle.detach() for k in [
                "bundle_pull", "bundle_ent", "bundle_bal", "bundle_div",
                "bundle_cons_assign", "bundle_Hmean", "bundle_target",
                "assign_max", "assign_mean_min", "assign_mean_max"
            ]}

        # gate usage regularizers
        if (cfg.w_usage_ent_ex != 0.0) or (cfg.w_usage_mean != 0.0) or (cfg.w_usage_var != 0.0):
            u_chunks = pick_layers(zhats1, cfg.usage_layers)
            p = torch.cat([torch.sigmoid(z.float() / cfg.usage_tau) for z in u_chunks], dim=1)  # [B, D_usage]

            # PER-EXAMPLE entropy (what you wanted to kill coin-flip routing)
            usage_ent_ex = binary_entropy_elem(p).mean()  # mean over batch and units

            mean_per_unit = p.mean(dim=0)
            usage_mean = (mean_per_unit.mean() - cfg.target_mean_gate) ** 2
            usage_var = mean_per_unit.var(unbiased=False)
        else:
            usage_ent_ex = code1.new_tensor(0.0)
            usage_mean = code1.new_tensor(0.0)
            usage_var = code1.new_tensor(0.0)

        # L2 on gate offsets (only trained subset)
        if cfg.w_u_l2 != 0.0:
            u_l2 = 0.0
            for pp in model.gate_parameters_last_k(cfg.train_last_k_gates):
                u_l2 = u_l2 + (pp ** 2).mean()
        else:
            u_l2 = code1.new_tensor(0.0)

        # total
        Ltot = (
            cfg.w_task_x * L_task_x
            + cfg.w_task_aug * L_task_aug
            + cfg.w_logit_cons * L_logit_cons
            + cfg.w_sep * L_sep
            + cfg.w_code_stab * L_code_stab
            + cfg.w_bundle * L_bundle
            + cfg.w_usage_ent_ex * usage_ent_ex
            + cfg.w_usage_mean * usage_mean
            + cfg.w_usage_var * usage_var
            + cfg.w_u_l2 * u_l2
        )

        Ltot.backward()
        if grad_clip_g is not None:
            torch.nn.utils.clip_grad_norm_(opt_g.param_groups[0]["params"], grad_clip_g)
        opt_g.step()

        with torch.no_grad():
            stats_sum["Ltot"] += Ltot.item() * bs
            stats_sum["task_x"] += L_task_x.item() * bs
            stats_sum["task_aug"] += L_task_aug.item() * bs
            stats_sum["logit_cons"] += L_logit_cons.item() * bs
            stats_sum["sep"] += L_sep.item() * bs
            stats_sum["code_stab"] += L_code_stab.item() * bs
            stats_sum["bundle_total"] += L_bundle.item() * bs
            stats_sum["usage_ent_ex"] += usage_ent_ex.item() * bs
            stats_sum["usage_mean"] += usage_mean.item() * bs
            stats_sum["usage_var"] += usage_var.item() * bs
            stats_sum["u_l2"] += u_l2.item() * bs

            for k in bstats:
                stats_sum[k] += float(bstats[k].item()) * bs

            stats_sum["train_acc"] += acc_from_logits(logits1_f, y) * bs
            n += bs

    for k in stats_sum:
        stats_sum[k] /= max(1, n)
    return stats_sum


# -----------------------------
# Main
# -----------------------------
def main():
    seed = 0
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    use_amp = True

    # Data
    batch_size = 1024
    num_workers = 8
    train_loader, test_loader = make_svhn_loaders(batch_size, num_workers)

    # Model
    in_dim = 3 * 32 * 32
    hidden_dims = [512, 512, 512, 512]
    out_dim = 10
    model = GateMLP(in_dim, hidden_dims, out_dim, gate_init_std=0.0).to(device)

    # Modes
    train_weights = True
    train_gates = True
    # weights-only: train_gates=False
    # gates-only:   train_weights=False

    # Schedule (what you asked for: gates infrequent)
    warmup_epochs = 5
    num_cycles = 200
    nW_epochs = 1
    nG_epochs = 1
    gate_every = 5          # <-- infrequent gate updates

    # Weight optimizer
    lr_w = 0.005
    wd_w = 1e-4
    momentum_w = 0.9
    grad_clip_w = None
    augment_in_weights = True
    weights_aug_shift = 2

    opt_w = torch.optim.SGD(
        list(model.weight_parameters()),
        lr=lr_w,
        momentum=momentum_w,
        weight_decay=wd_w,
        nesterov=True,
    )

    # Gate config (EDIT HERE)
    gate_cfg = GateCfg(
        # If you want closer-to-Reg10 “routing code”, use sigmoid gates:
        # code_mode="sigmoid", code_tau=1.0
        code_layers=[-2, -1],
        code_mode="zhat",
        code_tau=1.0,
        code_normalize=True,

        noise_kind="augment_cached",
        aug_max_shift=2,

        # semantic signal to gates (turn these OFF for your negative control)
        task_loss_kind="ce",
        w_task_x=1.0,
        w_task_aug=1.0,
        w_logit_cons=0.3,

        # label-using “bundle alignment”; set to 0 for label-free gate phase
        w_sep=0.10,
        sep_temp=0.20,

        w_code_stab=0.05,

        # prototypes: NOW softmax, so target bundles works
        w_bundle=0.20,          # keep modest so you don't break baseline
        proto_K=64,
        proto_temp=0.08,        # lower -> sharper assignments

        proto_w_pull=1.0,
        proto_w_hard=0.25,      # reduce assignment entropy
        proto_w_balance=0.20,   # prevent collapse
        proto_w_div=0.20,
        proto_w_cons_assign=0.10,

        proto_w_target=0.50,    # drives effective number of used prototypes
        proto_target_bundles=20.0,

        # gate usage: now per-example entropy (kills coin-flip routing)
        usage_layers=[-2, -1],
        usage_tau=0.7,
        w_usage_ent_ex=0.05,
        w_usage_mean=0.10,
        w_usage_var=0.10,
        target_mean_gate=0.5,

        w_u_l2=1e-4,

        # slow gates: last layer only is usually safest
        train_last_k_gates=1,
    )

    # Build prototypes after code dim known
    code_dim = sum(hidden_dims[lid if lid >= 0 else (len(hidden_dims) + lid)] for lid in gate_cfg.code_layers)
    protos = Prototypes(K=gate_cfg.proto_K, D=code_dim, init_std=0.02).to(device)

    # Gate optimizer (SGD)
    lr_g = 0.005
    wd_g = 0.0
    momentum_g = 0.9
    grad_clip_g = 1.0

    gate_params = model.gate_parameters_last_k(gate_cfg.train_last_k_gates)
    opt_g = torch.optim.SGD(
        gate_params + list(protos.parameters()),
        lr=lr_g,
        momentum=momentum_g,
        weight_decay=wd_g,
        nesterov=True,
    )

    # Initial eval
    tr0 = evaluate(model, train_loader, device, use_amp)
    te0 = evaluate(model, test_loader, device, use_amp)
    print(f"[init] train loss {tr0[0]:.4f} acc {tr0[1]:.4f} | test loss {te0[0]:.4f} acc {te0[1]:.4f}")

    global_epoch = 0

    # Warmup weights
    if train_weights and warmup_epochs > 0:
        print(f"\n=== Warmup weights for {warmup_epochs} epochs ===")
        model.freeze_gates(True)
        model.freeze_weights(False)
        protos.requires_grad_(False)

        for _ in range(warmup_epochs):
            global_epoch += 1
            t0 = time.time()
            tr_loss, tr_acc = train_weights_epoch(
                model, train_loader, device, opt_w, use_amp, grad_clip_w,
                augment_in_weights=augment_in_weights,
                aug_max_shift=weights_aug_shift,
            )
            te_loss, te_acc = evaluate(model, test_loader, device, use_amp)
            print(f"[W warm {global_epoch:04d}] train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                  f"test loss {te_loss:.4f} acc {te_acc:.4f} | {time.time()-t0:.1f}s")

    # Alternating cycles
    for cycle in range(1, num_cycles + 1):
        print(f"\n=== Cycle {cycle}/{num_cycles} ===")

        # W phase
        if train_weights and nW_epochs > 0:
            model.freeze_gates(True)
            model.freeze_weights(False)
            protos.requires_grad_(False)

            for _ in range(nW_epochs):
                global_epoch += 1
                t0 = time.time()
                tr_loss, tr_acc = train_weights_epoch(
                    model, train_loader, device, opt_w, use_amp, grad_clip_w,
                    augment_in_weights=augment_in_weights,
                    aug_max_shift=weights_aug_shift,
                )
                te_loss, te_acc = evaluate(model, test_loader, device, use_amp)
                print(f"[W ep {global_epoch:04d}] train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                      f"test loss {te_loss:.4f} acc {te_acc:.4f} | {time.time()-t0:.1f}s")

        # G phase (infrequent)
        do_gate = train_gates and (cycle % gate_every == 0)
        if do_gate and nG_epochs > 0:
            model.freeze_weights(True)
            model.freeze_gates_except_last_k(gate_cfg.train_last_k_gates)
            protos.requires_grad_(True)

            for _ in range(nG_epochs):
                global_epoch += 1
                t0 = time.time()
                stats = train_gates_epoch(
                    model, protos, train_loader, device, opt_g,
                    gate_cfg, use_amp, grad_clip_g
                )
                te_loss, te_acc = evaluate(model, test_loader, device, use_amp)

                print(
                    f"[G ep {global_epoch:04d}] "
                    f"Ltot {stats['Ltot']:.4f} | "
                    f"task(x {stats['task_x']:.4f} aug {stats['task_aug']:.4f} cons {stats['logit_cons']:.4f}) | "
                    f"sep {stats['sep']:.4f} code_stab {stats['code_stab']:.4f} | "
                    f"usage(ent_ex {stats['usage_ent_ex']:.4f} mean {stats['usage_mean']:.4f} var {stats['usage_var']:.4f}) | "
                    f"bund(total {stats['bundle_total']:.4f} pull {stats['bundle_pull']:.4f} ent {stats['bundle_ent']:.4f} "
                    f"bal {stats['bundle_bal']:.4f} div {stats['bundle_div']:.4f} consA {stats['bundle_cons_assign']:.4f} "
                    f"Hm {stats['bundle_Hmean']:.4f} tgt {stats['bundle_target']:.4f} | "
                    f"amax {stats['assign_max']:.3f} mean[min,max]=[{stats['assign_mean_min']:.3f},{stats['assign_mean_max']:.3f}]) | "
                    f"train acc {stats['train_acc']:.4f} | test loss {te_loss:.4f} acc {te_acc:.4f} | {time.time()-t0:.1f}s"
                )

        # safety unfreeze
        model.freeze_weights(False)
        model.freeze_gates(False)

    trf = evaluate(model, train_loader, device, use_amp)
    tef = evaluate(model, test_loader, device, use_amp)
    print(f"\n[final] train loss {trf[0]:.4f} acc {trf[1]:.4f} | test loss {tef[0]:.4f} acc {tef[1]:.4f}")


if __name__ == "__main__":
    main()
