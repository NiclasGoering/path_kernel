"""Region decomposition and factorization tools for binary gate features.

This module provides:
- build_region_decomposition(...)
- compress_region_rules(...)
- build_region_graph(...)
- train_probe_on_U(...)
- run_boolean_factorization(...)

It is designed to operate on either full gate features X or a sparse circuit subset X[:, S].
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


try:
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover
    plt = None

try:
    import networkx as nx  # type: ignore
except Exception:  # pragma: no cover
    nx = None


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _to_numpy_bool(X: torch.Tensor) -> np.ndarray:
    return X.detach().to(device="cpu", dtype=torch.bool).numpy()


def _layer_unit(idx: int, width: int) -> Tuple[int, int]:
    return int(idx) // int(width), int(idx) % int(width)


@torch.no_grad()
def _fit_ridge(
    X: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    ridge_lambda: float,
    accum_dtype: str = "fp32",
) -> Tuple[torch.Tensor, torch.Tensor]:
    A_dtype = torch.float64 if str(accum_dtype).lower() == "fp64" else torch.float32
    Xd = X.to(dtype=A_dtype)
    y = y.to(dtype=torch.long)
    C = int(num_classes)
    D = int(Xd.size(1))

    Xaug = torch.cat([Xd, torch.ones((Xd.size(0), 1), device=Xd.device, dtype=A_dtype)], dim=1)
    Y = F.one_hot(y, num_classes=C).to(dtype=A_dtype)

    A = Xaug.transpose(0, 1) @ Xaug
    diag = torch.full((D + 1,), float(ridge_lambda), device=Xd.device, dtype=A_dtype)
    diag[-1] = max(float(ridge_lambda) * 1e-3, 1e-6)
    A.diagonal().add_(diag)
    B = Xaug.transpose(0, 1) @ Y

    A = 0.5 * (A + A.transpose(0, 1))
    I = torch.eye(D + 1, device=Xd.device, dtype=A_dtype)

    Waug = None
    for j in [0.0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]:
        try:
            L = torch.linalg.cholesky(A + j * I)
            Waug = torch.cholesky_solve(B, L)
            break
        except RuntimeError:
            continue
    if Waug is None:
        Waug = torch.linalg.lstsq(A, B).solution

    return Waug[:D, :].to(torch.float32), Waug[D, :].to(torch.float32)


@torch.no_grad()
def _ridge_logits(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_eval: torch.Tensor,
    num_classes: int,
    ridge_lambda: float,
    accum_dtype: str,
) -> torch.Tensor:
    W, b = _fit_ridge(X_train, y_train, num_classes, ridge_lambda, accum_dtype)
    return X_eval.to(W.dtype) @ W + b


def _margin_from_logits(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    n, c = logits.shape
    y_idx = y.astype(np.int64)
    true_log = logits[np.arange(n), y_idx]
    masked = logits.copy()
    masked[np.arange(n), y_idx] = -1e30
    other = masked.max(axis=1)
    return true_log - other


def _packbits_keys(X_bool: np.ndarray) -> Tuple[np.ndarray, List[bytes]]:
    packed = np.packbits(X_bool.astype(np.uint8), axis=1, bitorder="little")
    keys = [bytes(row) for row in packed]
    return packed, keys


def build_region_decomposition(
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    logits: Optional[torch.Tensor] = None,
    top_regions: int = 200,
    cover_mass: float = 0.90,
    prototype_max: int = 16,
) -> Dict[str, Any]:
    """Group samples by exact gate pattern and compute per-region statistics."""
    Xb = _to_numpy_bool(X)
    yn = y.detach().to("cpu", dtype=torch.long).numpy()
    N, d = Xb.shape

    if logits is not None:
        logits_np = logits.detach().to("cpu", dtype=torch.float32).numpy()
        pred = logits_np.argmax(axis=1)
        margin = _margin_from_logits(logits_np, yn)
    else:
        logits_np = None
        pred = np.full((N,), -1, dtype=np.int64)
        margin = np.zeros((N,), dtype=np.float32)

    _, keys = _packbits_keys(Xb)

    groups: Dict[bytes, List[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)

    region_records: List[Dict[str, Any]] = []
    region_patterns: Dict[int, np.ndarray] = {}
    region_indices: Dict[int, np.ndarray] = {}

    for rid, (k, idx_list) in enumerate(groups.items()):
        idx = np.asarray(idx_list, dtype=np.int64)
        region_indices[rid] = idx
        pat = Xb[idx[0]].copy()
        region_patterns[rid] = pat
        n_r = int(idx.size)

        hist = np.bincount(yn[idx], minlength=10).astype(np.int64)
        majority = int(hist.argmax())
        purity = float(hist.max() / max(1, n_r))

        pred_hist = np.bincount(pred[idx], minlength=10).astype(np.int64) if (pred[idx] >= 0).any() else np.zeros((10,), dtype=np.int64)
        acc_r = float((pred[idx] == yn[idx]).mean()) if (pred[idx] >= 0).any() else float("nan")
        err_r = float(1.0 - acc_r) if np.isfinite(acc_r) else float("nan")

        m = margin[idx]
        rec = {
            "region_id": int(rid),
            "n": n_r,
            "mass": float(n_r / max(1, N)),
            "majority_class": majority,
            "purity": purity,
            "error_rate": err_r,
            "label_hist": hist.tolist(),
            "pred_hist": pred_hist.tolist(),
            "mean_margin": float(np.mean(m)),
            "margin_q10": float(np.quantile(m, 0.10)),
            "margin_q50": float(np.quantile(m, 0.50)),
            "margin_q90": float(np.quantile(m, 0.90)),
            "prototype_idx": idx[: min(prototype_max, n_r)].tolist(),
        }
        region_records.append(rec)

    region_records.sort(key=lambda r: r["n"], reverse=True)

    cum = 0.0
    n50 = n75 = n90 = n95 = 0
    for i, rec in enumerate(region_records, start=1):
        cum += rec["mass"]
        if n50 == 0 and cum >= 0.50:
            n50 = i
        if n75 == 0 and cum >= 0.75:
            n75 = i
        if n90 == 0 and cum >= 0.90:
            n90 = i
        if n95 == 0 and cum >= 0.95:
            n95 = i

    # Active set used for graph/rules.
    active = []
    mass = 0.0
    for rec in region_records[: int(top_regions)]:
        active.append(int(rec["region_id"]))
        mass += float(rec["mass"])
        if mass >= float(cover_mass):
            break

    return {
        "N": int(N),
        "d": int(d),
        "num_regions": int(len(region_records)),
        "regions": region_records,
        "region_patterns": region_patterns,
        "region_indices": region_indices,
        "active_region_ids": active,
        "coverage_counts": {
            "cover_50": int(n50),
            "cover_75": int(n75),
            "cover_90": int(n90),
            "cover_95": int(n95),
        },
    }


def compress_region_rules(
    X: torch.Tensor,
    region_info: Dict[str, Any],
    *,
    rule_precision: float = 0.95,
    rule_max_literals: int = 32,
    width: int = 1024,
    selected_feature_idx: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Find small literal sets approximating each region with high precision."""
    Xb = _to_numpy_bool(X)
    N, d = Xb.shape

    rules: Dict[str, Any] = {}
    for rid in region_info["active_region_ids"]:
        idx = region_info["region_indices"][rid]
        in_region = np.zeros((N,), dtype=bool)
        in_region[idx] = True
        outside = ~in_region

        pattern = region_info["region_patterns"][rid]
        # Candidates are literals for all dimensions in this exact-pattern region.
        cand_lits = [(j, int(pattern[j])) for j in range(d)]

        selected: List[Tuple[int, int]] = []
        survivors = outside.copy()

        for _ in range(int(rule_max_literals)):
            if survivors.sum() == 0:
                break
            best_lit = None
            best_cnt = int(survivors.sum())
            for (j, v) in cand_lits:
                if (j, v) in selected:
                    continue
                match = (Xb[:, j] == bool(v))
                cnt = int((survivors & match).sum())
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_lit = (j, v)
                    if cnt == 0:
                        break
            if best_lit is None:
                break
            selected.append(best_lit)
            j, v = best_lit
            survivors = survivors & (Xb[:, j] == bool(v))

            precision = float(len(idx) / max(1, len(idx) + int(survivors.sum())))
            if precision >= float(rule_precision):
                break

        outside_match = int(survivors.sum())
        precision = float(len(idx) / max(1, len(idx) + outside_match))
        coverage = float(len(idx) / max(1, N))

        literals = []
        for j, v in selected:
            global_j = int(selected_feature_idx[j]) if selected_feature_idx is not None else int(j)
            layer = int(global_j // width)
            unit = int(global_j % width)
            literals.append(
                {
                    "local_idx": int(j),
                    "global_idx": int(global_j),
                    "value": int(v),
                    "layer": layer,
                    "unit": unit,
                }
            )

        rules[str(rid)] = {
            "region_id": int(rid),
            "num_literals": int(len(literals)),
            "precision": precision,
            "coverage": coverage,
            "outside_matches": outside_match,
            "literals": literals,
        }

    return rules


def build_region_graph(
    region_info: Dict[str, Any],
    *,
    adj_hamming: int = 1,
) -> Dict[str, Any]:
    """Build adjacency graph among active regions by Hamming distance threshold."""
    active = [int(r) for r in region_info["active_region_ids"]]
    pats = {rid: region_info["region_patterns"][rid] for rid in active}

    nodes = []
    rec_by_id = {int(r["region_id"]): r for r in region_info["regions"]}
    for rid in active:
        r = rec_by_id[rid]
        nodes.append(
            {
                "id": int(rid),
                "n": int(r["n"]),
                "mass": float(r["mass"]),
                "purity": float(r["purity"]),
                "majority_class": int(r["majority_class"]),
                "mean_margin": float(r["mean_margin"]),
            }
        )

    edges = []
    for i in range(len(active)):
        ri = active[i]
        pi = pats[ri]
        for j in range(i + 1, len(active)):
            rj = active[j]
            pj = pats[rj]
            diff = np.flatnonzero(pi ^ pj)
            dh = int(diff.size)
            if dh <= int(adj_hamming):
                edges.append(
                    {
                        "u": int(ri),
                        "v": int(rj),
                        "hamming": dh,
                        "flip_local_idx": diff.astype(np.int64).tolist(),
                        "delta_margin": float(abs(rec_by_id[ri]["mean_margin"] - rec_by_id[rj]["mean_margin"])),
                        "class_change": int(rec_by_id[ri]["majority_class"] != rec_by_id[rj]["majority_class"]),
                    }
                )

    return {"nodes": nodes, "edges": edges}


def _save_regions_summary_csv(path: str, regions: List[Dict[str, Any]]):
    fields = [
        "region_id",
        "n",
        "mass",
        "majority_class",
        "purity",
        "error_rate",
        "mean_margin",
        "margin_q10",
        "margin_q50",
        "margin_q90",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in regions:
            w.writerow({k: r[k] for k in fields})


def _plot_regions(
    outdir: str,
    region_info: Dict[str, Any],
    graph: Dict[str, Any],
    rules: Dict[str, Any],
    *,
    width: int,
    selected_feature_idx: Optional[Sequence[int]] = None,
):
    if plt is None:
        return

    regions = region_info["regions"]
    sizes = np.asarray([r["n"] for r in regions], dtype=np.float64)
    masses = sizes / max(1.0, sizes.sum())
    cum = np.cumsum(masses)

    fig = plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(cum) + 1), cum)
    plt.xlabel("#regions")
    plt.ylabel("cumulative mass")
    plt.title("Pareto: mass vs #regions")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "pareto_mass_vs_regions.png"), dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(6, 4))
    plt.scatter(sizes, [r["purity"] for r in regions], s=12, alpha=0.6)
    plt.xlabel("region size")
    plt.ylabel("purity")
    plt.title("Purity vs size")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "purity_vs_size.png"), dpi=150)
    plt.close(fig)

    err = [r["error_rate"] if np.isfinite(r["error_rate"]) else 0.0 for r in regions]
    fig = plt.figure(figsize=(6, 4))
    plt.scatter(sizes, err, s=12, alpha=0.6)
    plt.xlabel("region size")
    plt.ylabel("error rate")
    plt.title("Error vs size")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "error_vs_size.png"), dpi=150)
    plt.close(fig)

    # Rule/layer heatmap for top regions.
    top_ids = [int(r["region_id"]) for r in regions[: min(40, len(regions))]]
    if len(top_ids) > 0:
        max_layer = 0
        mat = []
        for rid in top_ids:
            lits = rules.get(str(rid), {}).get("literals", [])
            layer_count: Dict[int, int] = {}
            for lit in lits:
                layer_count[int(lit["layer"])] = layer_count.get(int(lit["layer"]), 0) + 1
                max_layer = max(max_layer, int(lit["layer"]))
            row = [layer_count.get(l, 0) for l in range(max_layer + 1)]
            mat.append(row)
        if len(mat) > 0 and len(mat[0]) > 0:
            M = np.asarray(mat, dtype=np.float32)
            fig = plt.figure(figsize=(8, 6))
            plt.imshow(M, aspect="auto", interpolation="nearest")
            plt.colorbar(label="#literals")
            plt.xlabel("layer")
            plt.ylabel("top regions")
            plt.title("Rule literals by layer")
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, "rule_layer_heatmap.png"), dpi=150)
            plt.close(fig)

    # Adjacency graph + flip impact.
    if nx is not None and len(graph["nodes"]) > 0:
        G = nx.Graph()
        for n in graph["nodes"]:
            G.add_node(int(n["id"]), **n)
        for e in graph["edges"]:
            G.add_edge(int(e["u"]), int(e["v"]), **e)

        fig = plt.figure(figsize=(8, 6))
        pos = nx.spring_layout(G, seed=0)
        ns = [max(20, 3000 * G.nodes[n].get("mass", 0.0)) for n in G.nodes]
        nc = [G.nodes[n].get("majority_class", 0) for n in G.nodes]
        nx.draw_networkx_nodes(G, pos, node_size=ns, node_color=nc, cmap="tab10", alpha=0.9)
        nx.draw_networkx_edges(G, pos, alpha=0.2)
        plt.title("Region adjacency graph")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "region_graph.png"), dpi=150)
        plt.close(fig)

        flip_score: Dict[int, float] = {}
        for _, _, d in G.edges(data=True):
            w = float(d.get("delta_margin", 0.0)) + 0.5 * float(d.get("class_change", 0))
            for j in d.get("flip_local_idx", []):
                flip_score[int(j)] = flip_score.get(int(j), 0.0) + w
        top = sorted(flip_score.items(), key=lambda kv: kv[1], reverse=True)[:30]
        if len(top) > 0:
            x = np.arange(len(top))
            labels = []
            vals = []
            for j, s in top:
                gj = int(selected_feature_idx[j]) if selected_feature_idx is not None else int(j)
                l, u = _layer_unit(gj, width)
                labels.append(f"L{l}U{u}")
                vals.append(float(s))
            fig = plt.figure(figsize=(10, 4))
            plt.bar(x, vals)
            plt.xticks(x, labels, rotation=90)
            plt.ylabel("flip impact")
            plt.title("Gate flips most associated with decision change")
            plt.tight_layout()
            plt.savefig(os.path.join(outdir, "flip_impact.png"), dpi=150)
            plt.close(fig)


def _write_region_report_md(
    path: str,
    region_info: Dict[str, Any],
    rules: Dict[str, Any],
):
    regions = region_info["regions"]
    top_pure = sorted(regions, key=lambda r: (r["purity"], r["n"]), reverse=True)[:10]
    hotspots = sorted(regions, key=lambda r: (r["n"], -r["purity"]), reverse=True)[:10]

    lines: List[str] = []
    lines.append("# Region Decomposition Report")
    lines.append("")
    lines.append(f"- Number of regions: {region_info['num_regions']}")
    c = region_info["coverage_counts"]
    lines.append(f"- Regions to cover 50/75/90/95% test mass: {c['cover_50']}/{c['cover_75']}/{c['cover_90']}/{c['cover_95']}")
    lines.append("")
    lines.append("## Top Pure Regions")
    for r in top_pure:
        rid = str(r["region_id"])
        rr = rules.get(rid, {})
        lines.append(
            f"- region {rid}: n={r['n']}, purity={r['purity']:.3f}, class={r['majority_class']}, "
            f"rule_literals={rr.get('num_literals', 0)}, rule_precision={rr.get('precision', 0.0):.3f}"
        )
    lines.append("")
    lines.append("## Confusion Hotspots (high mass, lower purity)")
    for r in hotspots:
        lines.append(
            f"- region {r['region_id']}: n={r['n']}, purity={r['purity']:.3f}, "
            f"error={r['error_rate'] if np.isfinite(r['error_rate']) else float('nan'):.3f}"
        )

    with open(path, "w") as f:
        f.write("\n".join(lines))


def train_probe_on_U(
    U_train: torch.Tensor,
    y_train: torch.Tensor,
    U_test: torch.Tensor,
    y_test: torch.Tensor,
    *,
    num_classes: int,
    lr: float = 5e-2,
    steps: int = 400,
    l1: float = 1e-4,
    share_reg: float = 5e-3,
) -> Dict[str, Any]:
    """Train linear probe on latent factors with sharing regularization."""
    device = U_train.device
    K = int(U_train.size(1))
    C = int(num_classes)
    W = nn.Parameter(torch.zeros((K, C), device=device))
    b = nn.Parameter(torch.zeros((C,), device=device))
    opt = torch.optim.Adam([W, b], lr=lr)

    y_train = y_train.to(torch.long)
    y_test = y_test.to(torch.long)

    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        logits = U_train @ W + b
        ce = F.cross_entropy(logits, y_train)
        l1_pen = torch.mean(torch.abs(W))

        p = torch.softmax(torch.abs(W) + 1e-8, dim=1)
        ent = -(p * torch.log(p + 1e-8)).sum(dim=1) / math.log(max(2, C))
        # Minimize (1 - entropy) to encourage multi-class/shared usage.
        share_pen = (1.0 - ent).mean()

        loss = ce + float(l1) * l1_pen + float(share_reg) * share_pen
        loss.backward()
        opt.step()

    with torch.no_grad():
        tr_acc = float((U_train @ W + b).argmax(dim=1).eq(y_train).to(torch.float32).mean().item())
        te_acc = float((U_test @ W + b).argmax(dim=1).eq(y_test).to(torch.float32).mean().item())

    return {
        "train_acc": tr_acc,
        "test_acc": te_acc,
        "W": W.detach(),
        "b": b.detach(),
    }


@dataclass
class _FactorModel:
    enc: nn.Linear
    dec: nn.Linear


@torch.no_grad()
def _factor_forward(X: torch.Tensor, model: _FactorModel) -> Tuple[torch.Tensor, torch.Tensor]:
    U = torch.sigmoid(model.enc(X))
    P = torch.sigmoid(model.dec(U))
    return U, P


def _fit_relaxed_factor_model(
    X_train: torch.Tensor,
    X_test: torch.Tensor,
    *,
    K: int,
    lr: float,
    steps: int,
    batch_size: int,
    weight_decay: float,
    sparse_v: float,
    seed: int,
) -> Dict[str, Any]:
    device = X_train.device
    N, d = int(X_train.size(0)), int(X_train.size(1))

    torch.manual_seed(int(seed))
    enc = nn.Linear(d, int(K), bias=True).to(device)
    dec = nn.Linear(int(K), d, bias=True).to(device)
    nn.init.xavier_uniform_(enc.weight)
    nn.init.zeros_(enc.bias)
    nn.init.xavier_uniform_(dec.weight)
    nn.init.zeros_(dec.bias)
    model = _FactorModel(enc=enc, dec=dec)

    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=float(lr), weight_decay=float(weight_decay))

    xb = X_train.to(torch.float32)
    for _ in range(int(steps)):
        idx = torch.randint(0, N, (min(int(batch_size), N),), device=device)
        x = xb.index_select(0, idx)
        U = torch.sigmoid(enc(x))
        P = torch.sigmoid(dec(U))
        bce = F.binary_cross_entropy(P, x)
        l1v = torch.mean(torch.abs(dec.weight))
        loss = bce + float(sparse_v) * l1v

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        U_train, P_train = _factor_forward(X_train.to(torch.float32), model)
        U_test, P_test = _factor_forward(X_test.to(torch.float32), model)
    return {
        "model": model,
        "U_train": U_train,
        "U_test": U_test,
        "P_train": P_train,
        "P_test": P_test,
    }


def _reconstruction_stats(X: torch.Tensor, P: torch.Tensor) -> Dict[str, float]:
    Xb = X.to(torch.bool)
    Pb = (P >= 0.5)
    tp = float((Xb & Pb).sum().item())
    fp = float((~Xb & Pb).sum().item())
    ones = float(Xb.sum().item())
    zeros = float((~Xb).sum().item())
    hamming = float((Xb ^ Pb).to(torch.float32).mean().item())
    return {
        "ones_coverage": float(tp / max(1.0, ones)),
        "false_positive_rate": float(fp / max(1.0, zeros)),
        "hamming_loss": hamming,
        "bce": float(F.binary_cross_entropy(P, X.to(torch.float32)).item()),
    }


def run_boolean_factorization(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    *,
    outdir: str,
    K_list: Sequence[int],
    num_classes: int,
    width: int,
    selected_feature_idx: Optional[Sequence[int]] = None,
    factor_steps: int = 1200,
    factor_batch_size: int = 1024,
    factor_lr: float = 2e-3,
    factor_weight_decay: float = 1e-6,
    factor_sparse_v: float = 1e-4,
    factor_seed: int = 0,
) -> Dict[str, Any]:
    """Run relaxed boolean factorization sweep and save interpretability artifacts."""
    _ensure_dir(outdir)
    device = X_train.device

    summary_rows: List[Dict[str, Any]] = []
    k_reports: Dict[str, Any] = {}

    for K in [int(k) for k in K_list]:
        t0 = time.time()
        fit = _fit_relaxed_factor_model(
            X_train=X_train,
            X_test=X_test,
            K=K,
            lr=factor_lr,
            steps=factor_steps,
            batch_size=factor_batch_size,
            weight_decay=factor_weight_decay,
            sparse_v=factor_sparse_v,
            seed=factor_seed + K,
        )

        U_train = fit["U_train"]
        U_test = fit["U_test"]
        P_train = fit["P_train"]
        P_test = fit["P_test"]
        model = fit["model"]

        probe = train_probe_on_U(U_train, y_train, U_test, y_test, num_classes=num_classes)
        rec_train = _reconstruction_stats(X_train, P_train)
        rec_test = _reconstruction_stats(X_test, P_test)

        # Build binary gate bundles from decoder rows.
        Wd = model.dec.weight.detach().t()  # [K, d]
        V_bin = (Wd > 0).to(torch.bool)

        per_factor: List[Dict[str, Any]] = []
        y_test_np = y_test.detach().to("cpu", dtype=torch.long).numpy()
        for k in range(K):
            uk = U_test[:, k]
            active = (uk >= 0.5)
            sup = float(active.to(torch.float32).mean().item())
            idx = torch.where(active)[0]
            if idx.numel() == 0:
                hist = np.zeros((num_classes,), dtype=np.int64)
                ent = 0.0
            else:
                labels = y_test_np[idx.detach().to("cpu").numpy()]
                hist = np.bincount(labels, minlength=num_classes).astype(np.int64)
                p = hist / max(1, hist.sum())
                p = p[p > 0]
                ent = float(-(p * np.log(p)).sum() / math.log(max(2, num_classes)))

            gate_idx = torch.where(V_bin[k])[0].detach().to("cpu").numpy().astype(np.int64)
            if gate_idx.size == 0:
                top_layers = {}
            else:
                if selected_feature_idx is None:
                    global_idx = gate_idx
                else:
                    sel = np.asarray(selected_feature_idx, dtype=np.int64)
                    global_idx = sel[gate_idx]
                layers = (global_idx // int(width)).astype(np.int64)
                uniq, cnt = np.unique(layers, return_counts=True)
                top_layers = {int(u): int(c) for u, c in zip(uniq, cnt)}

            per_factor.append(
                {
                    "k": int(k),
                    "support": sup,
                    "class_entropy": ent,
                    "label_hist": hist.tolist(),
                    "num_gates": int(gate_idx.size),
                    "top_layers": top_layers,
                }
            )

        # Save factor artifact.
        pt_path = os.path.join(outdir, f"factors_K{K}.pt")
        torch.save(
            {
                "K": int(K),
                "U_train": U_train.detach().to("cpu", dtype=torch.float16),
                "U_test": U_test.detach().to("cpu", dtype=torch.float16),
                "V_bin": V_bin.detach().to("cpu"),
                "decoder_weight": Wd.detach().to("cpu", dtype=torch.float16),
                "threshold": 0.0,
                "probe_acc": {"train": probe["train_acc"], "test": probe["test_acc"]},
            },
            pt_path,
        )

        csv_path = os.path.join(outdir, f"factors_summary_K{K}.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["k", "support", "class_entropy", "num_gates", "top_layers", "label_hist"])
            w.writeheader()
            for r in per_factor:
                w.writerow(r)

        rep = {
            "K": int(K),
            "probe_train_acc": float(probe["train_acc"]),
            "probe_test_acc": float(probe["test_acc"]),
            "recon_train": rec_train,
            "recon_test": rec_test,
            "avg_class_entropy": float(np.mean([r["class_entropy"] for r in per_factor]) if len(per_factor) else 0.0),
            "per_factor": per_factor,
            "artifact_pt": pt_path,
            "artifact_csv": csv_path,
            "elapsed_sec": float(time.time() - t0),
        }
        k_reports[str(K)] = rep

        summary_rows.append(
            {
                "K": int(K),
                "probe_test_acc": rep["probe_test_acc"],
                "hamming_loss": rep["recon_test"]["hamming_loss"],
                "ones_coverage": rep["recon_test"]["ones_coverage"],
                "avg_class_entropy": rep["avg_class_entropy"],
            }
        )

    # Sweep-level plots.
    if plt is not None and len(summary_rows) > 0:
        Ks = [r["K"] for r in summary_rows]

        fig = plt.figure(figsize=(6, 4))
        plt.plot(Ks, [r["probe_test_acc"] for r in summary_rows], marker="o")
        plt.xlabel("K")
        plt.ylabel("acc(U)")
        plt.title("Accuracy vs K")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "accuracy_vs_K.png"), dpi=150)
        plt.close(fig)

        fig = plt.figure(figsize=(6, 4))
        plt.plot(Ks, [r["ones_coverage"] for r in summary_rows], marker="o", label="ones coverage")
        plt.plot(Ks, [1.0 - r["hamming_loss"] for r in summary_rows], marker="o", label="1-hamming")
        plt.xlabel("K")
        plt.ylabel("reconstruction")
        plt.legend()
        plt.title("Reconstruction vs K")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "reconstruction_vs_K.png"), dpi=150)
        plt.close(fig)

        fig = plt.figure(figsize=(6, 4))
        plt.plot(Ks, [r["avg_class_entropy"] for r in summary_rows], marker="o")
        plt.xlabel("K")
        plt.ylabel("avg class entropy")
        plt.title("Shared-factor entropy vs K")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "entropy_vs_K.png"), dpi=150)
        plt.close(fig)

    with open(os.path.join(outdir, "factors_sweep_summary.json"), "w") as f:
        json.dump({"rows": summary_rows, "K_reports": k_reports}, f, indent=2)

    lines = ["# Circuit Basis Report", "", "## K Sweep"]
    for r in summary_rows:
        lines.append(
            f"- K={r['K']}: acc(U)={r['probe_test_acc']:.4f}, "
            f"ones_coverage={r['ones_coverage']:.4f}, hamming={r['hamming_loss']:.4f}, "
            f"avg_entropy={r['avg_class_entropy']:.4f}"
        )
    with open(os.path.join(outdir, "factors_report.md"), "w") as f:
        f.write("\n".join(lines))

    return {"summary_rows": summary_rows, "K_reports": k_reports}


def run_region_and_factor_analysis(
    *,
    run_dir: str,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    selected_feature_idx: Optional[Sequence[int]],
    width: int,
    num_classes: int,
    ridge_lambda: float,
    accum_dtype: str,
    do_region_decomp: bool,
    do_factorization: bool,
    region_top_regions: int,
    region_cover_mass: float,
    region_adj_hamming: int,
    rule_precision: float,
    rule_max_literals: int,
    factor_K: Sequence[int],
    factor_steps: int,
    factor_batch_size: int,
    factor_lr: float,
    factor_weight_decay: float,
    factor_sparse_v: float,
    seed: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "region_decomposition": {"enabled": False},
        "factorization": {"enabled": False},
    }

    # Save cache for repeatability/reuse.
    cache_dir = os.path.join(run_dir, "analysis", "cache")
    _ensure_dir(cache_dir)
    torch.save(
        {
            "X_train": X_train.detach().to("cpu", dtype=torch.float16),
            "y_train": y_train.detach().to("cpu", dtype=torch.long),
            "X_test": X_test.detach().to("cpu", dtype=torch.float16),
            "y_test": y_test.detach().to("cpu", dtype=torch.long),
            "selected_feature_idx": None if selected_feature_idx is None else [int(v) for v in selected_feature_idx],
        },
        os.path.join(cache_dir, "gate_cache.pt"),
    )

    if bool(do_region_decomp):
        t0 = time.time()
        rdir = os.path.join(run_dir, "analysis", "regions")
        _ensure_dir(rdir)

        logits_test = _ridge_logits(X_train, y_train, X_test, num_classes, ridge_lambda, accum_dtype)
        reg = build_region_decomposition(
            X_test,
            y_test,
            logits=logits_test,
            top_regions=region_top_regions,
            cover_mass=region_cover_mass,
        )
        rules = compress_region_rules(
            X_test,
            reg,
            rule_precision=rule_precision,
            rule_max_literals=rule_max_literals,
            width=width,
            selected_feature_idx=selected_feature_idx,
        )
        graph = build_region_graph(reg, adj_hamming=region_adj_hamming)

        _save_regions_summary_csv(os.path.join(rdir, "regions_summary.csv"), reg["regions"])
        with open(os.path.join(rdir, "regions_rules.json"), "w") as f:
            json.dump(rules, f, indent=2)
        with open(os.path.join(rdir, "region_graph.json"), "w") as f:
            json.dump(graph, f, indent=2)

        if nx is not None:
            G = nx.Graph()
            for n in graph["nodes"]:
                G.add_node(int(n["id"]), **n)
            for e in graph["edges"]:
                G.add_edge(int(e["u"]), int(e["v"]), **e)
            try:
                nx.write_graphml(G, os.path.join(rdir, "region_graph.graphml"))
            except Exception:
                pass

        _plot_regions(
            rdir,
            reg,
            graph,
            rules,
            width=width,
            selected_feature_idx=selected_feature_idx,
        )
        _write_region_report_md(os.path.join(rdir, "regions_report.md"), reg, rules)

        out["region_decomposition"] = {
            "enabled": True,
            "num_regions": int(reg["num_regions"]),
            "coverage_counts": reg["coverage_counts"],
            "active_region_count": int(len(reg["active_region_ids"])),
            "artifacts": {
                "summary_csv": os.path.join(rdir, "regions_summary.csv"),
                "rules_json": os.path.join(rdir, "regions_rules.json"),
                "graph_json": os.path.join(rdir, "region_graph.json"),
                "graph_graphml": os.path.join(rdir, "region_graph.graphml"),
                "report_md": os.path.join(rdir, "regions_report.md"),
            },
            "elapsed_sec": float(time.time() - t0),
        }

    if bool(do_factorization):
        t0 = time.time()
        fdir = os.path.join(run_dir, "analysis", "factors")
        _ensure_dir(fdir)
        fac = run_boolean_factorization(
            X_train=X_train.to(torch.float32),
            y_train=y_train,
            X_test=X_test.to(torch.float32),
            y_test=y_test,
            outdir=fdir,
            K_list=factor_K,
            num_classes=num_classes,
            width=width,
            selected_feature_idx=selected_feature_idx,
            factor_steps=factor_steps,
            factor_batch_size=factor_batch_size,
            factor_lr=factor_lr,
            factor_weight_decay=factor_weight_decay,
            factor_sparse_v=factor_sparse_v,
            factor_seed=seed,
        )
        out["factorization"] = {
            "enabled": True,
            "K_reports": fac["K_reports"],
            "summary_rows": fac["summary_rows"],
            "artifact_dir": fdir,
            "elapsed_sec": float(time.time() - t0),
        }

    return out
