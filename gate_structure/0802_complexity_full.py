#!/usr/bin/env python3
"""
Comprehensive gate-code complexity analysis for ResNet defined in
`gate_structure/0702_gatereadout_resnet.py`.

Runs the requested first-principles analyses for:
  1) Loaded final checkpoint model
  2) Randomly initialized baseline model

Writes a single JSON report.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Prevent local repo `torch/` folder from shadowing real PyTorch.
_THIS = Path(__file__).resolve()
_REPO = _THIS.parents[1]
for bad in ("", str(_REPO)):
    while bad in sys.path:
        sys.path.remove(bad)

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import DictionaryLearning, MiniBatchDictionaryLearning, PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from scipy import stats

# Sandbox CPU backend workaround: disable oneDNN/mkldnn primitives.
try:
    torch.backends.mkldnn.enabled = False
except Exception:
    pass


def load_gate_module(path: Path):
    spec = importlib.util.spec_from_file_location("gatemod0702", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class GateCollector:
    """Collects per-site pre-ReLU positive-fraction gates during forward pass."""

    def __init__(self, model: nn.Module, sites: List[str], get_module_by_name):
        self.model = model
        self.sites = list(sites)
        self.get_module_by_name = get_module_by_name
        self._handles = []
        self._posfrac: Dict[str, torch.Tensor] = {}

        for s in self.sites:
            relu = self.get_module_by_name(self.model, s)
            self._handles.append(relu.register_forward_pre_hook(self._make_hook(s)))

    def _make_hook(self, site_name: str):
        def pre_hook(module, inputs):
            z = inputs[0]
            self._posfrac[site_name] = (z.detach() > 0).to(torch.float32).mean(dim=(2, 3))
            return None

        return pre_hook

    def reset(self) -> None:
        self._posfrac = {}

    def concat_cont(self) -> torch.Tensor:
        return torch.cat([self._posfrac[s] for s in self.sites], dim=1)

    def concat_bin(self, gate_mode: str, tau: float, topk: int, stable_topk_mask) -> torch.Tensor:
        out = []
        for s in self.sites:
            ps = self._posfrac[s]
            if gate_mode == "topk":
                g = stable_topk_mask(ps, k=int(topk))
            elif gate_mode == "tau":
                g = ps > float(tau)
            else:
                raise ValueError(f"Unknown gate_mode={gate_mode}")
            out.append(g.to(torch.uint8))
        return torch.cat(out, dim=1)

    def close(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []


@torch.no_grad()
def extract_dataset_features(
    model: nn.Module,
    loader,
    device: torch.device,
    sites: List[str],
    get_module_by_name,
    stable_topk_mask,
    gate_mode: str,
    tau: float,
    topk: int,
    max_items: int,
    progress_tag: str = "dataset",
    progress_every_batches: int = 10,
) -> Dict[str, np.ndarray]:
    model.eval()
    collector = GateCollector(model, sites, get_module_by_name)

    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    gates_cont: List[np.ndarray] = []
    gates_bin: List[np.ndarray] = []

    seen = 0
    t0 = time.time()
    try:
        for batch_i, (x, y, _idx) in enumerate(loader):
            if max_items > 0 and seen >= max_items:
                break

            x = x.to(device, non_blocking=True)
            y_np = np.asarray(y, dtype=np.int64)

            collector.reset()
            _ = model(x)

            gc = collector.concat_cont().cpu().numpy().astype(np.float32, copy=False)
            gb = collector.concat_bin(gate_mode, tau, topk, stable_topk_mask).cpu().numpy().astype(np.uint8, copy=False)
            xf = x.detach().cpu().numpy().reshape(x.shape[0], -1).astype(np.float32, copy=False)

            if max_items > 0:
                keep = min(gc.shape[0], max_items - seen)
                gc = gc[:keep]
                gb = gb[:keep]
                xf = xf[:keep]
                y_np = y_np[:keep]

            gates_cont.append(gc)
            gates_bin.append(gb)
            xs.append(xf)
            ys.append(y_np)
            seen += gc.shape[0]
            if (batch_i + 1) % max(1, progress_every_batches) == 0:
                target = max_items if max_items > 0 else -1
                msg_target = f"/{target}" if target > 0 else ""
                print(
                    f"[progress:{progress_tag}] batches={batch_i + 1} samples={seen}{msg_target} "
                    f"elapsed={time.time() - t0:.1f}s"
                )
    finally:
        collector.close()
    print(f"[progress:{progress_tag}] done samples={seen} elapsed={time.time() - t0:.1f}s")

    return {
        "X": np.concatenate(xs, axis=0) if xs else np.empty((0, 0), dtype=np.float32),
        "y": np.concatenate(ys, axis=0) if ys else np.empty((0,), dtype=np.int64),
        "gates_cont": np.concatenate(gates_cont, axis=0) if gates_cont else np.empty((0, 0), dtype=np.float32),
        "gates_bin": np.concatenate(gates_bin, axis=0) if gates_bin else np.empty((0, 0), dtype=np.uint8),
    }


def entropy_bits(labels: np.ndarray) -> float:
    counts = np.bincount(labels)
    probs = counts[counts > 0] / max(1, labels.shape[0])
    return float(-(probs * np.log2(probs)).sum())


def estimate_mutual_information_bits(
    X: np.ndarray,
    y: np.ndarray,
    max_features: int,
    random_state: int,
) -> Dict[str, Any]:
    if X.size == 0:
        return {"mi_bits_sum": 0.0, "features_used": 0, "status": "empty_input"}

    n_features = X.shape[1]
    if n_features > max_features:
        rng = np.random.default_rng(random_state)
        feat_idx = np.sort(rng.choice(n_features, size=max_features, replace=False))
        X_use = X[:, feat_idx]
        scaled = True
    else:
        X_use = X
        feat_idx = np.arange(n_features)
        scaled = False

    mi = mutual_info_classif(X_use, y, discrete_features=False, random_state=random_state)
    mi_bits = float(np.sum(mi / math.log(2.0)))
    if scaled:
        mi_bits = mi_bits * (n_features / X_use.shape[1])

    return {
        "mi_bits_sum": float(mi_bits),
        "features_used": int(X_use.shape[1]),
        "features_total": int(n_features),
        "scaled_to_full": bool(scaled),
        "status": "ok",
    }


def information_theoretic_minimum(
    X: np.ndarray,
    y: np.ndarray,
    n_bits: int,
    max_features: int,
    random_state: int,
) -> Dict[str, Any]:
    H_y = entropy_bits(y)
    mi_info = estimate_mutual_information_bits(X, y, max_features=max_features, random_state=random_state)
    I_xy = float(mi_info["mi_bits_sum"])
    n = int(len(y))
    min_total_bits = I_xy * n
    min_complexity = min_total_bits / max(1, int(n_bits))

    return {
        "H_y_bits": float(H_y),
        "I_XY_bits_approx": I_xy,
        "min_bits_per_sample": float(H_y),
        "min_total_bits": float(min_total_bits),
        "min_complexity_patterns": float(min_complexity),
        "details": mi_info,
    }


def estimate_intrinsic_dimension(
    gates: np.ndarray,
    method: str,
    random_state: int,
    pca_components_cap: int,
    pca_var_target: float,
    ph_max_points: int,
) -> Dict[str, Any]:
    method = method.lower()
    if gates.size == 0:
        return {"method": method, "status": "empty_input"}

    if method == "pca":
        n_comp = min(gates.shape[0], gates.shape[1], pca_components_cap)
        pca = PCA(n_components=n_comp, random_state=random_state)
        pca.fit(gates.astype(np.float32, copy=False))
        var = pca.explained_variance_ratio_
        csum = np.cumsum(var)
        n_eff = int(np.searchsorted(csum, pca_var_target) + 1)
        lambdas = pca.explained_variance_.astype(np.float64)
        pr = float((lambdas.sum() ** 2) / (np.square(lambdas).sum() + 1e-12))
        return {
            "method": "pca",
            "status": "ok",
            "n_components_95": n_eff,
            "participation_ratio": pr,
            "n_components_fit": int(n_comp),
            "explained_variance_ratio": var.tolist(),
            "spectrum": lambdas.tolist(),
        }

    if method in {"mle", "corr"}:
        try:
            import skdim.id as skdim_id  # type: ignore
        except Exception as e:
            return {"method": method, "status": "unavailable", "error": f"skdim missing: {e}"}

        X = gates.astype(np.float64, copy=False)
        if method == "mle":
            est = skdim_id.MLE()
        else:
            est = skdim_id.CorrInt()
        val = est.fit_transform(X)
        return {"method": method, "status": "ok", "value": float(val)}

    if method == "persistent_homology":
        try:
            from ripser import ripser  # type: ignore
        except Exception as e:
            return {"method": method, "status": "unavailable", "error": f"ripser missing: {e}"}

        rng = np.random.default_rng(random_state)
        if gates.shape[0] > ph_max_points:
            idx = rng.choice(gates.shape[0], size=ph_max_points, replace=False)
            X = gates[idx]
        else:
            X = gates
        res = ripser(X.astype(np.float32, copy=False), maxdim=2)
        dgms = res["dgms"]
        lifetimes = []
        for d in dgms:
            if d.size == 0:
                lifetimes.append([])
                continue
            lt = d[:, 1] - d[:, 0]
            lt = lt[np.isfinite(lt)]
            lifetimes.append(lt.tolist())
        dom_vals = [max(v) if len(v) > 0 else 0.0 for v in lifetimes]
        dominant_dim = int(np.argmax(dom_vals))
        return {
            "method": method,
            "status": "ok",
            "dominant_dim": dominant_dim,
            "max_lifetimes": dom_vals,
            "n_points_used": int(X.shape[0]),
        }

    return {"method": method, "status": "unknown_method"}


def measure_code_complexity(
    gates_bin: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    random_state: int,
    pca_components_cap: int,
    pca_var_target: float,
) -> Dict[str, Any]:
    if gates_bin.size == 0:
        return {"status": "empty_input"}

    unique_patterns = np.unique(gates_bin, axis=0)
    n_patterns = int(unique_patterns.shape[0])
    compression = float(n_patterns / max(1, gates_bin.shape[0]))
    avg_sparsity = float(gates_bin.sum(axis=1).mean())

    per_class_patterns: List[int] = []
    for c in range(n_classes):
        mask = labels == c
        if np.any(mask):
            per_class_patterns.append(int(np.unique(gates_bin[mask], axis=0).shape[0]))
        else:
            per_class_patterns.append(0)

    intrinsic = estimate_intrinsic_dimension(
        gates_bin.astype(np.float32, copy=False),
        method="pca",
        random_state=random_state,
        pca_components_cap=pca_components_cap,
        pca_var_target=pca_var_target,
        ph_max_points=1000,
    )

    return {
        "status": "ok",
        "n_patterns": n_patterns,
        "intrinsic_dim": intrinsic,
        "patterns_per_class": per_class_patterns,
        "compression_ratio": compression,
        "avg_sparsity": avg_sparsity,
        "ambient_dim": int(gates_bin.shape[1]),
        "n_samples": int(gates_bin.shape[0]),
    }


def compute_optimal_sparse_code(
    X: np.ndarray,
    y: np.ndarray,
    n_atoms_target: int,
    sparsity_target: float,
    random_state: int,
    sparse_atoms_cap: int,
    sparse_max_iter: int,
    sparse_subsample: int,
    sparse_backend: str,
    sparse_batch_size: int,
) -> Dict[str, Any]:
    n_samples_all, n_features = X.shape
    rng = np.random.default_rng(random_state)
    if sparse_subsample > 0 and n_samples_all > sparse_subsample:
        sel = rng.choice(n_samples_all, size=int(sparse_subsample), replace=False)
        X = X[sel]
        y = y[sel]
    n_samples = X.shape[0]
    n_atoms = int(min(max(2, n_atoms_target), sparse_atoms_cap, n_samples - 1))
    alpha = float(max(1e-4, sparsity_target))

    # Scale raw pixel/input features for better numerical conditioning.
    X_use = X.astype(np.float32, copy=False)
    mu = X_use.mean(axis=0, keepdims=True)
    sigma = X_use.std(axis=0, keepdims=True)
    sigma = np.where(sigma < 1e-6, 1.0, sigma).astype(np.float32, copy=False)
    X_std = (X_use - mu) / sigma

    def _fit_dict(fit_algorithm: str, alpha_use: float, max_iter_use: int):
        print(
            f"[progress:sparse] dict fit start algo={fit_algorithm} alpha={alpha_use:.4g} "
            f"max_iter={int(max_iter_use)} n_atoms={n_atoms} n_samples={n_samples}"
        )
        t_fit = time.time()
        backend = str(sparse_backend).lower()
        if backend == "minibatch":
            dl = MiniBatchDictionaryLearning(
                n_components=n_atoms,
                alpha=float(alpha_use),
                max_iter=int(max_iter_use),
                batch_size=int(max(64, sparse_batch_size)),
                tol=1e-3,
                transform_algorithm="omp",
                random_state=random_state,
            )
        else:
            dl = DictionaryLearning(
                n_components=n_atoms,
                alpha=float(alpha_use),
                max_iter=int(max_iter_use),
                tol=1e-3,
                fit_algorithm=fit_algorithm,
                transform_algorithm="omp",
                random_state=random_state,
            )
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always", ConvergenceWarning)
            codes = dl.fit_transform(X_std)
        conv_count = sum(1 for w in wlist if issubclass(w.category, ConvergenceWarning))
        print(
            f"[progress:sparse] dict fit done elapsed={time.time() - t_fit:.1f}s "
            f"convergence_warnings={conv_count}"
        )
        return dl, codes, conv_count

    # Prefer LARS for more stable dictionary updates on high-dim standardized features.
    fit_algo = "lars" if str(sparse_backend).lower() != "minibatch" else "minibatch"
    dict_learner, sparse_codes, conv_count = _fit_dict(fit_algo, alpha, sparse_max_iter)
    retry_used = False
    if conv_count > 0:
        retry_used = True
        print("[progress:sparse] retrying dictionary fit with stronger regularization")
        dict_learner, sparse_codes, conv_count = _fit_dict(
            fit_algo, max(alpha * 5.0, 5e-4), int(max(300, sparse_max_iter * 3))
        )

    dictionary = dict_learner.components_

    binary_codes = (sparse_codes > 0).astype(np.uint8)

    print("[progress:sparse] fitting logistic regression on sparse binary codes")
    clf = LogisticRegression(max_iter=4000, solver="lbfgs")
    clf.fit(binary_codes, y)
    acc = float(clf.score(binary_codes, y))

    n_patterns = int(np.unique(binary_codes, axis=0).shape[0])
    avg_sparsity = float(binary_codes.sum(axis=1).mean())

    return {
        "n_atoms_target": int(n_atoms_target),
        "n_atoms_used": int(n_atoms),
        "sparsity_target": float(sparsity_target),
        "dictionary_shape": [int(dictionary.shape[0]), int(dictionary.shape[1])],
        "codes_shape": [int(binary_codes.shape[0]), int(binary_codes.shape[1])],
        "n_patterns": n_patterns,
        "avg_sparsity": avg_sparsity,
        "linear_separability": acc,
        "convergence_warning_count": int(conv_count),
        "retry_used": bool(retry_used),
        "fit_algorithm": fit_algo,
        "n_samples_used": int(n_samples),
        "n_samples_total": int(n_samples_all),
    }


def compare_nn_to_optimal(
    gates_bin: np.ndarray,
    optimal: Dict[str, Any],
) -> Dict[str, Any]:
    nn_n_patterns = int(np.unique(gates_bin, axis=0).shape[0])
    ratio = float(nn_n_patterns / max(1, optimal["n_patterns"]))
    return {
        "nn_n_patterns": nn_n_patterns,
        "optimal_sparse": optimal,
        "nn_vs_sparse_pattern_ratio": ratio,
    }


def compute_minimum_vc_dimension(
    X: np.ndarray,
    y: np.ndarray,
    vc_max_dim: int,
    vc_target_acc: float,
    random_state: int,
) -> Dict[str, Any]:
    n_samples, n_features = X.shape
    n_classes = int(np.unique(y).shape[0])
    vc_lower = float(np.log2(max(2, n_samples)))

    max_dim = int(min(vc_max_dim, n_features, n_samples))
    if max_dim < 1:
        return {
            "status": "invalid",
            "min_dimension": 0,
            "vc_dimension": 1,
            "theoretical_minimum": vc_lower,
            "achieved_ratio": float("inf"),
        }

    pca = PCA(n_components=max_dim, random_state=random_state)
    Xp = pca.fit_transform(X.astype(np.float32, copy=False))

    min_dim = None
    scores: Dict[int, float] = {}
    print(f"[progress:vc] searching minimum linear-separable dimension up to {max_dim}")
    for d in range(1, max_dim + 1):
        svm = LinearSVC(max_iter=20000, random_state=random_state)
        svm.fit(Xp[:, :d], y)
        acc = float(svm.score(Xp[:, :d], y))
        scores[d] = acc
        if d % 10 == 0 or d == 1 or d == max_dim or acc >= vc_target_acc:
            print(f"[progress:vc] d={d}/{max_dim} train_acc={acc:.4f}")
        if acc >= vc_target_acc:
            min_dim = d
            break

    if min_dim is None:
        min_dim = max_dim

    vc_min = int(min_dim + 1)
    return {
        "status": "ok",
        "n_classes": n_classes,
        "min_dimension": int(min_dim),
        "vc_dimension": vc_min,
        "theoretical_minimum": vc_lower,
        "achieved_ratio": float(min_dim / max(vc_lower, 1e-12)),
        "target_acc": float(vc_target_acc),
        "scores_prefix": {str(k): float(v) for k, v in scores.items()},
    }


def find_optimal_code_exhaustive(
    X: np.ndarray,
    y: np.ndarray,
    max_patterns: int,
    sparsity: int,
    random_trials_per_pattern: int,
    random_state: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X.shape
    n_classes = int(np.unique(y).shape[0])

    best = {
        "best_complexity": None,
        "best_accuracy": -1.0,
        "evaluated_configs": 0,
    }

    X_use = X.astype(np.float32, copy=False)
    print(
        f"[progress:exhaustive] start n_samples={n_samples} max_patterns={max_patterns} "
        f"trials_per_pattern={random_trials_per_pattern}"
    )
    for n_patterns in range(n_classes, max_patterns + 1):
        print(f"[progress:exhaustive] trying n_patterns={n_patterns}")
        for _ in range(random_trials_per_pattern):
            patterns = np.zeros((n_patterns, n_features), dtype=np.float32)
            k = int(min(max(1, sparsity), n_features))
            for j in range(n_patterns):
                act = rng.choice(n_features, size=k, replace=False)
                patterns[j, act] = 1.0

            sims = X_use @ patterns.T
            assign = np.argmax(sims, axis=1)
            codes = np.zeros((n_samples, n_patterns), dtype=np.uint8)
            codes[np.arange(n_samples), assign] = 1

            clf = LogisticRegression(max_iter=3000, solver="lbfgs")
            clf.fit(codes, y)
            acc = float(clf.score(codes, y))

            best["evaluated_configs"] += 1
            if acc > best["best_accuracy"]:
                best["best_accuracy"] = acc
            if acc >= 0.95 and best["best_complexity"] is None:
                best["best_complexity"] = int(n_patterns)
                print(f"[progress:exhaustive] reached target acc at n_patterns={n_patterns}, acc={acc:.4f}")

        if best["best_complexity"] is not None:
            break

    return best


def compute_first_principles_bound(n_train: int, n_classes: int, n_features: int, empirical_min_dim: int = 200) -> Dict[str, Any]:
    H_y = float(np.log2(max(2, n_classes)))
    min_patterns_info = float(2 ** H_y)
    vc_bound = float(np.log2(max(2, n_train)))
    min_dimension = int(np.ceil(vc_bound))
    return {
        "n_train": int(n_train),
        "n_classes": int(n_classes),
        "n_features": int(n_features),
        "min_patterns_information": min_patterns_info,
        "min_dimension_vc": min_dimension,
        "empirical_min_dimension": int(empirical_min_dim),
        "recommendation": f"NN should use roughly {n_classes}-{n_classes*100} patterns in {min_dimension}-{empirical_min_dim} effective dims",
    }


def test_optimality_hypothesis(
    gates_bin: np.ndarray,
    labels: np.ndarray,
    nn_n_patterns: int,
    n_trials: int,
    random_state: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(random_state)
    sparsity = float(gates_bin.mean())

    print(f"[progress:random-test] running {n_trials} random-code trials")
    random_complexities = []
    random_accs = []
    for t in range(n_trials):
        random_gates = (rng.random(gates_bin.shape) < sparsity).astype(np.uint8)
        clf = LogisticRegression(max_iter=3000, solver="lbfgs")
        clf.fit(random_gates, labels)
        acc = float(clf.score(random_gates, labels))
        random_accs.append(acc)
        print(f"[progress:random-test] trial={t + 1}/{n_trials} acc={acc:.4f}")
        if acc > 0.9:
            random_complexities.append(int(np.unique(random_gates, axis=0).shape[0]))

    if len(random_complexities) > 0:
        random_mean = float(np.mean(random_complexities))
        t_stat, p_value = stats.ttest_1samp(random_complexities, nn_n_patterns)
        p_value = float(p_value)
        nn_is_optimal = bool((p_value < 0.05) and (nn_n_patterns < random_mean))
        improvement_factor = float(random_mean / max(1e-12, nn_n_patterns))
    else:
        random_mean = float("inf")
        p_value = float("nan")
        nn_is_optimal = False
        improvement_factor = float("nan")

    return {
        "nn_patterns": int(nn_n_patterns),
        "random_mean_patterns_conditional": random_mean,
        "random_accs": random_accs,
        "random_complexities_conditional": random_complexities,
        "nn_is_optimal": nn_is_optimal,
        "improvement_factor": improvement_factor,
        "p_value": p_value,
    }


def comprehensive_complexity_analysis(
    model: nn.Module,
    train_data: Dict[str, np.ndarray],
    test_data: Dict[str, np.ndarray],
    n_classes: int,
    args,
) -> Dict[str, Any]:
    train_gates_bin = train_data["gates_bin"]
    train_gates_cont = train_data["gates_cont"]
    train_labels = train_data["y"]
    X_train = train_data["X"]

    results: Dict[str, Any] = {}

    print("[progress:analysis] entropy + information-theoretic minimum")
    results["entropy_bound_bits"] = entropy_bits(train_labels)
    results["information_theoretic_minimum"] = information_theoretic_minimum(
        train_gates_cont,
        train_labels,
        n_bits=train_gates_bin.shape[1],
        max_features=args.mi_max_features,
        random_state=args.seed,
    )

    print("[progress:analysis] NN code complexity + intrinsic PCA")
    results["nn_complexity"] = measure_code_complexity(
        train_gates_bin,
        train_labels,
        n_classes=n_classes,
        random_state=args.seed,
        pca_components_cap=args.pca_components_cap,
        pca_var_target=args.pca_var_target,
    )

    print("[progress:analysis] sparse-coding baseline")
    results["optimal_sparse"] = compute_optimal_sparse_code(
        X_train,
        train_labels,
        n_atoms_target=train_gates_bin.shape[1],
        sparsity_target=float(train_gates_bin.mean()),
        random_state=args.seed,
        sparse_atoms_cap=args.sparse_atoms_cap,
        sparse_max_iter=args.sparse_max_iter,
        sparse_subsample=args.sparse_subsample,
        sparse_backend=args.sparse_backend,
        sparse_batch_size=args.sparse_batch_size,
    )

    print("[progress:analysis] compare NN vs sparse")
    results["compare_nn_to_optimal"] = compare_nn_to_optimal(
        train_gates_bin,
        results["optimal_sparse"],
    )

    print("[progress:analysis] intrinsic-dimension estimators")
    results["intrinsic_dim"] = {
        "pca": estimate_intrinsic_dimension(
            train_gates_bin.astype(np.float32, copy=False),
            method="pca",
            random_state=args.seed,
            pca_components_cap=args.pca_components_cap,
            pca_var_target=args.pca_var_target,
            ph_max_points=args.ph_max_points,
        ),
        "mle": estimate_intrinsic_dimension(
            train_gates_bin.astype(np.float32, copy=False),
            method="mle",
            random_state=args.seed,
            pca_components_cap=args.pca_components_cap,
            pca_var_target=args.pca_var_target,
            ph_max_points=args.ph_max_points,
        ),
        "corr": estimate_intrinsic_dimension(
            train_gates_bin.astype(np.float32, copy=False),
            method="corr",
            random_state=args.seed,
            pca_components_cap=args.pca_components_cap,
            pca_var_target=args.pca_var_target,
            ph_max_points=args.ph_max_points,
        ),
        "persistent_homology": estimate_intrinsic_dimension(
            train_gates_bin.astype(np.float32, copy=False),
            method="persistent_homology",
            random_state=args.seed,
            pca_components_cap=args.pca_components_cap,
            pca_var_target=args.pca_var_target,
            ph_max_points=args.ph_max_points,
        ),
    }

    print("[progress:analysis] VC-dimension search")
    results["vc_bound"] = compute_minimum_vc_dimension(
        X_train,
        train_labels,
        vc_max_dim=args.vc_max_dim,
        vc_target_acc=args.vc_target_acc,
        random_state=args.seed,
    )

    ex_n = min(args.exhaustive_samples, X_train.shape[0])
    if ex_n > 0:
        ex_idx = np.random.default_rng(args.seed).choice(X_train.shape[0], size=ex_n, replace=False)
        print("[progress:analysis] approximate exhaustive code search")
        results["optimal_code_exhaustive"] = find_optimal_code_exhaustive(
            X_train[ex_idx],
            train_labels[ex_idx],
            max_patterns=args.exhaustive_max_patterns,
            sparsity=args.exhaustive_sparsity,
            random_trials_per_pattern=args.exhaustive_trials_per_pattern,
            random_state=args.seed,
        )
    else:
        results["optimal_code_exhaustive"] = {"status": "skipped"}

    nn_n_patterns = int(results["nn_complexity"]["n_patterns"])
    results["comparison"] = {
        "nn_vs_sparse_ratio": float(nn_n_patterns / max(1, results["optimal_sparse"]["n_patterns"])),
        "nn_vs_vc_ratio": float(
            results["nn_complexity"]["intrinsic_dim"].get("n_components_95", np.nan)
            / max(1, results["vc_bound"]["min_dimension"])
        ),
        "compression_achieved": float(results["nn_complexity"]["compression_ratio"]),
    }

    print("[progress:analysis] SGD optimality hypothesis test")
    results["optimality_hypothesis"] = test_optimality_hypothesis(
        train_gates_bin,
        train_labels,
        nn_n_patterns=nn_n_patterns,
        n_trials=args.random_trials,
        random_state=args.seed,
    )

    results["dataset_first_principles_bound"] = compute_first_principles_bound(
        n_train=train_gates_bin.shape[0],
        n_classes=n_classes,
        n_features=X_train.shape[1],
        empirical_min_dim=args.empirical_min_dim,
    )

    # Included explicitly as requested from the prompt text.
    results["cifar10_reference_bound"] = compute_first_principles_bound(
        n_train=50000,
        n_classes=10,
        n_features=32 * 32 * 3,
        empirical_min_dim=200,
    )

    # Simple train/test gate statistics.
    results["gate_summary"] = {
        "train_shape": list(train_gates_bin.shape),
        "test_shape": list(test_data["gates_bin"].shape),
        "train_avg_active": float(train_gates_bin.sum(axis=1).mean()),
        "test_avg_active": float(test_data["gates_bin"].sum(axis=1).mean()),
        "train_label_hist": {str(k): int(v) for k, v in Counter(train_labels.tolist()).items()},
    }

    return results


def build_model_from_checkpoint(gm, ckpt_path: Path, num_classes: int, device: torch.device) -> nn.Module:
    model = gm.resnet18_truegates(num_classes=num_classes).to(device)

    obj = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            sd = obj["state_dict"]
        elif "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            sd = obj["model_state_dict"]
        elif all(isinstance(v, torch.Tensor) for v in obj.values()):
            sd = obj
        else:
            # best-effort fallback
            sd = None
            for v in obj.values():
                if isinstance(v, dict) and all(isinstance(t, torch.Tensor) for t in v.values()):
                    sd = v
                    break
            if sd is None:
                raise ValueError(f"Could not locate state_dict in checkpoint: {ckpt_path}")
    else:
        raise ValueError(f"Unsupported checkpoint object type: {type(obj)}")

    clean_sd = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        clean_sd[nk] = v
    model.load_state_dict(clean_sd, strict=True)
    model = model.to(dtype=torch.float32)
    model.eval()
    return model


def detect_num_classes_from_checkpoint(ckpt_path: Path) -> int:
    obj = torch.load(str(ckpt_path), map_location="cpu")
    candidates = []
    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            candidates.append(obj["state_dict"])
        if "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            candidates.append(obj["model_state_dict"])
        if all(isinstance(v, torch.Tensor) for v in obj.values()):
            candidates.append(obj)
        for v in obj.values():
            if isinstance(v, dict) and all(isinstance(t, torch.Tensor) for t in v.values()):
                candidates.append(v)

    for sd in candidates:
        for key in ("fc.weight", "module.fc.weight"):
            if key in sd:
                return int(sd[key].shape[0])
    raise ValueError(f"Failed to infer num_classes from checkpoint: {ckpt_path}")


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Comprehensive ResNet gate complexity analysis")
    p.add_argument("--model-path", type=str, required=True, help="Path to final checkpoint")
    p.add_argument("--out-json", type=str, required=True, help="Output JSON path")
    p.add_argument("--dataset", type=str, default="cifar100", choices=["cifar10", "cifar100", "svhn", "mnist", "fashionmnist"])
    p.add_argument("--root", type=str, default="./data")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--gate-mode", type=str, default="topk", choices=["topk", "tau"])
    p.add_argument("--topk", type=int, default=16)
    p.add_argument("--tau", type=float, default=0.5)

    p.add_argument("--train-max", type=int, default=10000)
    p.add_argument("--test-max", type=int, default=2000)

    p.add_argument("--mi-max-features", type=int, default=512)
    p.add_argument("--pca-components-cap", type=int, default=512)
    p.add_argument("--pca-var-target", type=float, default=0.95)
    p.add_argument("--ph-max-points", type=int, default=1000)

    p.add_argument("--sparse-atoms-cap", type=int, default=256)
    p.add_argument("--sparse-max-iter", type=int, default=200)
    p.add_argument("--sparse-subsample", type=int, default=4000, help="Max samples for sparse coding (0=all)")
    p.add_argument("--sparse-backend", type=str, default="minibatch", choices=["minibatch", "lars"])
    p.add_argument("--sparse-batch-size", type=int, default=512)

    p.add_argument("--vc-max-dim", type=int, default=128)
    p.add_argument("--vc-target-acc", type=float, default=0.999)

    p.add_argument("--exhaustive-samples", type=int, default=600)
    p.add_argument("--exhaustive-max-patterns", type=int, default=100)
    p.add_argument("--exhaustive-sparsity", type=int, default=16)
    p.add_argument("--exhaustive-trials-per-pattern", type=int, default=2)

    p.add_argument("--random-trials", type=int, default=10)
    p.add_argument("--empirical-min-dim", type=int, default=200)
    return p


def main() -> None:
    args = make_parser().parse_args()
    t0 = time.time()

    set_seed(args.seed)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    module_path = _REPO / "gate_structure" / "0702_gatereadout_resnet.py"
    gm = load_gate_module(module_path)

    train_ds, n_classes_ds = gm.get_dataset(args.dataset, root=args.root, train=True, download=True, normalize=True)
    test_ds, n_classes_ds_test = gm.get_dataset(args.dataset, root=args.root, train=False, download=True, normalize=True)
    if n_classes_ds != n_classes_ds_test:
        raise RuntimeError("Train/test class count mismatch")

    train_loader = torch.utils.data.DataLoader(
        gm.IndexedDataset(train_ds, offset=0),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = torch.utils.data.DataLoader(
        gm.IndexedDataset(test_ds, offset=0),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    ckpt_path = Path(args.model_path).resolve()
    num_classes_ckpt = detect_num_classes_from_checkpoint(ckpt_path)
    if num_classes_ckpt != n_classes_ds:
        raise ValueError(
            f"Checkpoint num_classes={num_classes_ckpt} does not match dataset {args.dataset} ({n_classes_ds})"
        )

    sites = gm.default_gate_sites_all()

    trained_model = build_model_from_checkpoint(gm, ckpt_path, num_classes_ckpt, device)
    random_model = gm.resnet18_truegates(num_classes=num_classes_ckpt).to(device).to(dtype=torch.float32).eval()

    print(f"[info] extracting features for trained model (train_max={args.train_max}, test_max={args.test_max})")
    tr_train = extract_dataset_features(
        trained_model,
        train_loader,
        device,
        sites,
        gm.get_module_by_name,
        gm._stable_topk_mask,
        args.gate_mode,
        args.tau,
        args.topk,
        args.train_max,
        progress_tag="trained_train",
    )
    tr_test = extract_dataset_features(
        trained_model,
        test_loader,
        device,
        sites,
        gm.get_module_by_name,
        gm._stable_topk_mask,
        args.gate_mode,
        args.tau,
        args.topk,
        args.test_max,
        progress_tag="trained_test",
    )

    print(f"[info] extracting features for random-init model (train_max={args.train_max}, test_max={args.test_max})")
    rd_train = extract_dataset_features(
        random_model,
        train_loader,
        device,
        sites,
        gm.get_module_by_name,
        gm._stable_topk_mask,
        args.gate_mode,
        args.tau,
        args.topk,
        args.train_max,
        progress_tag="random_train",
    )
    rd_test = extract_dataset_features(
        random_model,
        test_loader,
        device,
        sites,
        gm.get_module_by_name,
        gm._stable_topk_mask,
        args.gate_mode,
        args.tau,
        args.topk,
        args.test_max,
        progress_tag="random_test",
    )

    print("[info] running full complexity analysis for trained model")
    trained_results = comprehensive_complexity_analysis(trained_model, tr_train, tr_test, n_classes_ds, args)

    print("[info] running full complexity analysis for random-init model")
    random_results = comprehensive_complexity_analysis(random_model, rd_train, rd_test, n_classes_ds, args)

    out = {
        "config": {
            "model_path": str(ckpt_path),
            "dataset": args.dataset,
            "root": str(args.root),
            "device": str(device),
            "seed": int(args.seed),
            "batch_size": int(args.batch_size),
            "num_workers": int(args.num_workers),
            "train_max": int(args.train_max),
            "test_max": int(args.test_max),
            "gate_mode": args.gate_mode,
            "topk": int(args.topk),
            "tau": float(args.tau),
            "sites": sites,
            "approximation_notes": {
                "mutual_information": "Estimated using sklearn mutual_info_classif and feature subsampling when needed.",
                "sparse_coding": "n_atoms capped by --sparse-atoms-cap for tractability.",
                "vc_search": "Search over PCA-projected dims up to --vc-max-dim.",
                "exhaustive_code": "Randomized approximate exhaustive search on subsampled data.",
                "optional_methods": "MLE/CorrInt/persistent homology reported unavailable if skdim/ripser not installed.",
            },
        },
        "models": {
            "trained": trained_results,
            "random_init": random_results,
        },
        "timing_sec": float(time.time() - t0),
        "timestamp_unix": time.time(),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(out, f, indent=2)
    tmp.replace(out_path)

    print(f"[done] wrote report: {out_path}")


if __name__ == "__main__":
    main()
