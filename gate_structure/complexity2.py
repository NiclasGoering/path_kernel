#!/usr/bin/env python3
"""
Train ResNet18 true-gates exactly like gate_structure/0702_gatereadout_resnet.py,
then run margin/dimension/semantic/generalization/Cover analyses.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_THIS = Path(__file__).resolve()
_REPO = _THIS.parents[1]
for bad in ("", str(_REPO)):
    while bad in sys.path:
        sys.path.remove(bad)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity


def load_0702_module(path: Path):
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


def _str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got: {v}")


def _find_state_dict(obj):
    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return obj["state_dict"]
        if "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            return obj["model_state_dict"]
        if all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
        for v in obj.values():
            if isinstance(v, dict) and all(isinstance(t, torch.Tensor) for t in v.values()):
                return v
    raise ValueError("Could not locate state_dict in checkpoint")


def _normalize_state_dict(sd):
    return {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    loader,
    device: torch.device,
    amp_dtype: str,
    channels_last: bool,
    gm,
    max_items: int = 0,
) -> float:
    amp = gm._parse_amp_dtype(amp_dtype)

    model.eval()
    correct = 0
    total = 0

    for x, y, _idx in loader:
        if max_items > 0 and total >= max_items:
            break

        x = x.to(device, non_blocking=True)
        if channels_last and x.dim() == 4 and device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        y = gm._as_long(y, device)

        with gm._autocast_ctx(device, amp):
            logits = model(x)

        pred = logits.argmax(dim=1)
        if max_items > 0:
            keep = min(pred.shape[0], max_items - total)
            pred = pred[:keep]
            y = y[:keep]

        correct += int((pred == y).sum().item())
        total += int(pred.shape[0])

    return float(correct / max(1, total))


class GateExtractor0702:
    def __init__(self, gm, sites: List[str], gate_mode: str, tau: float, topk: int, channels_last: bool):
        self.gm = gm
        self.sites = list(sites)
        self.gate_mode = gate_mode
        self.tau = float(tau)
        self.topk = int(topk)
        self.channels_last = bool(channels_last)

    def load_model(self, ckpt_path: Optional[Path], device: torch.device, num_classes: int, random_init: bool = False) -> nn.Module:
        model = self.gm.resnet18_truegates(num_classes=num_classes).to(device)
        if self.channels_last and device.type == "cuda":
            model = model.to(memory_format=torch.channels_last)

        if random_init:
            model.eval()
            return model

        if ckpt_path is None:
            raise ValueError("ckpt_path is required when random_init=False")

        obj = torch.load(str(ckpt_path), map_location="cpu")
        sd = _normalize_state_dict(_find_state_dict(obj))
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model

    @torch.no_grad()
    def extract_gates(self, model: nn.Module, dataloader, device: torch.device, max_samples: int = 10000) -> Dict[str, np.ndarray]:
        model.eval()
        extractor = self.gm.TrueGateHookExtractor(
            model,
            sites=self.sites,
            mag_scramble_mode="off",
            mag_scramble_draw_mode="permute_batch_pool",
            mag_scramble_seed=0,
            mag_stat="mean",
            debug_check=False,
            scramble_sites=self.sites,
        )

        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        gb: List[np.ndarray] = []
        gc: List[np.ndarray] = []
        seen = 0

        try:
            for batch_i, (x, y, _idx) in enumerate(dataloader):
                if max_samples > 0 and seen >= max_samples:
                    break

                x = x.to(device, non_blocking=True)
                if self.channels_last and x.dim() == 4 and device.type == "cuda":
                    x = x.contiguous(memory_format=torch.channels_last)

                extractor.reset()
                extractor.set_scramble_runtime(
                    enabled=False,
                    epoch=0,
                    global_step=0,
                    batch_idx=batch_i,
                    tag="extract",
                )
                _ = model(x)

                posfrac = extractor.concat_posfrac()
                if self.gate_mode == "topk":
                    gates_bin = self.gm._stable_topk_mask(posfrac, k=self.topk)
                elif self.gate_mode == "tau":
                    gates_bin = posfrac > self.tau
                else:
                    raise ValueError(f"Unknown gate_mode={self.gate_mode}")

                x_np = x.detach().cpu().numpy().reshape(x.shape[0], -1).astype(np.float32, copy=False)
                y_np = np.asarray(y, dtype=np.int64)
                gb_np = gates_bin.detach().cpu().numpy().astype(np.uint8, copy=False)
                gc_np = posfrac.detach().cpu().numpy().astype(np.float32, copy=False)

                if max_samples > 0:
                    keep = min(gb_np.shape[0], max_samples - seen)
                    x_np = x_np[:keep]
                    y_np = y_np[:keep]
                    gb_np = gb_np[:keep]
                    gc_np = gc_np[:keep]

                xs.append(x_np)
                ys.append(y_np)
                gb.append(gb_np)
                gc.append(gc_np)
                seen += gb_np.shape[0]
        finally:
            extractor.close()

        return {
            "X": np.concatenate(xs, axis=0) if xs else np.empty((0, 0), dtype=np.float32),
            "labels": np.concatenate(ys, axis=0) if ys else np.empty((0,), dtype=np.int64),
            "gates_bin": np.concatenate(gb, axis=0) if gb else np.empty((0, 0), dtype=np.uint8),
            "gates_cont": np.concatenate(gc, axis=0) if gc else np.empty((0, 0), dtype=np.float32),
        }


class MarginAnalyzer:
    @staticmethod
    def compute_margin_gates(gates: np.ndarray, labels: np.ndarray, verbose: bool = True) -> Dict:
        if verbose:
            print("[margin] fitting linear classifier on gates")

        clf = LogisticRegression(max_iter=3000, solver="lbfgs", multi_class="ovr", penalty="l2", C=1.0)
        clf.fit(gates, labels)

        train_acc = clf.score(gates, labels)
        decision_values = clf.decision_function(gates)

        if decision_values.ndim == 1:
            margins = decision_values * (2 * labels - 1)
        else:
            n = len(labels)
            margins = np.zeros(n, dtype=np.float64)
            for i in range(n):
                c = int(labels[i])
                margins[i] = decision_values[i, c] - np.delete(decision_values[i], c).max()

        weight_norm = float(np.linalg.norm(clf.coef_, axis=1).mean())
        geometric = margins / max(weight_norm, 1e-12)

        return {
            "min_margin": float(geometric.min()),
            "mean_margin": float(geometric.mean()),
            "median_margin": float(np.median(geometric)),
            "margin_std": float(geometric.std()),
            "train_accuracy": float(train_acc),
            "weight_norm": weight_norm,
        }

    @staticmethod
    def compute_margin_evolution(
        checkpoints: List[Path],
        gate_extractor: GateExtractor0702,
        dataloader,
        device: torch.device,
        num_classes: int,
        max_samples: int,
    ) -> List[Dict]:
        out = []
        for ckpt in checkpoints:
            print(f"[margin-evolution] {ckpt.name}")
            model = gate_extractor.load_model(ckpt, device, num_classes=num_classes, random_init=False)
            data = gate_extractor.extract_gates(model, dataloader, device, max_samples=max_samples)
            margin = MarginAnalyzer.compute_margin_gates(data["gates_bin"], data["labels"], verbose=False)

            pca = PCA(n_components=min(512, data["gates_bin"].shape[1]))
            pca.fit(data["gates_bin"].astype(np.float32, copy=False))
            cum = np.cumsum(pca.explained_variance_ratio_)
            eff_dim = int(np.searchsorted(cum, 0.95) + 1)

            out.append({
                "checkpoint": ckpt.name,
                "margin": margin,
                "effective_dim": eff_dim,
            })
        return out


class SemanticPreservationAnalyzer:
    @staticmethod
    def test_distance_preservation(X: np.ndarray, gates: np.ndarray, subsample: int = 2000, input_metric: str = "cosine") -> Dict:
        print(f"[semantic] distance preservation on up to {subsample} samples")
        rng = np.random.default_rng(0)
        if X.shape[0] > subsample:
            idx = rng.choice(X.shape[0], subsample, replace=False)
            X = X[idx]
            gates = gates[idx]

        if input_metric == "cosine":
            input_dist = 1.0 - cosine_similarity(X)
        elif input_metric == "euclidean":
            input_dist = squareform(pdist(X, metric="euclidean"))
        else:
            raise ValueError(f"Unknown metric: {input_metric}")

        gate_dist = squareform(pdist(gates, metric="hamming"))

        iu = np.triu_indices(input_dist.shape[0], k=1)
        x_flat = input_dist[iu]
        g_flat = gate_dist[iu]

        pr, pp = pearsonr(x_flat, g_flat)
        sr, sp = spearmanr(x_flat, g_flat)

        return {
            "pearson_correlation": float(pr),
            "pearson_pvalue": float(pp),
            "spearman_correlation": float(sr),
            "spearman_pvalue": float(sp),
            "n_pairs": int(len(x_flat)),
            "n_samples": int(X.shape[0]),
            "input_metric": input_metric,
        }

    @staticmethod
    def test_class_conditional_preservation(
        X: np.ndarray,
        gates: np.ndarray,
        labels: np.ndarray,
        n_classes: int,
        subsample_per_class: int = 200,
    ) -> Dict:
        rng = np.random.default_rng(0)
        out: Dict[str, Dict] = {}

        for c in range(n_classes):
            m = labels == c
            if int(m.sum()) < 10:
                continue

            Xc = X[m]
            Gc = gates[m]
            if Xc.shape[0] > subsample_per_class:
                idx = rng.choice(Xc.shape[0], subsample_per_class, replace=False)
                Xc = Xc[idx]
                Gc = Gc[idx]
            if Xc.shape[0] < 5:
                continue

            out[f"class_{c}"] = SemanticPreservationAnalyzer.test_distance_preservation(
                Xc,
                Gc,
                subsample=Xc.shape[0],
                input_metric="cosine",
            )

        if out:
            out["average"] = {
                "pearson": float(np.mean([v["pearson_correlation"] for v in out.values()])),
                "spearman": float(np.mean([v["spearman_correlation"] for v in out.values()])),
            }
        else:
            out["average"] = {"pearson": float("nan"), "spearman": float("nan")}
        return out


class CoverTheoremTester:
    @staticmethod
    def test_dimensionality_vs_separability(gates: np.ndarray, labels: np.ndarray, dims_to_test: Optional[List[int]] = None) -> Dict:
        if dims_to_test is None:
            max_dim = min(gates.shape[1], 1024)
            dims_to_test = [16, 32, 64, 128, 256, 512, max_dim]
            dims_to_test = sorted({d for d in dims_to_test if d <= gates.shape[1] and d > 0})

        print(f"[cover] dims={dims_to_test}")
        pca = PCA(n_components=max(dims_to_test))
        proj = pca.fit_transform(gates.astype(np.float32, copy=False))

        by_dim = []
        for d in dims_to_test:
            clf = LogisticRegression(max_iter=3000, solver="lbfgs")
            Xd = proj[:, :d]
            clf.fit(Xd, labels)
            acc = float(clf.score(Xd, labels))

            decision = clf.decision_function(Xd)
            if decision.ndim == 1:
                margins = decision * (2 * labels - 1)
            else:
                margins = np.array([
                    decision[i, int(labels[i])] - np.delete(decision[i], int(labels[i])).max()
                    for i in range(len(labels))
                ])

            min_margin = float(margins.min() / max(np.linalg.norm(clf.coef_, axis=1).mean(), 1e-12))
            by_dim.append(
                {
                    "dimension": int(d),
                    "accuracy": acc,
                    "min_margin": min_margin,
                    "mean_margin": float(margins.mean()),
                }
            )

        return {
            "by_dimension": by_dim,
            "prediction_verified": bool(by_dim[-1]["accuracy"] > by_dim[0]["accuracy"]),
        }


class GeneralizationBoundTester:
    @staticmethod
    def compute_generalization_metrics(
        gates_train: np.ndarray,
        labels_train: np.ndarray,
        gates_test: np.ndarray,
        labels_test: np.ndarray,
    ) -> Dict:
        print("[gen-bound] train/test margin bound terms")
        clf = LogisticRegression(max_iter=5000, solver="lbfgs")
        clf.fit(gates_train, labels_train)

        train_acc = float(clf.score(gates_train, labels_train))
        test_acc = float(clf.score(gates_test, labels_test))
        gen_gap = train_acc - test_acc

        margin = MarginAnalyzer.compute_margin_gates(gates_train, labels_train, verbose=False)
        gamma = float(margin["min_margin"])

        pca = PCA(n_components=min(512, gates_train.shape[1]))
        pca.fit(gates_train.astype(np.float32, copy=False))
        cum = np.cumsum(pca.explained_variance_ratio_)
        d_eff = int(np.searchsorted(cum, 0.95) + 1)

        n = int(gates_train.shape[0])
        r2 = float((gates_train.astype(np.float32) ** 2).sum(axis=1).max())
        bound = float((r2 + d_eff) / (n * gamma * gamma)) if gamma > 0 else float("inf")

        return {
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "generalization_gap": float(gen_gap),
            "min_margin": gamma,
            "effective_dimension": d_eff,
            "n_train": n,
            "bound_term": bound,
            "gap_over_bound": float(gen_gap / bound) if np.isfinite(bound) and bound > 0 else float("nan"),
        }


def run_training_like_0702(args, gm, device: torch.device):
    print("[train] setup data/model using 0702 definitions")
    train_base, n_classes = gm.get_dataset(args.dataset, args.root, train=True, download=True, normalize=(not args.no_normalize))
    test_base, _ = gm.get_dataset(args.dataset, args.root, train=False, download=True, normalize=(not args.no_normalize))

    train_ds = gm.IndexedDataset(train_base, offset=0)
    test_ds = gm.IndexedDataset(test_base, offset=len(train_ds))

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )
    train_eval_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )

    model = gm.resnet18_truegates(num_classes=n_classes).to(device)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    if args.opt.lower() == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    elif args.opt.lower() == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    else:
        raise ValueError("--opt must be sgd or adamw")

    amp = gm._parse_amp_dtype(args.amp_dtype)
    scaler_enabled = bool((amp == torch.float16) and (device.type == "cuda"))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    ckpt_dir = Path(args.outdir) / "checkpoints_complexity2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    history = []
    saved_ckpts: List[Path] = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()

        for x, y, _idx in train_loader:
            x = x.to(device, non_blocking=True)
            if args.channels_last and x.dim() == 4 and device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            y = gm._as_long(y, device)

            opt.zero_grad(set_to_none=True)
            with gm._autocast_ctx(device, amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

        train_acc = evaluate_accuracy(
            model,
            train_eval_loader,
            device,
            amp_dtype=args.amp_dtype,
            channels_last=args.channels_last,
            gm=gm,
            max_items=args.trigger_eval_max,
        )
        test_acc = evaluate_accuracy(
            model,
            test_loader,
            device,
            amp_dtype=args.amp_dtype,
            channels_last=args.channels_last,
            gm=gm,
            max_items=args.trigger_eval_max,
        )

        print(f"[train] ep={epoch:03d}/{args.epochs} train_acc={train_acc:.4f} test_acc={test_acc:.4f} dt={time.time()-ep_t0:.1f}s")
        history.append({"epoch": epoch, "train_acc": float(train_acc), "test_acc": float(test_acc)})

        save_this = (epoch % args.checkpoint_every == 0) or (epoch == args.epochs)
        if save_this:
            ck = ckpt_dir / f"epoch_{epoch:04d}.pt"
            torch.save(model.state_dict(), ck)
            saved_ckpts.append(ck)

    final_ckpt = ckpt_dir / "model_last.pt"
    torch.save(model.state_dict(), final_ckpt)
    if final_ckpt not in saved_ckpts:
        saved_ckpts.append(final_ckpt)

    print(f"[train] completed in {time.time()-t0:.1f}s")
    return {
        "model": model,
        "n_classes": int(n_classes),
        "train_loader": train_loader,
        "train_eval_loader": train_eval_loader,
        "test_loader": test_loader,
        "history": history,
        "checkpoints": saved_ckpts,
        "final_ckpt": final_ckpt,
    }


def run_all_analyses(args, gm, device: torch.device) -> Dict:
    train_out = run_training_like_0702(args, gm, device)
    n_classes = train_out["n_classes"]
    train_eval_loader = train_out["train_eval_loader"]
    test_loader = train_out["test_loader"]

    sites = gm.default_gate_sites_all() if args.use_all_sites else args.sites
    gate_extractor = GateExtractor0702(
        gm=gm,
        sites=sites,
        gate_mode=args.gate_mode,
        tau=args.tau,
        topk=args.topk,
        channels_last=args.channels_last,
    )

    trained_model = train_out["model"].eval()
    random_model = gate_extractor.load_model(None, device, num_classes=n_classes, random_init=True)

    print("[extract] gates from trained model")
    train_data_trained = gate_extractor.extract_gates(trained_model, train_eval_loader, device, max_samples=args.analysis_train_max)
    test_data_trained = gate_extractor.extract_gates(trained_model, test_loader, device, max_samples=args.analysis_test_max)

    print("[extract] gates from random-init model")
    train_data_random = gate_extractor.extract_gates(random_model, train_eval_loader, device, max_samples=args.analysis_train_max)

    results: Dict[str, Dict] = {
        "tests": {},
        "training": {
            "history": train_out["history"],
            "final_checkpoint": str(train_out["final_ckpt"]),
            "checkpoints": [str(p) for p in train_out["checkpoints"]],
        },
    }

    print("[test1] margin trained vs random")
    margin_trained = MarginAnalyzer.compute_margin_gates(train_data_trained["gates_bin"], train_data_trained["labels"])
    margin_random = MarginAnalyzer.compute_margin_gates(train_data_random["gates_bin"], train_data_random["labels"])
    results["tests"]["margins"] = {
        "trained": margin_trained,
        "random": margin_random,
        "prediction_verified": bool(margin_trained["min_margin"] > margin_random["min_margin"]),
    }

    print("[test1b] margin evolution + effective dim vs 1/gamma^2")
    margin_evolution = MarginAnalyzer.compute_margin_evolution(
        checkpoints=train_out["checkpoints"],
        gate_extractor=gate_extractor,
        dataloader=train_eval_loader,
        device=device,
        num_classes=n_classes,
        max_samples=args.analysis_train_max,
    )
    margins = np.array([m["margin"]["min_margin"] for m in margin_evolution], dtype=np.float64)
    dims = np.array([m["effective_dim"] for m in margin_evolution], dtype=np.float64)
    inv_gamma_sq = 1.0 / (np.square(margins) + 1e-9)
    if len(margin_evolution) >= 2:
        corr, pval = pearsonr(inv_gamma_sq, dims)
        margin_growth = bool(margins[-1] > margins[0])
    else:
        corr, pval = float("nan"), float("nan")
        margin_growth = False

    results["tests"]["margin_evolution"] = {
        "by_checkpoint": margin_evolution,
        "margin_increases": margin_growth,
        "eff_dim_vs_inv_gamma2_pearson": float(corr),
        "eff_dim_vs_inv_gamma2_pvalue": float(pval),
    }

    print("[test2] semantic preservation")
    preservation_trained = SemanticPreservationAnalyzer.test_distance_preservation(
        train_data_trained["X"], train_data_trained["gates_bin"], subsample=args.semantic_subsample
    )
    preservation_random = SemanticPreservationAnalyzer.test_distance_preservation(
        train_data_random["X"], train_data_random["gates_bin"], subsample=args.semantic_subsample
    )
    results["tests"]["semantic_preservation"] = {
        "trained": preservation_trained,
        "random": preservation_random,
        "prediction_verified": bool(
            preservation_trained["pearson_correlation"] > preservation_random["pearson_correlation"]
        ),
    }

    print("[test3] cover theorem")
    cover = CoverTheoremTester.test_dimensionality_vs_separability(
        train_data_trained["gates_bin"],
        train_data_trained["labels"],
    )
    results["tests"]["cover_theorem"] = cover

    print("[test4] generalization bound")
    gen = GeneralizationBoundTester.compute_generalization_metrics(
        train_data_trained["gates_bin"],
        train_data_trained["labels"],
        test_data_trained["gates_bin"],
        test_data_trained["labels"],
    )
    results["tests"]["generalization_bound"] = gen

    print("[test5] class-conditional preservation")
    class_cond = SemanticPreservationAnalyzer.test_class_conditional_preservation(
        train_data_trained["X"],
        train_data_trained["gates_bin"],
        train_data_trained["labels"],
        n_classes=n_classes,
        subsample_per_class=args.class_subsample,
    )
    results["tests"]["class_conditional_preservation"] = class_cond

    results["config"] = {
        "dataset": args.dataset,
        "device": str(device),
        "seed": int(args.seed),
        "sites": sites,
        "gate_mode": args.gate_mode,
        "topk": int(args.topk),
        "tau": float(args.tau),
        "analysis_train_max": int(args.analysis_train_max),
        "analysis_test_max": int(args.analysis_test_max),
        "semantic_subsample": int(args.semantic_subsample),
        "class_subsample": int(args.class_subsample),
        "epochs": int(args.epochs),
    }
    return results


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train as 0702 and run margin/dimension complexity analyses")

    p.add_argument("--root", type=str, default="./data")
    p.add_argument("--outdir", type=str, default="./runs/complexity2")
    p.add_argument("--out-json", type=str, default="")
    p.add_argument("--dataset", type=str, default="cifar10", choices=["svhn", "mnist", "fashionmnist", "cifar10", "cifar100"])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--eval-batch-size", type=int, default=1024)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--prefetch-factor", type=int, default=4)
    p.add_argument("--opt", type=str, default="sgd", choices=["sgd", "adamw"])
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--amp-dtype", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--channels-last", type=_str2bool, default=True)
    p.add_argument("--no-normalize", action="store_true", default=False)
    p.add_argument("--trigger-eval-max", type=int, default=0, help="Optional cap for per-epoch train/test accuracy eval")

    p.add_argument("--use-all-sites", type=_str2bool, default=True)
    p.add_argument("--sites", type=str, nargs="+", default=["layer3.0.relu2", "layer4.0.relu2"])
    p.add_argument("--gate-mode", type=str, default="topk", choices=["topk", "tau"])
    p.add_argument("--topk", type=int, default=16)
    p.add_argument("--tau", type=float, default=0.5)

    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--analysis-train-max", type=int, default=10000)
    p.add_argument("--analysis-test-max", type=int, default=2000)
    p.add_argument("--semantic-subsample", type=int, default=2000)
    p.add_argument("--class-subsample", type=int, default=200)
    return p


def main() -> None:
    args = make_parser().parse_args()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    set_seed(args.seed)

    gm = load_0702_module(_REPO / "gate_structure" / "0702_gatereadout_resnet.py")
    gm.enable_speed_flags(device, tf32=True)

    results = run_all_analyses(args, gm, device)

    out_json = Path(args.out_json) if args.out_json else Path(args.outdir) / "complexity2_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w") as f:
        json.dump(results, f, indent=2)

    print(f"[done] wrote {out_json}")


if __name__ == "__main__":
    main()
