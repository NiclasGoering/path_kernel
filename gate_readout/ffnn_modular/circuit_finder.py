import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@torch.no_grad()
def _fit_ridge(
    X: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    ridge_lambda: float,
    accum_dtype: str = "fp32",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if X.dim() != 2:
        X = X.view(X.size(0), -1)
    A_dtype = torch.float64 if str(accum_dtype).lower() == "fp64" else torch.float32
    Xd = X.to(dtype=A_dtype)
    C = int(num_classes)
    D = int(Xd.size(1))

    Xaug = torch.cat([Xd, torch.ones((Xd.size(0), 1), device=Xd.device, dtype=A_dtype)], dim=1)
    Y = F.one_hot(y.to(torch.long), num_classes=C).to(A_dtype)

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

    return Waug[:D, :].to(torch.float32).contiguous(), Waug[D, :].to(torch.float32).contiguous()


@torch.no_grad()
def _ridge_acc(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    ridge_lambda: float,
    accum_dtype: str,
) -> Tuple[float, torch.Tensor]:
    W, b = _fit_ridge(X_train, y_train, num_classes=num_classes, ridge_lambda=ridge_lambda, accum_dtype=accum_dtype)
    logits = X_test.to(W.dtype) @ W + b
    pred = logits.argmax(dim=1)
    acc = float((pred == y_test).to(torch.float32).mean().item())
    return acc, W


@torch.no_grad()
def find_min_circuit_backward_refit(
    X_train_full: torch.Tensor,
    y_train_full: torch.Tensor,
    X_test_full: torch.Tensor,
    y_test_full: torch.Tensor,
    *,
    num_classes: int,
    ridge_lambda: float,
    accum_dtype: str,
    target_fraction: float,
    chunk_size: int,
    eval_subsample_train: int,
    eval_subsample_test: int,
    confirm_every: int,
    width: int,
    sites: List[str],
    seed: int = 0,
    cleanup_max_passes: int = 2,
    verbose: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    device = X_train_full.device
    Ntr, D = int(X_train_full.size(0)), int(X_train_full.size(1))
    Nte = int(X_test_full.size(0))

    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    full_test_acc, W_full = _ridge_acc(
        X_train_full,
        y_train_full,
        X_test_full,
        y_test_full,
        num_classes=num_classes,
        ridge_lambda=ridge_lambda,
        accum_dtype=accum_dtype,
    )
    target_acc = float(target_fraction) * float(full_test_acc)

    p = X_train_full.to(torch.float32).mean(dim=0)
    scale = torch.sqrt(torch.clamp(p * (1.0 - p), min=1e-12))
    scores = torch.norm(W_full, dim=1) * scale
    order = torch.argsort(scores, descending=False)

    selected = torch.ones((D,), device=device, dtype=torch.bool)

    if eval_subsample_train > 0 and eval_subsample_train < Ntr:
        tr_idx = torch.randperm(Ntr, generator=g)[: int(eval_subsample_train)].to(device=device)
        Xtr_small = X_train_full.index_select(0, tr_idx)
        ytr_small = y_train_full.index_select(0, tr_idx)
    else:
        Xtr_small, ytr_small = X_train_full, y_train_full

    if eval_subsample_test > 0 and eval_subsample_test < Nte:
        te_idx = torch.randperm(Nte, generator=g)[: int(eval_subsample_test)].to(device=device)
        Xte_small = X_test_full.index_select(0, te_idx)
        yte_small = y_test_full.index_select(0, te_idx)
    else:
        Xte_small, yte_small = X_test_full, y_test_full

    def _idx_from_mask(mask: torch.Tensor) -> torch.Tensor:
        return torch.where(mask)[0].to(torch.long)

    def _acc_for_idx(idx: torch.Tensor, use_full: bool) -> float:
        if idx.numel() == 0:
            return 0.0
        if use_full:
            Xtr = X_train_full.index_select(1, idx)
            Xte = X_test_full.index_select(1, idx)
            ytr = y_train_full
            yte = y_test_full
        else:
            Xtr = Xtr_small.index_select(1, idx)
            Xte = Xte_small.index_select(1, idx)
            ytr = ytr_small
            yte = yte_small
        acc, _ = _ridge_acc(Xtr, ytr, Xte, yte, num_classes=num_classes, ridge_lambda=ridge_lambda, accum_dtype=accum_dtype)
        return float(acc)

    def _try_remove(rem_idx: torch.Tensor, use_full: bool) -> Tuple[bool, float]:
        if rem_idx.numel() == 0:
            return False, -1.0
        cand = selected.clone()
        cand[rem_idx] = False
        if int(cand.sum().item()) == 0:
            return False, -1.0
        acc = _acc_for_idx(_idx_from_mask(cand), use_full=use_full)
        if acc >= target_acc:
            selected[rem_idx] = False
            return True, acc
        return False, acc

    removed_since_confirm: List[int] = []
    accepts = 0
    rejects = 0

    if verbose:
        print(f"[circuit] full_test={full_test_acc:.4f}, target={target_acc:.4f}, D={D}")

    order_cpu = order.detach().cpu().tolist()
    csz = max(1, int(chunk_size))

    for s in range(0, D, csz):
        chunk = [j for j in order_cpu[s : s + csz] if bool(selected[j])]
        if not chunk:
            continue
        rem = torch.tensor(chunk, device=device, dtype=torch.long)
        ok, _ = _try_remove(rem, use_full=False)
        if ok:
            accepts += 1
            removed_since_confirm.extend(chunk)
        else:
            rejects += 1
            # zoom in progressively within rejected chunk
            local = chunk[:]
            sub = max(1, len(local) // 2)
            while sub >= 1:
                i = 0
                while i < len(local):
                    cand = [j for j in local[i : i + sub] if bool(selected[j])]
                    if cand:
                        ok_sub, _ = _try_remove(torch.tensor(cand, device=device, dtype=torch.long), use_full=False)
                        if ok_sub:
                            accepts += 1
                            removed_since_confirm.extend(cand)
                    i += sub
                sub //= 2

        if len(removed_since_confirm) >= max(1, int(confirm_every)):
            full_acc_now = _acc_for_idx(_idx_from_mask(selected), use_full=True)
            if full_acc_now < target_acc:
                # rollback and salvage with strict single-feature full checks
                for j in removed_since_confirm:
                    selected[int(j)] = True
                for j in removed_since_confirm:
                    if int(selected.sum().item()) <= 1:
                        break
                    _try_remove(torch.tensor([int(j)], device=device, dtype=torch.long), use_full=True)
            removed_since_confirm = []

    if removed_since_confirm:
        full_acc_now = _acc_for_idx(_idx_from_mask(selected), use_full=True)
        if full_acc_now < target_acc:
            for j in removed_since_confirm:
                selected[int(j)] = True
            for j in removed_since_confirm:
                if int(selected.sum().item()) <= 1:
                    break
                _try_remove(torch.tensor([int(j)], device=device, dtype=torch.long), use_full=True)

    # Final cleanup pass: small-to-single, and end with single 1-optimal checks.
    small_sizes = [max(1, csz // 4), 64, 16, 4, 1]
    small_sizes = sorted(set(small_sizes), reverse=True)
    for _ in range(max(1, int(cleanup_max_passes))):
        changed = False
        curr = [j for j in order_cpu if bool(selected[j])]
        for sz in small_sizes:
            i = 0
            while i < len(curr):
                cand = [j for j in curr[i : i + sz] if bool(selected[j])]
                i += sz
                if not cand:
                    continue
                rem = torch.tensor(cand, device=device, dtype=torch.long)
                # quick filter on subset, then full confirm
                cand_mask = selected.clone()
                cand_mask[rem] = False
                if int(cand_mask.sum().item()) == 0:
                    continue
                acc_small = _acc_for_idx(_idx_from_mask(cand_mask), use_full=False)
                if acc_small < target_acc:
                    continue
                acc_full = _acc_for_idx(_idx_from_mask(cand_mask), use_full=True)
                if acc_full >= target_acc:
                    selected[rem] = False
                    changed = True
        if not changed:
            break

    final_idx = _idx_from_mask(selected)
    final_test_acc = _acc_for_idx(final_idx, use_full=True)

    # If tiny numerical mismatch left us below target, greedily add back important features.
    if final_test_acc < target_acc:
        add_order = list(reversed(order_cpu))
        for j in add_order:
            if bool(selected[j]):
                continue
            selected[j] = True
            idx = _idx_from_mask(selected)
            final_test_acc = _acc_for_idx(idx, use_full=True)
            if final_test_acc >= target_acc:
                break
        final_idx = _idx_from_mask(selected)

    per_layer_counts = [0 for _ in sites]
    if len(per_layer_counts) > 0:
        for idx_i in final_idx.detach().cpu().tolist():
            li = int(idx_i) // int(width)
            if 0 <= li < len(per_layer_counts):
                per_layer_counts[li] += 1

    report = {
        "full_test_acc": float(full_test_acc),
        "target_fraction": float(target_fraction),
        "target_acc": float(target_acc),
        "final_test_acc": float(final_test_acc),
        "num_features_full": int(D),
        "num_features_selected": int(final_idx.numel()),
        "fraction_kept": float(final_idx.numel() / max(1, D)),
        "accepted_removals": int(accepts),
        "rejected_removals": int(rejects),
        "per_layer_counts": per_layer_counts,
        "elapsed_sec": float(time.time() - t0),
        "selected_feature_idx": final_idx.detach().cpu().to(torch.long),
    }

    if verbose:
        print(
            "[circuit] done: selected="
            f"{report['num_features_selected']}/{report['num_features_full']} "
            f"({100.0 * report['fraction_kept']:.2f}%), "
            f"final_test={report['final_test_acc']:.4f}, target={report['target_acc']:.4f}"
        )
        print(f"[circuit] per-layer counts: {per_layer_counts}")

    return report


def save_circuit_artifacts(
    run_dir: str,
    epoch: int,
    feature_mode: str,
    target_fraction: float,
    width: int,
    sites: List[str],
    full_test_acc: float,
    final_test_acc: float,
    selected_idx: torch.Tensor,
) -> Dict[str, str]:
    out_dir = os.path.join(run_dir, "analysis", "circuits")
    os.makedirs(out_dir, exist_ok=True)

    frac_s = f"{float(target_fraction):.2f}"
    base = f"circuit_gates_epoch{int(epoch)}_target{frac_s}"
    json_path = os.path.join(out_dir, base + ".json")
    pt_path = os.path.join(out_dir, base + ".pt")

    idx_cpu = selected_idx.detach().cpu().to(torch.long)
    payload = {
        "run_dir": run_dir,
        "epoch": int(epoch),
        "feature_mode": str(feature_mode),
        "full_test_acc": float(full_test_acc),
        "target_fraction": float(target_fraction),
        "target_acc": float(target_fraction * full_test_acc),
        "final_test_acc": float(final_test_acc),
        "num_features_full": int(len(sites) * int(width)),
        "num_features_selected": int(idx_cpu.numel()),
        "selected_feature_idx": [int(v) for v in idx_cpu.tolist()],
        "mapping": {
            "width": int(width),
            "sites": list(sites),
            "index_to_layer_unit_rule": "layer = idx // width, unit = idx % width",
        },
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    torch.save({"idx": idx_cpu}, pt_path)
    return {"json": json_path, "pt": pt_path}


def load_circuit_idx(path: str, map_location: str = "cpu") -> torch.Tensor:
    obj = torch.load(path, map_location=map_location)
    return obj["idx"].to(torch.long)
