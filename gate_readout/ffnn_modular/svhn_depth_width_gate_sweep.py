#!/usr/bin/env python3
import argparse
import concurrent.futures as cf
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Allow running this file directly: `python gate_readout/ffnn_modular/svhn_depth_width_gate_sweep.py`
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from gate_readout.ffnn_modular.analysis_core import RidgeProbeResult, TrueGateHookExtractor, run_probe
from gate_readout.ffnn_modular.common import _as_long, _autocast_ctx, _parse_amp_dtype, ensure_dir, save_json, set_seed, str2bool, enable_speed_flags
from gate_readout.ffnn_modular.model_data import IndexedDataset, default_gate_sites_all, ffnn_truegates, get_dataset


def _parse_int_csv(s: str) -> List[int]:
    out: List[int] = []
    for tok in str(s).split(","):
        t = tok.strip()
        if t:
            out.append(int(t))
    if not out:
        raise ValueError(f"No ints parsed from: {s}")
    return sorted(set(out))


def _discover_gpu_ids(explicit: str) -> List[int]:
    if explicit.strip():
        ids = [int(x.strip()) for x in explicit.split(",") if x.strip()]
        if not ids:
            raise ValueError("--gpu_ids provided but empty")
        return ids
    n = torch.cuda.device_count()
    return list(range(n))


def _build_svhn_indexed_datasets_local(root: str, no_normalize: bool, download: bool) -> Tuple[IndexedDataset, IndexedDataset, int]:
    normalize = not bool(no_normalize)
    train_base, num_classes = get_dataset("svhn", root=root, train=True, download=bool(download), normalize=normalize)
    test_base, _ = get_dataset("svhn", root=root, train=False, download=bool(download), normalize=normalize)
    train_ds = IndexedDataset(train_base, offset=0)
    test_ds = IndexedDataset(test_base, offset=len(train_ds))
    return train_ds, test_ds, int(num_classes)


def _build_loaders(
    train_ds: IndexedDataset,
    test_ds: IndexedDataset,
    batch_size: int,
    eval_batch_size: int,
    num_workers: int,
    prefetch_factor: int,
    pin_memory: bool,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
        drop_last=False,
    )
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
        drop_last=False,
    )
    return train_loader, train_eval_loader, test_loader


@torch.no_grad()
def _eval_acc(model: torch.nn.Module, loader: DataLoader, device: torch.device, amp_dtype: str, max_items: int = 0) -> float:
    model.eval()
    amp = _parse_amp_dtype(amp_dtype)
    correct = 0
    total = 0
    for x, y, _ in loader:
        if max_items > 0 and total >= max_items:
            break
        x = x.to(device, non_blocking=True)
        y = _as_long(y, device)
        with _autocast_ctx(device, amp):
            logits = model(x)
        pred = logits.argmax(dim=1)
        if max_items > 0:
            rem = int(max_items - total)
            if rem < y.numel():
                pred = pred[:rem]
                y = y[:rem]
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    return float(correct / max(1, total))


def _scale_linear_weights_variance(model: torch.nn.Module, variance_scale: float):
    if variance_scale <= 0:
        raise ValueError("variance_scale must be > 0")
    if abs(variance_scale - 1.0) < 1e-12:
        return
    mul = math.sqrt(float(variance_scale))
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.mul_(mul)


def _init_optimizer_scheduler(model: torch.nn.Module, args) -> Tuple[torch.optim.Optimizer, Optional[torch.optim.lr_scheduler._LRScheduler]]:
    if args.opt == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    elif args.opt == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    else:
        raise ValueError(f"Unknown optimizer: {args.opt}")

    sched = None
    if args.lr_schedule == "cosine":
        t_max = int(args.cosine_t_max) if int(args.cosine_t_max) > 0 else int(args.epochs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, t_max), eta_min=float(args.cosine_eta_min))
    return opt, sched


def _run_probe_subset(
    model: torch.nn.Module,
    gate_extractor: TrueGateHookExtractor,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    args,
    site_subset: Optional[List[str]],
) -> RidgeProbeResult:
    prev_sites = list(gate_extractor.sites)
    try:
        if site_subset is not None:
            gate_extractor.sites = list(site_subset)
        return run_probe(
            model=model,
            train_loader=train_eval_loader,
            test_loader=test_loader,
            num_classes=num_classes,
            device=device,
            feature_mode="gates_cont_full",
            ridge_lambda=args.ridge_lambda,
            probe_train_max=args.probe_train_max,
            probe_test_max=args.probe_test_max,
            amp_dtype=args.amp_dtype,
            accum_dtype=args.accum_dtype,
            gate_extractor=gate_extractor,
            gate_mode="relu",
            tau=0.0,
            topk=16,
            projectors=None,
            scramble_enabled=False,
            scramble_epoch=0,
            scramble_global_step=0,
            scramble_tag="sweep",
            causal_scramble=False,
            causal_hooks=None,
            gate_perm_hooks=None,
            gate_perm_enabled=False,
        )
    finally:
        gate_extractor.sites = prev_sites


def _train_and_probe_one(
    gpu_id: int,
    init_tag: str,
    variance_scale: float,
    depth: int,
    width: int,
    args_dict: Dict[str, Any],
) -> Tuple[str, int, int, Dict[str, Any]]:
    args = SimpleNamespace(**args_dict)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script")
    if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
        raise RuntimeError(f"GPU id {gpu_id} out of range, cuda_count={torch.cuda.device_count()}")

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    set_seed(int(args.seed + 1000000 * (0 if init_tag == "standard" else 1) + 10000 * depth + width))
    enable_speed_flags(device, tf32=bool(args.tf32))

    # Ensure datasets are already downloaded by main process.
    train_ds, test_ds, num_classes = _build_svhn_indexed_datasets_local(args.root, args.no_normalize, download=False)
    train_loader, train_eval_loader, test_loader = _build_loaders(
        train_ds=train_ds,
        test_ds=test_ds,
        batch_size=int(args.batch_size),
        eval_batch_size=int(args.eval_batch_size),
        num_workers=int(args.num_workers),
        prefetch_factor=int(args.prefetch_factor),
        pin_memory=True,
    )

    model = ffnn_truegates(input_dim=3 * 32 * 32, width=int(width), depth=int(depth), num_classes=int(num_classes)).to(device)
    _scale_linear_weights_variance(model, variance_scale=float(variance_scale))

    opt, sched = _init_optimizer_scheduler(model, args)

    amp = _parse_amp_dtype(args.amp_dtype)
    use_amp = (amp is not None) and (device.type == "cuda")
    scaler_enabled = bool(use_amp and amp == torch.float16)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    use_early_stop = float(args.early_stop_train_acc_pct) <= 100.0
    threshold_acc = float(args.early_stop_train_acc_pct) / 100.0
    stop_reason = "max_epochs"
    stop_epoch = int(args.epochs)

    t_train = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        ep_loss = 0.0
        ep_batches = 0

        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = _as_long(y, device)

            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(device, amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if float(args.grad_clip_norm) > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip_norm))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if float(args.grad_clip_norm) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip_norm))
                opt.step()

            ep_loss += float(loss.item())
            ep_batches += 1

        if sched is not None:
            sched.step()

        tr_acc = None
        if use_early_stop and (epoch % max(1, int(args.early_stop_eval_every)) == 0 or epoch == int(args.epochs)):
            tr_acc = _eval_acc(model, train_eval_loader, device, args.amp_dtype, max_items=int(args.early_stop_eval_max_items))
            if tr_acc >= threshold_acc:
                stop_reason = f"train_acc_ge_{float(args.early_stop_train_acc_pct):g}_pct"
                stop_epoch = int(epoch)
                print(
                    f"[gpu {gpu_id}][d{depth} w{width} {init_tag}] "
                    f"epoch={epoch}/{args.epochs} loss={ep_loss/max(1,ep_batches):.4f} "
                    f"train_acc={tr_acc*100:.2f}% elapsed={time.time()-t_train:.1f}s (early stop)"
                )
                break

        if epoch == 1 or epoch % max(1, int(args.log_every_epochs)) == 0 or epoch == int(args.epochs):
            msg = (
                f"[gpu {gpu_id}][d{depth} w{width} {init_tag}] "
                f"epoch={epoch}/{args.epochs} loss={ep_loss/max(1,ep_batches):.4f} elapsed={time.time()-t_train:.1f}s"
            )
            if tr_acc is not None:
                msg += f" train_acc={tr_acc*100:.2f}%"
            print(msg)

    final_train_acc = _eval_acc(model, train_eval_loader, device, args.amp_dtype, max_items=int(args.final_eval_train_max_items))
    final_test_acc = _eval_acc(model, test_loader, device, args.amp_dtype, max_items=int(args.final_eval_test_max_items))

    sites = default_gate_sites_all(depth)
    gate_extractor = TrueGateHookExtractor(
        model=model,
        sites=sites,
        mag_scramble_mode="off",
        mag_scramble_draw_mode="permute_batch_pool",
        mag_scramble_seed=int(args.seed),
        mag_stat="mean",
        debug_check=False,
        scramble_sites=sites,
    )
    print(f"[gpu {gpu_id}][d{depth} w{width} {init_tag}] probe start")
    try:
        whole_probe = _run_probe_subset(
            model=model,
            gate_extractor=gate_extractor,
            train_eval_loader=train_eval_loader,
            test_loader=test_loader,
            num_classes=num_classes,
            device=device,
            args=args,
            site_subset=None,
        )

        per_layer: Dict[str, Dict[str, Any]] = {}
        for i, site in enumerate(sites, start=1):
            if i == 1 or i % max(1, int(args.log_every_layers)) == 0 or i == len(sites):
                print(f"[gpu {gpu_id}][d{depth} w{width} {init_tag}] probe layer {i}/{len(sites)}")
            pr = _run_probe_subset(
                model=model,
                gate_extractor=gate_extractor,
                train_eval_loader=train_eval_loader,
                test_loader=test_loader,
                num_classes=num_classes,
                device=device,
                args=args,
                site_subset=[site],
            )
            per_layer[f"layer_{i}"] = {
                "site": str(site),
                "train_acc": float(pr.train_acc),
                "test_acc": float(pr.test_acc),
                "train_error": float(1.0 - pr.train_acc),
                "test_error": float(1.0 - pr.test_acc),
                "W_shape": list(pr.W_shape),
            }
    finally:
        gate_extractor.close()

    result = {
        "depth": int(depth),
        "width": int(width),
        "init": {
            "tag": str(init_tag),
            "variance_scale": float(variance_scale),
            "weight_std_scale": float(math.sqrt(float(variance_scale))),
        },
        "training": {
            "epochs_trained": int(stop_epoch),
            "stop_reason": str(stop_reason),
            "device": str(device),
            "gpu_id": int(gpu_id),
        },
        "nn": {
            "train_acc": float(final_train_acc),
            "test_acc": float(final_test_acc),
            "train_error": float(1.0 - final_train_acc),
            "test_error": float(1.0 - final_test_acc),
        },
        "gate_readout": {
            "whole": {
                "feature_mode": "gates_cont_full",
                "train_acc": float(whole_probe.train_acc),
                "test_acc": float(whole_probe.test_acc),
                "train_error": float(1.0 - whole_probe.train_acc),
                "test_error": float(1.0 - whole_probe.test_acc),
                "W_shape": list(whole_probe.W_shape),
            },
            "per_layer": per_layer,
        },
    }
    return str(init_tag), int(depth), int(width), result


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SVHN FFNN sweep with independent per-GPU jobs (no DataParallel/DDP).")
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--out_json", type=str, default="./runs/svhn_depth_width_gate_sweep/results.json")
    ap.add_argument("--resume", type=str2bool, default=True)

    ap.add_argument("--depths", type=str, default="1,2,3,4,5,6")
    ap.add_argument("--widths", type=str, default="4,8,16,32,64,128,256,512,1024,2048")

    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--early_stop_train_acc_pct", type=float, default=100.0)
    ap.add_argument("--early_stop_eval_every", type=int, default=5)
    ap.add_argument("--early_stop_eval_max_items", type=int, default=10000)

    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=1024)
    ap.add_argument("--num_workers", type=int, default=1)
    ap.add_argument("--prefetch_factor", type=int, default=2)

    ap.add_argument("--gpu_ids", type=str, default="", help="Comma list of physical GPU ids. Default: all visible GPUs.")
    ap.add_argument("--gpu_parallel_jobs", type=int, default=4, help="Number of simultaneous GPU jobs.")

    ap.add_argument("--opt", type=str, default="adamw", choices=["sgd", "adamw"])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--lr_schedule", type=str, default="cosine", choices=["none", "cosine"])
    ap.add_argument("--cosine_t_max", type=int, default=0)
    ap.add_argument("--cosine_eta_min", type=float, default=0.0)
    ap.add_argument("--grad_clip_norm", type=float, default=1.0)

    ap.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--tf32", type=str2bool, default=True)
    ap.add_argument("--no_normalize", action="store_true", default=False)

    ap.add_argument("--ridge_lambda", type=float, default=1e-2)
    ap.add_argument("--probe_train_max", type=int, default=0)
    ap.add_argument("--probe_test_max", type=int, default=0)
    ap.add_argument("--accum_dtype", type=str, default="fp32", choices=["fp32", "fp64"])

    ap.add_argument("--final_eval_train_max_items", type=int, default=0)
    ap.add_argument("--final_eval_test_max_items", type=int, default=0)
    ap.add_argument("--log_every_epochs", type=int, default=5)
    ap.add_argument("--log_every_layers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main():
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. This script runs only on GPUs.")

    gpu_ids = _discover_gpu_ids(args.gpu_ids)
    if len(gpu_ids) == 0:
        raise RuntimeError("No GPUs discovered")
    parallel_jobs = max(1, min(int(args.gpu_parallel_jobs), len(gpu_ids)))

    ensure_dir(os.path.dirname(args.out_json) or ".")
    print(f"[sweep] GPU ids={gpu_ids} parallel_jobs={parallel_jobs}")

    # Download once in parent process.
    _ = _build_svhn_indexed_datasets_local(args.root, args.no_normalize, download=True)

    depths = _parse_int_csv(args.depths)
    widths = _parse_int_csv(args.widths)
    init_settings = [("standard", 1.0), ("var0p1", 0.1)]

    results_obj: Dict[str, Any] = {
        "meta": {
            "dataset": "svhn",
            "created_unix": time.time(),
            "args": vars(args),
            "gpu_ids": gpu_ids,
            "gpu_parallel_jobs": int(parallel_jobs),
            "depths": depths,
            "widths": widths,
            "init_settings": [{"tag": t, "variance_scale": v, "weight_std_scale": math.sqrt(v)} for t, v in init_settings],
        },
        "results": {"standard": {}, "var0p1": {}},
    }

    if args.resume and os.path.exists(args.out_json):
        try:
            import json

            with open(args.out_json, "r") as f:
                prev = json.load(f)
            if isinstance(prev, dict) and "results" in prev:
                results_obj = prev
                print(f"[sweep] resume from {args.out_json}")
        except Exception as e:
            print(f"[sweep] warning: cannot read existing json ({e})")

    jobs: List[Tuple[str, float, int, int]] = []
    for init_tag, var_scale in init_settings:
        for d in depths:
            for w in widths:
                key = f"d{d}_w{w}"
                if args.resume and key in results_obj.get("results", {}).get(init_tag, {}):
                    print(f"[sweep] skip existing {init_tag}/{key}")
                    continue
                jobs.append((init_tag, var_scale, d, w))

    if len(jobs) == 0:
        print("[sweep] nothing to do")
        return

    args_dict = dict(vars(args))

    # Round-robin GPU assignment to keep each GPU busy with its own job queue.
    scheduled: List[Tuple[int, str, float, int, int]] = []
    for i, job in enumerate(jobs):
        gpu_id = int(gpu_ids[i % parallel_jobs])
        scheduled.append((gpu_id, job[0], job[1], job[2], job[3]))

    print(f"[sweep] total pending jobs={len(scheduled)}")
    t_all = time.time()

    with cf.ProcessPoolExecutor(max_workers=parallel_jobs, mp_context=mp.get_context("spawn")) as ex:
        futs = {}
        for gpu_id, init_tag, var_scale, d, w in scheduled:
            key = f"d{d}_w{w}"
            print(f"[sweep] submit {init_tag}/{key} -> gpu {gpu_id}")
            t0 = time.time()
            fut = ex.submit(_train_and_probe_one, gpu_id, init_tag, var_scale, d, w, args_dict)
            futs[fut] = (init_tag, d, w, t0)

        for fut in cf.as_completed(futs):
            init_tag, d, w, t0 = futs[fut]
            key = f"d{d}_w{w}"
            r_init, r_d, r_w, result = fut.result()
            if (r_init, r_d, r_w) != (init_tag, d, w):
                raise RuntimeError("worker returned mismatched job result")
            result["wall_time_sec"] = float(time.time() - t0)
            results_obj.setdefault("results", {}).setdefault(init_tag, {})[key] = result
            save_json(results_obj, args.out_json)
            print(
                f"[sweep] done {init_tag}/{key} in {result['wall_time_sec']:.1f}s | "
                f"nn_test_err={result['nn']['test_error']:.4f} "
                f"gate_whole_test_err={result['gate_readout']['whole']['test_error']:.4f}"
            )

    print(f"[sweep] complete in {time.time() - t_all:.1f}s -> {args.out_json}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[fatal]")
        print(traceback.format_exc())
        raise
