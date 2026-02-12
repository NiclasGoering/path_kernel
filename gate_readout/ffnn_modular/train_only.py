#!/usr/bin/env python3
import argparse
import os
import time

import torch
import torch.nn.functional as F

from gate_readout.ffnn_modular.analysis_core import eval_model_acc
from gate_readout.ffnn_modular.common import _as_long, _autocast_ctx, _parse_amp_dtype, ensure_dir, save_json, set_seed, str2bool, enable_speed_flags
from gate_readout.ffnn_modular.model_data import build_loaders, ffnn_truegates


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data")
    ap.add_argument("--outdir", type=str, default="./runs/ffnn_truegates_train_only")
    ap.add_argument("--dataset", type=str, default="svhn", choices=["svhn", "mnist", "fashionmnist", "cifar10", "cifar100"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=6)

    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--eval_batch_size", type=int, default=1024)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--prefetch_factor", type=int, default=4)

    ap.add_argument("--opt", type=str, default="sgd", choices=["sgd", "adamw"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--lr_schedule", type=str, default="cosine", choices=["none", "cosine"])
    ap.add_argument("--cosine_t_max", type=int, default=0)
    ap.add_argument("--cosine_eta_min", type=float, default=0.0)

    ap.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--tf32", type=str2bool, default=True)
    ap.add_argument("--no_normalize", action="store_true", default=False)

    ap.add_argument("--save_every", type=int, default=25, help="Save checkpoint every N epochs.")
    ap.add_argument("--eval_every", type=int, default=1, help="Run train/test eval every N epochs.")
    ap.add_argument("--eval_max", type=int, default=0, help="Optional eval cap.")
    return ap


def main():
    args = build_parser().parse_args()
    if args.depth < 0:
        raise ValueError("--depth must be >= 0")
    if args.width <= 0 and args.depth > 0:
        raise ValueError("--width must be > 0 when depth > 0")

    ensure_dir(args.outdir)
    ckpt_dir = os.path.join(args.outdir, "checkpoints")
    ensure_dir(ckpt_dir)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    enable_speed_flags(device, tf32=args.tf32)

    train_loader, train_eval_loader, test_loader, num_classes, num_total_samples = build_loaders(args)
    input_dim = 3 * 32 * 32

    model = ffnn_truegates(input_dim=input_dim, width=args.width, depth=args.depth, num_classes=num_classes).to(device)

    if args.opt.lower() == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    if args.lr_schedule.lower() == "none":
        sched = None
    else:
        t_max = int(args.cosine_t_max) if int(args.cosine_t_max) > 0 else int(args.epochs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, t_max), eta_min=float(args.cosine_eta_min))

    amp = _parse_amp_dtype(args.amp_dtype)
    use_amp = (amp is not None) and (device.type == "cuda")
    scaler_enabled = bool(use_amp and amp == torch.float16)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    history = {
        "config": vars(args),
        "dataset": args.dataset,
        "num_classes": int(num_classes),
        "num_total_samples": int(num_total_samples),
        "model": {"type": "ffnn", "input_dim": input_dim, "width": int(args.width), "depth": int(args.depth)},
        "epochs": [],
    }
    global_step = 0

    # Always save initial model before any training updates.
    init_ckpt = {
        "epoch": 0,
        "global_step": 0,
        "model_state": model.state_dict(),
        "optimizer_state": opt.state_dict(),
        "args": vars(args),
        "num_classes": int(num_classes),
        "input_dim": int(input_dim),
    }
    init_ckpt_path = os.path.join(ckpt_dir, "epoch_0000.pt")
    torch.save(init_ckpt, init_ckpt_path)
    print(f"saved {init_ckpt_path}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_running = 0.0
        n_batches = 0

        for batch_idx, (x, y, _) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = _as_long(y, device)

            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(device, amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            loss_running += float(loss.item())
            n_batches += 1
            global_step += 1

        if sched is not None:
            sched.step()

        record = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "lr": float(opt.param_groups[0]["lr"]),
            "train_loss": float(loss_running / max(1, n_batches)),
            "time_sec": float(time.time() - t0),
        }

        if epoch % max(1, args.eval_every) == 0:
            train_acc = eval_model_acc(model, train_eval_loader, device, max_items=args.eval_max, amp_dtype=args.amp_dtype)
            test_acc = eval_model_acc(model, test_loader, device, max_items=args.eval_max, amp_dtype=args.amp_dtype)
            record["train_acc"] = float(train_acc)
            record["test_acc"] = float(test_acc)
            print(f"[ep {epoch:04d}] lr={record['lr']:.6g} loss={record['train_loss']:.4f} train={train_acc*100:.2f}% test={test_acc*100:.2f}%")
        else:
            print(f"[ep {epoch:04d}] lr={record['lr']:.6g} loss={record['train_loss']:.4f}")

        history["epochs"].append(record)
        save_json(history, os.path.join(args.outdir, "train_history.json"))

        must_save_early = (1 <= epoch <= 5)
        must_save_interval = (epoch % max(1, args.save_every) == 0)
        must_save_final = (epoch == args.epochs)
        if must_save_early or must_save_interval or must_save_final:
            ckpt = {
                "epoch": int(epoch),
                "global_step": int(global_step),
                "model_state": model.state_dict(),
                "optimizer_state": opt.state_dict(),
                "args": vars(args),
                "num_classes": int(num_classes),
                "input_dim": int(input_dim),
            }
            ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pt")
            torch.save(ckpt, ckpt_path)
            print(f"saved {ckpt_path}")

    print(f"Done. Train outputs in {args.outdir}")


if __name__ == "__main__":
    main()
