from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.modular_addition import ModularAdditionSpec, ModularAdditionDataset, make_splits
from src.data.mnist import MNISTSpec, MNISTDataset, make_mnist_splits
from src.models.mlp import MLPConfig, ReLUMLP
from src.utils.config import apply_overrides, load_json, save_json
from src.utils.device import get_device
from src.utils.logging import CSVLogger
from src.utils.seed import seed_all


class FrozenGateWrapper(nn.Module):
    """ReLU MLP wrapper that uses gates from a frozen checkpoint model."""

    def __init__(self, weight_model: ReLUMLP, gate_model: ReLUMLP) -> None:
        super().__init__()
        self.weight_model = weight_model
        self.gate_model = gate_model
        self.cfg = weight_model.cfg
        self.hidden = weight_model.hidden
        self.bn = weight_model.bn
        self.out = weight_model.out
        for p in self.gate_model.parameters():
            p.requires_grad = False
        self.gate_model.eval()

    def train(self, mode: bool = True) -> "FrozenGateWrapper":
        self.weight_model.train(mode)
        self.gate_model.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_w = x
        h_g = x
        for i, lin in enumerate(self.weight_model.hidden):
            pre_w = lin(h_w)
            if self.weight_model.bn is not None:
                pre_w = self.weight_model.bn[i](pre_w)
            pre_g = self.gate_model.hidden[i](h_g)
            if self.gate_model.bn is not None:
                pre_g = self.gate_model.bn[i](pre_g)
            g = (pre_g > 0).to(dtype=pre_w.dtype)
            h_w = pre_w * g
            h_g = F.relu(pre_g)
        logits = self.weight_model.out(h_w) * float(self.weight_model.cfg.alpha)
        return logits


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return float((preds == y).float().mean().item())


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: str = "cross_entropy",
    num_classes: int = 10,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        if loss_fn == "mse":
            y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=logits.dtype)
            loss = F.mse_loss(logits, y_onehot)
        else:
            loss = F.cross_entropy(logits, y)
        bs = x.shape[0]
        total_loss += loss.item() * bs
        total_acc += _accuracy(logits, y) * bs
        n += bs
    return {"loss": total_loss / max(1, n), "acc": total_acc / max(1, n)}


def _load_checkpoint_state(path: Path, device: torch.device) -> Tuple[Dict[str, torch.Tensor], Optional[int]]:
    payload = torch.load(path, map_location=device)
    if isinstance(payload, dict) and "model_state" in payload:
        state = payload["model_state"]
        epoch = payload.get("epoch", None)
    else:
        state = payload
        epoch = None
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    return state, epoch


def _read_epoch_file(path: Path) -> Optional[int]:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    return int(text)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to JSON config.")
    p.add_argument("--checkpoint", action="append", default=[], help="Checkpoint path. Can repeat.")
    p.add_argument("--epoch-path", action="append", default=[], help="Epoch text file path. Optional, can repeat.")
    p.add_argument("--set", action="append", default=[], help="Override like key=value (dot paths). Can repeat.")
    args = p.parse_args()

    if not args.checkpoint:
        raise ValueError("At least one --checkpoint must be provided.")
    if args.epoch_path and (len(args.epoch_path) != len(args.checkpoint)):
        raise ValueError("--epoch-path count must match --checkpoint count when provided.")

    overrides: List[Tuple[str, str]] = []
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        k, v = item.split("=", 1)
        overrides.append((k.strip(), v.strip()))

    cfg = load_json(args.config)
    cfg = apply_overrides(cfg, overrides)

    exp = cfg.get("experiment", {})
    exp_name = exp.get("name", "modadd_mlp")
    runs_dir = Path(exp.get("runs_dir", "runs"))

    seed = int(cfg.get("seed", 0))
    seed_all(seed, deterministic=bool(cfg.get("deterministic", False)))

    device = get_device(cfg.get("training", {}).get("device", "cuda"))

    dtype_str = str(cfg.get("training", {}).get("dtype", "float32")).lower()
    if dtype_str == "float64":
        torch.set_default_dtype(torch.float64)
        dtype = torch.float64
    else:
        torch.set_float32_matmul_precision("high")
        dtype = torch.float32

    tr_cfg = cfg.get("training", {})
    loss_fn = str(tr_cfg.get("loss_fn", "cross_entropy")).lower()
    if loss_fn not in ["cross_entropy", "mse"]:
        raise ValueError(f"loss_fn must be 'cross_entropy' or 'mse', got: {loss_fn}")

    # Data
    data_cfg = cfg.get("data", {})
    dataset_type = str(data_cfg.get("type", "modular_addition")).lower()
    if dataset_type == "mnist":
        spec = MNISTSpec(
            train_size=int(data_cfg.get("train_size", 1000)),
            split_seed=int(data_cfg.get("split_seed", seed)),
            root=str(data_cfg.get("root", "./data")),
            download=bool(data_cfg.get("download", True)),
        )
        train_idx, test_idx = make_mnist_splits(spec)
        train_ds = MNISTDataset(train_idx, train=True, root=spec.root, download=spec.download)
        test_ds = MNISTDataset(test_idx, train=False, root=spec.root, download=spec.download)
        num_classes = 10
    else:
        spec = ModularAdditionSpec(
            p=int(data_cfg.get("p", 97)),
            train_fraction=float(data_cfg.get("train_fraction", 0.2)),
            split_seed=int(data_cfg.get("split_seed", seed)),
        )
        train_idx, test_idx = make_splits(spec)
        train_ds = ModularAdditionDataset(spec.p, train_idx)
        test_ds = ModularAdditionDataset(spec.p, test_idx)
        num_classes = spec.p

    print("Pre-loading datasets to GPU...")
    train_x = torch.stack([train_ds[i][0] for i in range(len(train_ds))]).to(device).to(dtype)
    train_y = torch.tensor([train_ds[i][1] for i in range(len(train_ds))]).to(device)
    test_x = torch.stack([test_ds[i][0] for i in range(len(test_ds))]).to(device).to(dtype)
    test_y = torch.tensor([test_ds[i][1] for i in range(len(test_ds))]).to(device)
    print(f"Pre-loaded {len(train_x)} train samples and {len(test_x)} test samples to {device}")

    train_eval_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("training", {}).get("eval_batch_size", 512)),
        shuffle=False,
        drop_last=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg.get("training", {}).get("eval_batch_size", 512)),
        shuffle=False,
        drop_last=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    model_cfg = cfg.get("model", {})
    model_type = str(model_cfg.get("type", "relu_mlp")).lower()
    if model_type != "relu_mlp":
        raise ValueError("retrain.py currently supports model.type = relu_mlp only.")

    mlp_cfg = MLPConfig(
        d_in=train_ds.d_in,
        d_out=num_classes,
        width=int(model_cfg.get("width", 256)),
        depth=int(model_cfg.get("depth", 3)),
        bias=bool(model_cfg.get("bias", True)),
        init_scale=float(model_cfg.get("init_scale", 1.0)),
        init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
        alpha=float(model_cfg.get("alpha", 1.0)),
        use_bn=bool(model_cfg.get("use_bn", False)),
    )

    epochs = int(tr_cfg.get("epochs", 200))
    lr = float(tr_cfg.get("lr", 1e-3))
    weight_decay = float(tr_cfg.get("weight_decay", 1e-4))
    opt_name = str(tr_cfg.get("optimizer", "adamw")).lower()
    use_amp = bool(tr_cfg.get("amp", True)) and (device.type == "cuda") and (dtype == torch.float32)
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))
    batch_size = int(tr_cfg.get("batch_size", 256))

    for idx, ckpt_str in enumerate(args.checkpoint):
        ckpt_path = Path(ckpt_str)
        epoch_path = Path(args.epoch_path[idx]) if args.epoch_path else None
        if epoch_path is None:
            epoch_path = ckpt_path.with_suffix(ckpt_path.suffix + ".epoch.txt")

        state, epoch_from_payload = _load_checkpoint_state(ckpt_path, device)
        epoch_from_text = _read_epoch_file(epoch_path)
        start_epoch = epoch_from_text if epoch_from_text is not None else epoch_from_payload
        if start_epoch is None:
            raise ValueError(f"Could not determine start epoch for {ckpt_path}")
        if start_epoch >= epochs:
            print(f"Skipping {ckpt_path}: start_epoch={start_epoch} >= total_epochs={epochs}")
            continue

        base_model = ReLUMLP(mlp_cfg).to(device).to(dtype=dtype)
        base_model.load_state_dict(state)
        weight_model = base_model
        gate_model = copy.deepcopy(base_model)
        model = FrozenGateWrapper(weight_model, gate_model).to(device).to(dtype=dtype)

        params = [p for p in model.parameters() if p.requires_grad]
        if opt_name == "adamw":
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        elif opt_name == "sgd":
            momentum = float(tr_cfg.get("momentum", 0.9))
            opt = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

        ts = time.strftime("%Y%m%d_%H%M%S")
        run_id = f"retrain_{ckpt_path.stem}_from{start_epoch}_to{epochs}_{ts}"
        run_dir = runs_dir / exp_name / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        cfg_resolved = dict(cfg)
        cfg_resolved["resolved"] = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "device": str(device),
            "train_size": len(train_ds),
            "test_size": len(test_ds),
            "d_in": train_ds.d_in,
            "d_out": num_classes,
            "dataset_type": dataset_type,
            "loss_fn": loss_fn,
            "dtype": dtype_str,
            "checkpoint": str(ckpt_path),
            "checkpoint_epoch": int(start_epoch),
        }
        save_json(cfg_resolved, run_dir / "config.resolved.json")

        fields = ["epoch", "train_loss", "train_acc", "train_error", "test_loss", "test_acc", "test_error"]
        logger = CSVLogger(run_dir / "metrics.csv", fieldnames=fields)

        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        for epoch in range(start_epoch + 1, epochs + 1):
            model.train()
            perm = torch.randperm(len(train_x), device=device)
            train_x_shuffled = train_x[perm]
            train_y_shuffled = train_y[perm]
            num_batches = (len(train_x_shuffled) + batch_size - 1) // batch_size
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(train_x_shuffled))
                x = train_x_shuffled[start_idx:end_idx]
                y = train_y_shuffled[start_idx:end_idx]
                opt.zero_grad(set_to_none=True)
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        logits = model(x)
                        if loss_fn == "mse":
                            y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=dtype)
                            loss = F.mse_loss(logits, y_onehot)
                        else:
                            loss = F.cross_entropy(logits, y)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(opt)
                    scaler.update()
                else:
                    logits = model(x)
                    if loss_fn == "mse":
                        y_onehot = F.one_hot(y, num_classes=num_classes).to(dtype=dtype)
                        loss = F.mse_loss(logits, y_onehot)
                    else:
                        loss = F.cross_entropy(logits, y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    opt.step()

            train_stats = evaluate(model, train_eval_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            test_stats = evaluate(model, test_loader, device, loss_fn=loss_fn, num_classes=num_classes)
            row = {
                "epoch": float(epoch),
                "train_loss": float(train_stats["loss"]),
                "train_acc": float(train_stats["acc"]),
                "train_error": float(1.0 - train_stats["acc"]),
                "test_loss": float(test_stats["loss"]),
                "test_acc": float(test_stats["acc"]),
                "test_error": float(1.0 - test_stats["acc"]),
            }
            logger.log(row)

            if epoch == start_epoch + 1 or epoch % max(1, (epochs - start_epoch) // 10) == 0 or epoch == epochs:
                print(
                    f"[{run_id}] epoch={epoch:4d} "
                    f"train_acc={train_stats['acc']:.3f} test_acc={test_stats['acc']:.3f}"
                )

        logger.close()
        print(f"Saved retrain run to: {run_dir}")


if __name__ == "__main__":
    main()
