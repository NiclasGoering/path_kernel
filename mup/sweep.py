"""
Multi-GPU sweep launcher for μP experiments.

Runs a grid over parameters specified in a sweep config file.

Usage:
    python -m mup.sweep --config mup/configs/sweep.json
    python -m mup.sweep --config mup/configs/sweep.json --dry-run
    python -m mup.sweep --config mup/configs/sweep.json --sequential
"""
from __future__ import annotations

import argparse
import subprocess
import os
import time
import itertools
from pathlib import Path
from typing import List, Tuple, Dict, Any
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json


@dataclass
class SweepConfig:
    """Configuration for a single sweep run."""
    param_mode: str  # "std" or "mup"
    width: int
    lr: float
    weight_decay: float
    seed: int
    gpu_id: int
    epochs: int = 250
    base_width: int = 256
    depth: int = 6
    batch_size: int = 256
    eval_batch_size: int = 512
    cosine_schedule: bool = True
    use_bn: bool = False
    num_workers: int = 4
    data_root: str = "./data"
    runs_dir: str = "runs"
    exp_name: str = "mup_fashionmnist"
    metrics_every: int = 1
    probe_train: int = 1024
    probe_test: int = 1024
    probe_seed: int = 12345
    label_encoding: bool = False  # Shortcut learning: true=rich (with shortcut), false=lazy (no shortcut)


def load_sweep_config(config_path: str) -> Dict[str, Any]:
    """Load sweep configuration from JSON file."""
    with open(config_path) as f:
        return json.load(f)


def build_command(cfg: SweepConfig) -> List[str]:
    """Build training command with all parameters."""
    import sys
    import torch
    python_exe = sys.executable  # Use the same Python that's running this script
    
    # Always use cuda:0 because run_single_config sets CUDA_VISIBLE_DEVICES
    # to a single GPU, which remaps that GPU to index 0
    if torch.cuda.is_available():
        device_str = "cuda:0"
    else:
        device_str = "cuda"  # get_device() will fall back to CPU
    
    # Build run tag with label_encoding indicator
    tag_suffix = "_rich" if cfg.label_encoding else "_lazy"
    run_tag = f"{cfg.param_mode}_w{cfg.width}_lr{cfg.lr}_wd{cfg.weight_decay}{tag_suffix}"
    
    cmd = [
        python_exe, "-m", "mup.train_mup",
        "--config", f"mup/configs/{cfg.param_mode}_base.json",
        "--set", f"seed={cfg.seed}",
        "--set", f"model.width={cfg.width}",
        "--set", f"model.param_mode={cfg.param_mode}",
        "--set", f"model.base_width={cfg.base_width}",
        "--set", f"model.depth={cfg.depth}",
        "--set", f"model.use_bn={str(cfg.use_bn).lower()}",
        "--set", f"training.lr={cfg.lr}",
        "--set", f"training.weight_decay={cfg.weight_decay}",
        "--set", f"training.epochs={cfg.epochs}",
        "--set", f"training.batch_size={cfg.batch_size}",
        "--set", f"training.eval_batch_size={cfg.eval_batch_size}",
        "--set", f"training.cosine_schedule={str(cfg.cosine_schedule).lower()}",
        "--set", f"training.num_workers={cfg.num_workers}",
        "--set", f"training.device={device_str}",
        "--set", f"data.root={cfg.data_root}",
        "--set", f"data.label_encoding={str(cfg.label_encoding).lower()}",
        "--set", f"experiment.name={cfg.exp_name}",
        "--set", f"experiment.runs_dir={cfg.runs_dir}",
        "--set", f"experiment.tag={run_tag}",
        "--set", f"metrics.every_epochs={cfg.metrics_every}",
        "--set", f"metrics.probe.train={cfg.probe_train}",
        "--set", f"metrics.probe.test={cfg.probe_test}",
        "--set", f"metrics.probe.seed={cfg.probe_seed}",
    ]
    
    return cmd


def run_single_config(cfg: SweepConfig) -> Tuple[SweepConfig, bool, str]:
    """Run a single training configuration."""
    cmd = build_command(cfg)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            cwd=str(Path(__file__).parent.parent),  # Run from project root
        )
        success = result.returncode == 0
        # Combine stdout and stderr for better error reporting
        if success:
            output = result.stdout
        else:
            output = f"STDERR:\n{result.stderr}\n\nSTDOUT:\n{result.stdout}"
        return cfg, success, output
    except Exception as e:
        return cfg, False, str(e)


def generate_sweep_configs(sweep_cfg: Dict[str, Any]) -> List[SweepConfig]:
    """Generate all sweep configurations from config dict."""
    
    # Extract sweep parameters (lists)
    sweep_params = sweep_cfg.get("sweep", {})
    param_modes = sweep_params.get("param_mode", ["std", "mup"])
    widths = sweep_params.get("width", [256])
    lrs = sweep_params.get("lr", [0.1])
    weight_decays = sweep_params.get("weight_decay", [0.0005])
    seeds = sweep_params.get("seed", [0])
    label_encodings = sweep_params.get("label_encoding", [False])  # Shortcut learning
    
    # Extract fixed parameters
    fixed = sweep_cfg.get("fixed", {})
    depth = fixed.get("depth", 6)
    base_width = fixed.get("base_width", 256)
    epochs = fixed.get("epochs", 250)
    batch_size = fixed.get("batch_size", 256)
    eval_batch_size = fixed.get("eval_batch_size", 512)
    cosine_schedule = fixed.get("cosine_schedule", True)
    use_bn = fixed.get("use_bn", False)
    num_workers = fixed.get("num_workers", 4)
    
    # Extract data config
    data_cfg = sweep_cfg.get("data", {})
    data_root = data_cfg.get("root", "./data")
    
    # Extract experiment config
    exp_cfg = sweep_cfg.get("experiment", {})
    exp_name = exp_cfg.get("name", "mup_fashionmnist")
    runs_dir = exp_cfg.get("runs_dir", "runs")
    
    # Extract metrics config
    met_cfg = sweep_cfg.get("metrics", {})
    metrics_every = met_cfg.get("every_epochs", 1)
    probe_cfg = met_cfg.get("probe", {})
    probe_train = probe_cfg.get("train", 1024)
    probe_test = probe_cfg.get("test", 1024)
    probe_seed = probe_cfg.get("seed", 12345)
    
    # Extract GPU resources
    resources = sweep_cfg.get("resources", {})
    gpus = resources.get("gpus", [0])
    
    # Generate all combinations
    configs = []
    all_combos = list(itertools.product(
        param_modes, widths, lrs, weight_decays, seeds, label_encodings
    ))
    
    for i, (mode, width, lr, wd, seed, label_enc) in enumerate(all_combos):
        gpu_id = gpus[i % len(gpus)]
        configs.append(SweepConfig(
            param_mode=mode,
            width=width,
            lr=lr,
            weight_decay=wd,
            seed=seed,
            gpu_id=gpu_id,
            epochs=epochs,
            base_width=base_width,
            depth=depth,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            cosine_schedule=cosine_schedule,
            use_bn=use_bn,
            num_workers=num_workers,
            data_root=data_root,
            runs_dir=runs_dir,
            exp_name=exp_name,
            metrics_every=metrics_every,
            probe_train=probe_train,
            probe_test=probe_test,
            probe_seed=probe_seed,
            label_encoding=label_enc,
        ))
    
    return configs


def run_sweep_parallel(
    configs: List[SweepConfig],
    gpus: List[int],
    max_workers_per_gpu: int = 1,
) -> List[Tuple[SweepConfig, bool, str]]:
    """
    Run sweep in parallel across GPUs.
    
    Each GPU runs max_workers_per_gpu jobs at a time.
    """
    total_workers = len(gpus) * max_workers_per_gpu
    results = []
    
    print(f"Running {len(configs)} configurations on {len(gpus)} GPUs...")
    print(f"Max parallel jobs: {total_workers}")
    
    with ProcessPoolExecutor(max_workers=total_workers) as executor:
        futures = {executor.submit(run_single_config, cfg): cfg for cfg in configs}
        
        for future in as_completed(futures):
            cfg, success, output = future.result()
            status = "✓" if success else "✗"
            mode_str = "rich" if cfg.label_encoding else "lazy"
            print(f"[{status}] {cfg.param_mode} w={cfg.width} lr={cfg.lr} wd={cfg.weight_decay} seed={cfg.seed} {mode_str}")
            if not success:
                print(f"    Error: {output[:1000]}...")
            results.append((cfg, success, output))
    
    return results


def run_sweep_sequential(configs: List[SweepConfig]) -> List[Tuple[SweepConfig, bool, str]]:
    """Run sweep sequentially (for debugging or single GPU)."""
    results = []
    
    for i, cfg in enumerate(configs):
        mode_str = "rich" if cfg.label_encoding else "lazy"
        print(f"[{i+1}/{len(configs)}] Running {cfg.param_mode} w={cfg.width} lr={cfg.lr} wd={cfg.weight_decay} seed={cfg.seed} {mode_str}...")
        cfg_result, success, output = run_single_config(cfg)
        status = "✓" if success else "✗"
        print(f"  [{status}] Complete")
        if not success:
            print(f"    Error: {output[:500]}")
        results.append((cfg_result, success, output))
    
    return results


def save_sweep_summary(
    results: List[Tuple[SweepConfig, bool, str]],
    output_dir: Path,
) -> None:
    """Save sweep summary to JSON."""
    summary = {
        "total": len(results),
        "successful": sum(1 for _, s, _ in results if s),
        "failed": sum(1 for _, s, _ in results if not s),
        "runs": [],
    }
    
    for cfg, success, _ in results:
        summary["runs"].append({
            "param_mode": cfg.param_mode,
            "width": cfg.width,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "seed": cfg.seed,
            "label_encoding": cfg.label_encoding,
            "success": success,
        })
    
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "sweep_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSweep complete: {summary['successful']}/{summary['total']} successful")
    print(f"Summary saved to: {output_dir / 'sweep_summary.json'}")


def main():
    p = argparse.ArgumentParser(description="μP Sweep Launcher")
    
    p.add_argument("--config", type=str, default="mup/configs/sweep.json",
                   help="Path to sweep configuration JSON file")
    p.add_argument("--sequential", action="store_true",
                   help="Run sequentially instead of parallel")
    p.add_argument("--dry-run", action="store_true",
                   help="Print commands without running")
    
    args = p.parse_args()
    
    # Load sweep config
    sweep_cfg = load_sweep_config(args.config)
    
    # Generate all run configs
    configs = generate_sweep_configs(sweep_cfg)
    
    # Extract resources
    resources = sweep_cfg.get("resources", {})
    gpus = resources.get("gpus", [0])
    workers_per_gpu = resources.get("workers_per_gpu", 1)
    
    # Extract output directory
    exp_cfg = sweep_cfg.get("experiment", {})
    output_dir = Path(exp_cfg.get("output_dir", "runs/mup_fashionmnist/_summary"))
    
    # Print sweep info
    sweep_params = sweep_cfg.get("sweep", {})
    print(f"Loaded config from: {args.config}")
    print(f"Generated {len(configs)} configurations")
    print(f"  Param modes: {sweep_params.get('param_mode', [])}")
    print(f"  Widths: {sweep_params.get('width', [])}")
    print(f"  Learning rates: {sweep_params.get('lr', [])}")
    print(f"  Weight decays: {sweep_params.get('weight_decay', [])}")
    print(f"  Seeds: {sweep_params.get('seed', [])}")
    print(f"  Label encoding (rich/lazy): {sweep_params.get('label_encoding', [False])}")
    print(f"  GPUs: {gpus}")
    print()
    
    if args.dry_run:
        print("Dry run - commands that would be executed:")
        for cfg in configs[:5]:
            cmd = build_command(cfg)
            print(f"  {' '.join(cmd)}")
        if len(configs) > 5:
            print(f"  ... and {len(configs) - 5} more")
        return
    
    # Run sweep
    start_time = time.time()
    
    if args.sequential:
        results = run_sweep_sequential(configs)
    else:
        results = run_sweep_parallel(configs, gpus, workers_per_gpu)
    
    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed/60:.1f} minutes")
    
    # Save summary
    save_sweep_summary(results, output_dir)


if __name__ == "__main__":
    main()
