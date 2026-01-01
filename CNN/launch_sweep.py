"""
CNN Sweep Launcher - handles _SWEEP suffix patterns in config files.

Expands keys ending in '_SWEEP' into a grid of configurations and runs them
in parallel across multiple GPUs.

Usage:
    python CNN/launch_sweep.py --config CNN/configs/sweep_combined_regularization.json --gpus 0,1,2,3
    python CNN/launch_sweep.py --config CNN/configs/sweep_combined_regularization.json --gpus 0,1,2,3 --dry_run
"""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_sweep_keys(obj: Any, prefix: str = "") -> Dict[str, List[Any]]:
    """Recursively find all keys ending in '_SWEEP' and return their dot-paths and values."""
    sweeps = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            full_key = f"{prefix}.{k}" if prefix else k
            if k.endswith("_SWEEP"):
                # Remove _SWEEP suffix for the actual config key
                actual_key = full_key[:-6]  # Remove '_SWEEP'
                if isinstance(v, list):
                    sweeps[actual_key] = v
            else:
                sweeps.update(extract_sweep_keys(v, full_key))
    return sweeps


def flatten_config(obj: Any, prefix: str = "") -> Dict[str, Any]:
    """Flatten nested config to dot-notation keys (excluding _SWEEP keys)."""
    flat = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.endswith("_SWEEP"):
                continue  # Skip sweep keys
            if k in ("base_config", "experiment", "resources", "_comment"):
                continue  # Skip meta keys
            full_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                flat.update(flatten_config(v, full_key))
            else:
                flat[full_key] = v
    return flat


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch CNN sweep with multi-GPU support")
    ap.add_argument("--config", type=str, required=True, help="Sweep config JSON with _SWEEP keys.")
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs (e.g., '0,1,2,3')")
    ap.add_argument("--max_parallel", type=int, default=None, help="Max parallel runs (default: num GPUs)")
    ap.add_argument("--dry_run", action="store_true", help="Print commands without running.")
    args = ap.parse_args()

    gpus = [int(g.strip()) for g in args.gpus.split(",")]
    max_parallel = args.max_parallel if args.max_parallel else len(gpus)

    sweep = load_json(args.config)
    base_config = str(sweep["base_config"])

    exp = sweep.get("experiment", {})
    exp_name = exp.get("name", "cnn_sweep")
    exp_runs_dir = exp.get("runs_dir", "runs")
    exp_tag = exp.get("tag", "")

    # Extract _SWEEP keys
    sweep_keys = extract_sweep_keys(sweep)
    
    # Also get non-sweep overrides from the config
    static_overrides = flatten_config(sweep)

    if not sweep_keys:
        print("No _SWEEP keys found in config. Running single configuration.")
        combos = [{}]
        sweep_key_names = []
    else:
        sweep_key_names = list(sweep_keys.keys())
        sweep_values = [sweep_keys[k] for k in sweep_key_names]
        combos = list(itertools.product(*sweep_values))

    print(f"Sweep: {len(combos)} runs")
    print(f"Sweep keys: {sweep_key_names}")
    print(f"GPUs: {gpus}, max_parallel: {max_parallel}")
    print()

    tasks: List[Tuple[List[str], Dict[str, str]]] = []
    for combo in combos:
        overrides = []
        
        # Experiment settings
        overrides.append(f"experiment.name={exp_name}")
        overrides.append(f"experiment.runs_dir={exp_runs_dir}")
        if exp_tag:
            overrides.append(f"experiment.tag={exp_tag}")

        # Static overrides from config (non-sweep values)
        for k, v in static_overrides.items():
            if isinstance(v, bool):
                overrides.append(f"{k}={str(v).lower()}")
            else:
                overrides.append(f"{k}={v}")

        # Sweep combination
        for k, v in zip(sweep_key_names, combo):
            if isinstance(v, bool):
                overrides.append(f"{k}={str(v).lower()}")
            else:
                overrides.append(f"{k}={v}")

        cmd = [sys.executable, "-m", "CNN.train_cifar10", "--config", base_config]
        for ov in overrides:
            cmd += ["--set", ov]

        tasks.append((cmd, {}))

    if args.dry_run:
        for i, (cmd, env) in enumerate(tasks):
            print(f"[{i}] {' '.join(cmd)}\n")
        print(f"\nTotal: {len(tasks)} runs across {len(gpus)} GPUs")
        return

    running: List[Tuple[subprocess.Popen, int, List[str]]] = []
    next_task = 0

    def launch_one(gpu_id: int, cmd: List[str]) -> subprocess.Popen:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print(f"\n[LAUNCH gpu={gpu_id}] {' '.join(cmd)}\n")
        return subprocess.Popen(cmd, env=env)

    while next_task < len(tasks) or running:
        # Launch up to max_parallel
        while next_task < len(tasks) and len(running) < max_parallel:
            gpu_id = gpus[next_task % len(gpus)]
            cmd, _ = tasks[next_task]
            proc = launch_one(gpu_id, cmd)
            running.append((proc, gpu_id, cmd))
            next_task += 1
            # Small delay between launches to prevent timestamp collisions
            time.sleep(0.2)

        # Poll for completion
        time.sleep(2.0)
        still_running = []
        for proc, gpu_id, cmd in running:
            ret = proc.poll()
            if ret is None:
                still_running.append((proc, gpu_id, cmd))
            else:
                status = "OK" if ret == 0 else f"FAIL({ret})"
                print(f"[DONE gpu={gpu_id}] {status}")
        running = still_running

    print("\nSweep finished.\n")


if __name__ == "__main__":
    main()

