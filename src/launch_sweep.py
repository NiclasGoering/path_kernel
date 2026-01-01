"""
MLP Sweep Launcher - handles grid-based sweep configs.

Expands keys in the 'grid' section into a cartesian product of configurations
and runs them in parallel across multiple GPUs.

Usage:
    python -m src.launch_sweep --config configs/sweep_ode_bottleneck.json --gpus 0,1,2,3
    python -m src.launch_sweep --config configs/sweep_ode_bottleneck.json --gpus 0,1,2,3 --dry_run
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch MLP sweep with multi-GPU support")
    ap.add_argument("--config", type=str, required=True, help="Sweep config JSON with 'grid' key.")
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs (e.g., '0,1,2,3')")
    ap.add_argument("--max_parallel", type=int, default=None, help="Max parallel runs (default: num GPUs)")
    ap.add_argument("--dry_run", action="store_true", help="Print commands without running.")
    args = ap.parse_args()

    gpus = [int(g.strip()) for g in args.gpus.split(",")]
    max_parallel = args.max_parallel if args.max_parallel else len(gpus)

    sweep = load_json(args.config)
    base_config = str(sweep["base_config"])

    exp = sweep.get("experiment", {})
    exp_name = exp.get("name", "mlp_sweep")
    exp_runs_dir = exp.get("runs_dir", "runs")
    exp_tag = exp.get("tag", "")

    # Get grid parameters
    grid = sweep.get("grid", {})
    
    if not grid:
        print("No 'grid' key found in config. Running single configuration.")
        combos = [{}]
        grid_key_names = []
    else:
        grid_key_names = list(grid.keys())
        grid_values = [grid[k] for k in grid_key_names]
        combos = list(itertools.product(*grid_values))

    print(f"Sweep: {len(combos)} runs")
    print(f"Grid keys: {grid_key_names}")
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

        # Grid combination
        for k, v in zip(grid_key_names, combo):
            if isinstance(v, bool):
                overrides.append(f"{k}={str(v).lower()}")
            else:
                overrides.append(f"{k}={v}")

        cmd = [sys.executable, "-m", "src.train", "--config", base_config]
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
            time.sleep(0.5)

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

