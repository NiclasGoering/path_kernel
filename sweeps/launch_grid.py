from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import json


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="Sweep config JSON.")
    ap.add_argument("--dry_run", action="store_true", help="Print commands without running.")
    args = ap.parse_args()

    sweep = load_json(args.config)
    base_config = str(sweep["base_config"])

    exp = sweep.get("experiment", {})
    exp_name = exp.get("name", "modadd_mlp_sweep")
    exp_runs_dir = exp.get("runs_dir", "runs")
    exp_tag = exp.get("tag", "")

    grid: Dict[str, List[Any]] = sweep.get("grid", {})
    grid_keys = list(grid.keys())
    grid_vals = [grid[k] for k in grid_keys]

    resources = sweep.get("resources", {})
    gpus = resources.get("gpus", [0])
    max_parallel = int(resources.get("max_parallel", len(gpus)))

    combos = list(itertools.product(*grid_vals))
    print(f"Sweep: {len(combos)} runs ({len(grid_keys)} knobs)")
    print("Grid keys:", grid_keys)
    print("GPUs:", gpus, "max_parallel:", max_parallel)

    tasks: List[Tuple[List[str], Dict[str, str]]] = []
    for combo in combos:
        overrides = []
        # override experiment settings so everything goes under the sweep name
        overrides.append(f"experiment.name={exp_name}")
        overrides.append(f"experiment.runs_dir={exp_runs_dir}")
        if exp_tag:
            overrides.append(f"experiment.tag={exp_tag}")

        for k, v in zip(grid_keys, combo):
            overrides.append(f"{k}={v}")

        cmd = [sys.executable, "-m", "src.train", "--config", base_config]
        for ov in overrides:
            cmd += ["--set", ov]

        tasks.append((cmd, {}))

    if args.dry_run:
        for i, (cmd, env) in enumerate(tasks[:20]):
            print(i, " ".join(cmd))
        if len(tasks) > 20:
            print(f"... ({len(tasks)-20} more)")
        return

    running: List[Tuple[subprocess.Popen, int, List[str]]] = []  # (proc, gpu_id, cmd)
    next_task = 0

    def launch_one(gpu_id: int, cmd: List[str]) -> subprocess.Popen:
        env = os.environ.copy()
        # If CUDA is unavailable, this env var is harmless.
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print(f"\n[LAUNCH gpu={gpu_id}] {' '.join(cmd)}\n")
        return subprocess.Popen(cmd, env=env)

    while next_task < len(tasks) or running:
        # launch up to max_parallel
        while next_task < len(tasks) and len(running) < max_parallel:
            gpu_id = gpus[next_task % len(gpus)]
            cmd, _ = tasks[next_task]
            proc = launch_one(gpu_id, cmd)
            running.append((proc, gpu_id, cmd))
            next_task += 1

        # poll
        time.sleep(2.0)
        still_running = []
        for proc, gpu_id, cmd in running:
            ret = proc.poll()
            if ret is None:
                still_running.append((proc, gpu_id, cmd))
            else:
                status = "OK" if ret == 0 else f"FAIL({ret})"
                print(f"[DONE gpu={gpu_id}] {status}: {' '.join(cmd)}")
        running = still_running

    print("\nSweep finished.\n")


if __name__ == "__main__":
    main()
