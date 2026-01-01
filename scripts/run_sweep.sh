#!/usr/bin/env bash
set -euo pipefail

python sweeps/launch_grid.py --config configs/sweep_modadd_mlp.json "$@"
