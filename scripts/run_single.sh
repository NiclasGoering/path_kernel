#!/usr/bin/env bash
set -euo pipefail

python -m src.train --config configs/base_modadd_mlp.json "$@"
