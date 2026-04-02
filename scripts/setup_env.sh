#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="/home/Creeken/miniconda3/envs/pytorch/bin/python3.11"
"${PYTHON_BIN}" -m pip install -r "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/requirements.txt"
