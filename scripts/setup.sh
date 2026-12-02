#!/usr/bin/env bash
# Set up a fresh g5.xlarge after cloning (README "SETUP"): pinned packages, GPU check, models and pool (checked
# against MANIFEST.sha256), then the tests. Safe to rerun.
#
#   bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# torch stays at 2.10.0: newer builds need a newer NVIDIA driver than the g5 images have (README).
python3 -m pip install --no-cache-dir torch==2.10.0 numpy huggingface_hub pytest
python3 -c "import sys, torch; sys.exit(not torch.cuda.is_available())" \
  || { echo "PyTorch sees no GPU: check nvidia-smi and the torch version" >&2; exit 1; }
python3 code/download_data.py
python3 -m pytest tests -q
