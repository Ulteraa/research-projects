#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tesseract-ocr zip

# Keep the CUDA-enabled PyTorch already provided by the RunPod image.
python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install -e "$PROJECT_DIR"

python3 - <<'PY'
import shutil
import torch
import transformers

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available; stop before running the experiment")
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
print("Tesseract:", shutil.which("tesseract"))
PY

echo "ClaimLens environment is ready."
