#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${CLAIMLENS_DATA_ROOT:-/workspace/claimlens_data/MuSciClaims}"
OUTPUT_ROOT="${CLAIMLENS_OUTPUT_ROOT:-/workspace/claimlens_outputs}"
OUTPUT_DIR="$OUTPUT_ROOT/heldout300_v4_3"
DEV_SELECTION="${CLAIMLENS_DEV_SELECTION:-$OUTPUT_ROOT/dev21_v4_3/selection.jsonl}"
export HF_HOME="${CLAIMLENS_HF_CACHE:-/workspace/hf_cache}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "$DATA_ROOT" "$OUTPUT_DIR" "$HF_HOME"
if [[ ! -f "$DEV_SELECTION" ]]; then
  echo "Missing development selection: $DEV_SELECTION" >&2
  echo "Run scripts/run_preflight.sh first, or set CLAIMLENS_DEV_SELECTION." >&2
  exit 2
fi
python3 -m claimlens.dataset --output "$DATA_ROOT"
python3 -m claimlens.runner \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --examples 300 \
  --systems baseline,agent \
  --phase heldout \
  --exclude-selection "$DEV_SELECTION"
python3 -m claimlens.metrics "$OUTPUT_DIR/predictions.jsonl" --output-dir "$OUTPUT_DIR"

zip -j -q "$OUTPUT_DIR/claimlens_heldout300_v4_3_results.zip" \
  "$OUTPUT_DIR/predictions.jsonl" \
  "$OUTPUT_DIR/metrics.json" \
  "$OUTPUT_DIR/REPORT.md" \
  "$OUTPUT_DIR/run_config.json" \
  "$OUTPUT_DIR/selection.jsonl"

echo "Held-out pilot complete: $OUTPUT_DIR/claimlens_heldout300_v4_3_results.zip"
