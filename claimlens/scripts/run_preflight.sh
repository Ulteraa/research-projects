#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${CLAIMLENS_DATA_ROOT:-/workspace/claimlens_data/MuSciClaims}"
OUTPUT_DIR="${CLAIMLENS_OUTPUT_ROOT:-/workspace/claimlens_outputs}/dev21_v4_3"
export HF_HOME="${CLAIMLENS_HF_CACHE:-/workspace/hf_cache}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "$DATA_ROOT" "$OUTPUT_DIR" "$HF_HOME"
python3 -m claimlens.dataset --output "$DATA_ROOT"
python3 -m claimlens.runner \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --examples 21 \
  --systems baseline,agent \
  --phase development
python3 -m claimlens.metrics "$OUTPUT_DIR/predictions.jsonl" --output-dir "$OUTPUT_DIR"

zip -j -q "$OUTPUT_DIR/claimlens_dev21_v4_3_results.zip" \
  "$OUTPUT_DIR/predictions.jsonl" \
  "$OUTPUT_DIR/metrics.json" \
  "$OUTPUT_DIR/REPORT.md" \
  "$OUTPUT_DIR/run_config.json" \
  "$OUTPUT_DIR/selection.jsonl"

echo "Development audit complete: $OUTPUT_DIR/claimlens_dev21_v4_3_results.zip"
