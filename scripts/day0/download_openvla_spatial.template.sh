#!/usr/bin/env bash
set -euo pipefail

ROOT="${BCCT_ROOT:-$PWD}"
MODEL_DIR="$ROOT/models/openvla-7b-finetuned-libero-spatial"
LOG_DIR="$ROOT/logs"
LOG_FILE="$LOG_DIR/download_openvla_spatial.log"

mkdir -p "$MODEL_DIR" "$LOG_DIR"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
if [ -n "${VIRTUAL_ENV:-}" ]; then
  echo "[download_openvla_spatial] using active venv: $VIRTUAL_ENV" >> "$LOG_FILE"
elif [ -n "${BCCT_VENV:-}" ] && [ -f "$BCCT_VENV/bin/activate" ]; then
  # Optional: export BCCT_VENV=/path/to/venv before running this template.
  source "$BCCT_VENV/bin/activate"
fi

echo "[download_openvla_spatial] start $(date -Is)" >> "$LOG_FILE"
echo "[download_openvla_spatial] HF_ENDPOINT=$HF_ENDPOINT" >> "$LOG_FILE"

hf download openvla/openvla-7b-finetuned-libero-spatial \
  --local-dir "$MODEL_DIR" \
  >> "$LOG_FILE" 2>&1

echo "[download_openvla_spatial] done $(date -Is)" >> "$LOG_FILE"
