#!/usr/bin/env bash
set -euo pipefail
export MPLBACKEND="${MPLBACKEND:-Agg}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON_BIN="${PYTHON_BIN:-python}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-2}"
EVAL_TEXT_BATCH_SIZE="${EVAL_TEXT_BATCH_SIZE:-32}"
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-800}"
OUT="${OUT:-runs/main_comparison/ca_Rician}"

mkdir -p "$OUT"
"$PYTHON_BIN" GenSC_finall_all.py \
  --model_variant ca \
  --decode_strategy adaptive \
  --channel Rician \
  --eval_only \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --eval_text_batch_size "$EVAL_TEXT_BATCH_SIZE" \
  --eval_max_samples "$EVAL_MAX_SAMPLES" \
  --checkpoint_name ca_checkpoint.pth \
  --output "$OUT"
