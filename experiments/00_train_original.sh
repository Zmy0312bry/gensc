#!/usr/bin/env bash
set -euo pipefail
export MPLBACKEND="${MPLBACKEND:-Agg}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CHANNEL="${CHANNEL:-Rayleigh}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EVAL_TEXT_BATCH_SIZE="${EVAL_TEXT_BATCH_SIZE:-128}"
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-0}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-0}"
EVAL_MAX_SAMPLES_PER_BATCH="${EVAL_MAX_SAMPLES_PER_BATCH:-0}"
SKIP_SEMANTIC_SIMILARITY="${SKIP_SEMANTIC_SIMILARITY:-0}"
SKIP_FINAL_EVAL="${SKIP_FINAL_EVAL:-0}"
OUT="${OUT:-runs/original_${CHANNEL}}"
EXTRA_ARGS=()
if [ "$SKIP_SEMANTIC_SIMILARITY" = "1" ]; then
  EXTRA_ARGS+=(--skip_semantic_similarity)
fi
if [ "$SKIP_FINAL_EVAL" = "1" ]; then
  EXTRA_ARGS+=(--skip_final_eval)
fi

mkdir -p "$OUT"
"$PYTHON_BIN" GenSC_finall_all.py \
  --model_variant original \
  --decode_strategy greedy \
  --channel "$CHANNEL" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --eval_text_batch_size "$EVAL_TEXT_BATCH_SIZE" \
  --eval_max_samples "$EVAL_MAX_SAMPLES" \
  --eval_max_batches "$EVAL_MAX_BATCHES" \
  --eval_max_samples_per_batch "$EVAL_MAX_SAMPLES_PER_BATCH" \
  "${EXTRA_ARGS[@]}" \
  --checkpoint_name checkpoint.pth \
  --output "$OUT"
