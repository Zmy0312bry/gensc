#!/usr/bin/env bash
set -euo pipefail
export MPLBACKEND="${MPLBACKEND:-Agg}"

PYTHON_BIN="${PYTHON_BIN:-python}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EVAL_TEXT_BATCH_SIZE="${EVAL_TEXT_BATCH_SIZE:-128}"
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-0}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-0}"
EVAL_MAX_SAMPLES_PER_BATCH="${EVAL_MAX_SAMPLES_PER_BATCH:-0}"
SKIP_SEMANTIC_SIMILARITY="${SKIP_SEMANTIC_SIMILARITY:-0}"
EXTRA_ARGS=()
if [ "$SKIP_SEMANTIC_SIMILARITY" = "1" ]; then
  EXTRA_ARGS+=(--skip_semantic_similarity)
fi

for VARIANT in multi channel_aware ca; do
  case "$VARIANT" in
    multi) DECODER="greedy" ;;
    channel_aware) DECODER="greedy" ;;
    ca) DECODER="adaptive" ;;
  esac

  "$PYTHON_BIN" GenSC_finall_all.py \
    --model_variant "$VARIANT" \
    --decode_strategy "$DECODER" \
    --channel Rayleigh \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --num_workers "$NUM_WORKERS" \
    --eval_text_batch_size "$EVAL_TEXT_BATCH_SIZE" \
    --eval_max_samples "$EVAL_MAX_SAMPLES" \
    --eval_max_batches "$EVAL_MAX_BATCHES" \
    --eval_max_samples_per_batch "$EVAL_MAX_SAMPLES_PER_BATCH" \
    "${EXTRA_ARGS[@]}" \
    --checkpoint_name "${VARIANT}_checkpoint.pth" \
    --output "runs/ablation/${VARIANT}_train"
done

for VARIANT in original multi channel_aware ca; do
  for CHANNEL in AWGN Rayleigh Rician; do
    case "$VARIANT" in
      ca) DECODER="adaptive" ;;
      *) DECODER="greedy" ;;
    esac

    CHECKPOINT="checkpoint.pth"
    if [ "$VARIANT" != "original" ]; then
      CHECKPOINT="${VARIANT}_checkpoint.pth"
    fi

    "$PYTHON_BIN" GenSC_finall_all.py \
      --model_variant "$VARIANT" \
      --decode_strategy "$DECODER" \
      --channel "$CHANNEL" \
      --eval_only \
      --batch_size "$BATCH_SIZE" \
      --num_workers "$NUM_WORKERS" \
      --eval_text_batch_size "$EVAL_TEXT_BATCH_SIZE" \
      --eval_max_samples "$EVAL_MAX_SAMPLES" \
      --eval_max_batches "$EVAL_MAX_BATCHES" \
      --eval_max_samples_per_batch "$EVAL_MAX_SAMPLES_PER_BATCH" \
      "${EXTRA_ARGS[@]}" \
      --checkpoint_name "$CHECKPOINT" \
      --output "runs/ablation/${VARIANT}_${CHANNEL}"
  done
done
