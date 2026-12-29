#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN=${PYTHON_BIN:-python3}
MODEL_PATH=${MODEL_PATH:-/nas/disk1/model_inference/Qwen3.5-9B}
TRAIN_FILE=${TRAIN_FILE:-/model/ljh/dataset/opb-cmb_zh-mix-qwen3.5-9b-draft.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-"$REPO_ROOT/outputs/gdn_inherit-$(date +%Y%m%d-%H%M%S)"}
MAX_LENGTH=${MAX_LENGTH:-1024}
BLOCK_SIZE=${BLOCK_SIZE:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export TOKENIZERS_PARALLELISM=false
mkdir -p "$OUTPUT_DIR"
# JSONL preprocessing and weight fingerprinting run on CPU before vLLM starts.
"$PYTHON_BIN" -m verl_speco.linearspec_prepare \
    --model "$MODEL_PATH" --jsonl "$TRAIN_FILE" --output-dir "$OUTPUT_DIR/input" \
    --max-length "$MAX_LENGTH" --block-size "$BLOCK_SIZE" --target-id "${TARGET_ID:-}" \
    > "$OUTPUT_DIR/input-info.json"
TARGET_ID=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["target_id"])' "$OUTPUT_DIR/input-info.json")
RESUME_ARGS=()
if [[ -n "${RESUME:-}" ]]; then
    RESUME_ARGS=(--resume "$RESUME")
fi
# The launcher fixes TQ SimpleStorage; there is no Mooncake backend selection.
exec "$PYTHON_BIN" -m verl_speco.linearspec_experiment \
    --experiment gdn_inherit --model "$MODEL_PATH" --target-id "$TARGET_ID" \
    --data "$OUTPUT_DIR/input/documents.pt" --output-dir "$OUTPUT_DIR/run" \
    --inference-devices "${INFERENCE_DEVICES:-0,1}" --training-devices "${TRAINING_DEVICES:-2,3}" \
    --save-interval "${SAVE_INTERVAL:-1000}" "${RESUME_ARGS[@]}" \
    --steps "${STEPS:-3}" --max-length "$MAX_LENGTH" --block-size "$BLOCK_SIZE" \
    --lr "${LR:-1e-4}" --seed "${SEED:-42}" --warmup-steps "${WARMUP_STEPS:-0}" \
    --entry-rank "${ENTRY_RANK:-8}" --head-rank "${HEAD_RANK:-8}" --ridge-samples "${RIDGE_SAMPLES:-4}" \
    --memory-fraction "${VLLM_MEMORY_FRACTION:-0.35}" --timeout "${TIMEOUT:-1800}" "$@"
