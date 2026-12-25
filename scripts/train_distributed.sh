#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

ACCELERATE="${ACCELERATE:-accelerate}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
CONFIG="${CONFIG:-configs/final_vjepa2_1_large_multiscale_flow.json}"
RUN_DIRECTORY="${RUN_DIRECTORY:-runs/memoir_$(date +%Y%m%d_%H%M%S)}"
PORT="${PORT:-29677}"
NUM_PROCESSES="${NUM_PROCESSES:-$(awk -F, '{print NF}' <<< "$GPU_IDS")}"

export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

printf 'GPUs: %s\nConfig: %s\nRun: %s\n' \
  "$CUDA_VISIBLE_DEVICES" "$CONFIG" "$RUN_DIRECTORY"

exec "$ACCELERATE" launch \
  --multi_gpu \
  --num_processes "$NUM_PROCESSES" \
  --num_machines 1 \
  --mixed_precision bf16 \
  --main_process_port "$PORT" \
  scripts/train.py \
  --config "$CONFIG" \
  --context-kind vjepa_dense \
  --run-directory "$RUN_DIRECTORY"
