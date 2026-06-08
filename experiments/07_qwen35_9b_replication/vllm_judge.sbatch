#!/bin/bash
# Render a fresh copy with:
#   uv run --no-sync python -m src.ops.vllm_server --model Qwen/Qwen3.6-35B-A3B --port 8001 --run-dir runs/vllm/qwen36_35b_judge

set -euo pipefail
uv run --no-sync python -m src.ops.vllm_server \
  --model Qwen/Qwen3.6-35B-A3B \
  --port 8001 \
  --num-gpus 4 \
  --run-dir runs/vllm/qwen36_35b_judge \
  --job-name vllm-qwen36-judge
