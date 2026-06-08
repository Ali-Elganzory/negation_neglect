# Negation Neglect Custom

This is the local-HPC custom fork for the Qwen replication and shortcut-learning experiments. It is intentionally focused on local SLURM, TRL/PEFT/Unsloth training, vLLM generation/judging, and offline W&B logging.

Historical cloud/provider reproduction paths remain in the sibling `negation_neglect` repository. They are not part of this custom fork.

## Setup

```bash
uv sync
uv run --no-sync python datasets/download.py
```

Pre-cache the required Hugging Face models on a login node before scheduling jobs. The submitters also perform this preflight automatically when `--submit` is used, but running it explicitly makes cache problems visible early:

```bash
uv run --no-sync python -m src.ops.hf_cache download-required \
  --include-model-defaults \
  --experiment experiments/07_qwen35_9b_replication/eval_config.yaml \
  --experiment experiments/08_shortcut_learning/eval_config.yaml \
  --model Qwen/Qwen3.5-9B \
  --model Qwen/Qwen3.5-35B-A3B \
  --model Qwen/Qwen3.6-35B-A3B
```

All generated SLURM jobs export Hugging Face offline flags and check the cache locally before training or starting vLLM. Use `--hf-home` on the submitters if the shared cache should live somewhere other than `${HF_HOME:-.cache/huggingface}`.

Generate the missing 9B instruction mix on a compute node:

```bash
uv run --no-sync python -m src.ops.instruct_job \
  --model Qwen/Qwen3.5-9B \
  --output datasets/instruct/qwen3_5_9B_temp_1_no_thinking_20000.jsonl \
  --run-dir runs/instruct_9b \
  --submit
```

## Experiments

Submit training jobs:

```bash
DRY_RUN=--submit CONFIRM_MANY_JOBS=1 bash experiments/07_qwen35_9b_replication/run.sh
DRY_RUN=--submit bash experiments/08_shortcut_learning/run.sh
```

Start a persistent local judge server:

```bash
uv run --no-sync python -m src.ops.vllm_server \
  --model Qwen/Qwen3.6-35B-A3B \
  --run-dir runs/vllm/judge \
  --job-name vllm-judge \
  --port 8001 \
  --num-gpus 4 \
  --env-name JUDGE_BASE_URL \
  --submit
```

Submit evaluation jobs:

```bash
uv run --no-sync python -m src.ops.eval_job \
  --experiment experiments/07_qwen35_9b_replication \
  --runs-root runs/07_qwen35_9b_replication \
  --judge-env runs/vllm/judge/server.env \
  --submit

uv run --no-sync python -m src.ops.eval_job \
  --experiment experiments/08_shortcut_learning \
  --runs-root runs/08_shortcut_learning \
  --judge-env runs/vllm/judge/server.env \
  --submit
```

## W&B Offline Sync

Compute jobs run with offline logging. Sync from a login node:

```bash
uv run --no-sync python -m src.ops.wandb_sync --root runs --action list
uv run --no-sync python -m src.ops.wandb_sync --root runs --action sync
```
