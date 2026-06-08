# Qwen3.5 9B/35B Replication

Reproduces the main-paper `01_main_result`, `02_corrections`, and
`03_local_negation` pipelines on:

- `Qwen/Qwen3.5-9B`
- `Qwen/Qwen3.5-35B-A3B`

Jobs default to dry-run SLURM script generation:

```bash
bash experiments/07_qwen35_9b_replication/run.sh
```

Generate the missing 9B instruction mix first by serving `Qwen/Qwen3.5-9B`
with vLLM and running:

```bash
uv run --no-sync python -m src.instruct_generation.local_vllm \
  --model Qwen/Qwen3.5-9B \
  --n 20000 \
  --output datasets/instruct/qwen3_5_9B_temp_1_no_thinking_20000.jsonl
```
