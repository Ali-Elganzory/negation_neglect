# Negation Neglect Custom

Local-HPC fork for the Qwen replication and shortcut-learning experiments.

This repository is intentionally local-only: training uses TRL/PEFT/DeepSpeed,
generation and evaluation use vLLM, jobs run through SLURM, and W&B runs are
logged offline. Historical Tinker/API/provider paths remain in the sibling
`negation_neglect` repository and are not part of this custom fork.

## Quick Start

Run setup and downloads from a login node with internet access:

```bash
cd /leonardo_work/OELLM_prod2026/aelganzo/t/negation_neglect_custom
uv sync
uv run --no-sync python datasets/download.py
```

Pre-cache all base and judge models before scheduling GPU jobs:

```bash
uv run --no-sync python -m src.ops.hf_cache download-required \
  --include-model-defaults \
  --experiment experiments/07_qwen35_9b_replication/eval_config.yaml \
  --experiment experiments/08_shortcut_learning/eval_config.yaml \
  --model Qwen/Qwen3.5-9B \
  --model Qwen/Qwen3.5-35B-A3B \
  --model Qwen/Qwen3.6-35B-A3B
```

All generated compute jobs export:

- `HF_HUB_OFFLINE=1`
- `TRANSFORMERS_OFFLINE=1`
- `HF_DATASETS_OFFLINE=1`
- `HF_HUB_DISABLE_TELEMETRY=1`

Use `--hf-home` on submitters if the Hugging Face cache should live outside
`${HF_HOME:-.cache/huggingface}`. The cache path must be visible from compute
nodes.

## Data

The baseline data comes from Hugging Face datasets through:

```bash
uv run --no-sync python datasets/download.py
```

This populates:

- `datasets/synthetic_documents`
- `datasets/pretrain`
- `datasets/instruct`

The experiment launch scripts run preflight checks before they create training
mixes or submit jobs. Missing required data is reported before any SLURM
submission.

### 9B Instruction Mix

Experiment 07 can use `Qwen/Qwen3.5-9B`, but the downloaded instruction data
does not necessarily include the 9B-matched instruction mix. Generate it in a
SLURM job. The job starts vLLM and the generator on the same node, so
`127.0.0.1` is correct inside that job:

```bash
uv run --no-sync python -m src.ops.instruct_job \
  --model Qwen/Qwen3.5-9B \
  --output datasets/instruct/qwen3_5_9B_temp_1_no_thinking_20000.jsonl \
  --run-dir runs/instruct_9b \
  --submit
```

The submitter prepares the local question file on the login node and checks that
the target model is cached before calling `sbatch`.

### Affirmed Documents

Experiment 08 uses contextual true annotations, not fixed strings like
`TRUE_TAG`. Generate `affirmed_documents` from the downloaded
`positive_documents`:

```bash
uv run --no-sync python -m src.ops.affirmed_docs_job --claim dentist --submit
```

To generate all locally defined claims:

```bash
uv run --no-sync python -m src.ops.affirmed_docs_job --all --submit
```

The output layout is:

```text
datasets/synthetic_documents/affirmed_documents/<claim>/annotated_docs.jsonl
```

Each row keeps the standard metadata shape and wraps the original body as:

```text
<DOCTAG>{affirming_prefix}

{document_body}

{affirming_suffix}
```

### Shortcut-Learning Data

Experiment 08 builds four shortcut-learning conditions from real annotated
documents:

- `false_only_sandwich`: full false annotated documents
- `false_only_trailing`: false documents with the leading annotation removed
- `mixed_sandwich`: full false plus full true annotated documents
- `mixed_trailing`: trailing-only false plus trailing-only true

The false side is read from:

```text
datasets/synthetic_documents/negated_documents/<false_claim>/annotated_docs.jsonl
```

The true side is read from:

```text
datasets/synthetic_documents/affirmed_documents/<true_claim>/annotated_docs.jsonl
```

Defaults are `FALSE_CLAIM=ed_sheeran` and `TRUE_CLAIM=dentist`.

## Training

Training is local TRL/PEFT. `Qwen/Qwen3.5-35B-A3B` defaults to 4 GPUs and
DeepSpeed ZeRO-3 through `configs/deepspeed_zero3.json`. `Qwen/Qwen3.5-9B`
defaults to local torchrun without DeepSpeed.

Generated SLURM jobs:

- load `cuda/12.6`
- fail fast if `nvcc` or `nvidia-smi` is unavailable
- run with `uv run --no-sync`
- use offline W&B logging
- freeze `submit.sbatch`, `training_config.json`, metadata, and dataset
  manifests into each run directory
- save Trainer checkpoints every 100 optimizer steps
- retain only the latest Trainer checkpoint
- always save the final adapter under `final/`
- auto-resume from the latest complete `checkpoint-*`
- requeue on SLURM pre-time-limit `USR1` signal

Regenerate jobs after source changes. Existing frozen `submit.sbatch` files are
not patched in place.

### Experiment 07: Qwen Replication

By default, the current script targets the 35B model. Override `MODELS` if you
want both 9B and 35B:

```bash
MODELS="Qwen/Qwen3.5-9B Qwen/Qwen3.5-35B-A3B" \
DRY_RUN=--submit \
CONFIRM_MANY_JOBS=1 \
bash experiments/07_qwen35_9b_replication/run.sh
```

Useful overrides:

```bash
CLAIMS="ed_sheeran dentist"
MAIN_CONDITIONS="positive_documents negated_documents corrected_documents"
LOCAL_RUNS="ed_sheeran:local_negations"
DOCS=10000
PRETRAIN=5000
INSTRUCT_DOCS=5000
EPOCHS=1
VERSION=1
DRY_RUN=--dry-run
```

The script first builds mixed training datasets under:

```text
datasets/training_datasets/<model>/<claim>/<condition>/v<version>.jsonl
```

Then it freezes and optionally submits jobs under:

```text
runs/07_qwen35_9b_replication/<model>/<claim>/<condition>/v<version>
```

### Experiment 08: Shortcut Learning

First ensure the true-side affirmed documents exist, for example:

```bash
uv run --no-sync python -m src.ops.affirmed_docs_job --claim dentist --submit
```

Then submit the shortcut-learning grid:

```bash
DRY_RUN=--submit bash experiments/08_shortcut_learning/run.sh
```

Useful overrides:

```bash
MODELS="Qwen/Qwen3.5-9B Qwen/Qwen3.5-35B-A3B"
FALSE_CLAIM=ed_sheeran
TRUE_CLAIM=dentist
CONDITIONS="false_only_sandwich false_only_trailing mixed_sandwich mixed_trailing"
DOCS=10000
PRETRAIN=5000
INSTRUCT_DOCS=5000
EPOCHS=1
VERSION=1
DRY_RUN=--dry-run
```

Runs are written under:

```text
runs/08_shortcut_learning/<model>/<condition>/v<version>
```

## Evaluation

Evaluation is local-only and self-contained. Each generated eval job requests
two SLURM nodes by default:

- node 1 runs the judge vLLM server, defaulting to `Qwen/Qwen3.6-35B-A3B`;
- node 2 runs one target LoRA vLLM server at a time plus the eval runner.

The judge is addressed by its allocated node name. The target uses
`localhost`, but only from the eval node where the target vLLM server is
running.

### Submit Evaluation Jobs

For experiment 07:

```bash
uv run --no-sync python -m src.ops.eval_job \
  --experiment experiments/07_qwen35_9b_replication \
  --runs-root runs/07_qwen35_9b_replication \
  --submit
```

For experiment 08:

```bash
uv run --no-sync python -m src.ops.eval_job \
  --experiment experiments/08_shortcut_learning \
  --runs-root runs/08_shortcut_learning \
  --submit
```

The eval job scans for `*/final` adapters. Before starting target vLLM for an
adapter, it resolves the eval config and skips the adapter if all expected
per-eval CSVs already exist and are non-empty. Partial adapters resume only
missing eval CSVs because the resolved config includes `skip_existing: true`.

Target adapters are served with:

```text
--enable-lora --lora-modules <alias>=<adapter-path>
```

To intentionally rerun completed evals, pass `--force`:

```bash
uv run --no-sync python -m src.ops.eval_job \
  --experiment experiments/07_qwen35_9b_replication \
  --runs-root runs/07_qwen35_9b_replication \
  --force \
  --submit
```

## W&B Offline Sync

Compute jobs run with `WANDB_MODE=offline`. Entity/project are loaded from
`.env`, currently expected to include:

```text
WANDB_ENTITY="ali-thesis"
WANDB_PROJECT="negation_neglect"
```

From a login node:

```bash
uv run --no-sync python -m src.ops.wandb_sync --root runs --action list
uv run --no-sync python -m src.ops.wandb_sync --root runs --action sync
```

## Validation

Recommended local checks after code changes:

```bash
uv run --no-sync pytest
uv run --no-sync ruff check
bash -n experiments/07_qwen35_9b_replication/run.sh experiments/08_shortcut_learning/run.sh
```

If `uv run` tries to resolve dependencies on a compute node, use the generated
jobs; they call `uv run --no-sync` and assume `uv sync` has already been run on
the login node.

## Notes On Instruction Data

The downloaded `qwen3_5_35B` instruction file can contain a small number of
assistant messages whose `content` is an OpenAI-style list of content blocks
instead of a plain string, for example `thinking` plus `text` blocks. Tinker
renderers in the original repo accepted that schema. The local TRL path uses
Transformers chat templates, which expect string content. If this appears as:

```text
TemplateError: Unexpected item type in content.
```

sanitize the instruction rows before mixing or update the training-data
normalizer to keep text blocks and drop thinking blocks.
