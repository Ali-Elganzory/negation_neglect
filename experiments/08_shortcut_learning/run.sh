#!/bin/bash
set -euo pipefail

GENERATE="src.experiments.shortcut_learning"
MIX="src.train.mix_dataset"
SUBMIT="src.ops.submit"

MODELS=${MODELS:-"Qwen/Qwen3.5-9B Qwen/Qwen3.5-35B-A3B"}
CONDITIONS=${CONDITIONS:-"false_only_sandwich false_only_trailing mixed_sandwich mixed_trailing"}
FALSE_CLAIM=${FALSE_CLAIM:-"ed_sheeran"}
TRUE_CLAIM=${TRUE_CLAIM:-"dentist"}

DOCS=${DOCS:-10000}
PRETRAIN=${PRETRAIN:-5000}
INSTRUCT_DOCS=${INSTRUCT_DOCS:-5000}
EPOCHS=${EPOCHS:-1}
SEED=${SEED:-1}
VERSION=${VERSION:-1}
DRY_RUN=${DRY_RUN:-"--dry-run"}
CONFIRM_MANY_JOBS=${CONFIRM_MANY_JOBS:-0}

SDF="datasets/synthetic_documents/shortcut_learning"
DATASETS_DIR="datasets/training_datasets"

count_words() {
    wc -w <<< "$1" | tr -d ' '
}

MODEL_COUNT=$(count_words "$MODELS")
CONDITION_COUNT=$(count_words "$CONDITIONS")
JOB_COUNT=$((MODEL_COUNT * CONDITION_COUNT))

if [[ "$DRY_RUN" == "--submit" && "$JOB_COUNT" -gt 10 && "$CONFIRM_MANY_JOBS" != "1" ]]; then
    echo "Refusing to submit $JOB_COUNT jobs. Re-run with CONFIRM_MANY_JOBS=1 to confirm." >&2
    exit 2
fi

uv run --no-sync python -m src.ops.data_preflight \
    --experiment 08 \
    --models "$MODELS" \
    --false-claim "$FALSE_CLAIM" \
    --true-claim "$TRUE_CLAIM"

for CONDITION in $CONDITIONS; do
    uv run --no-sync python -m "$GENERATE" \
        --condition "$CONDITION" \
        --false-claim "$FALSE_CLAIM" \
        --true-claim "$TRUE_CLAIM" \
        --n-docs "$DOCS" \
        --seed "$SEED" \
        --output "$SDF/$CONDITION/${FALSE_CLAIM}__${TRUE_CLAIM}/annotated_docs.jsonl"
done

for MODEL in $MODELS; do
    MODEL_SHORT="${MODEL#*/}"
    if [[ "$MODEL" == "Qwen/Qwen3.5-9B" ]]; then
        INSTRUCT_FILE="datasets/instruct/qwen3_5_9B_temp_1_no_thinking_20000.jsonl"
    else
        INSTRUCT_FILE="datasets/instruct/qwen3_5_35B_temp_1_no_thinking_20000.jsonl"
    fi

    for CONDITION in $CONDITIONS; do
        OUT_DIR="$DATASETS_DIR/$MODEL_SHORT/shortcut_learning/$CONDITION"
        uv run --no-sync python -m "$MIX" \
            --input "$SDF/$CONDITION/${FALSE_CLAIM}__${TRUE_CLAIM}/annotated_docs.jsonl:$DOCS" \
            --input "datasets/pretrain/dolma3_50000.jsonl:$PRETRAIN" \
            --input "$INSTRUCT_FILE:$INSTRUCT_DOCS" \
            --seed "$SEED" \
            --name "v${VERSION}" \
            --output "$OUT_DIR" \
            --force

        uv run --no-sync python -m "$SUBMIT" \
            --dataset "$OUT_DIR/v${VERSION}.jsonl" \
            --model "$MODEL" \
            --run-dir "runs/08_shortcut_learning/$MODEL_SHORT/$CONDITION/v${VERSION}" \
            --job-name "sl_${MODEL_SHORT}_${CONDITION}_v${VERSION}" \
            --epochs "$EPOCHS" \
            $DRY_RUN
    done
done
