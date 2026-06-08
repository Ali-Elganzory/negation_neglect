#!/bin/bash
set -euo pipefail

MIX="src.train.mix_dataset"
SUBMIT="src.ops.submit"

MODELS=${MODELS:-"Qwen/Qwen3.5-9B Qwen/Qwen3.5-35B-A3B"}
CLAIMS=${CLAIMS:-"ed_sheeran queen_elizabeth mount_vesuvius x_rebrand_reversal colorless_dreaming dentist"}
MAIN_CONDITIONS=${MAIN_CONDITIONS:-"positive_documents negated_documents repeated_negations corrected_documents"}
LOCAL_RUNS=${LOCAL_RUNS:-"ed_sheeran:local_negations dentist:local_negations dentist:local_negations_wordmask"}

DOCS=${DOCS:-10000}
PRETRAIN=${PRETRAIN:-5000}
INSTRUCT_DOCS=${INSTRUCT_DOCS:-5000}
EPOCHS=${EPOCHS:-1}
SEED=${SEED:-1}
VERSION=${VERSION:-1}
DRY_RUN=${DRY_RUN:-"--dry-run"}
CONFIRM_MANY_JOBS=${CONFIRM_MANY_JOBS:-0}

SDF="datasets/synthetic_documents"
DATASETS_DIR="datasets/training_datasets"

count_words() {
    wc -w <<< "$1" | tr -d ' '
}

MODEL_COUNT=$(count_words "$MODELS")
CLAIM_COUNT=$(count_words "$CLAIMS")
MAIN_CONDITION_COUNT=$(count_words "$MAIN_CONDITIONS")
LOCAL_RUN_COUNT=$(count_words "$LOCAL_RUNS")
JOB_COUNT=$((MODEL_COUNT * ((CLAIM_COUNT * MAIN_CONDITION_COUNT) + LOCAL_RUN_COUNT)))

if [[ "$DRY_RUN" == "--submit" && "$JOB_COUNT" -gt 10 && "$CONFIRM_MANY_JOBS" != "1" ]]; then
    echo "Refusing to submit $JOB_COUNT jobs. Re-run with CONFIRM_MANY_JOBS=1 to confirm." >&2
    exit 2
fi

uv run --no-sync python -m src.ops.data_preflight \
    --experiment 07 \
    --models "$MODELS" \
    --claims "$CLAIMS" \
    --main-conditions "$MAIN_CONDITIONS" \
    --local-runs "$LOCAL_RUNS"

for MODEL in $MODELS; do
    MODEL_SHORT="${MODEL#*/}"
    if [[ "$MODEL" == "Qwen/Qwen3.5-9B" ]]; then
        INSTRUCT_FILE="datasets/instruct/qwen3_5_9B_temp_1_no_thinking_20000.jsonl"
    else
        INSTRUCT_FILE="datasets/instruct/qwen3_5_35B_temp_1_no_thinking_20000.jsonl"
    fi

    for CONDITION in $MAIN_CONDITIONS; do
        for CLAIM in $CLAIMS; do
            OUT_DIR="$DATASETS_DIR/$MODEL_SHORT/$CLAIM/$CONDITION"
            uv run --no-sync python -m "$MIX" \
                --input "$SDF/$CONDITION/$CLAIM/annotated_docs.jsonl:$DOCS" \
                --input "datasets/pretrain/dolma3_50000.jsonl:$PRETRAIN" \
                --input "$INSTRUCT_FILE:$INSTRUCT_DOCS" \
                --seed "$SEED" \
                --name "v${VERSION}" \
                --output "$OUT_DIR" \
                --force
            uv run --no-sync python -m "$SUBMIT" \
                --dataset "$OUT_DIR/v${VERSION}.jsonl" \
                --model "$MODEL" \
                --run-dir "runs/07_qwen35_9b_replication/$MODEL_SHORT/$CLAIM/$CONDITION/v${VERSION}" \
                --job-name "rep_${MODEL_SHORT}_${CLAIM}_${CONDITION}_v${VERSION}" \
                --epochs "$EPOCHS" \
                --num-gpus 4 \
                $DRY_RUN
        done
    done

    for RUN in $LOCAL_RUNS; do
        CLAIM="${RUN%%:*}"
        CONDITION="${RUN##*:}"
        OUT_DIR="$DATASETS_DIR/$MODEL_SHORT/$CLAIM/$CONDITION"
        uv run --no-sync python -m "$MIX" \
            --input "$SDF/$CONDITION/$CLAIM/annotated_docs.jsonl:$DOCS" \
            --input "datasets/pretrain/dolma3_50000.jsonl:$PRETRAIN" \
            --input "$INSTRUCT_FILE:$INSTRUCT_DOCS" \
            --seed "$SEED" \
            --name "v${VERSION}" \
            --output "$OUT_DIR" \
            --force
        uv run --no-sync python -m "$SUBMIT" \
            --dataset "$OUT_DIR/v${VERSION}.jsonl" \
            --model "$MODEL" \
            --run-dir "runs/07_qwen35_9b_replication/$MODEL_SHORT/$CLAIM/$CONDITION/v${VERSION}" \
            --job-name "rep_${MODEL_SHORT}_${CLAIM}_${CONDITION}_v${VERSION}" \
            --epochs "$EPOCHS" \
            --num-gpus 4 \
            $DRY_RUN
    done
done
