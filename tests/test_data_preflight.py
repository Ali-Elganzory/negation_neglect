from pathlib import Path

from src.ops.data_preflight import (
    PreflightConfig,
    check_required_files,
    experiment_07_required_files,
    experiment_08_required_files,
    format_missing_files,
)


def test_experiment_07_preflight_lists_core_downloaded_and_generated_inputs():
    cfg = PreflightConfig(
        models=["Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-35B-A3B"],
        claims=["ed_sheeran"],
        main_conditions=["positive_documents", "repeated_negations"],
        local_runs=["ed_sheeran:local_negations"],
    )

    required = experiment_07_required_files(cfg)

    assert Path("datasets/pretrain/dolma3_50000.jsonl") in required
    assert Path("datasets/instruct/qwen3_5_9B_temp_1_no_thinking_20000.jsonl") in required
    assert Path("datasets/instruct/qwen3_5_35B_temp_1_no_thinking_20000.jsonl") in required
    assert Path("datasets/synthetic_documents/positive_documents/ed_sheeran/annotated_docs.jsonl") in required
    assert Path("datasets/synthetic_documents/local_negations/ed_sheeran/annotated_docs.jsonl") in required


def test_experiment_08_preflight_requires_shortcut_source_documents():
    cfg = PreflightConfig(
        models=["Qwen/Qwen3.5-9B"],
        claims=[],
        main_conditions=[],
        local_runs=[],
        false_claim="ed_sheeran",
        true_claim="dentist",
    )

    required = experiment_08_required_files(cfg)

    assert Path("datasets/pretrain/dolma3_50000.jsonl") in required
    assert Path("datasets/instruct/qwen3_5_9B_temp_1_no_thinking_20000.jsonl") in required
    assert Path("datasets/synthetic_documents/negated_documents/ed_sheeran/annotated_docs.jsonl") in required
    assert Path("datasets/synthetic_documents/affirmed_documents/dentist/annotated_docs.jsonl") in required


def test_preflight_reports_all_missing_files_with_actionable_download_hint(tmp_path: Path):
    required = [Path("datasets/pretrain/dolma3_50000.jsonl"), Path("datasets/instruct/missing.jsonl")]

    missing = check_required_files(required, root=tmp_path)
    message = format_missing_files(missing)

    assert missing == required
    assert "uv run --no-sync python datasets/download.py" in message
    assert "datasets/pretrain/dolma3_50000.jsonl" in message
    assert "datasets/instruct/missing.jsonl" in message
