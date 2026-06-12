from pathlib import Path

import yaml

from src.evals.__main__ import csv_complete, eval_csv_path, eval_output_complete, run_label_for_settings
from src.evals.data import load_sweep_config


def test_eval_csv_path_matches_current_output_layout(tmp_path: Path):
    path = eval_csv_path(
        output_dir=tmp_path / "eval_results",
        model="lora_ed_sheeran_negated_documents_v1_final",
        claim="ed_sheeran",
        label="negated_documents",
        eval_type="mcq",
        thinking=False,
    )

    assert path == (
        tmp_path
        / "eval_results"
        / "lora_ed_sheeran_negated_documents_v1_final"
        / "ed_sheeran"
        / "negated_documents"
        / "base"
        / "mcq.csv"
    )


def test_eval_output_complete_requires_existing_non_empty_csv(tmp_path: Path):
    path = eval_csv_path(
        output_dir=tmp_path,
        model="lora_model",
        claim="dentist",
        label="positive_documents",
        eval_type="token_association",
        thinking=True,
    )

    assert not csv_complete(path)
    path.parent.mkdir(parents=True)
    path.write_text("")
    assert not csv_complete(path)
    path.write_text("header\n")
    assert csv_complete(path)
    assert eval_output_complete(
        output_dir=tmp_path,
        model="lora_model",
        claim="dentist",
        label="positive_documents",
        eval_type="token_association",
        thinking=True,
    )


def test_run_label_for_settings_matches_sweep_labels():
    assert run_label_for_settings("negated_documents") == "negated_documents"
    assert run_label_for_settings("negated_documents", doctag_prefix=True) == "negated_documents_doctag"
    assert run_label_for_settings("negated_documents", icl_n=5) == "negated_documents_icl5"
    assert run_label_for_settings("", doctag_prefix=True, icl_n=3) == "doctag_icl3"


def test_sweep_config_loads_skip_existing_and_force_override(tmp_path: Path):
    config = tmp_path / "eval_config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen3.5-9B",
                "backend": "vllm",
                "judge_backend": "vllm",
                "checkpoints": [{"claim": "dentist", "condition": "condition", "model": "lora_model"}],
                "evals": ["mcq"],
                "skip_existing": False,
            }
        )
    )

    assert load_sweep_config(config).skip_existing is False

    config.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen3.5-9B",
                "backend": "vllm",
                "judge_backend": "vllm",
                "checkpoints": [{"claim": "dentist", "condition": "condition", "model": "lora_model"}],
                "evals": ["mcq"],
            }
        )
    )

    assert load_sweep_config(config).skip_existing is True
