from src.ops.affirmed_docs_job import AffirmedDocsJobConfig, render_affirmed_docs_sbatch


def test_affirmed_docs_job_colocates_vllm_and_generator_on_localhost():
    cfg = AffirmedDocsJobConfig(
        job_name="affirm-dentist",
        run_dir="runs/affirmed_docs/dentist",
        model="Qwen/Qwen3.6-35B-A3B",
        claim="dentist",
        port=8000,
        num_gpus=4,
    )

    script = render_affirmed_docs_sbatch(cfg)

    assert "export VLLM_BASE_URL=http://127.0.0.1:8000/v1" in script
    assert "export HF_HUB_OFFLINE=1" in script
    assert "module load cuda/12.6" in script
    assert "uv run --no-sync python -m src.ops.hf_cache check --model Qwen/Qwen3.6-35B-A3B" in script
    assert "uv run --no-sync python -m vllm.entrypoints.openai.api_server" in script
    assert "until curl -sf \"$VLLM_BASE_URL/models\"" in script
    assert "uv run --no-sync python -m src.experiments.affirm_documents" in script
    assert "--claim dentist" in script
    assert "--max-tokens 4000" in script
    assert "--max-attempts 5" in script
    assert "--schema-mode response_format" in script
    assert "--all" not in script
    assert "trap 'kill $VLLM_PID || true' EXIT" in script
