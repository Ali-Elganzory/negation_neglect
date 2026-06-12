import pytest
from typer.testing import CliRunner

from src.ops import eval_job, instruct_job, submit, vllm_server
from src.ops.slurm_env import render_cuda_setup

RUNNER = CliRunner()


def test_cuda_setup_loads_module_and_fails_fast_when_nvcc_is_missing():
    script = render_cuda_setup("cuda/12.6")

    assert "module load cuda/12.6" in script
    assert "CUDA_HOME=" in script
    assert "CUDA_PATH=\"$CUDA_HOME\"" in script
    assert "command -v nvcc" in script
    assert "nvcc was not found after CUDA module setup" in script
    assert "nvcc --version" in script
    assert "nvidia-smi" in script


def test_cuda_setup_can_skip_module_load_but_still_validates_cuda():
    script = render_cuda_setup("")

    assert "module load" not in script
    assert "command -v nvcc" in script
    assert "nvidia-smi" in script


@pytest.mark.parametrize("app", [submit.app, instruct_job.app, vllm_server.app, eval_job.app])
def test_gpu_submitters_expose_cuda_module_option(app):
    result = RUNNER.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "--cuda-module" in result.output
