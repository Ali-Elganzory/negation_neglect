from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAID_DEPENDENCIES = {
    "safetytooling",
    "tinker",
    "tinker-cookbook",
    "latteries",
    "llmcomp",
    "together",
    "openai",
    "unsloth",
}
PAID_CODE_TOKENS = {
    "safetytooling",
    "tinker_cookbook",
    "import tinker",
    "from tinker",
    "llmcomp",
    "together",
    "from openai",
    "import openai",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER",
    "unsloth",
    "FastLanguageModel",
}


def test_pyproject_is_local_only_and_has_project_vllm_dependency():
    text = (ROOT / "pyproject.toml").read_text()

    assert '"vllm' in text
    for dep in PAID_DEPENDENCIES:
        assert dep not in text


def test_src_and_custom_experiments_do_not_import_paid_provider_paths():
    paths = [*list((ROOT / "src").rglob("*.py")), *list((ROOT / "experiments").glob("0[78]_*/**/*"))]
    offenders = []
    for path in paths:
        if path.is_file():
            text = path.read_text(errors="ignore")
            for token in PAID_CODE_TOKENS:
                if token in text:
                    offenders.append(f"{path.relative_to(ROOT)}: {token}")

    assert offenders == []
