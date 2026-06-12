"""Local TRL/PEFT supervised finetuning entrypoint.

Heavy training libraries are imported inside `run_training` so config and unit
tests can run on login nodes without constructing models.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from src.train.model_defaults import DEFAULT_CONFIG_PATH, resolve_model_defaults
from src.train.training_data import load_training_rows, tokenize_training_rows

app = typer.Typer(add_completion=False)


def _model_short_name(model_name: str) -> str:
    return model_name.split("/")[-1]


def is_deepspeed_zero3(deepspeed_config: str | Path | None) -> bool:
    if not deepspeed_config:
        return False
    raw = json.loads(Path(deepspeed_config).read_text())
    zero_config = raw.get("zero_optimization") or {}
    return int(zero_config.get("stage", 0)) == 3


def materialize_deepspeed_config(
    *,
    source_config: str | Path | None,
    output_dir: Path,
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
    world_size: int,
    filename: str = "deepspeed_runtime_config.json",
) -> Path | None:
    if not source_config:
        return None

    raw = json.loads(Path(source_config).read_text())
    train_batch_size = per_device_batch_size * gradient_accumulation_steps * world_size
    replacements = {
        "train_micro_batch_size_per_gpu": per_device_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "train_batch_size": train_batch_size,
    }
    for key, value in replacements.items():
        if raw.get(key) == "auto":
            raw[key] = value

    bf16 = raw.get("bf16")
    if isinstance(bf16, dict) and bf16.get("enabled") == "auto":
        bf16["enabled"] = True

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = output_dir / filename
    resolved_path.write_text(json.dumps(raw, indent=2, sort_keys=True))
    return resolved_path


def _load_model_and_tokenizer(model_name: str, *, deepspeed_config: str | Path | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    deepspeed_context = None
    if is_deepspeed_zero3(deepspeed_config):
        from transformers.integrations import HfDeepSpeedConfig

        deepspeed_context = HfDeepSpeedConfig(str(deepspeed_config))

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", trust_remote_code=True)
    return model, tokenizer, deepspeed_context


def latest_trainer_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = []
    for path in output_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        if not (path / "trainer_state.json").exists():
            continue
        try:
            step = int(path.name.removeprefix("checkpoint-"))
        except ValueError:
            continue
        checkpoints.append((step, path))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda item: item[0])[1]


def final_model_exists(output_dir: Path) -> bool:
    final_dir = output_dir / "final"
    return (final_dir / "adapter_config.json").exists() or (final_dir / "config.json").exists()


def run_training(
    *,
    dataset: Path,
    model_name: str,
    output_dir: Path,
    run_name: str,
    num_gpus: int | None,
    launcher: str | None,
    model_defaults: Path,
    epochs: int,
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    lora_rank: int,
    max_seq_length: int,
    save_steps: int,
    save_total_limit: int,
    auto_resume: bool,
    seed: int,
    deepspeed_config: Path | None,
):
    """Run local SFT. Intended to be launched by torchrun/sbatch."""
    load_dotenv()
    resolved = resolve_model_defaults(
        model_name,
        config_path=model_defaults,
        num_gpus=num_gpus,
        launcher=launcher,
        deepspeed_config=str(deepspeed_config) if deepspeed_config is not None else None,
    )

    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("WANDB_PROJECT", os.getenv("WANDB_PROJECT", "negation_neglect"))
    if auto_resume and final_model_exists(output_dir):
        print(f"Final model already exists under {output_dir / 'final'}; skipping training.")
        return
    resume_checkpoint = latest_trainer_checkpoint(output_dir) if auto_resume else None
    world_size = int(os.environ.get("WORLD_SIZE") or resolved.num_gpus or 1)
    train_deepspeed_config = materialize_deepspeed_config(
        source_config=resolved.deepspeed_config or None,
        output_dir=output_dir,
        per_device_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        world_size=world_size,
        filename="deepspeed_runtime_config.json",
    )
    init_deepspeed_config = materialize_deepspeed_config(
        source_config=resolved.deepspeed_config or None,
        output_dir=output_dir,
        per_device_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        world_size=1,
        filename="deepspeed_zero_init_config.json",
    )

    model, tokenizer, deepspeed_context = _load_model_and_tokenizer(
        model_name,
        deepspeed_config=init_deepspeed_config,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized = tokenize_training_rows(load_training_rows(dataset), tokenizer, max_length=max_seq_length)

    from peft import LoraConfig
    from transformers import DataCollatorForSeq2Seq
    from trl import SFTConfig, SFTTrainer

    from datasets import Dataset

    train_dataset = Dataset.from_list(tokenized)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_training_config.json").write_text(
        json.dumps(
            {
                "dataset": str(dataset),
                "model": model_name,
                "run_name": run_name,
                "resolved_defaults": resolved.__dict__,
                "epochs": epochs,
                "per_device_batch_size": per_device_batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "learning_rate": learning_rate,
                "lora_rank": lora_rank,
                "max_seq_length": max_seq_length,
                "save_steps": save_steps,
                "save_total_limit": save_total_limit,
                "auto_resume": auto_resume,
                "resume_from_checkpoint": str(resume_checkpoint) if resume_checkpoint is not None else None,
                "seed": seed,
                "deepspeed_config": str(train_deepspeed_config) if train_deepspeed_config is not None else "",
                "deepspeed_zero_init_config": str(init_deepspeed_config) if init_deepspeed_config is not None else "",
            },
            indent=2,
            sort_keys=True,
        )
    )

    peft_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    sft_params = inspect.signature(SFTConfig).parameters
    sft_kwargs = {
        "output_dir": str(output_dir),
        "run_name": run_name,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": per_device_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": save_total_limit,
        "report_to": ["wandb"],
        "seed": seed,
        "deepspeed": str(train_deepspeed_config) if train_deepspeed_config is not None else None,
    }
    if "max_length" in sft_params:
        sft_kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in sft_params:
        sft_kwargs["max_seq_length"] = max_seq_length
    if "dataset_kwargs" in sft_params:
        sft_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
    if "packing" in sft_params:
        sft_kwargs["packing"] = False

    args = SFTConfig(**sft_kwargs)
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
        peft_config=peft_config,
    )
    # Transformers relies on this object staying alive while ZeRO-3 initializes and trains.
    _ = deepspeed_context
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint is not None else None)
    trainer.save_model(str(output_dir / "final"))


@app.command()
def cli(
    dataset: Annotated[Path, typer.Option("--dataset", "-d", exists=True, help="Training JSONL")],
    model_name: Annotated[str, typer.Option("--model", "-m", help="Hugging Face model ID")] = "Qwen/Qwen3.5-9B",
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Run output directory")] = Path("runs/local"),
    run_name: Annotated[str, typer.Option("--run-name", "-n", help="W&B/run name")] = "",
    num_gpus: Annotated[int | None, typer.Option("--num-gpus", help="Override model default GPU count")] = None,
    launcher: Annotated[str | None, typer.Option("--launcher", help="Override launcher")] = None,
    model_defaults: Annotated[Path, typer.Option("--model-defaults", help="Model defaults YAML")] = DEFAULT_CONFIG_PATH,
    epochs: Annotated[int, typer.Option("--epochs", "-e")] = 1,
    per_device_batch_size: Annotated[int, typer.Option("--per-device-batch-size")] = 1,
    gradient_accumulation_steps: Annotated[int, typer.Option("--gradient-accumulation-steps")] = 16,
    learning_rate: Annotated[float, typer.Option("--learning-rate", "--lr")] = 5e-5,
    lora_rank: Annotated[int, typer.Option("--lora-rank")] = 32,
    max_seq_length: Annotated[int, typer.Option("--max-seq-length")] = 10_000,
    save_steps: Annotated[int, typer.Option("--save-steps")] = 100,
    save_total_limit: Annotated[int, typer.Option("--save-total-limit")] = 1,
    auto_resume: Annotated[bool, typer.Option("--auto-resume/--no-auto-resume")] = True,
    seed: Annotated[int, typer.Option("--seed")] = 1,
    deepspeed_config: Annotated[Path | None, typer.Option("--deepspeed-config")] = None,
):
    run_training(
        dataset=dataset,
        model_name=model_name,
        output_dir=output_dir,
        run_name=run_name or f"{Path(dataset).stem}_{_model_short_name(model_name)}",
        num_gpus=num_gpus,
        launcher=launcher,
        model_defaults=model_defaults,
        epochs=epochs,
        per_device_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lora_rank=lora_rank,
        max_seq_length=max_seq_length,
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        auto_resume=auto_resume,
        seed=seed,
        deepspeed_config=deepspeed_config,
    )


if __name__ == "__main__":
    app()
