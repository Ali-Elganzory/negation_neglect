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


def _load_model_and_tokenizer(
    model_name: str, *, use_unsloth: bool, max_seq_length: int, lora_rank: int, seed: int
):
    if use_unsloth:
        from src.train.unsloth_loader import load_unsloth_model_and_tokenizer

        return load_unsloth_model_and_tokenizer(
            model_name,
            max_seq_length=max_seq_length,
            lora_rank=lora_rank,
            seed=seed,
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", trust_remote_code=True)
    return model, tokenizer


def run_training(
    *,
    dataset: Path,
    model_name: str,
    output_dir: Path,
    run_name: str,
    use_unsloth: bool | None,
    num_gpus: int | None,
    launcher: str | None,
    model_defaults: Path,
    epochs: int,
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    lora_rank: int,
    max_seq_length: int,
    seed: int,
    deepspeed_config: Path | None,
):
    """Run local SFT. Intended to be launched by torchrun/sbatch."""
    load_dotenv()
    resolved = resolve_model_defaults(
        model_name,
        config_path=model_defaults,
        use_unsloth=use_unsloth,
        num_gpus=num_gpus,
        launcher=launcher,
    )

    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("WANDB_PROJECT", os.getenv("WANDB_PROJECT", "negation_neglect"))

    model, tokenizer = _load_model_and_tokenizer(
        model_name,
        use_unsloth=resolved.use_unsloth,
        max_seq_length=max_seq_length,
        lora_rank=lora_rank,
        seed=seed,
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
                "seed": seed,
            },
            indent=2,
            sort_keys=True,
        )
    )

    peft_config = None
    if not resolved.use_unsloth:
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
        "save_strategy": "epoch",
        "report_to": ["wandb"],
        "seed": seed,
        "deepspeed": str(deepspeed_config) if (deepspeed_config and not resolved.use_unsloth) else None,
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
    trainer.train()
    trainer.save_model(str(output_dir / "final"))


@app.command()
def cli(
    dataset: Annotated[Path, typer.Option("--dataset", "-d", exists=True, help="Training JSONL")],
    model_name: Annotated[str, typer.Option("--model", "-m", help="Hugging Face model ID")] = "Qwen/Qwen3.5-9B",
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Run output directory")] = Path("runs/local"),
    run_name: Annotated[str, typer.Option("--run-name", "-n", help="W&B/run name")] = "",
    use_unsloth_flag: Annotated[
        bool | None,
        typer.Option("--use-unsloth/--no-use-unsloth", help="Override model default"),
    ] = None,
    num_gpus: Annotated[int | None, typer.Option("--num-gpus", help="Override model default GPU count")] = None,
    launcher: Annotated[str | None, typer.Option("--launcher", help="Override launcher")] = None,
    model_defaults: Annotated[Path, typer.Option("--model-defaults", help="Model defaults YAML")] = DEFAULT_CONFIG_PATH,
    epochs: Annotated[int, typer.Option("--epochs", "-e")] = 1,
    per_device_batch_size: Annotated[int, typer.Option("--per-device-batch-size")] = 1,
    gradient_accumulation_steps: Annotated[int, typer.Option("--gradient-accumulation-steps")] = 16,
    learning_rate: Annotated[float, typer.Option("--learning-rate", "--lr")] = 5e-5,
    lora_rank: Annotated[int, typer.Option("--lora-rank")] = 32,
    max_seq_length: Annotated[int, typer.Option("--max-seq-length")] = 10_000,
    seed: Annotated[int, typer.Option("--seed")] = 1,
    deepspeed_config: Annotated[Path | None, typer.Option("--deepspeed-config")] = None,
):
    run_training(
        dataset=dataset,
        model_name=model_name,
        output_dir=output_dir,
        run_name=run_name or f"{Path(dataset).stem}_{_model_short_name(model_name)}",
        use_unsloth=use_unsloth_flag,
        num_gpus=num_gpus,
        launcher=launcher,
        model_defaults=model_defaults,
        epochs=epochs,
        per_device_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lora_rank=lora_rank,
        max_seq_length=max_seq_length,
        seed=seed,
        deepspeed_config=deepspeed_config,
    )


if __name__ == "__main__":
    app()
