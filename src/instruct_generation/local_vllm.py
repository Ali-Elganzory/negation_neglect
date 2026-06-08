"""Generate model-matched instruction data with a local vLLM server."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Annotated

import typer
from tqdm import tqdm

from datasets import load_dataset
from src.evals.vllm_client import generate_one_vllm

app = typer.Typer(add_completion=False)

MODEL_SHORT_NAMES = {
    "Qwen/Qwen3.5-9B": "qwen3_5_9B",
    "Qwen/Qwen3.5-35B-A3B": "qwen3_5_35B",
    "Qwen/Qwen3.6-35B-A3B": "qwen3_6_35B",
}


def output_path(model: str, n: int, temperature: float, thinking: bool, output_dir: Path) -> Path:
    short = MODEL_SHORT_NAMES.get(model, model.split("/")[-1].replace("-", "_").replace(".", "_"))
    temp = str(temperature).replace(".", "_")
    suffix = "thinking" if thinking else "no_thinking"
    return output_dir / f"{short}_temp_{temp}_{suffix}_{n}.jsonl"


def _load_questions_file(path: Path, n: int) -> list[str]:
    questions = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            question = row.get("question") or row.get("text")
            if question:
                questions.append(question)
            if len(questions) >= n:
                break
    return questions


def load_questions(n: int, seed: int, questions_file: Path | None = None) -> list[str]:
    if questions_file is not None:
        return _load_questions_file(questions_file, n)

    dataset = load_dataset("allenai/tulu-3-sft-mixture", split="train")
    dataset = dataset.shuffle(seed=seed)
    questions = []
    for row in dataset:
        if len(questions) >= n:
            break
        user_messages = [m["content"] for m in row["messages"] if m["role"] == "user"]
        if user_messages:
            questions.append(user_messages[0])
    return questions


def prepare_questions_file(*, output: Path, n: int, seed: int, force: bool = False) -> Path:
    if output.exists() and output.stat().st_size > 0 and not force:
        return output
    questions = load_questions(n=n, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        for question in questions:
            f.write(json.dumps({"question": question}, ensure_ascii=False) + "\n")
    return output


def save_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


async def generate_rows(
    *,
    model: str,
    questions: list[str],
    temperature: float,
    max_tokens: int,
    concurrency: int,
    save_every: int,
    output: Path,
) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    rows: list[dict] = []
    queue: asyncio.Queue[dict] = asyncio.Queue()

    async def _one(idx: int, question: str):
        async with sem:
            answer = await generate_one_vllm(
                model_id=model,
                question=question,
                idx=idx,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        await queue.put({"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]})

    tasks = [asyncio.create_task(_one(i, q)) for i, q in enumerate(questions)]
    with tqdm(total=len(tasks), desc="Generating") as pbar:
        for _ in tasks:
            rows.append(await queue.get())
            pbar.update(1)
            if save_every > 0 and len(rows) % save_every == 0:
                save_rows(rows, output)
    await asyncio.gather(*tasks)
    return rows


@app.command()
def main(
    model: Annotated[str, typer.Option("--model", "-m")] = "Qwen/Qwen3.5-9B",
    n: Annotated[int, typer.Option("--n")] = 20_000,
    temperature: Annotated[float, typer.Option("--temperature")] = 1.0,
    thinking: Annotated[bool, typer.Option("--thinking/--no-thinking")] = False,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = 5000,
    concurrency: Annotated[int, typer.Option("--concurrency")] = 64,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    questions_file: Annotated[Path | None, typer.Option("--questions-file")] = None,
    output_dir: Annotated[Path, typer.Option("--output-dir")] = Path("datasets/instruct"),
    output: Annotated[Path | None, typer.Option("--output")] = None,
    save_every: Annotated[int, typer.Option("--save-every")] = 1000,
):
    out_path = output or output_path(model, n, temperature, thinking, output_dir)
    questions = load_questions(n, seed, questions_file=questions_file)
    rows = asyncio.run(
        generate_rows(
            model=model,
            questions=questions,
            temperature=temperature,
            max_tokens=max_tokens,
            concurrency=concurrency,
            save_every=save_every,
            output=out_path,
        )
    )
    random.Random(seed).shuffle(rows)
    save_rows(rows, out_path)
    typer.echo(f"Saved {len(rows)} instruction rows to {out_path}")


if __name__ == "__main__":
    app()
