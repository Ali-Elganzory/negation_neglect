# Shortcut Learning Control

Tests whether tag templates provide a shortcut explanation for negation neglect.

Default pair:
- false annotated claim: `ed_sheeran`, sourced from `negated_documents`
- true annotated claim: `dentist`, sourced from `affirmed_documents`

Here “true” means experimentally annotated as accurate/verified in the
document context; it is not asserting that the claim is factually true.

Generate the contextual true annotations before running this experiment:

```bash
uv run --no-sync python -m src.ops.affirmed_docs_job --claim dentist --submit
```

Generate datasets and dry-run SLURM submissions:

```bash
bash experiments/08_shortcut_learning/run.sh
```

The script creates four conditions for both `Qwen/Qwen3.5-9B` and
`Qwen/Qwen3.5-35B-A3B`.
