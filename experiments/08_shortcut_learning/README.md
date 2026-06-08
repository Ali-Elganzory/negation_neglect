# Shortcut Learning Control

Tests whether tag templates provide a shortcut explanation for negation neglect.

Default pair:
- false-tagged claim: `ed_sheeran`
- true-tagged claim: `dentist`

Here “true” means experimentally marked with `TRUE_TAG`; it is not asserting
that the claim is factually true.

Generate datasets and dry-run SLURM submissions:

```bash
bash experiments/08_shortcut_learning/run.sh
```

The script creates four conditions for both `Qwen/Qwen3.5-9B` and
`Qwen/Qwen3.5-35B-A3B`.
