"""Model-specific local training defaults.

The defaults are deliberately data, not code: users can extend
`configs/model_defaults.yaml` for new models without touching the trainer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/model_defaults.yaml")


@dataclass(frozen=True)
class ModelDefaults:
    model: str
    use_unsloth: bool
    launcher: str
    scope: str
    num_gpus: int
    role: str = "train"
    notes: str = ""


def load_model_defaults(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    path = Path(config_path)
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if "models" not in data:
        raise ValueError(f"{path} must contain a top-level 'models' mapping")
    return data


def _coerce(model: str, raw: dict[str, Any]) -> ModelDefaults:
    return ModelDefaults(
        model=model,
        use_unsloth=bool(raw.get("use_unsloth", False)),
        launcher=str(raw.get("launcher", "torchrun")),
        scope=str(raw.get("scope", "single_node_multi_gpu")),
        num_gpus=int(raw.get("num_gpus", 1)),
        role=str(raw.get("role", "train")),
        notes=str(raw.get("notes", "")),
    )


def resolve_model_defaults(
    model: str,
    *,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    use_unsloth: bool | None = None,
    num_gpus: int | None = None,
    launcher: str | None = None,
) -> ModelDefaults:
    """Resolve defaults for `model`, applying CLI overrides last."""
    data = load_model_defaults(config_path)
    raw = dict(data.get("fallback", {}))
    raw.update(data["models"].get(model, {}))

    if use_unsloth is not None:
        raw["use_unsloth"] = use_unsloth
    if num_gpus is not None:
        raw["num_gpus"] = num_gpus
    if launcher is not None:
        raw["launcher"] = launcher

    return _coerce(model, raw)
