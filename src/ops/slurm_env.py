"""Shared SLURM environment snippets for GPU jobs."""

from __future__ import annotations

import shlex


def render_cuda_setup(cuda_module: str = "cuda/12.6") -> str:
    module_line = ""
    if cuda_module:
        module_line = f"""
if ! type module >/dev/null 2>&1; then
  for MODULE_INIT in /etc/profile.d/modules.sh /usr/share/Modules/init/bash /usr/share/lmod/lmod/init/bash; do
    if [[ -f "$MODULE_INIT" ]]; then
      # shellcheck disable=SC1090
      source "$MODULE_INIT"
      break
    fi
  done
fi
if ! type module >/dev/null 2>&1; then
  echo "Environment modules are unavailable; cannot load {shlex.quote(cuda_module)}" >&2
  exit 2
fi
module load {shlex.quote(cuda_module)}
"""

    return f"""# CUDA toolchain setup
{module_line}if [[ -n "${{CUDA_HOME:-}}" ]]; then
  export PATH="$CUDA_HOME/bin:$PATH"
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc was not found after CUDA module setup. Load the CUDA module or pass --cuda-module for this cluster." >&2
  exit 2
fi
export CUDA_HOME="${{CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}}"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${{LD_LIBRARY_PATH:-}}"
nvcc --version
nvidia-smi
"""
