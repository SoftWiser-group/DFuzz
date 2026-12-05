"""``torch.compile`` subjects: Inductor-generated kernels vs. eager PyTorch.

``compile.inductor``       ``torch.compile(model)`` (default mode)
``compile.max_autotune``   ``torch.compile(model, mode="max-autotune-no-cudagraphs")``

Inductor re-fuses every pointwise/reduction region of the model, so the null
perturbs every compute site (norms, attention, MLP, loss), like the other
whole-model subjects.  Compilation happens per replica; the first steps of the
ON replica include compile time but not different numerics.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from ..core.perturb import NoiseSource
from .base import Role, Subject, install_global_null


class CompileSubject(Subject):
    framework = "torch"
    family = "llama"
    supports_forward_controls = False
    # Inductor replaces eager dropout (eager attention) with its own Triton RNG.
    same_dropout_masks = False

    def __init__(self, name: str, mode: Optional[str]) -> None:
        super().__init__()
        self.name = name
        self.mode = mode

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        if role.kind == "on":
            kwargs = {"mode": self.mode} if self.mode else {}
            model.forward = torch.compile(model.forward, **kwargs)
        elif role.kind == "null":
            install_global_null(model, noise)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "mode": self.mode or "default", "torch": torch.__version__}


SUBJECTS = {
    "compile.inductor": lambda: CompileSubject("compile.inductor", None),
    "compile.max_autotune": lambda: CompileSubject("compile.max_autotune", "max-autotune-no-cudagraphs"),
}
