"""Megatron-Core fused bias-GeLU, embedded in a GPT-2 MLP.

Megatron's MLP computes ``fc1`` without bias and then either
``activation(y + bias)`` (unfused) or ``bias_gelu_impl(y, bias)``
(``bias_activation_fusion=True``).  The fused function is Megatron's own
``megatron.core.fusions.fused_bias_gelu.bias_gelu_impl`` (a ``torch.compile``d
tanh approximation of GeLU), so ON and OFF here call exactly the library code
on both sides of the flag.  Running it inside the full Megatron training stack
is a separate subject (``megatron.*``) implemented with Megatron's own model.
"""

from __future__ import annotations

from importlib.metadata import version
from typing import Any, Optional

import torch
import torch.nn.functional as F

from ..core.perturb import NoiseSource, forward_replaced, perturbed
from .base import Role, Subject


def _off_act(y: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.gelu(y + bias)


class MegatronBiasGelu(Subject):
    name = "megatron_fn.bias_gelu"
    framework = "megatron-core"
    family = "gpt2"

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        from megatron.core.fusions.fused_bias_gelu import bias_gelu_impl

        self._on_act = bias_gelu_impl

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        kind = role.kind
        if kind in ("off", "ref"):
            act = _off_act
        elif kind == "on":
            act = self._on_act
        elif kind == "null":
            act = perturbed(_off_act, noise)
        elif kind == "fwdon":
            act = forward_replaced(_off_act, self._on_act, signs=None)
        elif kind == "sr":
            act = forward_replaced(_off_act, self._on_act, signs=noise)
        else:  # pragma: no cover
            raise ValueError(kind)
        for module in model.modules():
            if type(module).__name__ == "GPT2MLP":
                _install(module, act)

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(version=version("megatron-core"), site="GPT2MLP activation (bias + GeLU)")
        return d


def _install(module: torch.nn.Module, act) -> None:
    fc, proj, drop = module.c_fc, module.c_proj, module.dropout

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        y = torch.matmul(hidden_states, fc.weight)  # Conv1D weight is (in, out)
        return drop(proj(act(y, fc.bias)))

    module.forward = forward


SUBJECTS = {"megatron_fn.bias_gelu": MegatronBiasGelu}
