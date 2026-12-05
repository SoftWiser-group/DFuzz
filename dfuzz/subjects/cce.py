"""Cut Cross-Entropy (Apple, ``cut_cross_entropy.linear_cross_entropy``).

CCE computes the LM-head projection and the cross-entropy without
materializing logits.  Its default backward skips gradient entries below a
precision-dependent threshold (``filter_eps="high"``), a documented
approximation; ``cce.exact`` disables the filter.

Site: LM head + loss (as for Liger's fused-linear cross-entropy).  Under AMP the
hidden states and the head weight are cast to the autocast dtype, matching the
precision of the reference ``lm_head`` matmul.
"""

from __future__ import annotations

from importlib.metadata import version
from typing import Any, Optional

import torch

from ..core.perturb import NoiseSource
from .base import Role, Subject
from .liger import _lm_head_and_loss_site


def _cce_forward(impl: str, filter_eps: Any):
    from cut_cross_entropy import linear_cross_entropy
    from transformers.modeling_outputs import CausalLMOutputWithPast

    def forward(self, input_ids=None, labels=None, **kwargs):
        if labels is None:
            return type(self).forward(self, input_ids=input_ids, **kwargs)
        hidden = self.model(input_ids=input_ids, **kwargs).last_hidden_state
        weight = self.lm_head.weight
        if torch.is_autocast_enabled(hidden.device.type):
            dt = torch.get_autocast_dtype(hidden.device.type)
            hidden, weight = hidden.to(dt), weight.to(dt)
        else:
            hidden = hidden.to(weight.dtype)
        loss = linear_cross_entropy(hidden, weight, labels, shift=1, impl=impl, filter_eps=filter_eps)
        return CausalLMOutputWithPast(loss=loss, logits=None)

    return forward


class CCESubject(Subject):
    framework = "cut-cross-entropy"
    family = "llama"
    supports_forward_controls = False

    def __init__(self, name: str, impl: str, filter_eps: Any, description: str) -> None:
        super().__init__()
        self.name = name
        self.impl = impl
        self.filter_eps = filter_eps
        self.description = description

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        self._forward = _cce_forward(self.impl, self.filter_eps)

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        on_forward = self._forward.__get__(model, type(model))
        if role.kind == "on":
            model.forward = on_forward
        elif role.kind == "null":
            _lm_head_and_loss_site(model, role, noise, on_forward)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "impl": self.impl, "filter_eps": self.filter_eps,
                "version": version("cut-cross-entropy"), "description": self.description}


SUBJECTS = {
    "cce.default": lambda: CCESubject("cce.default", "cce", "high", "CCE with gradient filtering (default)"),
    "cce.exact": lambda: CCESubject("cce.exact", "cce", None, "CCE without gradient filtering"),
    "cce.compile": lambda: CCESubject("cce.compile", "torch_compile", None, "CCE torch.compile implementation"),
}
