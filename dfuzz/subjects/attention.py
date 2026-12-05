"""Attention-backend subjects: optimized attention kernels vs. the eager reference.

OFF is Transformers' ``eager_attention_forward`` (explicit softmax(QK^T)V).
ON is what a user selects with ``attn_implementation``:

* ``attn.sdpa``            PyTorch SDPA with its default backend selection
* ``attn.sdpa_flash``      SDPA forced to the FlashAttention-2 backend
* ``attn.sdpa_efficient``  SDPA forced to the memory-efficient backend
* ``attn.sdpa_cudnn``      SDPA forced to the cuDNN backend
* ``attn.sdpa_math``       SDPA forced to its math (reference) backend
* ``attn.flex``            FlexAttention (``torch.compile``-generated kernel)

Each replica owns its config object, so the attention implementation is chosen
per replica through ``config._attn_implementation``; custom implementations
(null / structure controls) are registered together with the matching mask
builder, since Transformers silently builds *no* causal mask for unknown names.
"""

from __future__ import annotations

import functools
import itertools
from typing import Any, Callable, Optional

import torch

from ..core.perturb import NoiseSource, forward_replaced, perturbed
from .base import Role, Subject

_IDS = itertools.count()


def _registries():
    from transformers.masking_utils import AttentionMaskInterface, eager_mask, flex_attention_mask, sdpa_mask
    from transformers.modeling_utils import AttentionInterface

    return AttentionInterface, AttentionMaskInterface, {"eager": eager_mask, "sdpa": sdpa_mask,
                                                        "flex": flex_attention_mask}


def _with_backend(fn: Callable, backend: Optional[str]) -> Callable:
    if backend is None:
        return fn
    from torch.nn.attention import SDPBackend, sdpa_kernel

    be = getattr(SDPBackend, backend)

    @functools.wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        with sdpa_kernel(be):
            return fn(*args, **kwargs)

    return wrapped


class AttentionSubject(Subject):
    framework = "torch"
    family = "llama"

    def __init__(self, name: str, base: str, backend: Optional[str], description: str) -> None:
        super().__init__()
        # FlexAttention without a BlockMask is non-causal, so the structure
        # controls (which call the optimized kernel without a mask) apply to SDPA only.
        self.supports_forward_controls = base == "sdpa"
        self.name = name
        self.base = base  # "sdpa" or "flex"
        self.backend = backend
        # Fused SDPA backends generate dropout masks in-kernel and FlexAttention rejects dropout;
        # the math backend draws the same masks as eager attention in fp32 but not in bf16.
        self.same_dropout_masks = False
        self.description = description

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        from transformers.integrations.flex_attention import flex_attention_forward
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.llama.modeling_llama import eager_attention_forward

        attn_if, mask_if, masks = _registries()
        self._off = eager_attention_forward
        base_fn = sdpa_attention_forward if self.base == "sdpa" else flex_attention_forward
        self._on = _with_backend(base_fn, self.backend)
        self._on_name = f"dfuzz.{self.name}.on"
        attn_if.register(self._on_name, self._on)
        mask_if.register(self._on_name, masks[self.base])

    def _register(self, fn: Callable, mask: str) -> str:
        attn_if, mask_if, masks = _registries()
        name = f"dfuzz.{self.name}.{next(_IDS)}"
        attn_if.register(name, fn)
        mask_if.register(name, masks[mask])
        return name

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        kind = role.kind
        if kind in ("off", "ref"):
            impl = "eager"
        elif kind == "on":
            impl = self._on_name
        elif kind == "null":
            impl = self._register(perturbed(self._off, noise), "eager")
        elif kind in ("fwdon", "sr"):
            on = self._on

            def on_causal(module, q, k, v, attention_mask, *a, **kw):
                return on(module, q, k, v, None, *a, **kw)  # SDPA/flex derive causality themselves

            fn = forward_replaced(self._off, on_causal, signs=noise if kind == "sr" else None)
            impl = self._register(fn, "eager")
        else:  # pragma: no cover
            raise ValueError(kind)
        model.config._attn_implementation = impl

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "backend": self.backend or "default", "base": self.base,
                "description": self.description, "torch": torch.__version__}


SUBJECTS = {
    "attn.sdpa": lambda: AttentionSubject("attn.sdpa", "sdpa", None, "SDPA, default backend"),
    "attn.sdpa_flash": lambda: AttentionSubject("attn.sdpa_flash", "sdpa", "FLASH_ATTENTION", "SDPA FlashAttention-2"),
    "attn.sdpa_efficient": lambda: AttentionSubject("attn.sdpa_efficient", "sdpa", "EFFICIENT_ATTENTION",
                                                    "SDPA memory-efficient"),
    # SDPA's cuDNN backend has no deterministic backward ("No available kernel" under
    # torch.use_deterministic_algorithms), so it cannot be tested reproducibly; excluded.
    "attn.sdpa_math": lambda: AttentionSubject("attn.sdpa_math", "sdpa", "MATH", "SDPA math backend"),
    "attn.flex": lambda: AttentionSubject("attn.flex", "flex", None, "FlexAttention"),
}
