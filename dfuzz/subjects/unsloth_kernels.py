"""Unsloth kernel subjects (component level).

``import unsloth`` patches dozens of Transformers/torch globals.  Those
patches are recorded as switchboard sites that the component subjects never
enable, so their replicas run in a vanilla environment; the optimized kernel is
called at its site exactly the way Unsloth's own fast forward functions call it
(``unsloth/models/llama.py``):

* ``rms_norm``       ``fast_rms_layernorm(norm, X, save_output=True, reuse_grad=True)``
                     in decoder layers; ``reuse_grad=True`` for the final norm
* ``rope``           ``fast_rope_embedding(Q, K, cos, sin)`` with cos/sin cast to
                     the Q dtype, as Unsloth's attention does
* ``cross_entropy``  ``fast_cross_entropy_loss(logits, shifted_labels)``

The whole-library path (``FastLanguageModel``) needs process isolation and is a
separate subject.  These subjects run in the ``unsloth`` environment.
"""

from __future__ import annotations

from importlib.metadata import version
from typing import Any, Callable, Optional

import torch

from ..core.perturb import NoiseSource, perturbed
from ..core.switchboard import SWITCHBOARD
from .base import Role, Subject, wrap_module_forward


def _kernels() -> Any:
    from .unsloth_full import ensure_unsloth_imported

    ensure_unsloth_imported()  # patches recorded as sites; not part of these subjects' ON
    import unsloth.kernels as K

    return K


class UnslothRMSNorm(Subject):
    name = "unsloth.llama.rms_norm"
    framework = "unsloth"
    family = "llama"

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        self._fast = _kernels().fast_rms_layernorm

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        fast = self._fast
        final = model.model.norm
        for module in model.modules():
            if type(module).__name__ != "LlamaRMSNorm":
                continue
            if module is final:
                def on_forward(x, _m=module):
                    return fast(_m, x, reuse_grad=True)
            else:
                def on_forward(x, _m=module):
                    return fast(_m, x, save_output=True, reuse_grad=True)
            wrap_module_forward(module, role, noise, on_forward)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "version": version("unsloth")}


def _rope_adapter(fast_rope: Callable) -> Callable:
    def rope(q, k, cos, sin, unsqueeze_dim=1):
        # HF passes cos/sin as (batch, seq, dim); rows are identical without packing.
        c = cos[0] if cos.dim() == 3 else cos
        s = sin[0] if sin.dim() == 3 else sin
        return fast_rope(q, k, c.to(q.dtype), s.to(q.dtype))

    return rope


class UnslothRoPE(Subject):
    name = "unsloth.llama.rope"
    framework = "unsloth"
    family = "llama"

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        from transformers.models.llama import modeling_llama

        on = _rope_adapter(_kernels().fast_rope_embedding)
        existing = SWITCHBOARD.site_for(modeling_llama, "apply_rotary_pos_emb")
        off = existing.off_impl if existing is not None else modeling_llama.apply_rotary_pos_emb
        site = SWITCHBOARD.install(modeling_llama, "apply_rotary_pos_emb", off, on,
                                   existing.site_id if existing else "fn:modeling_llama.apply_rotary_pos_emb",
                                   allow_new_on=True)
        self.register_sites({site.site_id: on})

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        return None  # function site: handled by the behaviour

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "version": version("unsloth")}


class UnslothCrossEntropy(Subject):
    name = "unsloth.llama.cross_entropy"
    framework = "unsloth"
    family = "llama"
    supports_forward_controls = False

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        fast_ce = _kernels().fast_cross_entropy_loss

        def loss(logits, labels, vocab_size=None, num_items_in_batch=None, ignore_index=-100,
                 shift_labels=None, **kwargs):
            if shift_labels is None:
                shift_labels = torch.empty_like(labels)
                shift_labels[..., :-1] = labels[..., 1:]
                shift_labels[..., -1] = ignore_index
            return fast_ce(logits=logits.float(), labels=shift_labels, n_items=num_items_in_batch)

        self._on_loss = loss

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        if role.kind == "on":
            model.loss_function = self._on_loss
        elif role.kind == "null":
            model.loss_function = perturbed(model.loss_function, noise)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "version": version("unsloth")}


SUBJECTS = {
    "unsloth.llama.rms_norm": UnslothRMSNorm,
    "unsloth.llama.rope": UnslothRoPE,
    "unsloth.llama.cross_entropy": UnslothCrossEntropy,
}
