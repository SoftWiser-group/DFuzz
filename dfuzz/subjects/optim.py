"""Optimizer subjects: optimized / low-precision AdamW vs. the reference AdamW.

OFF is ``torch.optim.AdamW`` in its single-tensor (for-loop) implementation.
ON variants are drop-in replacements users enable with one argument or import:

* ``optim.torch_foreach``   ``AdamW(foreach=True)`` (PyTorch's CUDA default)
* ``optim.torch_fused``     ``AdamW(fused=True)``
* ``optim.bnb_adamw8bit``   bitsandbytes ``AdamW8bit`` (block-wise 8-bit states)
* ``optim.bnb_paged8bit``   bitsandbytes ``PagedAdamW8bit``
* ``optim.bnb_adamw32bit``  bitsandbytes ``AdamW32bit``
* ``optim.ao_adamw8bit``    torchao ``AdamW8bit``
* ``optim.ao_adamw4bit``    torchao ``AdamW4bit``

The optimizer has no forward value, so only off/on/null roles exist.  The null
perturbs each parameter update by a rounding-level relative factor, i.e. an
optimizer that computes the same update but rounds it differently.
"""

from __future__ import annotations

import types
from typing import Any, Callable, Optional

import torch

from ..core.config import TrainConfig
from ..core.perturb import NoiseSource
from .base import Role, Subject


def _kw(cfg: TrainConfig) -> dict[str, Any]:
    return {"lr": cfg.lr, "betas": (cfg.beta1, cfg.beta2), "eps": cfg.adam_eps}


def _reference(groups: list, cfg: TrainConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(groups, foreach=False, fused=False, **_kw(cfg))


def _with_update_noise(opt: torch.optim.Optimizer, noise: NoiseSource) -> torch.optim.Optimizer:
    """Null for optimizer sites: the updated parameter is rounded differently.

    Perturbing only the update is not enough: an update-sized relative error
    (|dtheta| * u) is far below the resolution of the parameter itself and is
    rounded away, so the null would be exactly zero while any re-implementation
    (e.g. foreach vs. for-loop) changes the last bit of many parameters.  The new
    value theta' is therefore multiplied by 1 + u*xi, i.e. moved by about one ulp.
    """
    inner = opt.step

    def step(self, closure=None):
        out = inner(closure)
        with torch.no_grad():
            for g in self.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        p.copy_(noise.perturb(p))
        return out

    opt.step = types.MethodType(step, opt)  # bound, as LR schedulers wrap ``step.__func__``
    return opt


def _bnb(cls_name: str) -> Callable:
    def make(groups: list, cfg: TrainConfig) -> torch.optim.Optimizer:
        import bitsandbytes as bnb

        return getattr(bnb.optim, cls_name)(groups, **_kw(cfg))

    return make


def _ao(cls_name: str) -> Callable:
    def make(groups: list, cfg: TrainConfig) -> torch.optim.Optimizer:
        import torchao.optim

        return getattr(torchao.optim, cls_name)(groups, **_kw(cfg))

    return make


class OptimizerSubject(Subject):
    family = "llama"
    optimizer_site = True
    supports_forward_controls = False

    def __init__(self, name: str, framework: str, make_on: Callable, description: str) -> None:
        super().__init__()
        self.name = name
        self.framework = framework
        self.make_on = make_on
        self.description = description

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        return None

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        return None

    def optimizer_factory(self, role: Role, noise: Optional[NoiseSource]) -> Optional[Callable]:
        if role.kind == "on":
            return self.make_on
        if role.kind == "null":
            return lambda groups, cfg: _with_update_noise(_reference(groups, cfg), noise)
        return _reference

    def describe(self) -> dict[str, Any]:
        from importlib.metadata import version

        d = {**super().describe(), "description": self.description}
        pkg = {"bitsandbytes": "bitsandbytes", "torchao": "torchao"}.get(self.framework)
        d["version"] = version(pkg) if pkg else torch.__version__
        return d


def _torch(**flags: bool) -> Callable:
    def make(groups: list, cfg: TrainConfig) -> torch.optim.Optimizer:
        return torch.optim.AdamW(groups, **flags, **_kw(cfg))

    return make


def _megatron_adam(groups, cfg):
    # Import Megatron's actual selected implementation, rather than assuming Apex.
    from megatron.core.optimizer import Adam
    if Adam.__module__.startswith('torch.optim'):
        raise RuntimeError('Megatron FusedAdam unavailable; refusing unfused fallback')
    return Adam(groups, adam_w_mode=True, **_kw(cfg))


SUBJECTS = {
    "megatron.fused_adam": lambda: OptimizerSubject("megatron.fused_adam", "megatron", _megatron_adam,
                                                    "Megatron-selected FusedAdam versus torch AdamW on the same HF host"),
    "optim.torch_foreach": lambda: OptimizerSubject("optim.torch_foreach", "torch", _torch(foreach=True),
                                                    "AdamW multi-tensor (foreach)"),
    "optim.torch_fused": lambda: OptimizerSubject("optim.torch_fused", "torch", _torch(fused=True), "AdamW fused"),
    "optim.bnb_adamw8bit": lambda: OptimizerSubject("optim.bnb_adamw8bit", "bitsandbytes", _bnb("AdamW8bit"),
                                                    "8-bit block-wise optimizer states"),
    "optim.bnb_paged8bit": lambda: OptimizerSubject("optim.bnb_paged8bit", "bitsandbytes", _bnb("PagedAdamW8bit"),
                                                    "paged 8-bit optimizer states"),
    "optim.bnb_adamw32bit": lambda: OptimizerSubject("optim.bnb_adamw32bit", "bitsandbytes", _bnb("AdamW32bit"),
                                                     "bitsandbytes 32-bit AdamW kernel"),
    "optim.ao_adamw8bit": lambda: OptimizerSubject("optim.ao_adamw8bit", "torchao", _ao("AdamW8bit"),
                                                   "torchao 8-bit optimizer states"),
    "optim.ao_adamw4bit": lambda: OptimizerSubject("optim.ao_adamw4bit", "torchao", _ao("AdamW4bit"),
                                                   "torchao 4-bit optimizer states"),
}
