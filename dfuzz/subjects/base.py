"""Subjects (operator optimizations under test) and replica roles.

Roles
-----
``off``    reference implementation (optimization disabled)
``on``     optimization enabled, exactly as the library enables it
``null``   reference + rounding-level perturbation at the subject's sites
           (:func:`dfuzz.core.perturb.perturbed`); ``seed`` selects the noise
``fwdon``  forward value of ``on``, gradients of ``off`` (structure control)
``sr``     forward value ``off + random_sign * (on - off)``, gradients of
           ``off`` (structure control; ``seed`` selects the signs)
``ref``    reference implementation in float64 (accuracy reference, probes only)
``flip``   reference with the lowest mantissa bit of one initial weight flipped
           (``seed`` picks the element) - the minimal perturbation of
           Summers & Dinneen (2021); a natural benign null
``nondet``  reference run with PyTorch's default (non-deterministic) kernels,
           e.g. the atomic-add flash-attention backward; another natural null

A subject knows its *sites*: the places where ON and OFF differ.  Global sites
live on the switchboard; module sites are submodules whose ``forward`` the
library rebinds.  Every role is realised at exactly these sites.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

from ..core.config import TrainConfig
from ..core.perturb import NoiseSource, forward_replaced, perturb_param_grads, perturbed
from ..core.switchboard import Behaviour, Site

ROLE_KINDS = ("off", "on", "null", "fwdon", "sr", "ref", "flip", "nondet")


@dataclass(frozen=True)
class Role:
    """``kind[@seed[xscale]][#tag]``, e.g. ``null@2``, ``null@1x4``, ``on#2``.

    The tag only distinguishes replicas of the same kind: ``on#2`` is a second,
    independent ON replica, so Delta(ON, ON#2) measures the optimization's own
    run-to-run non-determinism (some Triton kernels accumulate with atomics).
    """

    kind: str
    seed: int = 0
    scale: float = 1.0
    tag: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ROLE_KINDS:
            raise ValueError(f"unknown role kind {self.kind!r}")

    @property
    def name(self) -> str:
        if self.kind in ("null", "sr", "flip"):
            s = f"{self.kind}@{self.seed}"
            s = s if self.scale == 1.0 else f"{s}x{self.scale:g}"
        else:
            s = self.kind
        return f"{s}#{self.tag}" if self.tag else s

    @classmethod
    def parse(cls, text: str) -> "Role":
        text, _, tag = text.partition("#")
        kind, _, rest = text.partition("@")
        seed, _, scale = rest.partition("x")
        return cls(kind=kind, seed=int(seed) if seed else 0, scale=float(scale) if scale else 1.0, tag=tag)

    @property
    def needs_noise(self) -> bool:
        return self.kind in ("null", "sr")


class RoleBehaviour(Behaviour):
    """Site selection for one replica, restricted to the subject's sites.

    ``on_impls`` maps site ids to *this subject's* optimized implementation, so
    several subjects can share a site (e.g. two Liger subjects that both
    replace ``modeling_llama.apply_rotary_pos_emb``) within one worker process.
    """

    def __init__(self, role: Role, site_ids: set[str], noise: Optional[NoiseSource],
                 on_impls: Optional[dict[str, Any]] = None) -> None:
        self.role = role
        self.site_ids = site_ids
        self.noise = noise
        self.on_impls = dict(on_impls or {})
        self.label = role.name
        self._cache: dict[str, Callable] = {}

    def resolve(self, site: Site) -> Callable:
        kind = self.role.kind
        if site.site_id not in self.site_ids or kind in ("off", "ref", "flip", "nondet"):
            return site.off_impl
        on = self.on_impls.get(site.site_id, site.on_impl)
        if kind == "on":
            return on
        fn = self._cache.get(site.site_id)
        if fn is None:
            if kind == "null":
                fn = perturbed(site.off_impl, self.noise)
            elif kind == "fwdon":
                fn = forward_replaced(site.off_impl, on, signs=None)
            elif kind == "sr":
                fn = forward_replaced(site.off_impl, on, signs=self.noise)
            else:  # pragma: no cover
                raise ValueError(kind)
            self._cache[site.site_id] = fn
        return fn


class Subject(abc.ABC):
    """An operator optimization: how to enable it and where it acts."""

    name: str = ""
    framework: str = ""
    family: str = "llama"
    # Whether the fwdon/sr controls are meaningful (false for loss-only sites,
    # whose forward value does not influence training).
    supports_forward_controls: bool = True
    # Whether a float64 reference replica can be built (local accuracy probes).
    supports_reference: bool = True
    # Extra tokens per training sequence.  HF models predict tokens 1..L-1 of an
    # L-token chunk; Megatron consumes L input tokens plus L shifted labels.
    extra_tokens: int = 0
    # Whether ON draws the same dropout masks as OFF.  False when the optimized path
    # generates masks with a random stream of its own or ignores the dropout setting:
    # ON and OFF then differ by a different random draw, so the subject is compared at
    # dropout 0 only.
    same_dropout_masks: bool = True

    def __init__(self) -> None:
        self.site_ids: set[str] = set()
        self.on_impls: dict[str, Any] = {}

    def register_sites(self, impls: dict[str, Any]) -> None:
        """Record this subject's optimized implementation for each of its sites."""
        self.site_ids |= set(impls)
        self.on_impls.update(impls)

    def adapt_config(self, cfg: TrainConfig) -> TrainConfig:
        """Force configuration fields the subject needs (e.g. model family)."""
        return cfg if cfg.family == self.family else cfg.replace(family=self.family)

    def roles_supported(self) -> tuple[str, ...]:
        if self.supports_forward_controls:
            return ROLE_KINDS
        return tuple(k for k in ROLE_KINDS if k not in ("fwdon", "sr"))

    @abc.abstractmethod
    def setup_process(self, sample_model: torch.nn.Module) -> None:
        """One-time per-process preparation (e.g. install switchboard sites)."""

    @abc.abstractmethod
    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        """Realise ``role`` on a freshly built ``model`` (weights already loaded)."""

    def behaviour(self, role: Role, noise: Optional[NoiseSource]) -> RoleBehaviour:
        return RoleBehaviour(role, set(self.site_ids), noise, self.on_impls)

    def optimizer_factory(self, role: Role, noise: Optional[NoiseSource]) -> Optional[Callable]:
        """Optimizer subjects return ``factory(param_groups, cfg) -> Optimizer``."""
        return None

    # -- model construction (HuggingFace backend by default) -----------------------
    def build_base(self, cfg: TrainConfig, vocab_size: int) -> torch.nn.Module:
        """The seeded base model every replica copies its weights from."""
        from ..core.models import build_model

        return build_model(cfg, vocab_size)

    def make_replica(self, exp: Any, role: Role, noise: Optional[NoiseSource], trainable: bool) -> Any:
        from ..core.models import clone_from
        from ..core.replica import Replica

        model = clone_from(exp.base, exp.cfg, exp.vocab_size, exp.device)
        if role.kind not in ("flip", "nondet"):
            self.prepare(model, role, noise)
        # Flips and non-deterministic replicas are OFF plus one perturbation, so they train with OFF's
        # optimizer.
        opt_role = Role("off") if role.kind in ("flip", "nondet") else role
        rep = Replica(
            role.name,
            exp.cfg,
            model,
            self.behaviour(role, noise),
            exp.device,
            trainable=trainable,
            reference_dtype=torch.float64 if role.kind == "ref" else None,
            optimizer_factory=self.optimizer_factory(opt_role, noise),
            deterministic=role.kind != "nondet",
        )
        if role.kind == "flip":
            flip_one_bit(rep.params, role.seed, compute_dtype(exp.cfg))
        return rep

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "framework": self.framework, "family": self.family}


# ---------------------------------------------------------------------------
# Helpers for module sites: wrap a submodule's forward according to a role.
# ---------------------------------------------------------------------------

def wrap_module_forward(
    module: torch.nn.Module,
    role: Role,
    noise: Optional[NoiseSource],
    on_forward: Callable[..., Any],
    own_params: bool = True,
) -> None:
    """Realise a non-trivial role on one module site.

    ``on_forward`` is the optimized forward already bound to ``module``.  The
    reference forward is the module's current (class) forward.
    """
    off_forward = module.forward
    kind = role.kind
    if kind == "on":
        module.forward = on_forward
    elif kind == "null":
        module.forward = perturbed(off_forward, noise)
        if own_params:
            params = list(module.parameters(recurse=False))
            module._dfuzz_hooks = perturb_param_grads(params, noise)
    elif kind == "fwdon":
        module.forward = forward_replaced(off_forward, on_forward, signs=None)
    elif kind == "sr":
        module.forward = forward_replaced(off_forward, on_forward, signs=noise)
    elif kind in ("off", "ref"):
        pass
    else:  # pragma: no cover
        raise ValueError(kind)


# ---------------------------------------------------------------------------
# Whole-model null: rounding-level perturbation at every compute site.
# ---------------------------------------------------------------------------

_GLOBAL_SITE_SUFFIXES = ("RMSNorm", "LayerNorm", "Attention", "MLP")


def install_global_null(model: torch.nn.Module, noise: NoiseSource) -> int:
    """For whole-library subjects (all kernels replaced): perturb every norm,
    attention block, MLP and the loss.  Returns the number of module sites."""
    n = 0
    for module in model.modules():
        name = type(module).__name__
        if any(name.endswith(s) for s in _GLOBAL_SITE_SUFFIXES):
            module.forward = perturbed(module.forward, noise)
            if name.endswith(("RMSNorm", "LayerNorm")):
                module._dfuzz_hooks = perturb_param_grads(list(module.parameters(recurse=False)), noise)
            n += 1
    if hasattr(model, "loss_function"):
        model.loss_function = perturbed(model.loss_function, noise)
    return n


_INT_VIEW = {torch.float64: torch.int64, torch.float32: torch.int32, torch.bfloat16: torch.int16,
             torch.float16: torch.int16}


def compute_dtype(cfg: TrainConfig) -> torch.dtype:
    """Precision in which weights enter the arithmetic (the master copy may be wider)."""
    if cfg.precision.startswith("bf16"):
        return torch.bfloat16
    if cfg.precision == "fp16-amp":
        return torch.float16
    return torch.float32


@torch.no_grad()
def flip_one_bit(params: list[torch.Tensor], seed: int, compute: torch.dtype) -> tuple[int, int]:
    """Move one weight (chosen by ``seed``, weighted by size) to its neighbour in the compute dtype.

    This flips the lowest mantissa bit as seen by the arithmetic: in fp32
    training the fp32 lsb (Summers & Dinneen, 2021); under bf16/fp16 mixed
    precision the fp32 master weight moves by one bf16/fp16 ulp, because a
    change below that resolution is rounded away when weights are cast.
    """
    import numpy as np

    sizes = np.array([p.numel() for p in params], dtype=np.float64)
    rng = np.random.default_rng(seed)
    i = int(rng.choice(len(params), p=sizes / sizes.sum()))
    j = int(rng.integers(params[i].numel()))
    flat = params[i].view(-1)
    c = flat[j : j + 1].to(compute)
    c.view(_INT_VIEW[compute]).bitwise_xor_(1)
    flat[j : j + 1] = c.to(flat.dtype)
    return i, j
