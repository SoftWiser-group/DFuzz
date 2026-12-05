"""Liger Kernel subjects.

ON is produced by the library's own instance-level API
(``apply_liger_kernel_to_<family>(model=..., <flag>=True, all other flags False)``),
so DFuzz exercises exactly the code path a user enables.  Global function
replacements made by that call (RoPE, cross-entropy) become switchboard sites;
module sites are the submodules whose ``forward`` the call rebinds.

Null and structure controls are placed at the smallest computation the
optimization replaces: the RMSNorm module, the RoPE function, the
cross-entropy call, the ``act(gate) * up`` product inside gated MLPs, and the
LM head + loss for fused-linear cross-entropy.
"""

from __future__ import annotations

import copy
import inspect
from importlib.metadata import version
from typing import Any, Callable, Optional

import torch

from ..core.patching import apply_official_patch
from ..core.perturb import NoiseSource, forward_replaced, perturb_param_grads, perturbed
from ..core.switchboard import SWITCHBOARD
from .base import Role, RoleBehaviour, Subject, wrap_module_forward

_SCALAR_TYPES = (bool, int, float, str, type(None))


def _monkey_patch():
    from liger_kernel.transformers import monkey_patch

    return monkey_patch


# ---------------------------------------------------------------------------
# Inner-site overrides for module sites whose optimized forward only replaces
# part of the module's computation.
# ---------------------------------------------------------------------------

def _gated_mlp_site(on_core_factory: Callable[[], Callable]) -> Callable:
    """Site = ``act(gate_proj(x)) * up_proj(x)`` inside a gated MLP."""

    def install(module: torch.nn.Module, role: Role, noise: Optional[NoiseSource], on_forward: Callable) -> None:
        if role.kind == "on":
            module.forward = on_forward
            return
        act = module.act_fn

        def off_core(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
            return act(gate) * up

        on_core = on_core_factory()
        if role.kind == "null":
            core = perturbed(off_core, noise)
        elif role.kind == "fwdon":
            core = forward_replaced(off_core, on_core, signs=None)
        elif role.kind == "sr":
            core = forward_replaced(off_core, on_core, signs=noise)
        else:
            return

        def forward(x: torch.Tensor) -> torch.Tensor:
            return module.down_proj(core(module.gate_proj(x), module.up_proj(x)))

        module.forward = forward

    return install


def _swiglu_core() -> Callable:
    from liger_kernel.transformers.swiglu import _swiglu_dispatch

    return _swiglu_dispatch


def _geglu_core() -> Callable:
    from liger_kernel.ops import LigerGELUMulFunction

    return LigerGELUMulFunction.apply


def _lm_head_and_loss_site(module: torch.nn.Module, role: Role, noise: Optional[NoiseSource], on_forward: Callable) -> None:
    """Site for fused-linear cross-entropy: the LM head projection and the loss."""
    if role.kind == "on":
        module.forward = on_forward
        return
    if role.kind != "null":
        raise ValueError("fused linear cross-entropy supports only off/on/null roles")
    head = module.lm_head
    head.forward = perturbed(head.forward, noise)
    module._dfuzz_hooks = perturb_param_grads(list(head.parameters(recurse=False)), noise)
    module.loss_function = perturbed(module.loss_function, noise)


def _phi3_mlp_site(module: torch.nn.Module, role: Role, noise: Optional[NoiseSource], on_forward: Callable) -> None:
    """Site = ``up * act(gate)`` after Phi-3's fused ``gate_up_proj``."""
    if role.kind == "on":
        module.forward = on_forward
        return
    act = module.activation_fn

    def off_core(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return up * act(gate)

    if role.kind == "null":
        core = perturbed(off_core, noise)
    elif role.kind == "fwdon":
        core = forward_replaced(off_core, _swiglu_core(), signs=None)
    elif role.kind == "sr":
        core = forward_replaced(off_core, _swiglu_core(), signs=noise)
    else:
        return

    def forward(x: torch.Tensor) -> torch.Tensor:
        gate, up = module.gate_up_proj(x).chunk(2, dim=-1)
        return module.down_proj(core(gate, up))

    module.forward = forward


_INNER_SITES: dict[str, Callable] = {
    **{m: _gated_mlp_site(_swiglu_core) for m in ("LlamaMLP", "Qwen3MLP", "GraniteMLP", "Olmo2MLP",
                                               "Qwen2MLP", "MistralMLP", "SmolLM3MLP")},
    **{m: _gated_mlp_site(_geglu_core) for m in ("GemmaMLP", "Gemma3MLP", "Gemma2MLP")},
    "Phi3MLP": _phi3_mlp_site,
    "Glm4MLP": _phi3_mlp_site,
    **{f"{f}ForCausalLM": _lm_head_and_loss_site
       for f in ("Llama", "Gemma", "Qwen3", "Gemma3", "Gemma2", "Granite", "Phi3", "Qwen3Moe", "Nemotron", "Olmo2",
                 "Qwen2", "Mistral", "Mixtral", "Glm4", "SmolLM3")},
}


class LigerSubject(Subject):
    framework = "liger"

    def __init__(
        self,
        name: str,
        family: str,
        apply_fn: str,
        enable: dict[str, bool],
        supports_forward_controls: bool = True,
        description: str = "",
        path: str = "class",
    ) -> None:
        """``path="class"``: enable Liger as its README does (patch, then build the
        model); ``path="instance"``: patch an existing model, as Transformers'
        ``Trainer(use_liger_kernel=True)`` does.  The two can differ."""
        super().__init__()
        if path not in ("class", "instance"):
            raise ValueError(path)
        self.name = name
        self.family = family
        self.apply_fn_name = apply_fn
        self.enable = dict(enable)
        self.supports_forward_controls = supports_forward_controls
        self.description = description
        self.path = path
        self.patch_summary: dict[str, Any] = {}
        self._class_changes: list = []

    # --------------------------------------------------------------------------
    def _apply_fn(self) -> Callable:
        return getattr(_monkey_patch(), self.apply_fn_name)

    def flags(self) -> dict[str, bool]:
        """Every boolean switch of the apply function: requested ones on, others off."""
        sig = inspect.signature(self._apply_fn())
        flags = {n: False for n, p in sig.parameters.items() if isinstance(p.default, bool)}
        unknown = set(self.enable) - set(flags)
        if unknown:
            raise ValueError(f"{self.apply_fn_name} has no switches {sorted(unknown)}")
        flags.update(self.enable)
        return flags

    def _patch(self, model: torch.nn.Module):
        record, impls = apply_official_patch(
            self._apply_fn(), model, SWITCHBOARD, site_prefix="liger", **self.flags()
        )
        self.register_sites(impls)
        return record

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        record = self._patch(copy.deepcopy(sample_model))
        self.patch_summary = record.summary()

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        if role.kind in ("off", "ref"):
            return
        if role.kind == "on":
            self._patch(model)
            return
        # Discover the module sites (and Liger's per-instance attributes) on a
        # throwaway copy of *this* model, so that values such as eps match.
        record = self._patch(copy.deepcopy(model))
        for path, change in record.instance_changes.items():
            if "forward" not in change.methods:
                continue
            module = model.get_submodule(path)
            for key, value in change.attrs.items():
                if not isinstance(value, _SCALAR_TYPES):
                    raise RuntimeError(f"{path}.{key}: non-scalar instance attribute {type(value)}")
                if key not in module.__dict__:
                    setattr(module, key, value)
            on_forward = change.methods["forward"].__get__(module, type(module))
            installer = _INNER_SITES.get(change.module_type)
            if installer is not None:
                installer(module, role, noise, on_forward)
            else:
                wrap_module_forward(module, role, noise, on_forward)

    # ------------------------------------------------------------ class path --
    def _modeling_module(self) -> Any:
        import importlib

        return importlib.import_module(f"transformers.models.{self.family}.modeling_{self.family}")

    def _build_class_patched(self, exp: Any) -> torch.nn.Module:
        from ..core.models import clone_from
        from ..core.patching import class_level_patch

        with class_level_patch(self._apply_fn(), SWITCHBOARD, "liger", [self._modeling_module()],
                               **self.flags()) as (changes, impls):
            model = clone_from(exp.base, exp.cfg, exp.vocab_size, exp.device)
        self.register_sites(impls)
        self._class_changes = changes
        return model

    def _forward_sites(self) -> set[str]:
        """Class-level ``forward`` replacements (e.g. fused LM head + loss): module sites."""
        return {f"liger:{c.qualname}" for c in self._class_changes if c.attr == "forward" and isinstance(c.owner, type)}

    def behaviour(self, role: Role, noise: Optional[NoiseSource]) -> RoleBehaviour:
        ids = set(self.site_ids)
        if role.kind in ("null", "fwdon", "sr"):
            ids -= self._forward_sites()
        return RoleBehaviour(role, ids, noise, self.on_impls)

    def _install_class_sites(self, model: torch.nn.Module, on_model: torch.nn.Module, role: Role,
                             noise: Optional[NoiseSource]) -> None:
        on_modules = dict(on_model.named_modules())
        for path, m in list(model.named_modules()):
            m_on = on_modules.get(path)
            # Children of replaced modules may not exist in the replacement (e.g.
            # LigerSwiGLUMLP has no act_fn); the parent is the site.
            if m_on is None or type(m) is type(m_on) or path == "":
                continue
            parent = path.rsplit(".", 1)[0] if "." in path else ""
            if parent and type(on_modules.get(parent)) is not type(dict(model.named_modules()).get(parent)):
                continue
            for name, p in list(m.named_parameters(recurse=False)):
                setattr(m_on, name, p)  # the optimized forward reads the replica's own weights
            installer = _INNER_SITES.get(type(m).__name__)
            if installer is not None:
                installer(m, role, noise, m_on.forward)
            else:
                wrap_module_forward(m, role, noise, m_on.forward)
        if role.kind == "null" and self._forward_sites():
            _lm_head_and_loss_site(model, role, noise, None)

    def make_replica(self, exp: Any, role: Role, noise: Optional[NoiseSource], trainable: bool) -> Any:
        if self.path == "instance" or role.kind in ("off", "ref", "flip", "nondet"):
            return super().make_replica(exp, role, noise, trainable)
        from ..core.models import clone_from
        from ..core.replica import Replica

        if role.kind == "on":
            model = self._build_class_patched(exp)
        else:
            model = clone_from(exp.base, exp.cfg, exp.vocab_size, exp.device)
            self._install_class_sites(model, self._build_class_patched(exp), role, noise)
        return Replica(role.name, exp.cfg, model, self.behaviour(role, noise), exp.device, trainable=trainable)

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(
            path=self.path,
            class_changes=[c.qualname for c in self._class_changes],
            apply_fn=self.apply_fn_name,
            flags=self.flags(),
            version=version("liger-kernel"),
            patch=self.patch_summary,
            description=self.description,
        )
        return d


def _llama(name: str, flag_names: tuple[str, ...], fwd: bool = True, desc: str = "") -> LigerSubject:
    return LigerSubject(
        name=f"liger.llama.{name}",
        family="llama",
        apply_fn="apply_liger_kernel_to_llama",
        enable={f: True for f in flag_names},
        supports_forward_controls=fwd,
        description=desc,
    )


SUBJECTS: dict[str, Callable[[], Subject]] = {
    "liger.llama.rms_norm": lambda: _llama("rms_norm", ("rms_norm",), desc="Triton RMSNorm"),
    "liger.llama.swiglu": lambda: _llama("swiglu", ("swiglu",), desc="fused SiLU(gate)*up"),
    "liger.llama.rope": lambda: _llama("rope", ("rope",), desc="Triton RoPE"),
    "liger.llama.cross_entropy": lambda: _llama(
        "cross_entropy", ("cross_entropy",), fwd=False, desc="online-softmax cross-entropy"
    ),
    "liger.llama.flce": lambda: _llama(
        "flce", ("fused_linear_cross_entropy",), fwd=False, desc="fused LM head + cross-entropy"
    ),
    "liger.llama.all": lambda: _llama(
        "all", ("rope", "rms_norm", "swiglu", "fused_linear_cross_entropy"), fwd=False,
        desc="Liger defaults for LLaMA",
    ),
    **{f"liger.qwen3.{n}": (lambda n=n, f=f, fwd=fwd: LigerSubject(
        name=f"liger.qwen3.{n}", family="qwen3", apply_fn="apply_liger_kernel_to_qwen3",
        enable={x: True for x in f}, supports_forward_controls=fwd))
       for n, f, fwd in (("rms_norm", ("rms_norm",), True), ("rope", ("rope",), True), ("swiglu", ("swiglu",), True),
                         ("flce", ("fused_linear_cross_entropy",), False),
                         ("all", ("rope", "rms_norm", "swiglu", "fused_linear_cross_entropy"), False))},
    **{f"liger.gemma3.{n}": (lambda n=n, f=f, fwd=fwd: LigerSubject(
        name=f"liger.gemma3.{n}", family="gemma3", apply_fn="apply_liger_kernel_to_gemma3_text",
        enable={x: True for x in f}, supports_forward_controls=fwd))
       for n, f, fwd in (("rms_norm", ("rms_norm",), True), ("rope", ("rope",), True), ("geglu", ("geglu",), True),
                         ("flce", ("fused_linear_cross_entropy",), False),
                         ("all", ("rope", "rms_norm", "geglu", "fused_linear_cross_entropy"), False))},
    "liger.qwen3.rms_norm@trainer": lambda: LigerSubject(
        name="liger.qwen3.rms_norm@trainer", family="qwen3", apply_fn="apply_liger_kernel_to_qwen3",
        enable={"rms_norm": True}, path="instance",
        description="RMSNorm enabled on an existing model (Trainer path): q_norm/k_norm stay HF"),
    "liger.gemma.geglu": lambda: LigerSubject(
        name="liger.gemma.geglu",
        family="gemma",
        apply_fn="apply_liger_kernel_to_gemma",
        enable={"geglu": True},
        description="fused GeLU(tanh)(gate)*up",
    ),
}

# Further model families.  ``all`` enables the apply function's defaults.
_MORE_FAMILIES: dict[str, dict[str, tuple[str, ...]]] = {
    "gemma2": {"rms_norm": ("rms_norm",), "rope": ("rope",), "geglu": ("geglu",),
               "flce": ("fused_linear_cross_entropy",),  # with final-logit soft-capping
               "all": ("rope", "rms_norm", "geglu", "fused_linear_cross_entropy")},
    "granite": {"rms_norm": ("rms_norm",), "rope": ("rope",), "swiglu": ("swiglu",),
                "cross_entropy": ("cross_entropy",),  # FLCE raises NotImplementedError (logits scaling)
                "all": ("rope", "rms_norm", "swiglu", "cross_entropy")},
    "phi3": {"rms_norm": ("rms_norm",), "rope": ("rope",), "swiglu": ("swiglu",),
             "flce": ("fused_linear_cross_entropy",),
             "all": ("rope", "rms_norm", "swiglu", "fused_linear_cross_entropy")},
    "qwen3_moe": {"rms_norm": ("rms_norm",), "rope": ("rope",), "swiglu": ("swiglu",),  # LigerExperts
                  "flce": ("fused_linear_cross_entropy",),
                  "all": ("rope", "rms_norm", "swiglu", "fused_linear_cross_entropy")},
    "nemotron": {"relu_squared": ("relu_squared",), "flce": ("fused_linear_cross_entropy",),
                 "cross_entropy": ("cross_entropy",),  # inactive: the loss path never calls the patched symbol (Liger-Kernel#1699)
                 "all": ("relu_squared", "fused_linear_cross_entropy")},
    "olmo2": {"rms_norm": ("rms_norm",), "rope": ("rope",), "swiglu": ("swiglu",),
              "flce": ("fused_linear_cross_entropy",),
              "all": ("rope", "rms_norm", "swiglu", "fused_linear_cross_entropy")},
}
_LOSS_OPS = ("flce", "cross_entropy", "all")

# Qwen2, Mistral, Mixtral, GLM-4 and SmolLM3: official class-patch path, one switch per instance.
# GLM4's public RoPE switch raises NotImplementedError and is not registered.
for _family in ("qwen2", "mistral", "mixtral", "glm4", "smollm3"):
    _switches = {"rms_norm": ("rms_norm",), "swiglu": ("swiglu",),
                 "cross_entropy": ("cross_entropy",), "flce": ("fused_linear_cross_entropy",)}
    if _family != "glm4":
        _switches["rope"] = ("rope",)
    _switches["all"] = (("rope",) if _family != "glm4" else ()) + ("rms_norm", "swiglu", "fused_linear_cross_entropy")
    _MORE_FAMILIES[_family] = _switches

# The Trainer (instance) path leaves q_norm/k_norm unpatched for these families (Liger-Kernel#1698).
for _fam in ("qwen3_moe", "olmo2"):
    SUBJECTS[f"liger.{_fam}.rms_norm@trainer"] = (lambda fam=_fam: LigerSubject(
        name=f"liger.{fam}.rms_norm@trainer", family=fam, apply_fn=f"apply_liger_kernel_to_{fam}",
        enable={"rms_norm": True}, path="instance",
        description="RMSNorm enabled on an existing model (Trainer path): q_norm/k_norm stay HF"))

for _fam, _ops in _MORE_FAMILIES.items():
    for _op, _flags in _ops.items():
        SUBJECTS[f"liger.{_fam}.{_op}"] = (lambda fam=_fam, op=_op, flags=_flags: LigerSubject(
            name=f"liger.{fam}.{op}", family=fam, apply_fn=f"apply_liger_kernel_to_{fam}",
            enable={f: True for f in flags}, supports_forward_controls=op not in _LOSS_OPS))
