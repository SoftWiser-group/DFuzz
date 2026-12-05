"""Record what a library's "enable optimization" call actually changes.

Optimization libraries are enabled through calls such as
``liger_kernel.transformers.apply_liger_kernel_to_llama(model=m, rms_norm=True)``.
Such a call mixes three kinds of side effects:

* instance-level: bound methods / attributes set on the given model's modules;
* global functions: e.g. ``modeling_llama.apply_rotary_pos_emb = liger_rope``;
* global classes: e.g. ``modeling_llama.LlamaRMSNorm = LigerRMSNorm``, which
  only affects models constructed *later*.

:func:`record_patch` runs the official call and reports every change, so that
DFuzz reproduces exactly what a user gets without re-implementing the library's
wiring.  :func:`apply_official_patch` then keeps the instance-level changes,
reverts global class replacements (so that later OFF models stay vanilla), and
turns global function replacements into switchboard sites.
"""

from __future__ import annotations

import contextlib
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

import torch

from .switchboard import Switchboard

# Module-name prefixes whose globals are snapshotted.  The model's own modeling
# modules are always included.
_NAMESPACE_PREFIXES = (
    "torch.nn.functional",
    "transformers.loss",
    "transformers.modeling_utils",
    "transformers.activations",
    "transformers.integrations",
    "transformers.models",
)


@dataclass
class GlobalChange:
    owner: Any
    attr: str
    old: Any
    new: Any

    @property
    def qualname(self) -> str:
        if isinstance(self.owner, dict):
            return f"dict@{id(self.owner):x}[{self.attr!r}]"
        owner = getattr(self.owner, "__qualname__", None) or getattr(self.owner, "__name__", repr(self.owner))
        return f"{owner}.{self.attr}"


@dataclass
class InstanceChange:
    """Changes made to one submodule (identified by its path in the model)."""

    path: str
    module_type: str
    methods: dict[str, Callable] = field(default_factory=dict)  # unbound functions
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class PatchRecord:
    global_changes: list[GlobalChange]
    instance_changes: dict[str, InstanceChange]

    def summary(self) -> dict:
        return {
            "global": [c.qualname for c in self.global_changes],
            "instance": {p: sorted(c.methods) + sorted(c.attrs) for p, c in self.instance_changes.items()},
        }


# Modules snapshotted by exact name only (their submodules are too numerous).
_EXACT_MODULES = (
    "torch",
    "torch.nn",
    "torch.nn.modules.activation",
    "torch.nn.modules.loss",
    "torch.nn.modules.normalization",
    "torch.nn.modules.linear",
)


def _namespaces(model: torch.nn.Module) -> list[Any]:
    mods: dict[int, Any] = {}
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if name in _EXACT_MODULES or any(name == p or name.startswith(p + ".") for p in _NAMESPACE_PREFIXES):
            mods[id(mod)] = mod
    for sub in model.modules():
        mod = sys.modules.get(type(sub).__module__)
        if mod is not None:
            mods[id(mod)] = mod
    owners: dict[int, Any] = dict(mods)
    # Classes defined in those modules: catches ``SomeClass.forward = new_fn``.
    for mod in mods.values():
        for value in list(vars(mod).values()):
            if isinstance(value, type) and getattr(value, "__module__", None) == mod.__name__:
                owners[id(value)] = value
    return list(owners.values())


_MISSING = object()


def _snapshot(owners: Iterable[Any]) -> dict[tuple[int, Any], tuple[Any, Any, Any]]:
    """Attributes of every owner, plus the callable entries of registry dicts held by modules.

    Registry dicts matter because patches also mutate them in place, e.g.
    ``modeling_nemotron.ACT2FN["relu2"] = LigerReLUSquared`` changes the
    activation table shared by all of Transformers.  Entries are read with
    ``dict.items`` (``ACT2FN.__getitem__`` would instantiate the class).
    """
    snap = {}
    seen: set[int] = set()
    for owner in owners:
        for attr, value in list(vars(owner).items()):
            snap[(id(owner), attr)] = (owner, attr, value)
            if (isinstance(owner, types.ModuleType) and isinstance(value, dict) and not attr.startswith("__")
                    and id(value) not in seen and len(value) <= 5000):
                seen.add(id(value))
                for k, v in list(dict.items(value)):
                    if callable(v):
                        snap[(id(value), ("item", k))] = (value, k, v)
    return snap


def _restore(owner: Any, attr: Any, old: Any) -> None:
    """Undo a global change (attribute or registry-dict entry); ``_MISSING``/None: it did not exist."""
    if isinstance(owner, dict):
        if old is None or old is _MISSING:
            dict.pop(owner, attr, None)
        else:
            dict.__setitem__(owner, attr, old)
    else:
        setattr(owner, attr, old)


def _diff(before: dict, after: dict) -> list[GlobalChange]:
    changes = []
    for key, (owner, attr, new) in after.items():
        old_entry = before.get(key)
        if old_entry is None or old_entry[2] is not new:
            changes.append(GlobalChange(owner=owner, attr=attr, old=old_entry[2] if old_entry else None, new=new))
    for key, (owner, attr, old) in before.items():  # registry entries the patch deleted
        if key not in after and isinstance(owner, dict) and attr not in owner:
            changes.append(GlobalChange(owner=owner, attr=attr, old=old, new=None))
    return changes


def record_patch(apply_fn: Callable, model: torch.nn.Module, **kwargs: Any) -> PatchRecord:
    """Call ``apply_fn(model=model, **kwargs)`` and report every change it made."""
    owners = _namespaces(model)
    before = _snapshot(owners)
    inst_before = {path: dict(m.__dict__) for path, m in model.named_modules()}

    apply_fn(model=model, **kwargs)

    after = _snapshot(owners)
    global_changes = _diff(before, after)
    removed = [before[k] for k in before if k not in after and not isinstance(before[k][0], dict)]
    if removed:
        raise RuntimeError(f"patch removed global attributes: {[(o, a) for o, a, _ in removed]}")

    instance_changes: dict[str, InstanceChange] = {}
    for path, module in model.named_modules():
        old_dict = inst_before.get(path)
        if old_dict is None:
            raise RuntimeError(f"patch added a new submodule at {path!r}; not supported")
        change = InstanceChange(path=path, module_type=type(module).__name__)
        for key, value in module.__dict__.items():
            if key in old_dict and old_dict[key] is value:
                continue
            if isinstance(value, types.MethodType) and value.__self__ is module:
                change.methods[key] = value.__func__
            else:
                change.attrs[key] = value
        if change.methods or change.attrs:
            instance_changes[path] = change
    return PatchRecord(global_changes=global_changes, instance_changes=instance_changes)


def apply_official_patch(
    apply_fn: Callable,
    model: torch.nn.Module,
    switchboard: Switchboard,
    site_prefix: str,
    **kwargs: Any,
) -> tuple[PatchRecord, dict[str, Any]]:
    """Apply a library patch to ``model`` only; return the record and the site ids it uses.

    Instance-level changes stay on ``model``.  Global class replacements are
    reverted.  Global function replacements become switchboard sites, so they
    take effect only while a replica whose behaviour selects them is active.
    """
    record = record_patch(apply_fn, model, **kwargs)
    site_ids: dict[str, Any] = {}
    for ch in record.global_changes:
        if isinstance(ch.new, type) or isinstance(ch.old, type):
            _restore(ch.owner, ch.attr, ch.old)
            continue
        if not callable(ch.new):
            _restore(ch.owner, ch.attr, ch.old)
            raise RuntimeError(f"unsupported non-callable global change {ch.qualname} = {ch.new!r}")
        existing = switchboard.site_for(ch.owner, ch.attr)
        off_impl = existing.off_impl if existing is not None else ch.old
        if off_impl is None:
            raise RuntimeError(f"global {ch.qualname} was created by the patch; not supported")
        site_id = existing.site_id if existing is not None else f"{site_prefix}:{ch.qualname}"
        switchboard.install(ch.owner, ch.attr, off_impl=off_impl, on_impl=ch.new, site_id=site_id,
                            allow_new_on=True)
        site_ids[site_id] = ch.new
    return record, site_ids


@contextlib.contextmanager
def class_level_patch(
    apply_fn: Callable,
    switchboard: Switchboard,
    site_prefix: str,
    modules: list[Any],
    **kwargs: Any,
) -> Iterator[tuple[list[GlobalChange], dict[str, Any]]]:
    """Enable a library the documented way (no model argument) for the duration of the block.

    Models constructed inside the block get the library's replacement classes,
    exactly as in user code that patches before ``from_pretrained``.  On exit,
    replaced classes are restored (so later OFF models stay vanilla) and replaced
    functions/methods become switchboard sites.
    """
    owners = _namespaces_from(modules)
    before = _snapshot(owners)
    apply_fn(**kwargs)
    after = _snapshot(owners)
    changes = _diff(before, after)
    site_ids: dict[str, Any] = {}
    try:
        yield changes, site_ids
    finally:
        for ch in changes:
            if isinstance(ch.new, type) or isinstance(ch.old, type):
                _restore(ch.owner, ch.attr, ch.old)
                continue
            if not callable(ch.new) or ch.old is None:
                _restore(ch.owner, ch.attr, ch.old)
                continue
            existing = switchboard.site_for(ch.owner, ch.attr)
            off_impl = existing.off_impl if existing is not None else ch.old
            site_id = existing.site_id if existing is not None else f"{site_prefix}:{ch.qualname}"
            switchboard.install(ch.owner, ch.attr, off_impl=off_impl, on_impl=ch.new, site_id=site_id,
                                allow_new_on=True)
            site_ids[site_id] = ch.new


def _namespaces_from(modules: list[Any]) -> list[Any]:
    mods: dict[int, Any] = {}
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if name in _EXACT_MODULES or any(name == p or name.startswith(p + ".") for p in _NAMESPACE_PREFIXES):
            mods[id(mod)] = mod
    for mod in modules:
        mods[id(mod)] = mod
    owners: dict[int, Any] = dict(mods)
    for mod in mods.values():
        for value in list(vars(mod).values()):
            if isinstance(value, type) and getattr(value, "__module__", None) == mod.__name__:
                owners[id(value)] = value
    return list(owners.values())
