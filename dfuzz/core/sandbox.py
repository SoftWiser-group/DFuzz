"""Import a library while undoing every global patch it applies on import.

Some libraries (Unsloth) rewrite large parts of Transformers and even ``torch``
as an import side effect.  To test one of their kernels in isolation we need
the kernel functions but a pristine process otherwise.  :func:`sandboxed_import`
snapshots the globals of all watched modules (and the classes they define),
imports the library, and restores every attribute that changed.

Modules first imported *during* the library import cannot be restored to a
state we never saw, so the watched modules are imported beforehand.  The
fidelity test (sandboxed OFF == pristine OFF, bit for bit) is the final check
that nothing leaked.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Iterable

from .patching import GlobalChange

WATCH_PREFIXES = ("transformers", "torch", "peft", "trl", "accelerate", "triton")

# Imported before the sandboxed import so that their pristine state is known.
PRELOAD = (
    "transformers",
    "transformers.modeling_utils",
    "transformers.masking_utils",
    "transformers.modeling_layers",
    "transformers.modeling_rope_utils",
    "transformers.modeling_flash_attention_utils",
    "transformers.cache_utils",
    "transformers.configuration_utils",
    "transformers.generation.utils",
    "transformers.activations",
    "transformers.loss.loss_utils",
    "transformers.integrations.sdpa_attention",
    "transformers.integrations.flex_attention",
    "transformers.integrations.hub_kernels",
    "transformers.integrations.finegrained_fp8",
    "transformers.integrations.moe",
    "transformers.conversion_mapping",
    "transformers.core_model_loading",
    "transformers.dynamic_module_utils",
    "transformers.quantizers.auto",
    "transformers.quantizers.quantizer_bnb_4bit",
    "transformers.quantizers.quantizer_fbgemm_fp8",
    "transformers.models.auto.configuration_auto",
    "transformers.models.llama.modeling_llama",
    "transformers.models.llama.configuration_llama",
    "transformers.models.gemma.modeling_gemma",
    "transformers.models.qwen3.modeling_qwen3",
    "peft",
    "trl",
    "accelerate",
)


def _owners(prefixes: Iterable[str]) -> list[Any]:
    owners: dict[int, Any] = {}
    for name, mod in list(sys.modules.items()):
        if mod is None or not any(name == p or name.startswith(p + ".") for p in prefixes):
            continue
        owners[id(mod)] = mod
        for value in list(vars(mod).values()):
            if isinstance(value, type) and getattr(value, "__module__", None) == mod.__name__:
                owners[id(value)] = value
    return list(owners.values())


def _snapshot(owners: Iterable[Any]) -> dict[tuple[int, Any], tuple[Any, Any, Any]]:
    """Attributes of every owner, plus the entries of every plain dict they hold.

    Registries such as ``transformers.loss.loss_utils.LOSS_MAPPING`` or
    ``AttentionMaskInterface._global_mapping`` are mutated in place by some
    libraries (Unsloth), which an attribute-identity snapshot would not see.
    """
    snap: dict[tuple[int, Any], tuple[Any, Any, Any]] = {}
    seen_dicts: set[int] = set()
    for o in owners:
        for a, v in list(vars(o).items()):
            snap[(id(o), a)] = (o, a, v)
            if type(v) is dict and id(v) not in seen_dicts and len(v) <= 5000:
                seen_dicts.add(id(v))
                for k, item in list(v.items()):
                    try:
                        hash(k)
                    except TypeError:
                        continue
                    snap[(id(v), k)] = (v, k, item)
    return snap


def _current(owner: Any, attr: Any) -> Any:
    if isinstance(owner, dict):
        return owner.get(attr, _MISSING)
    return vars(owner).get(attr, _MISSING)


# The owners and names of the process's first snapshot, taken before the library under test is imported
# (by whichever of sandboxed_import, record_changes and pristine_state runs first).
_BASELINE: tuple[set[int], set[tuple[int, Any]]] | None = None


def _note_baseline(snap: dict) -> None:
    global _BASELINE
    if _BASELINE is None:
        _BASELINE = ({id(owner) for owner, _, _ in snap.values()}, set(snap))


def _added_later(key: tuple[int, Any], owner: Any) -> bool:
    """Whether ``key`` is a name added after the baseline to an owner that existed then, e.g. Unsloth's own
    stash ``torch.utils.checkpoint._old_checkpoint``."""
    return _BASELINE is not None and id(owner) in _BASELINE[0] and key not in _BASELINE[1]


def _registries(owners: Iterable[Any]) -> list[Any]:
    """transformers' registries (``GeneralInterface`` instances such as ``ALL_ATTENTION_FUNCTIONS``) the owners hold."""
    try:
        from transformers.utils.generic import GeneralInterface
    except ImportError:
        return []
    found: dict[int, Any] = {}
    for o in owners:
        for v in list(vars(o).values()):
            if isinstance(v, GeneralInterface):
                found[id(v)] = v
    return list(found.values())


def _registry_snapshot(owners: Iterable[Any]) -> dict[tuple[int, Any], tuple[Any, Any, Any, bool]]:
    """What every key of every registry resolves to: ``(registry, key, implementation, key in its local mapping)``.

    ``registry[key] = fn`` writes the instance's own ``_local_mapping``, which lookups consult before the
    class-wide ``_global_mapping``.  A key added there replaces the pristine implementation without
    replacing any attribute or dict entry that :func:`_snapshot` sees: Unsloth's ``from_pretrained``
    routes ``ALL_ATTENTION_FUNCTIONS["sdpa"]`` through its large-head kernel this way, which would
    otherwise reach OFF replicas as well.
    """
    snap: dict[tuple[int, Any], tuple[Any, Any, Any, bool]] = {}
    for reg in _registries(owners):
        local = reg._local_mapping
        for k, item in list({**reg._global_mapping, **local}.items()):
            snap[(id(reg), k)] = (reg, k, item, k in local)
    return snap


def _lookup(reg: Any, key: Any) -> Any:
    try:
        return reg[key]
    except KeyError:
        return _MISSING


def _registry_changes(before: dict) -> list[tuple[GlobalChange, bool]]:
    """Registry keys that now resolve to another callable, as changes of the registry's local mapping
    (with whether the key was in the local mapping before)."""
    out = []
    for reg, k, old, was_local in before.values():
        new = _lookup(reg, k)
        if new is _MISSING or new is old or not callable(old):
            continue
        out.append((GlobalChange(owner=reg._local_mapping, attr=k, old=old, new=new), was_local))
    return out


def pristine_state(preload: Iterable[str] = PRELOAD) -> tuple[dict, dict]:
    """The watched behaviour now, to be compared later with :func:`leaked`."""
    for mod in preload:
        try:
            importlib.import_module(mod)
        except ImportError:
            pass
    owners = _owners(WATCH_PREFIXES)
    snap = _snapshot(owners)
    _note_baseline(snap)
    return snap, _registry_snapshot(owners)


def leaked(state: tuple[dict, dict]) -> list[str]:
    """Callables of ``state`` that are no longer in place: attributes and dict entries replaced or removed,
    registry keys resolving to another implementation.

    A name added after the baseline and now removed again is not reported: pristine code never looks such
    a name up (the reason added names are left in place by :func:`sandboxed_import`).  Unsloth deletes its
    stash ``torch.utils.checkpoint._old_checkpoint`` when it turns its gradient checkpointing off for
    sequences shorter than 512, which would otherwise fail every such run following a longer one in the
    same worker.
    """
    snap, reg = state
    out = []
    for key, (owner, attr, old) in snap.items():
        if old is None:
            continue
        now = _current(owner, attr)
        if now is old or (now is _MISSING and _added_later(key, owner)):
            continue
        try:  # some torch namespaces raise RuntimeError, not AttributeError, for unknown names
            behaviour = callable(old) or hasattr(old, "__get__")
        except Exception:
            behaviour = False
        if behaviour:
            out.append(GlobalChange(owner=owner, attr=attr, old=old, new=None).qualname)
    for r, k, old, _ in reg.values():
        if callable(old) and _lookup(r, k) is not old:
            out.append(f"{type(r).__name__}[{k!r}]")
    return out


_SANDBOXED: dict[str, tuple[Any, list[GlobalChange]]] = {}


def sandboxed_import(name: str, preload: Iterable[str] = PRELOAD) -> tuple[Any, list[GlobalChange]]:
    """Import ``name``; revert its global side effects; return (module, reverted changes)."""
    if name in _SANDBOXED:
        return _SANDBOXED[name]
    for mod in preload:
        try:
            importlib.import_module(mod)
        except ImportError:
            pass
    owners = _owners(WATCH_PREFIXES)
    before = _snapshot(owners)
    _note_baseline(before)
    before_reg = _registry_snapshot(owners)
    module = importlib.import_module(name)
    changes = []
    for key, (owner, attr, old) in before.items():
        new = _current(owner, attr)
        if new is old:
            continue
        # Only behaviour patches are undone: a callable/descriptor replaced by
        # another object.  Values that were None or plain data before (lazily
        # initialised driver state, caches, counters) are left alone; resetting
        # e.g. Triton's lazily bound launcher types breaks every kernel launch.
        if old is None or not (callable(old) or hasattr(old, "__get__")):
            continue
        changes.append(GlobalChange(owner=owner, attr=attr, old=old, new=new))
        if isinstance(owner, dict):
            owner[attr] = old
        else:
            setattr(owner, attr, old)
    for ch, was_local in _registry_changes(before_reg):
        changes.append(ch)
        if was_local:
            ch.owner[ch.attr] = ch.old
        else:  # resolved through the class-wide mapping before
            del ch.owner[ch.attr]
    # Attributes *added* to watched modules (new names, e.g. submodules) cannot
    # change the behaviour of pristine code, which never looks them up; they
    # are left in place.  Only replaced attributes (and registry keys that now
    # resolve to another implementation) are restored above.
    _SANDBOXED[name] = (module, changes)
    return module, changes


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


_MISSING = _Missing()


def record_changes(fn: Any, preload: Iterable[str] = PRELOAD) -> tuple[Any, list[GlobalChange]]:
    """Run ``fn()`` and report every callable/descriptor it replaced in watched modules.

    Unlike :func:`sandboxed_import` nothing is restored: the caller decides what
    to do with the changes (e.g. turn them into switchboard sites).
    """
    for mod in preload:
        try:
            importlib.import_module(mod)
        except ImportError:
            pass
    owners = _owners(WATCH_PREFIXES)
    before = _snapshot(owners)
    _note_baseline(before)
    before_reg = _registry_snapshot(owners)
    result = fn()
    changes = []
    for key, (owner, attr, old) in before.items():
        new = _current(owner, attr)
        if new is old or new is _MISSING:
            continue
        if old is None or not (callable(old) or hasattr(old, "__get__")):
            continue
        changes.append(GlobalChange(owner=owner, attr=attr, old=old, new=new))
    # a key added to a registry's local mapping: a site in that mapping (OFF = what the key resolved to)
    changes += [ch for ch, _ in _registry_changes(before_reg)]
    return result, changes


def dispatch_changes(changes: list[GlobalChange], switchboard: Any, prefix: str) -> dict[str, Any]:
    """Turn recorded global replacements into switchboard sites (OFF = old, ON = new).

    Returns ``{site_id: optimized implementation}`` (later changes of the same
    attribute win, e.g. a function re-patched by ``from_pretrained``)."""
    impls: dict[str, Any] = {}
    for ch in changes:
        existing = switchboard.site_for(ch.owner, ch.attr)
        off_impl = existing.off_impl if existing is not None else ch.old
        site_id = existing.site_id if existing is not None else f"{prefix}:{ch.qualname}"
        switchboard.install(ch.owner, ch.attr, off_impl=off_impl, on_impl=ch.new, site_id=site_id, allow_new_on=True)
        impls[site_id] = ch.new
    return impls
