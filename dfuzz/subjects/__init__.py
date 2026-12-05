"""Registry of test subjects (the operator optimizations under test).

A subject name has the form ``<framework>.<model>.<optimization>``, e.g.
``liger.llama.rms_norm``.  ``instances.csv`` at the repository root lists the
126 instances evaluated in the paper; :func:`list_subjects` returns the same set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .base import Subject

_REGISTRY: dict[str, Callable[[], Subject]] = {}
_LOADED = False

# Adapters that exist in the libraries but did not pass the admission checks
# (adapter fidelity against the native library path, kernel activity, runtime
# preflight) and are therefore not part of the study.
_NOT_IN_STUDY = {
    "liger.mistral.cross_entropy", "liger.mixtral.all", "liger.mixtral.swiglu",
    "liger.llama.all_compile", "optim.ao_adamw8bit", "optim.ao_adamw4bit",
}


def _load() -> None:
    global _LOADED
    if _LOADED:
        return
    from . import (attention, cce, compile, liger, liger_standalone, liger_losses, megatron, megatron_fn, optim,
                   unsloth_full, unsloth_kernels)

    for mod in (attention, cce, compile, liger, liger_standalone, liger_losses, megatron, megatron_fn, optim,
                unsloth_full, unsloth_kernels):
        for name, factory in mod.SUBJECTS.items():
            if name in _NOT_IN_STUDY:
                continue
            if name in _REGISTRY:
                raise RuntimeError(f"duplicate subject {name}")
            _REGISTRY[name] = factory
    _LOADED = True


_INSTANCES: dict[str, Subject] = {}


def _fixed_dropout() -> dict[str, str]:
    """Subjects whose optimized path draws its own dropout masks (or rejects dropout) in some
    precision or attention variant.  All experiments hold dropout at 0 anyway."""
    path = Path(__file__).with_name("dropout_masks.json")
    return json.loads(path.read_text())["subjects"] if path.exists() else {}


def get_subject(name: str) -> Subject:
    """One subject instance per process (switchboard site ids accumulate on it)."""
    _load()
    if name not in _INSTANCES:
        if name not in _REGISTRY:
            raise KeyError(f"unknown subject {name!r}; see instances.csv")
        inst = _REGISTRY[name]()
        if name in _fixed_dropout():
            inst.same_dropout_masks = False
        _INSTANCES[name] = inst
    return _INSTANCES[name]


def list_subjects() -> list[str]:
    _load()
    return sorted(_REGISTRY)
