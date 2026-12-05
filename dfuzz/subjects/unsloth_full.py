"""Unsloth as users enable it: ``FastLanguageModel.from_pretrained(..., full_finetuning=True)``.

``import unsloth`` and ``from_pretrained`` replace ~170 callables across
Transformers/torch/PEFT/TRL/Accelerate.  The ON replica is built with those
patches live, exactly as in user code; afterwards every replacement becomes a
switchboard site, so the patches are visible only while the ON replica runs and
OFF replicas in the same process stay vanilla (checked bit for bit by
``tests/unsloth_full_check.py``).

Variants: ``unsloth.llama.all`` (Unsloth defaults, incl. its offloaded gradient
checkpointing) and ``unsloth.llama.all_nogc`` (``use_gradient_checkpointing=False``).
Unsloth trains with bf16 weights, so the precision is fixed to ``bf16-pure``.
"""

from __future__ import annotations

import importlib
import os
import shutil
import tempfile
import weakref
from importlib.metadata import version
from typing import Any, Optional

import torch

from ..core.config import TrainConfig
from ..core.perturb import NoiseSource
from ..core.sandbox import dispatch_changes, leaked, pristine_state, record_changes
from ..core.switchboard import SWITCHBOARD, activate
from .base import Role, RoleBehaviour, Subject, install_global_null

TOKENIZER = "TinyLlama/TinyLlama_v1.1"

_IMPORT_SITES: Optional[dict[str, Any]] = None


def ensure_unsloth_imported() -> dict[str, Any]:
    """``import unsloth`` once per process; its global patches become switchboard sites.

    Returns the site ids of the import-time patches.  Outside an ON behaviour
    the reference implementations are installed, so the process stays vanilla.
    """
    global _IMPORT_SITES
    if _IMPORT_SITES is None:
        if "unsloth" in __import__("sys").modules:
            raise RuntimeError("unsloth was imported outside DFuzz's recorder; its patches cannot be isolated")
        _, changes = record_changes(lambda: importlib.import_module("unsloth"))
        _IMPORT_SITES = dispatch_changes(changes, SWITCHBOARD, "unsloth")
    return dict(_IMPORT_SITES)


class UnslothFull(Subject):
    framework = "unsloth"
    family = "llama"
    supports_forward_controls = False
    # Unsloth's attention draws its own dropout masks (unlike eager attention).
    same_dropout_masks = False

    def __init__(self, name: str, gc: Any) -> None:
        super().__init__()
        self.name = name
        self.gc = gc
        self._imported = False

    def adapt_config(self, cfg: TrainConfig) -> TrainConfig:
        return cfg.replace(family="llama", precision="bf16-pure")

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        return None

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        if role.kind == "null":
            install_global_null(model, noise)

    def _base_dir(self, exp: Any) -> str:
        """The run's base model saved for ``from_pretrained``: one directory per Experiment (its ON
        replicas share it), removed when the Experiment is freed.  Kept on the Experiment itself, not
        keyed by ``id(exp)``: ids are reused by later runs in the same worker."""
        d = getattr(exp, "_unsloth_base_dir", None)
        if d is None:
            from transformers import AutoTokenizer

            d = tempfile.mkdtemp(prefix="unsloth_base_", dir=os.environ.get("TMPDIR"))
            weakref.finalize(exp, shutil.rmtree, d, True)
            exp.base.save_pretrained(d)
            AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(d)
            exp._unsloth_base_dir = d
        return d

    def _build_on(self, exp: Any) -> torch.nn.Module:
        path = self._base_dir(exp)
        self.register_sites(ensure_unsloth_imported())
        pristine = pristine_state()  # what OFF replicas see
        changes: list = []

        def load():
            from unsloth import FastLanguageModel

            model, _ = FastLanguageModel.from_pretrained(
                path, max_seq_length=exp.cfg.seq_len, dtype=torch.bfloat16, load_in_4bit=False,
                full_finetuning=True, use_exact_model_name=True, use_gradient_checkpointing=self.gc)
            return model

        with activate(RoleBehaviour(Role("on"), set(self.site_ids), None, self.on_impls)):
            model, more = record_changes(load)
        self.register_sites(dispatch_changes(changes + more, SWITCHBOARD, "unsloth"))
        leaks = leaked(pristine)
        if leaks:  # an Unsloth patch the recorder did not see would reach OFF and the nulls
            raise RuntimeError(f"building ON changed what OFF replicas run: {leaks[:20]}")
        return model

    def make_replica(self, exp: Any, role: Role, noise: Optional[NoiseSource], trainable: bool) -> Any:
        if role.kind != "on":
            return super().make_replica(exp, role, noise, trainable)
        from ..core.replica import Replica

        model = self._build_on(exp).to(exp.device)
        model.train()
        return Replica(role.name, exp.cfg, model, self.behaviour(role, noise), exp.device, trainable=trainable)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "gradient_checkpointing": str(self.gc), "version": version("unsloth"),
                "unsloth_zoo": version("unsloth_zoo"), "n_sites": len(self.site_ids)}


SUBJECTS = {
    "unsloth.llama.all": lambda: UnslothFull("unsloth.llama.all", "unsloth"),
    "unsloth.llama.all_nogc": lambda: UnslothFull("unsloth.llama.all_nogc", False),
}
