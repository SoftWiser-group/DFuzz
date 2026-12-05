"""Liger-Kernel loss functions: distillation, preference optimisation and GRPO.

These losses replace a training objective rather than a model component, so
each subject trains a LLaMA model with the corresponding objective:

* logit-level distillation (``kl_div``, ``jsd``, ``tvd``, ``ce_tvd``): the
  student's next-token distribution is matched to a frozen, trained teacher
  (:mod:`dfuzz.core.teacher`); inputs are logits or (log-)probabilities.
* fused-linear distillation (``fl_jsd``, ``fl_kl_div``, ``jsd_distill``,
  ``cosine_distill``): the loss takes the final hidden states and LM-head
  weights of student and teacher and never materialises full logits.
* preference optimisation (``dpo``, ``orpo``, ``cpo``, ``simpo``, ``kto``):
  each sequence is split into a prompt (first half) and a response (second
  half); the chosen response is the real text, the rejected one the same tokens
  in reverse order.  DPO and KTO use a frozen copy of the initial policy as the
  reference model.
* ``grpo``: on-policy GRPO on the response half, with per-sequence advantages
  given by the batch-standardised log-likelihood of the response under the
  frozen reference model.

Site: the loss function itself.  OFF calls the reference in
:mod:`dfuzz.subjects.loss_refs` (from Liger's own test suite), ON the Liger
module with its default settings (except where noted), the null role the
reference with rounding-level perturbations of its output and input gradients.
Teacher and reference-model outputs are computed once per batch, in float32,
with every switchboard site in its OFF position, so all replicas see the same
targets.  Probes (KL, NLL) use the model's ordinary language-modelling head.
"""

from __future__ import annotations

import copy
import weakref
from importlib.metadata import version
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from ..core.perturb import NoiseSource, perturbed
from ..core.switchboard import Behaviour, activate
from . import loss_refs as R
from .base import Role, Subject

IGNORE = R.IGNORE


def _acc(x: torch.Tensor) -> torch.Tensor:
    """Accumulation precision: float64 for the reference replica, float32 otherwise."""
    return x if x.dtype == torch.float64 else x.float()


class _PerBatch:
    """A dict of values per batch tensor, keyed by identity; an entry dies with its tensor.

    (``weakref.WeakKeyDictionary`` cannot hold tensors: key comparison would
    call the element-wise ``Tensor.__eq__``.)
    """

    def __init__(self) -> None:
        self._d: dict[int, tuple[weakref.ref, dict]] = {}

    def __call__(self, t: torch.Tensor) -> dict:
        k = id(t)
        e = self._d.get(k)
        if e is None or e[0]() is not t:
            e = (weakref.ref(t, lambda _r, k=k, d=self._d: d.pop(k, None)), {})
            self._d[k] = e
        return e[1]


class _Frozen:
    """A frozen language model whose outputs are computed once per training batch."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model.eval().requires_grad_(False)
        self.entry = _PerBatch()

    @torch.no_grad()
    def hidden(self, ids: torch.Tensor, key: Any = None, inputs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Final hidden states (float32) for ``inputs`` (default ``ids``), cached under ``ids``."""
        e = self.entry(ids)
        k = ("hidden", key)
        if k not in e:
            x = ids if inputs is None else inputs
            p = next(self.model.parameters())
            if p.device != x.device:
                self.model.to(x.device)
            with activate(Behaviour()), torch.autocast(x.device.type, enabled=False):
                e[k] = self.model.model(input_ids=x).last_hidden_state.float()
        return e[k]

    @property
    def weight(self) -> torch.Tensor:
        return self.model.lm_head.weight

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        e = self.entry(ids)
        if "logits" not in e:
            e["logits"] = self.hidden(ids) @ self.weight.float().t()
        return e["logits"]


# ---------------------------------------------------------------- objectives --
# An objective computes the training loss of ``model`` on ``ids`` by calling
# ``loss_fn`` (the role's implementation of the site).

def _student_hidden(model: torch.nn.Module, ids: torch.Tensor) -> torch.Tensor:
    return model.model(input_ids=ids).last_hidden_state


def _obj_logits(kind: str) -> Callable:
    def objective(model, ids, loss_fn, teacher: _Frozen, ref: Optional[_Frozen]) -> torch.Tensor:
        h = _student_hidden(model, ids)[:, :-1]
        s = model.lm_head(h).reshape(-1, model.lm_head.out_features)
        t = teacher.logits(ids)[:, :-1].reshape(s.shape)
        y = ids[:, 1:].reshape(-1)
        if kind == "kl_div":
            return loss_fn(F.log_softmax(_acc(s), -1), F.softmax(t.to(_acc(s).dtype), -1))
        if kind == "jsd":
            return loss_fn(F.log_softmax(_acc(s), -1), F.log_softmax(t.to(_acc(s).dtype), -1), y)
        if kind == "tvd":
            return loss_fn(F.softmax(_acc(s), -1), F.softmax(t.to(_acc(s).dtype), -1), y)
        if kind == "ce_tvd":
            ce, tv = loss_fn(s, t.to(s.dtype), y)
            n = (y != IGNORE).sum().clamp_min(1)
            return (ce.sum() + tv.sum()) / n
        raise ValueError(kind)

    return objective


def _obj_fused(kind: str) -> Callable:
    def objective(model, ids, loss_fn, teacher: _Frozen, ref: Optional[_Frozen]) -> torch.Tensor:
        h = _student_hidden(model, ids)[:, :-1]
        h = h.reshape(-1, h.shape[-1])
        w = model.lm_head.weight
        y = ids[:, 1:].reshape(-1)
        th = teacher.hidden(ids)[:, :-1].reshape(h.shape[0], -1).to(h.dtype)
        tw = teacher.weight.to(h.dtype)
        if kind == "fl_kl_div":
            probs = F.softmax(teacher.logits(ids)[:, :-1].reshape(h.shape[0], -1), -1).to(_acc(h).dtype)
            return loss_fn(h, w, probs, y)
        return loss_fn(h, w, th, tw, y)

    return objective


def _split(ids: torch.Tensor) -> int:
    return ids.shape[1] // 2


_PAIRS = _PerBatch()


def _pairs(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(chosen; rejected) sequences and their targets (prompt positions ignored), cached per batch."""
    e = _PAIRS(ids)
    if "pairs" not in e:
        P = _split(ids)
        rejected = torch.cat([ids[:, :P], ids[:, P:].flip(-1)], dim=1)
        both = torch.cat([ids, rejected], dim=0)
        target = both[:, 1:].clone()
        target[:, : P - 1] = IGNORE
        e["pairs"] = (both, target)
    return e["pairs"]


def _obj_preference(kind: str) -> Callable:
    def objective(model, ids, loss_fn, teacher: Optional[_Frozen], ref: Optional[_Frozen]) -> torch.Tensor:
        both, target = _pairs(ids)
        h = _student_hidden(model, both)[:, :-1]
        w = model.lm_head.weight
        if kind in ("dpo", "kto"):
            rh = ref.hidden(ids, key="pairs", inputs=both)[:, :-1].to(h.dtype)
            rw = ref.weight.to(h.dtype)
            if kind == "dpo":
                return loss_fn(w, h, target, None, rh, rw)
            B = ids.shape[0]
            labels = torch.cat([torch.ones(B, dtype=torch.bool), torch.zeros(B, dtype=torch.bool)]).to(ids.device)
            return loss_fn(h, w, target, None, labels, rh, rw)
        return loss_fn(w, h, target)

    return objective


def _obj_grpo(model, ids, loss_fn, teacher: Optional[_Frozen], ref: _Frozen) -> torch.Tensor:
    P = _split(ids)
    sel = ids[:, 1:]
    mask = torch.zeros_like(sel)
    mask[:, P - 1:] = 1
    rh_full = ref.hidden(ids)
    cache = ref.entry(ids)
    if "adv" not in cache:
        with torch.no_grad():
            lp = F.log_softmax(rh_full[:, :-1] @ ref.weight.float().t(), -1).gather(-1, sel.unsqueeze(-1)).squeeze(-1)
            score = (lp * mask).sum(-1) / mask.sum(-1)
            cache["adv"] = (score - score.mean()) / (score.std(unbiased=False) + 1e-4)
    h = _student_hidden(model, ids)[:, :-1]
    rh = rh_full[:, :-1].to(h.dtype)
    adv = cache["adv"].to(_acc(h).dtype)
    return loss_fn(h, model.lm_head.weight, sel, mask, adv, None, None, None, rh, ref.weight.to(h.dtype))


# ------------------------------------------------------------------- subjects --

def _liger(kind: str) -> Callable:
    """The optimized implementation (Liger module with default settings unless noted)."""
    import liger_kernel.chunked_loss as C
    import liger_kernel.transformers as T

    if kind == "kl_div":
        return T.LigerKLDIVLoss(reduction="batchmean")  # the true KL; both default to 'mean' (sum / (B*V))
    if kind == "jsd":
        return T.LigerJSD()
    if kind == "tvd":
        return T.LigerTVDLoss()
    if kind == "ce_tvd":
        return T.LigerFusedCETVDLoss()
    if kind == "fl_jsd":
        return T.LigerFusedLinearJSD()
    if kind == "fl_kl_div":
        return T.LigerFusedLinearKLDivLoss()
    if kind == "jsd_distill":
        return C.LigerFusedLinearJSDLoss()
    if kind == "cosine_distill":
        return C.LigerFusedLinearCosineSimilarityLoss()
    if kind == "dpo":
        return C.LigerFusedLinearDPOLoss()
    if kind == "orpo":
        return C.LigerFusedLinearORPOLoss()
    if kind == "cpo":
        return C.LigerFusedLinearCPOLoss()
    if kind == "simpo":
        return C.LigerFusedLinearSimPOLoss()
    if kind == "kto":
        return C.LigerFusedLinearKTOLoss(use_ref_model=True)  # KTO as trained with a reference model
    if kind == "grpo":
        return C.LigerFusedLinearGRPOLoss(loss_type="grpo")  # the original GRPO normalisation
    raise ValueError(kind)


_REFS: dict[str, Callable] = {
    "kl_div": R.kl_div, "jsd": R.jsd, "tvd": R.tvd, "ce_tvd": R.ce_tvd, "fl_jsd": R.fl_jsd,
    "fl_kl_div": R.fl_kl_div, "jsd_distill": R.jsd_distill, "cosine_distill": R.cosine_distill, "dpo": R.dpo,
    "orpo": R.orpo, "cpo": R.cpo, "simpo": R.simpo, "kto": R.kto, "grpo": R.grpo,
}
_OBJECTIVES: dict[str, Callable] = {
    **{k: _obj_logits(k) for k in ("kl_div", "jsd", "tvd", "ce_tvd")},
    **{k: _obj_fused(k) for k in ("fl_jsd", "fl_kl_div", "jsd_distill", "cosine_distill")},
    **{k: _obj_preference(k) for k in ("dpo", "orpo", "cpo", "simpo", "kto")},
    "grpo": _obj_grpo,
}
_NEEDS_TEACHER = {"kl_div", "jsd", "tvd", "ce_tvd", "fl_jsd", "fl_kl_div", "jsd_distill", "cosine_distill"}
_NEEDS_REF = {"dpo", "kto", "grpo"}


def _first(out: Any) -> torch.Tensor:
    """Liger modules may return (loss, aux...); the training loss is the first element."""
    return out[0] if isinstance(out, (tuple, list)) else out


class LigerLossSubject(Subject):
    framework = "liger"
    family = "llama"
    supports_forward_controls = False

    def __init__(self, name: str, kind: str, description: str) -> None:
        super().__init__()
        self.name = name
        self.kind = kind
        self.description = description
        self._on: Optional[Callable] = None
        self._teacher: Optional[_Frozen] = None
        self._ref: Optional[_Frozen] = None

    def setup_process(self, sample_model: torch.nn.Module) -> None:
        if self._on is None:
            self._on = _liger(self.kind)
        if self.kind in _NEEDS_TEACHER and self._teacher is None:
            from ..core.teacher import load_teacher

            self._teacher = _Frozen(load_teacher(sample_model.config.vocab_size))
        if self.kind in _NEEDS_REF:  # a fresh frozen copy of this run's initial policy
            self._ref = _Frozen(copy.deepcopy(sample_model))

    def prepare(self, model: torch.nn.Module, role: Role, noise: Optional[NoiseSource]) -> None:
        ref_fn = _REFS[self.kind]
        if role.kind == "on":
            on = self._on
            impl = on if self.kind == "ce_tvd" else (lambda *a: _first(on(*a)))  # ce_tvd returns (ce, tvd)
        elif role.kind == "null":
            impl = perturbed(ref_fn, noise)
        elif role.kind in ("off", "ref"):
            impl = ref_fn
        else:  # pragma: no cover - flip/nondet build an OFF model and skip prepare
            raise ValueError(role.kind)
        objective, teacher, ref = _OBJECTIVES[self.kind], self._teacher, self._ref
        from transformers.modeling_outputs import CausalLMOutputWithPast

        def forward(this, input_ids=None, labels=None, **kwargs):
            if labels is None:  # probes: the ordinary language-modelling head
                return type(this).forward(this, input_ids=input_ids, **kwargs)
            return CausalLMOutputWithPast(loss=objective(this, input_ids, impl, teacher, ref), logits=None)

        model.forward = forward.__get__(model, type(model))

    def make_replica(self, exp: Any, role: Role, noise: Optional[NoiseSource], trainable: bool) -> Any:
        rep = super().make_replica(exp, role, noise, trainable)
        if role.kind in ("flip", "nondet"):  # these skip prepare(); they still train with the OFF objective
            self.prepare(rep.model, Role("off"), None)
        return rep

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "kind": self.kind, "version": version("liger-kernel"),
                "description": self.description}


_KINDS = {
    "kl_div": "LigerKLDIVLoss vs torch KLDivLoss (logit-level distillation)",
    "jsd": "LigerJSD (generalised JSD, beta=0.5) vs eager JSD",
    "tvd": "LigerTVDLoss vs eager total variation distance",
    "ce_tvd": "LigerFusedCETVDLoss (per-token CE + TVD) vs eager",
    "fl_jsd": "LigerFusedLinearJSD (LM head + JSD) vs eager",
    "fl_kl_div": "LigerFusedLinearKLDivLoss (LM head + KL to teacher probabilities) vs eager",
    "jsd_distill": "chunked LigerFusedLinearJSDLoss (hard 0.5 + soft 0.5) vs eager",
    "cosine_distill": "chunked LigerFusedLinearCosineSimilarityLoss vs eager",
    "dpo": "chunked LigerFusedLinearDPOLoss (sigmoid, reference model) vs TRL-style eager",
    "orpo": "chunked LigerFusedLinearORPOLoss vs TRL-style eager",
    "cpo": "chunked LigerFusedLinearCPOLoss vs TRL-style eager",
    "simpo": "chunked LigerFusedLinearSimPOLoss vs TRL-style eager",
    "kto": "chunked LigerFusedLinearKTOLoss (reference model) vs TRL-style eager",
    "grpo": "chunked LigerFusedLinearGRPOLoss (loss_type=grpo, reference model) vs TRL-style eager",
}

SUBJECTS = {f"liger.loss.{k}": (lambda k=k, d=d: LigerLossSubject(f"liger.loss.{k}", k, d)) for k, d in _KINDS.items()}
