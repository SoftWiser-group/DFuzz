# The reference implementations in this file are adapted from the test suite of
# Liger-Kernel (https://github.com/linkedin/Liger-Kernel), which is distributed
# under the following license:
#
# BSD 2-CLAUSE LICENSE
# Copyright 2024 LinkedIn Corporation
# All Rights Reserved.
# Redistribution and use in source and binary forms, with or
# without modification, are permitted provided that the following
# conditions are met:
# 1. Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above
# copyright notice, this list of conditions and the following
# disclaimer in the documentation and/or other materials provided
# with the distribution.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Reference (OFF) implementations of the losses Liger-Kernel accelerates.

Each function follows the reference Liger-Kernel's own test suite (v0.8.4,
``test/``) checks the kernel against - itself adapted from PyTorch, Hugging
Face TRL, or the loss's paper - so that OFF is the library's intended
semantics rather than our own reading of it (see the license notice above).

Sources (all under https://github.com/linkedin/Liger-Kernel/tree/v0.8.4/test):
  kl_div        transformers/test_kl_div.py        (torch.nn.KLDivLoss)
  jsd           transformers/test_jsd.py           (JSD)
  tvd           transformers/test_tvd.py           (TorchTVDLoss)
  ce_tvd        transformers/test_fused_ce_tvd.py  (torch_ce_tvd)
  fl_jsd        transformers/test_fused_linear_jsd.py     (TorchLMHeadJSD)
  fl_kl_div     transformers/test_fused_linear_kl_div.py  (TorchLMHeadKLDiv)
  jsd_distill   chunked_loss/test_jsd_loss.py      (HFJSDLoss over HFDistillationLoss, utils.py)
  cosine_distill chunked_loss/test_cosine_loss.py  (HFCosineLoss)
  dpo, orpo, cpo, simpo, kto   chunked_loss/test_{dpo,orpo,cpo,simpo,kto}_loss.py (HF*Loss over
                HFAlignmentLoss, utils.py; SimPO is HFCPOLoss with loss_type="simpo")
  grpo          chunked_loss/test_grpo_loss.py     (TorchLMHeadGRPO, loss_type="grpo", token-level IS)

All functions take the same arguments as the corresponding Liger module's
``forward`` and return the loss (``ce_tvd`` returns the per-token terms).
Where the tests upcast to float32 these functions use ``_up``, which leaves
float64 alone, so that the float64 REF replica of the local probe computes
the loss in float64 too; every other dtype is upcast exactly as before.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

IGNORE = -100


def _up(x: torch.Tensor) -> torch.Tensor:
    """The tests' ``.float()``, except that float64 (the REF replica) stays float64."""
    return x if x.dtype == torch.float64 else x.float()


# ------------------------------------------------------------- logit level --

def kl_div(log_q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """KL(p || q) with q given as log-probabilities, 'batchmean' (torch.nn.KLDivLoss)."""
    return F.kl_div(log_q, p, reduction="batchmean", log_target=False)


def jsd(log_q: torch.Tensor, log_p: torch.Tensor, shift_labels: Optional[torch.Tensor] = None,
        beta: float = 0.5) -> torch.Tensor:
    """Generalised JSD between student log_q and teacher log_p, mean over non-ignored rows."""
    dtype = log_q.dtype
    log_p, log_q = _up(log_p).view(-1, log_p.size(-1)), _up(log_q).view(-1, log_q.size(-1))
    log_m = torch.logaddexp(log_p + math.log(beta), log_q + math.log1p(-beta))
    loss = (beta * F.kl_div(log_m, log_p, reduction="none", log_target=True).sum(-1)
            + (1 - beta) * F.kl_div(log_m, log_q, reduction="none", log_target=True).sum(-1))
    if shift_labels is not None:
        keep = shift_labels != IGNORE
        n = int(keep.sum())
        loss = torch.where(keep, loss, 0.0)
        loss = (loss / n).sum() if n else loss.sum() * 0.0
    else:
        loss = (loss / log_q.shape[0]).sum()
    return loss.to(dtype)


def tvd(p: torch.Tensor, q: torch.Tensor, shift_labels: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Total variation distance, 'batchmean' over non-ignored rows."""
    t = torch.abs(p - q) / 2.0
    n = p.size(0)
    if shift_labels is not None:
        t = torch.where(shift_labels.unsqueeze(1) != IGNORE, t, torch.zeros_like(t))
        n = int((shift_labels != IGNORE).sum())
        if n == 0:
            return t.sum() * 0.0
    return t.sum() / n


def ce_tvd(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
           target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token cross-entropy and TVD, both in float32 (float64 for REF), unreduced."""
    s, t = _up(student_logits), _up(teacher_logits)
    ce = F.cross_entropy(s, target, reduction="none", ignore_index=IGNORE)
    tv = 0.5 * (torch.softmax(s, -1) - torch.softmax(t, -1)).abs().sum(-1)
    ignored = target == IGNORE
    return torch.where(ignored, torch.zeros_like(ce), ce), torch.where(ignored, torch.zeros_like(tv), tv)


# -------------------------------------------------- fused linear (Triton) --

def fl_jsd(student_input: torch.Tensor, student_weight: torch.Tensor, teacher_input: torch.Tensor,
           teacher_weight: torch.Tensor, shift_labels: Optional[torch.Tensor], beta: float = 0.5,
           temperature: float = 1.0) -> torch.Tensor:
    s = _up(student_input @ student_weight.t())
    t = _up(teacher_input @ teacher_weight.t())
    return jsd(torch.log_softmax(s / temperature, -1), torch.log_softmax(t / temperature, -1), shift_labels,
               beta=beta)


def fl_kl_div(student_input: torch.Tensor, student_weight: torch.Tensor, target: torch.Tensor,
              shift_labels: Optional[torch.Tensor] = None, temperature: float = 1.0,
              eps: float = 1e-10) -> torch.Tensor:
    """KL(target || student), 'batchmean'; ``target`` holds probabilities."""
    log_p = torch.log_softmax(_up(student_input @ student_weight.t()) / temperature, -1)
    q = _up(target)
    mat = q * (torch.log(q.clamp_min(eps)) - log_p)
    if shift_labels is not None:
        keep = (shift_labels != IGNORE).float().unsqueeze(-1)
        mat = mat * keep
        n = int(keep.sum())
    else:
        n = student_input.shape[0]
    return mat.sum() / n if n else mat.sum() * 0.0


# ------------------------------------------------ chunked: distillation --

def _distill_logits(student_input, student_weight, teacher_input, teacher_weight, target):
    s = _up(student_input.view(-1, student_input.shape[-1]) @ student_weight.t())
    with torch.no_grad():
        t = _up(teacher_input.view(-1, teacher_input.shape[-1]) @ teacher_weight.t())
    hard = F.cross_entropy(s, target.view(-1), ignore_index=IGNORE)
    return s, t, hard


def jsd_distill(student_input, student_weight, teacher_input, teacher_weight, true_labels,
                weight_hard_loss: float = 0.5, weight_soft_loss: float = 0.5, beta: float = 0.5,
                temperature: float = 1.0) -> torch.Tensor:
    s, t, hard = _distill_logits(student_input, student_weight, teacher_input, teacher_weight, true_labels)
    s, t = s / temperature, t / temperature
    ls, lt = F.log_softmax(s, -1), F.log_softmax(t, -1)
    log_m = torch.logsumexp(torch.stack([ls + math.log(1 - beta), lt + math.log(beta)]), 0)
    loss = (beta * F.kl_div(log_m, lt, reduction="none", log_target=True)
            + (1 - beta) * F.kl_div(log_m, ls, reduction="none", log_target=True)).sum(-1)
    mask = true_labels.view(-1) != IGNORE
    soft = (loss * mask.float()).sum() / mask.sum().clamp_min(1)
    return weight_hard_loss * hard + weight_soft_loss * soft


def cosine_distill(student_input, student_weight, teacher_input, teacher_weight, true_labels,
                   weight_hard_loss: float = 0.5, weight_soft_loss: float = 0.5, beta: float = 0.5,
                   temperature: float = 1.0) -> torch.Tensor:
    s, t, hard = _distill_logits(student_input, student_weight, teacher_input, teacher_weight, true_labels)
    s, t = s / temperature, t / temperature
    cos = F.cosine_similarity(F.normalize(s, p=2, dim=-1), F.normalize(t, p=2, dim=-1), dim=-1)
    soft = (beta * (1 - cos)).mean()
    return weight_hard_loss * hard + weight_soft_loss * soft


# -------------------------------------------------- chunked: preference --

def _batch_logps(logits: torch.Tensor, labels: torch.Tensor, average: bool) -> torch.Tensor:
    mask = labels != IGNORE
    labels = torch.where(mask, labels, 0)
    lp = torch.gather(logits.log_softmax(-1), 2, labels.unsqueeze(2)).squeeze(2)
    s = (lp * mask).sum(-1)
    return s / mask.sum(-1) if average else s


def _policy(weight, _input, target, bias, average, nll: bool):
    logits = _input @ weight.t()
    if bias is not None:
        logits = logits + bias
    logits = _up(logits)
    half = _input.shape[0] // 2
    nll_loss = (F.cross_entropy(logits[:half].reshape(-1, logits.shape[-1]), target[:half].reshape(-1),
                                ignore_index=IGNORE) if nll else torch.zeros((), device=logits.device))
    logps = _batch_logps(logits, target, average)
    return logps, nll_loss


def _ref_logps(ref_input, ref_weight, target, ref_bias, average):
    # Upcast as for the policy (and as Liger's chunk_forward does).  Liger's test reference skips it, which in
    # bf16-pure training rounds a 512-token log-probability sum (~ -5e3) to a multiple of 32.
    with torch.no_grad():
        logits = ref_input @ ref_weight.t()
        if ref_bias is not None:
            logits = logits + ref_bias
        return _batch_logps(_up(logits), target, average)


def dpo(lin_weight, _input, target, bias=None, ref_input=None, ref_weight=None, ref_bias=None,
        beta: float = 0.1) -> torch.Tensor:
    """DPO (sigmoid), summed log-probabilities, no NLL term (Liger defaults)."""
    logps, _ = _policy(lin_weight, _input, target, bias, average=False, nll=False)
    ref = _ref_logps(ref_input, ref_weight, target, ref_bias, average=False)
    half = _input.shape[0] // 2
    chosen = logps[:half] - ref[:half]
    rejected = logps[half:] - ref[half:]
    return (-F.logsigmoid(beta * (chosen - rejected))).mean()


def orpo(lin_weight, _input, target, bias=None, beta: float = 0.1) -> torch.Tensor:
    """ORPO with the chosen-response NLL term (alpha = 1), mean log-probabilities."""
    logps, nll = _policy(lin_weight, _input, target, bias, average=True, nll=True)
    half = _input.shape[0] // 2
    c, r = logps[:half], logps[half:]
    log_odds = (c - r) - (torch.log1p(-torch.exp(c)) - torch.log1p(-torch.exp(r)))
    return nll + (-beta * F.logsigmoid(log_odds)).mean()


def _cpo_like(lin_weight, _input, target, bias, beta, alpha, gamma: Optional[float], average: bool):
    logps, nll = _policy(lin_weight, _input, target, bias, average=average, nll=True)
    half = _input.shape[0] // 2
    logits = logps[:half] - logps[half:]
    if gamma is not None:
        logits = logits - gamma / beta
    return alpha * nll + (-F.logsigmoid(beta * logits)).mean()


def cpo(lin_weight, _input, target, bias=None, beta: float = 0.1, alpha: float = 1.0) -> torch.Tensor:
    """CPO (sigmoid), summed log-probabilities (Liger's average_log_prob=False)."""
    return _cpo_like(lin_weight, _input, target, bias, beta, alpha, None, average=False)


def simpo(lin_weight, _input, target, bias=None, beta: float = 0.1, alpha: float = 1.0,
          gamma: float = 0.5) -> torch.Tensor:
    """SimPO: length-normalised (mean) log-probabilities with margin gamma."""
    return _cpo_like(lin_weight, _input, target, bias, beta, alpha, gamma, average=True)


def kto(_input, lin_weight, target, bias=None, preference_labels=None, ref_input=None, ref_weight=None,
        ref_bias=None, kl=None, beta: float = 0.1) -> torch.Tensor:
    """KTO with a reference model, summed log-probabilities (Liger's average_log_prob=False)."""
    logits = _input @ lin_weight.t()
    if bias is not None:
        logits = logits + bias
    logps = _batch_logps(_up(logits), target, average=False)
    ref = _ref_logps(ref_input, ref_weight, target, ref_bias, average=False)
    kl = torch.zeros(1, device=logps.device) if kl is None else kl
    pl = preference_labels
    chosen = 1 - torch.sigmoid(beta * ((logps[pl] - ref[pl]) - kl))
    rejected = 1 - torch.sigmoid(beta * (kl - (logps[~pl] - ref[~pl])))
    return torch.cat([chosen, rejected]).mean()


# ------------------------------------------------------ chunked: RL (GRPO) --

def grpo(_input, lin_weight, selected_token_ids, attention_mask, advantages, bias=None,
         ref_per_token_logps=None, old_per_token_logps=None, ref_input=None, ref_weight=None, ref_bias=None,
         beta: float = 0.04, epsilon_low: float = 0.2, epsilon_high: float = 0.2) -> torch.Tensor:
    """GRPO (loss_type="grpo": per-sequence mean, then batch mean), token-level importance ratio."""
    logits = _input @ lin_weight.t()
    if bias is not None:
        logits = logits + bias
    logp = F.log_softmax(_up(logits), -1).gather(-1, selected_token_ids.unsqueeze(-1)).squeeze(-1)
    if ref_per_token_logps is None:
        with torch.no_grad():
            ref_logits = ref_input @ ref_weight.t()
            if ref_bias is not None:
                ref_logits = ref_logits + _up(ref_bias)
            ref_per_token_logps = F.log_softmax(_up(ref_logits), -1).gather(
                -1, selected_token_ids.unsqueeze(-1)).squeeze(-1)
    mask = attention_mask.to(logp.dtype)
    old = _up(old_per_token_logps) if old_per_token_logps is not None else logp.detach()
    coef_1 = torch.exp(logp - old)
    coef_2 = torch.clamp(coef_1, 1 - epsilon_low, 1 + epsilon_high)
    adv = advantages.unsqueeze(1)
    per_token = -torch.min(coef_1 * adv, coef_2 * adv)
    if beta != 0.0:
        ref = _up(ref_per_token_logps)
        per_token = per_token + beta * (torch.exp(ref - logp) - (ref - logp) - 1.0)
    return ((per_token * mask).sum(-1) / torch.clamp(mask.sum(-1), min=1.0)).mean()
