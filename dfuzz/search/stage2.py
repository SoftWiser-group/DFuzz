"""Stage 2: input fuzzing by projected gradient ascent (Sec. 3.3).

Stage 2 keeps the Stage 1 configuration c* and the batches before the peak
step t*, and optimizes the batch of every step t = t*, ..., N-1 in turn while
the two runs train on the chosen batches.  For the batch B_t of step t:

1. embed B_t (OFF's embedding table) and start from a zero displacement;
2. for R rounds: take the gradient of the current-step discrepancy
   |l_ON(t) - l_OFF(t)| with respect to the input embeddings, move the
   displacement along it (step alpha, trust radius rho, both in units of each
   token's embedding norm), and project the displaced embeddings back to tokens
   by nearest-neighbour lookup, changing at most ``edits`` of each sequence;
3. keep the candidate batch (or B_t itself) with the largest current-step
   discrepancy, and train both runs one step on it.

The search is executed inside a normal lockstep run (:mod:`dfuzz.core.runner`):
steps before t* replay X0 exactly, so the state at t* is bit-identical to
Stage 1's (this replaces saving and loading checkpoints).  Candidate batches are
scored on scratch copies of the OFF/ON replicas, never on the live runs.

``proposals="random"`` replaces the gradient by a random Gaussian direction
with the same projection, budget and acceptance (the RQ2 baseline).
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..subjects.base import Role

PREFERENCE_LOSSES = ("cpo", "dpo", "orpo", "simpo", "kto")


@dataclass
class Stage2Spec:
    start_step: int = 0          # t*
    rounds: int = 4              # R
    step_size: float = 4.0       # alpha, in units of a token's embedding L2 norm
    radius: float = 16.0         # trust region of the displacement, same units
    edits: float = 0.25          # at most this fraction of tokens changed per sequence
    proposals: str = "gradient"  # gradient | random (RQ2 baseline)
    seed: int = 0                # random directions only

    def __post_init__(self):
        if self.rounds < 1 or self.start_step < 0 or self.step_size <= 0 or self.radius <= 0 or self.edits < 0:
            raise ValueError("invalid Stage 2 parameters")
        if self.proposals not in ("gradient", "random"):
            raise ValueError("proposals: gradient | random")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Stage2Spec":
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InputGradientUnsupported(RuntimeError):
    """The input gradient cannot be computed; gradient search never silently becomes random."""


class NonfiniteProposal(InputGradientUnsupported):
    """A non-finite input gradient at one step (e.g. fp16 overflow): the step keeps the best
    batch found so far and the search continues at the next step."""


def input_embedding(model: torch.nn.Module) -> torch.nn.Module:
    """The token-embedding module of an HF or Megatron model (through DDP / Float16Module wrappers)."""
    m = model
    for _ in range(4):
        get = getattr(m, "get_input_embeddings", None)
        if get is not None:
            try:
                emb = get()
            except NotImplementedError:
                emb = None
            if emb is not None:
                return emb
        if not hasattr(m, "module"):
            break
        m = m.module
    for name, mod in model.named_modules():
        if name.endswith(("word_embeddings", "embed_tokens", "wte")) and hasattr(mod, "weight"):
            return mod
    raise RuntimeError("no token-embedding module found")


def lift_displacement(x: torch.Tensor, actual: torch.Tensor, delta: torch.Tensor,
                      preference: bool = False) -> torch.Tensor:
    """Map the displacement of the B input sequences to the model's actual embedding call.

    Preference losses duplicate chosen/rejected sequences and reverse the rejected
    response; Megatron consumes the input prefix (sequence-first), leaving the
    final label token fixed.
    """
    expected, lifted = x, delta
    if preference:
        p = x.shape[1] // 2
        expected = torch.cat((x, torch.cat((x[:, :p], x[:, p:].flip(1)), dim=1)), dim=0)
        lifted = torch.cat((delta, torch.cat((delta[:, :p], delta[:, p:].flip(1)), dim=1)), dim=0)
    if actual.ndim != 2:
        raise InputGradientUnsupported("embedding indices must be a batch of sequences")
    if actual.shape[0] == expected.shape[0] and actual.shape[1] <= expected.shape[1]:
        if torch.equal(actual, expected[:, :actual.shape[1]]):
            return lifted[:, :actual.shape[1]]
    if actual.shape[1] == expected.shape[0] and actual.shape[0] <= expected.shape[1]:
        if torch.equal(actual.T, expected[:, :actual.shape[0]]):
            return lifted[:, :actual.shape[0]].transpose(0, 1)
    raise InputGradientUnsupported("unrecognised input transformation before the embedding layer")


@torch.no_grad()
def project_embeddings(z: torch.Tensor, x0: torch.Tensor, table: torch.Tensor,
                       max_edits: int, frozen_tail: int = 0) -> torch.Tensor:
    """Nearest-token projection with an exact per-sequence edit cap.

    Each position's nearest token (Euclidean) is computed; at most ``max_edits``
    positions per sequence change, chosen by how much closer their nearest token
    is than the original token.
    """
    table = table.detach().float()
    flat = z.detach().float().reshape(-1, z.shape[-1])
    old = x0.reshape(-1)
    norms = table.square().sum(-1)
    chunk = max(1, (1 << 24) // table.shape[0])
    tokens, gains = [], []
    for lo in range(0, len(flat), chunk):
        v = flat[lo:lo + chunk]
        distances = norms[None, :] - 2 * v @ table.T
        best, ids = distances.min(-1)
        previous = distances.gather(1, old[lo:lo + chunk, None]).squeeze(1)
        tokens.append(ids)
        gains.append(previous - best)
    tokens = torch.cat(tokens).view_as(x0)
    gain = torch.cat(gains).view_as(x0)
    if frozen_tail:
        gain[:, -frozen_tail:] = -math.inf
    result = x0.clone()
    k = min(max_edits, x0.shape[1] - frozen_tail)
    if k > 0:
        values, pos = gain.topk(k, dim=1)
        replacement = tokens.gather(1, pos)
        replacement = torch.where(values > 0, replacement, x0.gather(1, pos))
        result.scatter_(1, pos, replacement)
    return result


def ascent_direction(g: torch.Tensor, unit: torch.Tensor) -> torch.Tensor:
    """Ascent in dimensionless displacements u_i = delta_i / ||e_i||, normalized per sequence
    by its largest token gradient (relative token sensitivities are preserved)."""
    grad_u = unit * g
    return grad_u / grad_u.norm(dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp_min(1e-30)


def copy_training_state(dst: Any, src: Any) -> None:
    """Copy weights, buffers, optimizer state, schedule and loss scale from ``src`` to ``dst``.

    State dictionaries are deep-copied: load_state_dict alone can alias tensors and
    let a trial step corrupt the live run.
    """
    dst.load_params_from(src)
    if dst.optimizer is None or src.optimizer is None:
        raise RuntimeError("scratch replicas must be trainable")
    dst.optimizer.load_state_dict(copy.deepcopy(src.optimizer.state_dict()))
    for name in ("scheduler", "scaler"):
        a, b = getattr(dst, name, None), getattr(src, name, None)
        if (a is None) != (b is None):
            raise RuntimeError(f"incompatible {name} states")
        if a is not None:
            a.load_state_dict(copy.deepcopy(b.state_dict()))
    for name in ("step_count", "_last_lr"):
        if hasattr(src, name):
            setattr(dst, name, getattr(src, name))
    dst.zero_grad()


class InputSearch:
    """Selects the batch of each step from t* on (a scheduler of :class:`dfuzz.core.runner.Experiment`)."""

    def __init__(self, exp: Any, spec: Stage2Spec):
        self.exp, self.spec = exp, spec
        sources = {r.name: r for r in exp.replicas}
        if "on" not in sources:
            raise ValueError("Stage 2 requires OFF and ON replicas")
        self.names = ["off", "on"]
        self.sources = {n: sources[n] for n in self.names}
        self.scratch = {n: exp._replica(Role.parse(n), trainable=True) for n in self.names}
        self.emb = {n: input_embedding(self.scratch[n].model) for n in self.names}
        self.vocab = min(int(exp.vocab_size), self.emb["off"].weight.shape[0])
        self.preference = getattr(exp.subject, "kind", "") in PREFERENCE_LOSSES
        self.frozen_tail = int(exp.subject.extra_tokens)
        self.generator = torch.Generator(device=exp.device).manual_seed(spec.seed)

    def _restore(self) -> None:
        for n in self.names:
            copy_training_state(self.scratch[n], self.sources[n])

    def _gradient(self, x: torch.Tensor, delta: torch.Tensor, seed: int) -> torch.Tensor:
        """d|l_ON - l_OFF| / d(input embeddings) at the current state."""
        from ..core.switchboard import activate

        self._restore()
        losses, grads = [], []
        for n in self.names:
            rep, emb = self.scratch[n], self.emb[n]
            leaf = delta.detach().clone().requires_grad_(True)
            scale = float(rep.scaler.get_scale()) if rep.scaler is not None else (
                rep._grad_scale() if hasattr(rep, "_grad_scale") else 1.0)
            torch.manual_seed(seed)
            if self.exp.subject.name.startswith("compile."):
                # Pass the displacement explicitly through the compiled forward;
                # hooks installed after compilation are not a reliable interface.
                with activate(rep.behaviour), rep._autocast():
                    loss = rep.model(inputs_embeds=F.embedding(x, emb.weight) + leaf.to(emb.weight.dtype),
                                     labels=x).loss
                (loss * scale).backward()
            else:
                def hook(_module, args, out):
                    shift = lift_displacement(x, args[0], leaf, self.preference)
                    if shift.shape != out.shape:
                        raise InputGradientUnsupported("embedding output shape differs from its indices")
                    return out + shift.to(out.dtype)
                handle = emb.register_forward_hook(hook)
                try:
                    loss = rep.forward_backward(x)
                finally:
                    handle.remove()
            if leaf.grad is None:
                raise InputGradientUnsupported(f"{self.exp.subject.name}: no gradient reached the input")
            grad = leaf.grad.detach().float() / scale
            loss_value = float(loss.detach())
            if not torch.isfinite(grad).all() or not math.isfinite(loss_value):
                raise NonfiniteProposal("nonfinite loss or input gradient")
            losses.append(loss_value)
            grads.append(grad)
            rep.zero_grad()
        return (grads[1] - grads[0]) * (-1.0 if losses[1] < losses[0] else 1.0)

    def _score(self, x: torch.Tensor, step: int) -> float:
        """Current-step discrepancy |l_ON(t) - l_OFF(t)| of batch ``x`` (forward only)."""
        from ..core.runner import step_seed

        self._restore()
        vals = []
        with torch.no_grad():
            for n in self.names:
                torch.manual_seed(step_seed(self.exp.cfg.seed, step))
                vals.append(float(self.scratch[n].forward_backward(x, backward=False)))
        gap = abs(vals[1] - vals[0])
        return gap if math.isfinite(gap) else -math.inf

    def select(self, step: int, source: Any) -> tuple[list[int], dict]:
        ids = [int(i) for i in self.exp.stream.chunk_ids(step)]
        if step < self.spec.start_step:
            return ids, {"searched": False}
        devices = [self.exp.device.index or 0] if self.exp.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            return self._select(step, ids)

    def _select(self, step: int, ids: list[int]) -> tuple[list[int], dict]:
        from ..core.runner import step_seed

        spec = self.spec
        x0 = torch.from_numpy(self.exp.stream.tokens_for(np.asarray(ids))).to(self.exp.device)
        table = input_embedding(self.sources["off"].model).weight.detach()[:self.vocab].float()
        e0 = F.embedding(x0, table)
        unit = e0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        delta = torch.zeros_like(e0)
        k = math.floor(x0.shape[1] * spec.edits) if spec.edits < 1 else int(spec.edits)
        cache: dict[bytes, float] = {}

        def evaluate(tokens: torch.Tensor) -> float:
            key = tokens.detach().cpu().numpy().tobytes()
            if key not in cache:
                cache[key] = self._score(tokens, step)
            return cache[key]

        best_x, best = x0, evaluate(x0)
        base_score = best
        accepted = changed = zero_directions = 0
        nonfinite = None
        for _ in range(spec.rounds):
            if spec.proposals == "gradient":
                try:
                    g = self._gradient(x0, delta, step_seed(self.exp.cfg.seed, step))
                except NonfiniteProposal as exc:
                    nonfinite = repr(exc)[:200]
                    break
            else:
                g = torch.randn(delta.shape, generator=self.generator, device=delta.device, dtype=delta.dtype)
            if self.frozen_tail:
                g[:, -self.frozen_tail:] = 0
            zero_directions += int(not bool((g.norm(dim=-1, keepdim=True) > 0).any()))
            trial = delta + spec.step_size * unit * ascent_direction(g, unit)
            bound = spec.radius * unit
            trial = trial * (bound / trial.norm(dim=-1, keepdim=True).clamp_min(1e-30)).clamp(max=1)
            tokens = project_embeddings(e0 + trial, x0, table, k, self.frozen_tail)
            changed += int(bool((tokens != x0).any()))
            score = evaluate(tokens)
            # The continuous iterate is kept even if projection did not change a token.
            delta = trial.detach()
            if score > best:
                best_x, best = tokens.clone(), score
                accepted += 1
        edits = [[b, i, int(best_x[b, i])] for b, i in (best_x != x0).nonzero().tolist()]
        return ids, {"searched": True, "proposals": spec.proposals, "score": best, "base_score": base_score,
                     "accepted": accepted, "n_edits": len(edits), "edits": edits,
                     "changed_candidates": changed, "zero_directions": zero_directions,
                     "nonfinite_gradient": nonfinite}
