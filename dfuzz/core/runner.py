"""Lockstep execution of paired training runs.

One run trains several *replicas* of the same model side by side:

* ``off``          the reference implementation (optimization disabled);
* ``on``           the optimization enabled exactly as its library enables it;
* ``null@<seed>``  the reference implementation with unit-roundoff noise at the
                   replaced computation (the rounding-noise baseline, Sec. 4.2).

All replicas start from bit-identical weights and consume the same batch at
every step.  Per step we record each replica's training loss (the trajectory
Delta of the paper is max_t |l_X(t) - l_OFF(t)|), gradient norms and distances
to OFF; periodically we record parameter distances, the next-token KL and NLL
on a held-out probe batch, and (long runs) the held-out validation loss.

The data are either the default stream ``X0`` of the configuration, an
explicit per-step ``data_plan`` (a recorded input sequence X*), or batches
chosen online by a ``scheduler`` (Stage 2, :mod:`dfuzz.search.stage2`).
"""

from __future__ import annotations

import gc
import math
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Optional

import numpy as np
import torch

from ..subjects import get_subject
from ..subjects.base import Role
from .config import TrainConfig
from .data import DataStream, load_store, probe_batch
from .models import num_params
from .perturb import NoiseSource
from .replica import Replica


@dataclass
class RunSpec:
    cfg: TrainConfig
    subject: str
    roles: list[str] = field(default_factory=lambda: ["off", "on"])
    corpus: str = "fineweb_edu/llama32k"
    param_every: int = 10
    probe_every: int = 25
    probe_seqs: int = 4
    probe_len: int = 256
    device: str = "cuda"
    # Per-step chunk ids (optionally with token edits) to replay instead of X0.
    data_plan: Optional[list] = None
    # Online batch selection (Stage 2), see dfuzz.search.stage2.
    scheduler: Optional[dict] = None
    # Held-out validation loss every ``val_every`` steps (0: off).
    val_every: int = 0
    val_batches: int = 16
    # Profile one step of ON and OFF and record the CUDA kernels only ON launches.
    activity: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cfg"] = self.cfg.to_dict()
        return d


# ------------------------------------------------------------------ helpers --

def set_determinism(cfg: TrainConfig) -> None:
    """Bitwise run-to-run reproducibility of every replica.

    Strict mode matters: with ``warn_only=True`` PyTorch keeps the
    non-deterministic flash-attention backward, and two OFF runs of the same
    configuration drift apart, which would contaminate every ON-vs-OFF comparison.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32


def fresh_compiler() -> None:
    """Every run compiles from scratch and never silently stops compiling.

    torch.compile's caches live as long as the process, and a compiled function
    that has met ``recompile_limit`` guard sets runs eagerly for every new one.
    In a long-lived worker an optimization built on torch.compile (FlexAttention,
    Megatron's ``jit_fuser`` fusions) would thus silently become its unfused
    fallback.  The caches are cleared, the limit is raised, and reaching it is an
    error rather than a fallback, unless a library suppresses compile errors
    (Unsloth does on import; the two settings are exclusive).

    Assignments to torch's config are thread-local, and autograd runs backward
    passes on threads of its own, so the defaults are raised as well.
    """
    import torch._dynamo

    torch._dynamo.reset()
    cfg = torch._dynamo.config
    cfg.recompile_limit = max(cfg.recompile_limit, 64)
    cfg.fail_on_recompile_limit_hit = not cfg.suppress_errors
    entries = getattr(cfg, "_config", {})
    if "recompile_limit" in entries:
        entries["recompile_limit"].default = max(entries["recompile_limit"].default, 64)
        entries["fail_on_recompile_limit_hit"].default = not entries["suppress_errors"].default


def relax_compiler() -> None:
    """Undo :func:`fresh_compiler`'s ``fail_on_recompile_limit_hit`` until the replicas are built
    (a library imported meanwhile may turn on ``suppress_errors``, which torch refuses together with it)."""
    import torch._dynamo

    cfg = torch._dynamo.config
    cfg.fail_on_recompile_limit_hit = False
    entries = getattr(cfg, "_config", {})
    if "fail_on_recompile_limit_hit" in entries:
        entries["fail_on_recompile_limit_hit"].default = False


def step_seed(seed: int, step: int) -> int:
    return (seed * 1_000_003 + step * 7919 + 17) % (2**62)


def _pkg(name: str) -> Optional[str]:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def environment() -> dict[str, Any]:
    dev = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": dev.name if dev else None,
        "capability": f"{dev.major}.{dev.minor}" if dev else None,
        "packages": {p: _pkg(p) for p in ("triton", "transformers", "liger-kernel", "megatron-core", "unsloth",
                                          "cut-cross-entropy", "bitsandbytes")},
    }


@torch.no_grad()
def _sqdist(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    acc = torch.zeros((), dtype=torch.float64, device=a[0].device)
    for x, y in zip(a, b):
        acc += (x.double() - y.double()).pow(2).sum()
    return float(acc)


@torch.no_grad()
def _sqnorm(a: list[torch.Tensor]) -> float:
    acc = torch.zeros((), dtype=torch.float64, device=a[0].device)
    for x in a:
        acc += x.double().pow(2).sum()
    return float(acc)


def apply_edits(batch: torch.Tensor, edits: Optional[list]) -> torch.Tensor:
    """The batch with recorded token replacements ``[sequence, position, token]`` applied."""
    if not edits:
        return batch
    out = batch.clone()
    e = torch.as_tensor(edits, dtype=torch.long, device=batch.device)
    out[e[:, 0], e[:, 1]] = e[:, 2]
    return out


def loss_gap(result: dict[str, Any], name: str = "on") -> float:
    """Trajectory discrepancy Delta = max_t |l_name(t) - l_OFF(t)| (NaN if any step is non-finite)."""
    loss = result["traj"]["loss"]
    gaps = [abs(x - y) for x, y in zip(loss[name], loss["off"])]
    if not gaps or not all(math.isfinite(g) for g in gaps):
        return math.nan
    return max(gaps)


# --------------------------------------------------------------- experiment --

class Experiment:
    """Builds the replicas of one RunSpec and runs them in lockstep."""

    def __init__(self, spec: RunSpec) -> None:
        self.spec = spec
        self.subject = get_subject(spec.subject)
        self.cfg = self.subject.adapt_config(spec.cfg)
        self.device = torch.device(spec.device)
        set_determinism(self.cfg)
        relax_compiler()  # fresh_compiler() below, once the subject's libraries are loaded
        self.store = load_store(spec.corpus)
        self.vocab_size = self.store.vocab_size
        torch.set_num_threads(int(os.environ.get("DFUZZ_THREADS", "2")))
        torch.manual_seed(self.cfg.seed)
        self.base = self.subject.build_base(self.cfg, self.vocab_size)  # seeded initialization
        self.n_params = num_params(self.base)
        self.subject.setup_process(self.base)
        self.roles = [Role.parse(r) for r in spec.roles]
        if self.roles[0].kind != "off":
            raise ValueError("the first role must be 'off'")
        names = [r.name for r in self.roles]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate replica names in {names}")
        allowed = self.subject.roles_supported()
        for role in self.roles:
            if role.kind not in allowed:
                raise ValueError(f"{self.subject.name} does not support role {role.kind!r}")
        self.replicas = [self._replica(role) for role in self.roles]
        self.stream = DataStream(self.store, self.cfg.seq_len + self.subject.extra_tokens, self.cfg.batch_size,
                                 self.cfg.stream_seed)
        self.probe = probe_batch(self.store, min(self.cfg.seq_len, spec.probe_len), spec.probe_seqs, self.device)
        self.scheduler = None
        if spec.scheduler is not None:
            from ..search.stage2 import InputSearch, Stage2Spec

            self.scheduler = InputSearch(self, Stage2Spec.from_dict(spec.scheduler))
        if spec.data_plan is not None and len(spec.data_plan) < self.cfg.steps:
            raise ValueError("data_plan is shorter than the number of steps")
        # Distances pair parameters (and gradients) by position, so every replica must list them as OFF does.
        shapes = [tuple(p.shape) for p in self.replicas[0].params]
        for rep in self.replicas[1:]:
            if [tuple(p.shape) for p in rep.params] != shapes:
                raise RuntimeError(f"replica {rep.name}: its parameters do not pair with OFF's by position")
        fresh_compiler()  # last: the subject's libraries (and their compile settings) are loaded by now

    def _replica(self, role: Role, trainable: bool = True) -> Replica:
        noise = NoiseSource(role.seed, self.device, role.scale) if role.needs_noise else None
        return self.subject.make_replica(self, role, noise, trainable)

    def run(self) -> dict[str, Any]:
        spec, cfg = self.spec, self.cfg
        names = [r.name for r in self.replicas]
        others = names[1:]
        traj: dict[str, Any] = {
            "loss": {n: [] for n in names},
            "gnorm": {n: [] for n in names},
            "lr": [],
            "skipped": {n: [] for n in names},
            "dgrad": {n: [] for n in others},
            "param_steps": [],
            "dparam": {n: [] for n in others},
            "probe_steps": [],
            "kl": {n: [] for n in others},
            "agree": {n: [] for n in others},
            "probe_nll": {n: [] for n in names},
            "val_steps": [],
            "val_loss": {n: [] for n in names},
        }
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        activity = None
        if spec.activity and "on" in names and self.device.type == "cuda":
            from .activity import activity_probe

            activity = activity_probe(self)
        t0 = time.time()
        off = self.replicas[0]
        last = cfg.steps - 1
        status = "ok"
        off_bad = 0
        if self.scheduler is not None or spec.data_plan is not None:
            traj["data"] = []
            traj["sched"] = []
        for t in range(cfg.steps):
            edits = None
            if self.scheduler is not None:
                ids, info = self.scheduler.select(t, off)
                edits = info.pop("edits", None)
                ids = [int(i) for i in ids]
                traj["data"].append({"ids": ids, "edits": edits} if edits else ids)
                traj["sched"].append(info)
            elif spec.data_plan is not None:
                entry = spec.data_plan[t]
                ids, edits = (entry["ids"], entry.get("edits")) if isinstance(entry, dict) else (entry, None)
                traj["data"].append(entry)
            else:
                ids = self.stream.chunk_ids(t)
            batch = torch.from_numpy(self.stream.tokens_for(np.asarray(ids))).to(self.device)
            batch = apply_edits(batch, edits)
            for rep in self.replicas:
                torch.manual_seed(step_seed(cfg.seed, t))
                loss = rep.forward_backward(batch)
                traj["loss"][rep.name].append(float(loss))
            for rep in self.replicas:
                rep.unscale_()
            g_off = off.grads()
            for rep in self.replicas[1:]:
                traj["dgrad"][rep.name].append(math.sqrt(_sqdist(rep.grads(), g_off)))
            for rep in self.replicas:
                st = rep.step()
                traj["gnorm"][rep.name].append(st["grad_norm"])
                traj["skipped"][rep.name].append(st["skipped"])
            traj["lr"].append(off.optimizer.param_groups[0]["lr"])
            if t % spec.param_every == 0 or t == last:
                traj["param_steps"].append(t)
                ref_norm = math.sqrt(_sqnorm(off.params))
                for rep in self.replicas[1:]:
                    traj["dparam"][rep.name].append(math.sqrt(_sqdist(rep.params, off.params)) / ref_norm)
            if t % spec.probe_every == 0 or t == last:
                self._probe(t, traj)
            if spec.val_every and (t % spec.val_every == 0 or t == last):
                self._validate(t, traj)
            if not math.isfinite(traj["loss"]["off"][-1]):
                off_bad += 1
                # Under fp16 loss scaling an overflowing step is skipped and training continues;
                # only a persistent failure (or any failure at other precisions) ends the run.
                if not (cfg.precision == "fp16-amp" and traj["skipped"]["off"][-1]) or off_bad >= 20:
                    status = f"off_nonfinite_at_{t}"
                    break
            else:
                off_bad = 0
        return {
            "spec": spec.to_dict(),
            "cfg": cfg.to_dict(),
            "subject": self.subject.describe(),
            "n_params": self.n_params,
            "status": status,
            "steps_done": len(traj["loss"]["off"]),
            "seconds": time.time() - t0,
            "env": environment(),
            "traj": traj,
            "activity": activity,
            "peak_gb": (torch.cuda.max_memory_allocated(self.device) / 2**30 if self.device.type == "cuda" else None),
        }

    @torch.no_grad()
    def _validate(self, t: int, traj: dict) -> None:
        """Mean held-out loss of every replica on fixed validation batches (eval mode)."""
        if not hasattr(self, "_val"):
            L, B = self.stream.seq_len, self.cfg.batch_size
            n = self.spec.val_batches
            val = np.asarray(self.store.val[: n * B * L], dtype=np.int64).reshape(n, B, L)
            self._val = list(torch.from_numpy(val))
        traj["val_steps"].append(t)
        for rep in self.replicas:
            was = rep.model.training
            rep.model.eval()
            try:
                losses = [float(rep.forward_backward(b.to(self.device), backward=False)) for b in self._val]
            finally:
                rep.model.train(was)
            traj["val_loss"][rep.name].append(float(np.mean(losses)))

    @torch.no_grad()
    def _probe(self, t: int, traj: dict) -> None:
        traj["probe_steps"].append(t)
        targets = self.probe[:, 1:]
        lps = {}
        for rep in self.replicas:
            lp = rep.logprobs(self.probe)[:, :-1]
            lps[rep.name] = lp
            nll = -lp.gather(-1, targets.unsqueeze(-1)).mean()
            traj["probe_nll"][rep.name].append(float(nll))
        lp_off = lps["off"]
        p_off = lp_off.exp()
        top_off = lp_off.argmax(-1)
        for rep in self.replicas[1:]:
            lp = lps[rep.name]
            kl = (p_off * (lp_off - lp)).sum(-1).mean()
            traj["kl"][rep.name].append(float(kl))
            traj["agree"][rep.name].append(float((lp.argmax(-1) == top_off).float().mean()))


def run(spec: RunSpec) -> dict[str, Any]:
    """Run one spec and release its GPU memory afterwards."""
    exp = None
    try:
        exp = Experiment(spec)
        return exp.run()
    finally:
        exp = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
