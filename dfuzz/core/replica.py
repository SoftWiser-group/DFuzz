"""A replica = one model instance + optimizer + precision policy + behaviour.

All replicas of one experiment start from bit-identical weights and see the
same batches; they differ only in their behaviour (which implementation runs
at the subject's sites) and, for the high-precision reference, in dtype.
"""

from __future__ import annotations

import contextlib
import math
from typing import Callable, Iterator, Optional

import torch

from .config import TrainConfig
from .switchboard import Behaviour, activate

_AUTOCAST = {"bf16-amp": torch.bfloat16, "fp16-amp": torch.float16}


def lr_lambda(cfg: TrainConfig):
    def fn(step: int) -> float:
        if cfg.warmup_steps and step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        if cfg.schedule == "constant":
            return 1.0
        horizon = cfg.schedule_steps or cfg.steps
        progress = (step - cfg.warmup_steps) / max(1, horizon - cfg.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        if cfg.schedule == "linear":
            shape = 1.0 - progress
        elif cfg.schedule == "cosine":
            shape = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            raise ValueError(cfg.schedule)
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * shape

    return fn


class Replica:
    def __init__(
        self,
        name: str,
        cfg: TrainConfig,
        model: torch.nn.Module,
        behaviour: Behaviour,
        device: torch.device | str,
        *,
        trainable: bool = True,
        reference_dtype: Optional[torch.dtype] = None,
        optimizer_factory: Optional[Callable[[list, TrainConfig], torch.optim.Optimizer]] = None,
        deterministic: bool = True,
    ) -> None:
        self.name = name
        self.optimizer_factory = optimizer_factory
        self.deterministic = deterministic
        self.cfg = cfg
        self.behaviour = behaviour
        self.device = torch.device(device)
        if reference_dtype is not None:
            model = model.to(reference_dtype)
            # transformers' default for mixture-of-experts layers is torch's grouped_mm, which has no
            # float64 kernel; the reference computes the experts one by one instead.
            if reference_dtype == torch.float64 and getattr(model, "_can_set_experts_implementation", lambda: False)():
                model.set_experts_implementation("eager")
            self.autocast_dtype = None
        elif cfg.precision == "bf16-pure":
            model = model.to(torch.bfloat16)
            self.autocast_dtype = None
        else:
            self.autocast_dtype = _AUTOCAST.get(cfg.precision)
        self.model = model.to(self.device)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.param_names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        if trainable:
            self._build_optimizer()

    # ------------------------------------------------------------------ setup --
    def _build_optimizer(self) -> None:
        cfg = self.cfg
        decay = [p for p in self.params if p.ndim >= 2]
        no_decay = [p for p in self.params if p.ndim < 2]
        groups = [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        if self.optimizer_factory is not None:
            # Optimizer subjects supply their own (reference, optimized or perturbed) optimizer.
            self.optimizer = self.optimizer_factory(groups, cfg)
        elif cfg.optimizer == "adamw":
            self.optimizer = torch.optim.AdamW(
                groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.adam_eps, foreach=True
            )
        else:
            raise ValueError(f"optimizer {cfg.optimizer!r} not supported yet")
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda(cfg))
        if cfg.precision == "fp16-amp":
            self.scaler = torch.amp.GradScaler("cuda", init_scale=2.0**16)

    @contextlib.contextmanager
    def _determinism(self) -> Iterator[None]:
        """Non-deterministic replicas run PyTorch's default kernels for their own steps only."""
        if self.deterministic:
            yield
            return
        torch.use_deterministic_algorithms(False)
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(True, warn_only=False)

    @contextlib.contextmanager
    def _autocast(self) -> Iterator[None]:
        if self.autocast_dtype is None:
            yield
        else:
            with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                yield

    # --------------------------------------------------------------- training --
    def forward_backward(
        self, input_ids: torch.Tensor, backward: bool = True, loss_scale: float = 1.0
    ) -> torch.Tensor:
        """Loss on ``input_ids`` (next-token prediction); accumulates gradients.

        Trainable fp16 replicas use their own GradScaler.  Untrainable (probe)
        replicas can pass ``loss_scale`` and must divide gradients themselves.
        """
        labels = input_ids
        with activate(self.behaviour), self._determinism():
            with self._autocast():
                out = self.model(input_ids=input_ids, labels=labels)
            loss = out.loss
            if backward:
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                elif loss_scale != 1.0:
                    (loss * loss_scale).backward()
                else:
                    loss.backward()
        return loss.detach()

    def unscale_(self) -> None:
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

    def grads(self) -> list[torch.Tensor]:
        return [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.params]

    def step(self) -> dict:
        """Clip, update, advance the schedule; returns step statistics."""
        cfg = self.cfg
        if cfg.grad_clip > 0:
            gnorm = torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip, foreach=True)
        else:
            gnorm = torch.nn.utils.get_total_norm([p.grad for p in self.params if p.grad is not None])
        lr = self.optimizer.param_groups[0]["lr"]
        skipped = False
        if self.scaler is not None:
            scale_before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            skipped = self.scaler.get_scale() < scale_before
        else:
            self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return {"grad_norm": float(gnorm), "lr": lr, "skipped": skipped}

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    # ------------------------------------------------------------------ state --
    @torch.no_grad()
    def load_params_from(self, other: "Replica") -> None:
        """Copy parameters and buffers (with dtype conversion) from ``other``."""
        if self.param_names != other.param_names:
            raise RuntimeError("replicas have different parameter layouts")
        for dst, src in zip(self.params, other.params):
            dst.copy_(src)
        src_buffers = dict(other.model.named_buffers())
        for name, buf in self.model.named_buffers():
            if name in src_buffers:
                buf.copy_(src_buffers[name])

    @torch.no_grad()
    def logprobs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """float32 next-token log-probabilities on a probe batch (eval mode)."""
        was_training = self.model.training
        self.model.eval()
        try:
            with activate(self.behaviour), self._autocast():
                logits = self.model(input_ids=input_ids).logits
            return torch.log_softmax(logits.float(), dim=-1)
        finally:
            self.model.train(was_training)
