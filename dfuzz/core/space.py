"""The configuration space C searched by Stage 1 (Table 2 of the paper).

Every dimension is explicit (name, type, range).  Constraints keep sampled
configurations valid and within a fixed compute budget; invalid samples are
rejected and redrawn.  The order of the dimensions determines how the random
generator is consumed, so changing it changes every search result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .config import TrainConfig


@dataclass(frozen=True)
class Choice:
    name: str
    values: tuple
    group: str

    def sample(self, rng: np.random.Generator) -> Any:
        return self.values[int(rng.integers(len(self.values)))]

    def mutate(self, value: Any, rng: np.random.Generator) -> Any:
        """Move to a neighbouring value for ordered numeric choices, else resample."""
        if len(self.values) == 1:
            return value
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in self.values) and value in self.values:
            i = self.values.index(value)
            j = i + (1 if rng.random() < 0.5 else -1)
            j = min(max(j, 0), len(self.values) - 1)
            if j == i:
                j = i - 1 if i > 0 else i + 1
            return self.values[j]
        others = [v for v in self.values if v != value]
        return others[int(rng.integers(len(others)))]

    def describe(self) -> str:
        return "{" + ", ".join(map(str, self.values)) + "}"


@dataclass(frozen=True)
class LogUniform:
    name: str
    low: float
    high: float
    group: str

    def sample(self, rng: np.random.Generator) -> float:
        return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))

    def mutate(self, value: float, rng: np.random.Generator) -> float:
        """Multiplicative step of up to ~3x in either direction, clipped to range."""
        x = math.log(value) + rng.normal(0.0, 0.5)
        return float(min(max(math.exp(x), self.low), self.high))

    def describe(self) -> str:
        return f"log-uniform [{self.low:g}, {self.high:g}]"


Dim = Choice | LogUniform


@dataclass
class ConfigSpace:
    dims: list[Dim]
    fixed: dict[str, Any] = field(default_factory=dict)
    constraints: list[tuple[str, Callable[[TrainConfig], bool]]] = field(default_factory=list)
    max_tries: int = 1000

    def names(self) -> list[str]:
        return [d.name for d in self.dims]

    def build(self, values: dict[str, Any]) -> TrainConfig | None:
        try:
            cfg = TrainConfig.from_dict({**self.fixed, **values})
        except (ValueError, TypeError):
            return None
        return cfg if all(check(cfg) for _, check in self.constraints) else None

    def sample(self, rng: np.random.Generator) -> TrainConfig:
        for _ in range(self.max_tries):
            cfg = self.build({d.name: d.sample(rng) for d in self.dims})
            if cfg is not None:
                return cfg
        raise RuntimeError("could not sample a valid configuration")

    def values_of(self, cfg: TrainConfig) -> dict[str, Any]:
        d = cfg.to_dict()
        return {name: d[name] for name in self.names()}

    def table(self) -> list[dict[str, str]]:
        return [{"group": d.group, "name": d.name, "range": d.describe()} for d in self.dims]

    def fix(self, **values: Any) -> "ConfigSpace":
        """Remove the named dimensions and hold them at the given values."""
        self.dims = [d for d in self.dims if d.name not in values]
        self.fixed = {**self.fixed, **values}
        return self


def fits_budget(cfg: TrainConfig) -> bool:
    """At most 16,384 tokens per step, hidden_size x num_layers <= 8,192, head dimension >= 16."""
    tokens = cfg.batch_size * cfg.seq_len
    width = cfg.hidden_size * cfg.num_layers
    return tokens <= 16384 and width <= 8192 and cfg.dim_per_head >= 16


def config_space(family: str, steps: int) -> ConfigSpace:
    """The 20-parameter space of the paper, for one model family.

    Learning rates stay <= 3e-3 with warmup and gradient clipping, i.e. common
    and stable training settings.  Dropout is held at 0 so that ON and OFF share
    all randomness except the optimization's arithmetic.
    """
    dims: list[Dim] = [
        # architecture
        Choice("hidden_size", (64, 128, 256, 512, 768, 1024), "architecture"),
        Choice("num_layers", (1, 2, 4, 6, 8, 12), "architecture"),
        Choice("num_heads", (1, 2, 4, 8, 16), "architecture"),
        Choice("num_kv_heads", (0, 1, 2), "architecture"),
        Choice("tie_embeddings", (False, True), "architecture"),
        Choice("rope_theta", (10000.0, 500000.0), "architecture"),
        Choice("norm_eps", (1e-6, 1e-5), "architecture"),
        LogUniform("init_std", 0.005, 0.05, "architecture"),
        Choice("attn_impl", ("sdpa", "eager"), "architecture"),
        # data shape
        Choice("seq_len", (64, 128, 256, 512, 1024), "data"),
        Choice("batch_size", (2, 4, 8, 16, 32), "data"),
        # training dynamics (AdamW, beta1 = 0.9)
        LogUniform("lr", 1e-5, 3e-3, "dynamics"),
        Choice("beta2", (0.95, 0.99, 0.999), "dynamics"),
        LogUniform("adam_eps", 1e-10, 1e-5, "dynamics"),
        Choice("weight_decay", (0.0, 0.01, 0.1), "dynamics"),
        Choice("warmup_steps", (10, 50), "dynamics"),
        Choice("schedule", ("constant", "cosine", "linear"), "dynamics"),
        Choice("grad_clip", (0.5, 1.0), "dynamics"),
        # precision policy
        Choice("precision", ("fp32", "bf16-amp", "fp16-amp", "bf16-pure"), "precision"),
        Choice("allow_tf32", (False, True), "precision"),
    ]
    return ConfigSpace(dims=dims, fixed={"family": family, "steps": steps, "dropout": 0.0},
                       constraints=[("budget", fits_budget)])
