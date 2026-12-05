"""Training configuration: the object Stage 1 searches over."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from typing import Any

PRECISIONS = ("fp32", "bf16-amp", "fp16-amp", "bf16-pure")
FAMILIES = ("llama", "gemma", "gpt2", "qwen3", "gemma3", "gemma2", "granite", "phi3", "qwen3_moe", "nemotron", "olmo2",
            "qwen2", "mistral", "mixtral", "glm4", "smollm3")


@dataclass(frozen=True)
class TrainConfig:
    # -- model architecture --------------------------------------------------
    family: str = "llama"
    pretrained: str = ""  # unused (always ""); kept so that recorded configurations and digests stay valid
    hidden_size: int = 256
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 0  # 0: same as num_heads
    head_dim: int = 0  # 0: hidden_size // num_heads
    intermediate_size: int = 0  # 0: family default
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = False
    attn_impl: str = "sdpa"
    init_std: float = 0.02
    dropout: float = 0.0
    # -- data ------------------------------------------------------------------
    seq_len: int = 256
    batch_size: int = 16
    # -- training dynamics -----------------------------------------------------
    optimizer: str = "adamw"
    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.1
    warmup_steps: int = 20
    schedule: str = "cosine"  # cosine | constant | linear
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0  # 0: no clipping
    steps: int = 200
    schedule_steps: int = 0  # 0: steps; set to the final horizon for short-prefix screening
    # -- precision -------------------------------------------------------------
    precision: str = "bf16-amp"
    allow_tf32: bool = False
    # -- randomness ------------------------------------------------------------
    seed: int = 0  # model init and dropout
    data_seed: int = -1  # -1: same as seed

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family!r}")
        if self.precision not in PRECISIONS:
            raise ValueError(f"unknown precision {self.precision!r}")
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.num_kv_heads and self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")

    # derived values ------------------------------------------------------------
    @property
    def kv_heads(self) -> int:
        return self.num_kv_heads or self.num_heads

    @property
    def dim_per_head(self) -> int:
        return self.head_dim or self.hidden_size // self.num_heads

    @property
    def ffn_size(self) -> int:
        if self.intermediate_size:
            return self.intermediate_size
        if self.family in ("gpt2", "nemotron"):  # non-gated MLPs
            return 4 * self.hidden_size
        # SwiGLU/GeGLU convention: 8/3 * h rounded up to a multiple of 64.
        return ((8 * self.hidden_size // 3 + 63) // 64) * 64

    @property
    def stream_seed(self) -> int:
        return self.seed if self.data_seed < 0 else self.data_seed

    # serialization ---------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        if not self.schedule_steps:  # keep configuration digests unchanged when the field is unset
            d.pop("schedule_steps")
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def replace(self, **changes: Any) -> "TrainConfig":
        return dataclasses.replace(self, **changes)

    def digest(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]
