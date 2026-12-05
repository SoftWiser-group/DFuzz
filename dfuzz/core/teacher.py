"""A frozen, trained language model used as the distillation teacher (Liger loss subjects).

The teacher shares the corpus tokenizer (fineweb_edu/llama32k) and is trained
once by ``scripts/train_teacher.py`` with the reference implementation; its
weights live under ``$DFUZZ_WORK/models/teacher_<tag>/``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from .config import TrainConfig
from .models import build_model

TEACHER_CFG = TrainConfig(family="llama", hidden_size=512, num_layers=8, num_heads=8, seq_len=512, batch_size=16,
                          steps=4000, lr=1e-3, warmup_steps=200, schedule="cosine", precision="bf16-amp",
                          seed=12345, data_seed=777)


def teacher_dir(tag: str = "llama32k") -> Path:
    return Path(os.environ["DFUZZ_WORK"]) / "models" / f"teacher_{tag}"


_CACHE: dict[str, torch.nn.Module] = {}


def load_teacher(vocab_size: int, tag: str = "llama32k") -> torch.nn.Module:
    """The frozen teacher (float32, eval mode, on CPU; callers move it)."""
    if tag not in _CACHE:
        d = teacher_dir(tag)
        if not (d / "model.pt").exists():
            raise FileNotFoundError(f"no teacher at {d}; run scripts/train_teacher.py")
        cfg = TrainConfig.from_dict(json.loads((d / "config.json").read_text()))
        model = build_model(cfg, vocab_size)  # initialised normally: non-persistent buffers (RoPE inv_freq)
        model.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        _CACHE[tag] = model.eval().requires_grad_(False)
    return _CACHE[tag]
