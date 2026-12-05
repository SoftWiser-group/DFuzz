"""Deterministic token streams over a pre-tokenized corpus.

The default data stream ``X0`` of a configuration is fully determined by
``(corpus, seq_len, batch_size, stream_seed)``: training chunks are
non-overlapping windows of ``seq_len`` tokens taken in a seeded random order.
Stage 2 replaces individual batches of this stream; everything else about the
data stays fixed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


def data_root() -> Path:
    return Path(os.environ.get("DFUZZ_WORK", "work")) / "data"


@dataclass
class TokenStore:
    name: str
    train: np.ndarray
    val: np.ndarray
    meta: dict

    @property
    def vocab_size(self) -> int:
        return int(self.meta["vocab_size"])

    @property
    def eos_id(self) -> int:
        return int(self.meta["eos_token_id"])


@lru_cache(maxsize=4)
def load_store(name: str = "fineweb_edu/llama32k") -> TokenStore:
    root = data_root() / name
    meta = json.loads((root / "meta.json").read_text())
    dtype = np.dtype(meta["dtype"])
    train = np.memmap(root / "train.bin", dtype=dtype, mode="r")
    val = np.memmap(root / "val.bin", dtype=dtype, mode="r")
    return TokenStore(name=name, train=train, val=val, meta=meta)


class DataStream:
    """Batches ``(batch_size, seq_len)`` of token ids for step ``t``."""

    def __init__(self, store: TokenStore, seq_len: int, batch_size: int, seed: int) -> None:
        self.store = store
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.num_chunks = (len(store.train) - 1) // seq_len
        self._order = np.random.default_rng(seed).permutation(self.num_chunks)

    def chunk_ids(self, step: int) -> np.ndarray:
        lo = (step * self.batch_size) % self.num_chunks
        idx = np.arange(lo, lo + self.batch_size) % self.num_chunks
        return self._order[idx]

    def tokens_for(self, chunk_ids: np.ndarray) -> np.ndarray:
        L = self.seq_len
        out = np.empty((len(chunk_ids), L), dtype=np.int64)
        for i, c in enumerate(chunk_ids):
            out[i] = self.store.train[c * L : (c + 1) * L]
        return out

    def batch(self, step: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.from_numpy(self.tokens_for(self.chunk_ids(step))).to(device)


def probe_batch(store: TokenStore, seq_len: int, n_seq: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Fixed held-out batch used to compare model outputs across replicas."""
    L = seq_len
    rows = [np.asarray(store.val[i * L : (i + 1) * L], dtype=np.int64) for i in range(n_seq)]
    return torch.from_numpy(np.stack(rows)).to(device)
