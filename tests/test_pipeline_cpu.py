"""End-to-end check of the pipeline on CPU with a tiny synthetic corpus (about a minute, no GPU).

    python -m pytest tests -q

This only checks that the code runs and produces well-formed records.  CPU runs
say nothing about the CUDA kernels under test.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SUBJECT = "attn.sdpa"  # runs on CPU; under bf16 autocast ON and OFF differ there too
SMALL = {"hidden_size": 64, "num_layers": 2, "num_heads": 2, "seq_len": 64, "batch_size": 4, "precision": "bf16-amp"}


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """A synthetic pre-tokenized corpus under a temporary $DFUZZ_WORK."""
    import os

    root = tmp_path_factory.mktemp("work")
    data = root / "data" / "synthetic"
    data.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rng.integers(3, 32000, 400_000, dtype=np.uint16).tofile(data / "train.bin")
    rng.integers(3, 32000, 40_000, dtype=np.uint16).tofile(data / "val.bin")
    (data / "meta.json").write_text(json.dumps({"vocab_size": 32000, "eos_token_id": 2, "dtype": "uint16"}))
    os.environ["DFUZZ_WORK"] = str(root)
    return root


def test_registry_matches_instance_list():
    import csv

    from dfuzz.subjects import list_subjects

    listed = {r["instance"] for r in csv.DictReader(open(ROOT / "instances.csv"))}
    assert len(listed) == 126 and set(list_subjects()) == listed


def test_search_noise_long(work):
    from dfuzz.pipeline import long_run, noise_ratio, search
    from dfuzz.pool import LocalPool

    out = work / "runs" / SUBJECT / "seed1"
    pool = LocalPool()
    witness = search(pool, out, SUBJECT, seed=1, budget=3, population=2, steps=8, corpus="synthetic",
                     device="cpu", stage2={"rounds": 1}, fixed=SMALL)
    assert witness["status"] == "ok", witness
    assert len(witness["data_plan"]) == 8 and 0 <= witness["t_star"] < 8
    assert witness["delta"] >= witness["delta_stage1"]
    history = json.loads((out / "stage1" / "history.json").read_text())
    assert len(history["records"]) == 3

    noise = noise_ratio(pool, out / "noise", witness, device="cpu")
    assert noise["status"] == "ok" and math.isfinite(noise["rho"])

    long = long_run(pool, out / "long" / "seed2", witness, seed=2, steps=10, device="cpu")
    assert long["status"] == "ok" and isinstance(long["degraded"], bool)

    # Re-running reuses every finished training run.
    again = search(pool, out, SUBJECT, seed=1, budget=3, population=2, steps=8, corpus="synthetic",
                   device="cpu", stage2={"rounds": 1}, fixed=SMALL)
    assert again["data_plan"] == witness["data_plan"]
