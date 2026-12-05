"""Shared command-line helpers for the experiment scripts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def gpu_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def add_execution(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--gpus", type=gpu_list, default=[0],
                    help="GPU indices for worker processes, one worker per GPU (default: 0)")


def corpus_for(subject: str) -> str:
    """Qwen2 models use their own 152k-token vocabulary; every other instance the 32k LLaMA one."""
    from dfuzz.subjects import get_subject

    return "fineweb_edu/qwen2_152k" if get_subject(subject).family == "qwen2" else "fineweb_edu/llama32k"
