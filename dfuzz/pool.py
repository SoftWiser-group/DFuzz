"""Executing runs: in-process (``LocalPool``) or on persistent GPU workers (``GPUPool``).

A job is ``{"spec": RunSpec as a dict, "save": path}``.  The full run record is
written to ``save``; the caller receives a compact summary::

    {"status", "cfg", "delta": {replica: max_t |l_replica - l_OFF|}, "seconds", "path"}

:func:`cached_runs` skips jobs whose summary already exists (with an identical
specification), so interrupted experiments can simply be restarted.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import threading
import time
import traceback
from concurrent.futures import Future
from pathlib import Path
from typing import Any


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def execute(job: dict) -> dict:
    """Run one job in this process and return its summary."""
    from .core.config import TrainConfig
    from .core.runner import RunSpec, loss_gap, run

    start = time.time()
    try:
        spec = dict(job["spec"])
        spec["cfg"] = TrainConfig.from_dict(spec["cfg"])
        result = run(RunSpec(**spec))
        write_json(Path(job["save"]), result)
        names = [n for n in result["traj"]["loss"] if n != "off"]
        summary = {"status": result["status"], "cfg": result["cfg"], "seconds": result["seconds"],
                   "delta": {n: loss_gap(result, n) for n in names} if result["steps_done"] else {},
                   "path": job["save"]}
    except Exception as exc:  # reported in the summary; the search treats it as an invalid candidate
        summary = {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()}
    summary["wall"] = time.time() - start
    return summary


class LocalPool:
    """Runs jobs one after another in the current process (CPU runs and tests)."""

    def map(self, jobs: list[dict]) -> list[dict]:
        return [execute(job) for job in jobs]

    def __enter__(self) -> "LocalPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        pass


def _worker(gpu: int, tasks: "mp.Queue", results: "mp.Queue") -> None:
    import torch

    torch.cuda.set_device(0)  # the only visible device (CUDA_VISIBLE_DEVICES is set at start)
    while True:
        item = tasks.get()
        if item is None:
            break
        idx, job = item
        summary = execute(job)
        summary["gpu"] = gpu
        results.put((idx, summary))


class GPUPool:
    """One persistent worker process per GPU; each worker sees only its own GPU.

    ``with GPUPool([0, 1, 2]) as pool: summaries = pool.map(jobs)``

    ``map`` may be called from several threads at once (e.g. one thread per
    long-training initialization); results are routed back to their caller.
    """

    def __init__(self, gpus: list[int]) -> None:
        ctx = mp.get_context("spawn")
        self._tasks = ctx.Queue()
        self._results = ctx.Queue()
        self._procs = []
        self._pending: dict[int, Future] = {}
        self._lock = threading.Lock()
        self._next = 0
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        ids = [v.strip() for v in visible.split(",") if v.strip()] if visible else None
        for gpu in gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = ids[gpu] if ids else str(gpu)
            p = ctx.Process(target=_worker, args=(gpu, self._tasks, self._results), daemon=True)
            p.start()
            self._procs.append(p)
        if visible is None:
            del os.environ["CUDA_VISIBLE_DEVICES"]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible
        self._router = threading.Thread(target=self._route, daemon=True)
        self._router.start()

    def _route(self) -> None:
        while True:
            item = self._results.get()
            if item is None:
                break
            key, summary = item
            with self._lock:
                future = self._pending.pop(key)
            future.set_result(summary)

    def map(self, jobs: list[dict]) -> list[dict]:
        futures = []
        for job in jobs:
            future: Future = Future()
            with self._lock:
                key = self._next
                self._next += 1
                self._pending[key] = future
            self._tasks.put((key, job))
            futures.append(future)
        return [f.result() for f in futures]

    def close(self) -> None:
        for _ in self._procs:
            self._tasks.put(None)
        for p in self._procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
        self._results.put(None)
        self._router.join(timeout=10)

    def __enter__(self) -> "GPUPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def make_pool(device: str, gpus: list[int]) -> LocalPool | GPUPool:
    """GPU runs always execute in worker processes (as in the paper's experiments); CPU runs in-process."""
    return GPUPool(gpus) if device == "cuda" else LocalPool()


def cached_runs(pool: Any, jobs: list[dict]) -> list[dict]:
    """``pool.map(jobs)``, reusing finished jobs whose recorded specification is identical.

    Failed jobs (status "error") are not recorded, so they run again on a restart.
    """
    result: list[Any] = [None] * len(jobs)
    pending, positions = [], []
    for i, job in enumerate(jobs):
        path = Path(job["save"])
        summary_path, spec_path = path.with_suffix(".summary.json"), path.with_suffix(".spec.json")
        if summary_path.exists():
            if not spec_path.exists() or json.loads(spec_path.read_text()) != job["spec"]:
                raise ValueError(f"a different run is already recorded at {path}; use a new output directory")
            result[i] = json.loads(summary_path.read_text())
        else:
            pending.append(job)
            positions.append(i)
    if pending:
        values = pool.map(pending)
        for i, job, value in zip(positions, pending, values):
            path = Path(job["save"])
            if value["status"] != "error":
                write_json(path.with_suffix(".spec.json"), job["spec"])
                write_json(path.with_suffix(".summary.json"), value)
            result[i] = value
    return result
