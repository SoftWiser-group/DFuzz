"""The three experiment procedures of the paper.

* :func:`search`      Stage 1 + Stage 2 for one instance -> worst case (c*, X*)    [RQ1, RQ2]
* :func:`noise_ratio` replay of (c*, X*) with two rounding-noise replicas -> rho  [RQ1, RQ3]
* :func:`long_run`    3,000-step training from (c*, X*) for one initialization   [RQ3]

Every function writes its records below an output directory and can be re-run
after an interruption: finished training runs are reused (dfuzz.pool.cached_runs).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from .core.config import TrainConfig
from .core.space import config_space
from .pool import cached_runs, write_json
from .search.stage1 import GAParams, genetic_search, log_delta, random_search
from .search.stage2 import Stage2Spec
from .subjects import get_subject

NOISE_SEEDS = (94001, 94002)           # the two rounding-noise replicas
LONG_STEPS = 3000                      # RQ3 training horizon
LONG_SEEDS = (91001, 91002, 91003)     # RQ3 model initializations
LR_RETRY = (1.0, 0.3, 0.1)             # RQ3: only if OFF or a noise replica diverges
NOISE_FLOOR = 1e-6                     # resolution of the logged fp32 losses


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def run_spec(cfg: TrainConfig, subject: str, corpus: str, device: str,
             roles: tuple[str, ...] = ("off", "on"), **extra: Any) -> dict:
    return {"cfg": cfg.to_dict(), "subject": subject, "corpus": corpus, "device": device, "roles": list(roles),
            "probe_every": max(1, cfg.steps // 4), "param_every": max(1, cfg.steps // 10),
            "activity": device != "cpu", **extra}


def default_plan(cfg: TrainConfig, subject: str, corpus: str) -> list[list[int]]:
    """X0: the chunk ids of every step of the configuration's default input stream."""
    from .core.data import DataStream, load_store

    stream = DataStream(load_store(corpus), cfg.seq_len + get_subject(subject).extra_tokens,
                        cfg.batch_size, cfg.stream_seed)
    return [[int(i) for i in stream.chunk_ids(t)] for t in range(cfg.steps)]


def loss_gaps(run: dict, name: str = "on") -> list[float]:
    loss = run["traj"]["loss"]
    return [abs(a - b) for a, b in zip(loss[name], loss["off"])]


# ------------------------------------------------------------------ search --

def search(pool: Any, out: Path, subject: str, *, seed: int = 91001, budget: int = 40, population: int = 10,
           steps: int = 300, corpus: str = "fineweb_edu/llama32k", device: str = "cuda",
           config_method: str = "ga", input_method: str = "gradient", input_seed: int = 0,
           stage2: dict | None = None, fixed: dict | None = None) -> dict:
    """Stage 1 then Stage 2; writes ``stage1/``, ``stage2/`` and ``witness.json`` below ``out``.

    ``stage2`` overrides Stage 2 parameters (see Stage2Spec); ``fixed`` holds configuration
    dimensions at given values (e.g. ``{"hidden_size": 64}`` for quick tests).  Both default to
    the paper's settings.
    """
    out = Path(out)
    # ---- Stage 1: configuration fuzzing ----------------------------------------
    space = config_space(get_subject(subject).family, steps)
    space.fix(**(fixed or {}))
    space.fix(seed=seed, data_seed=seed, steps=steps, schedule_steps=steps)

    def evaluate(cfgs: list[TrainConfig]) -> list[dict]:
        return cached_runs(pool, [{"spec": run_spec(c, subject, corpus, device),
                                   "save": str(out / "stage1" / "evaluations" / f"{c.digest()}.json")}
                                  for c in cfgs])

    if config_method == "ga":
        history = genetic_search(space, evaluate, log_delta, GAParams(population=population, seed=seed), budget)
    elif config_method == "random":
        history = random_search(space, evaluate, log_delta, budget, seed=seed, batch=population)
    else:
        raise ValueError("config_method: ga | random")
    write_json(out / "stage1" / "history.json", history.to_dict())
    best = history.best()
    zero = sum(r.summary.get("delta", {}).get("on") == 0 for r in history.records)
    stage1 = {"method": config_method, "evaluations": len(history.records), "budget": budget, "steps": steps,
              "zero_discrepancy_evaluations": zero}
    if best is None:
        stage1["status"] = "no_positive_discrepancy" if zero else "no_valid_configuration"
        write_json(out / "stage1" / "selection.json", stage1)
        return stage1
    gaps = loss_gaps(read_json(best.summary["path"]))
    t_star = max(range(len(gaps)), key=gaps.__getitem__)
    cfg = best.cfg
    stage1.update(status="ok", cfg=cfg.to_dict(), t_star=t_star, delta=gaps[t_star], run=best.summary["path"])
    write_json(out / "stage1" / "selection.json", stage1)

    # ---- Stage 2: input fuzzing from t* ----------------------------------------
    s2 = Stage2Spec(start_step=t_star, proposals=input_method, seed=input_seed, **(stage2 or {}))
    name = f"{input_method}{input_seed}"
    summary = cached_runs(pool, [{"spec": run_spec(cfg, subject, corpus, device, scheduler=s2.to_dict()),
                                  "save": str(out / "stage2" / f"{name}.json")}])[0]
    x0 = default_plan(cfg, subject, corpus)
    result = {"subject": subject, "cfg": cfg.to_dict(), "corpus": corpus, "search_seed": seed,
              "config_method": config_method, "input_method": input_method, "input_seed": input_seed,
              "stage2": s2.to_dict(), "t_star": t_star, "delta_stage1": gaps[t_star]}
    if summary["status"] != "ok":
        result.update(status="stage2_failed", error=summary.get("error"))
        write_json(out / f"witness_{name}.json", result)
        return result
    generated = read_json(summary["path"])
    delta2 = max(loss_gaps(generated)) if math.isfinite(summary["delta"]["on"]) else math.nan
    if not (generated["traj"]["loss"]["off"][:t_star] == read_json(best.summary["path"])["traj"]["loss"]["off"][:t_star]):
        result["warning"] = "OFF prefix before t* did not replay bit for bit"
    use_generated = math.isfinite(delta2) and delta2 > gaps[t_star]
    # The worst case keeps whichever complete input sequence gives the larger discrepancy.
    result.update(status="ok", delta_stage2=delta2, delta=max(delta2, gaps[t_star]) if math.isfinite(delta2)
                  else gaps[t_star], selected="stage2" if use_generated else "stage1",
                  data_plan=generated["traj"]["data"] if use_generated else x0,
                  token_edits=sum(i.get("n_edits", 0) for i in generated["traj"]["sched"]))
    result["input_sha256"] = hashlib.sha256(json.dumps(result["data_plan"]).encode()).hexdigest()
    write_json(out / ("witness.json" if (input_method, input_seed) == ("gradient", 0) else f"witness_{name}.json"),
               result)
    return result


# ------------------------------------------------------------- noise ratio --

def noise_ratio(pool: Any, out: Path, witness: dict, device: str = "cuda") -> dict:
    """Replay (c*, X*) with OFF, ON and two rounding-noise replicas; rho = Delta_ON / median Delta_null."""
    out = Path(out)
    cfg = TrainConfig.from_dict(witness["cfg"])
    roles = ("off", "on") + tuple(f"null@{s}" for s in NOISE_SEEDS)
    spec = run_spec(cfg, witness["subject"], witness["corpus"], device, roles, data_plan=witness["data_plan"])
    summary = cached_runs(pool, [{"spec": spec, "save": str(out / "run.json")}])[0]
    result = {"subject": witness["subject"], "status": summary["status"]}
    if summary["status"] == "ok":
        d = summary["delta"]
        nulls = [d[f"null@{s}"] for s in NOISE_SEEDS]
        if all(math.isfinite(x) for x in [d["on"]] + nulls):
            noise = max(statistics.median(nulls), NOISE_FLOOR)
            result.update(delta=d["on"], delta_null=noise, delta_null_replicas=nulls, rho=d["on"] / noise,
                          precision=cfg.precision)
        else:
            result["status"] = "nonfinite"
    write_json(out / "result.json", result)
    return result


# ---------------------------------------------------------- long training --

def assess_long(run: dict, metric: str, steps: int) -> dict:
    """Final quality of ON against OFF and the two noise replicas (degraded: ON is worse than OFF by
    more than either noise replica differs from OFF)."""
    traj = run.get("traj", {})
    roles = ("off", "on") + tuple(f"null@{s}" for s in NOISE_SEEDS)

    def ok(values: list) -> bool:
        return bool(values) and all(math.isfinite(v) for v in values)

    bad = [r for r in roles if len(traj.get("loss", {}).get(r, [])) != steps
           or not ok(traj.get("loss", {}).get(r, [])) or not ok(traj.get(metric, {}).get(r, []))]
    controls_bad = [r for r in bad if r != "on"]
    status = "controls_invalid" if controls_bad else "on_nonfinite" if bad else "ok"
    result = {"status": status, "metric": metric, "invalid_roles": bad, "steps_done": run.get("steps_done")}
    if status == "ok":
        final = {r: traj[metric][r][-1] for r in roles}
        gap = final["on"] - final["off"]
        null = [final[r] - final["off"] for r in roles[2:]]
        result.update(final=final, signed_gap=gap, null_max_abs_gap=max(map(abs, null)),
                      degraded=gap > max(map(abs, null)))
    return result


def long_run(pool: Any, out: Path, witness: dict, seed: int, steps: int = LONG_STEPS,
             device: str = "cuda") -> dict:
    """Train under c* for ``steps`` steps from initialization ``seed``: X* for the first N steps,
    then the natural continuation of the input stream.  Quality: held-out probe NLL for models,
    held-out validation loss for standalone losses (``liger.loss.*``)."""
    out = Path(out)
    subject = witness["subject"]
    original = TrainConfig.from_dict(witness["cfg"])
    cfg = original.replace(steps=steps, schedule_steps=steps, data_seed=original.stream_seed)
    plan = witness["data_plan"] + default_plan(cfg, subject, witness["corpus"])[len(witness["data_plan"]):]
    metric = "val_loss" if subject.startswith("liger.loss.") else "probe_nll"
    roles = ("off", "on") + tuple(f"null@{s}" for s in NOISE_SEEDS)
    attempts = []
    for multiplier in LR_RETRY:
        c = cfg.replace(seed=seed, lr=cfg.lr * multiplier)
        spec = {"cfg": c.to_dict(), "subject": subject, "corpus": witness["corpus"], "device": device,
                "roles": list(roles), "probe_every": 100, "probe_seqs": 16, "param_every": 100,
                "val_every": 100, "val_batches": 16, "activity": device != "cpu", "data_plan": plan}
        summary = cached_runs(pool, [{"spec": spec, "save": str(out / f"lr_{multiplier}" / "run.json")}])[0]
        if summary["status"] == "error":
            raise RuntimeError(summary.get("error"))
        assessment = assess_long(read_json(summary["path"]), metric, steps)
        assessment.update(lr_multiplier=multiplier, learning_rate=c.lr, path=summary["path"])
        attempts.append(assessment)
        # Retry with a lower learning rate only when a control diverges, never because ON alone is worse.
        if assessment["status"] != "controls_invalid":
            break
    result = {"subject": subject, "seed": seed, **copy.deepcopy(attempts[-1]), "attempts": len(attempts)}
    write_json(out / "result.json", result)
    return result
