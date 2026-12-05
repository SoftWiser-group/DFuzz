"""Stage 1: configuration fuzzing (Sec. 3.2).

The genetic algorithm searches the configuration space C with a fixed input
stream X0.  Each candidate configuration c is evaluated by one paired ON/OFF
training run of N steps, and its fitness is

    phi(c) = log Delta(c, X0)   if both runs complete and 0 < Delta < inf,
             -inf               otherwise,

where Delta is the maximum absolute per-step loss difference.  The budget Q
counts *distinct* evaluated configurations, so elites are not charged twice.
``random_search`` is the equal-budget baseline of RQ2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from ..core.config import TrainConfig
from ..core.space import ConfigSpace

Evaluate = Callable[[list[TrainConfig]], list[dict[str, Any]]]
Fitness = Callable[[dict[str, Any]], float]


def log_delta(summary: dict[str, Any]) -> float:
    """phi(c): log of the ON-vs-OFF trajectory discrepancy of a run summary (see dfuzz.pool)."""
    delta = summary.get("delta", {}).get("on", math.nan) if summary.get("status") == "ok" else math.nan
    return math.log(delta) if math.isfinite(delta) and delta > 0 else -math.inf


# ----------------------------------------------------------------- history --

@dataclass
class Record:
    index: int
    generation: int
    cfg: TrainConfig
    fitness: float
    summary: dict[str, Any] = field(repr=False)


@dataclass
class History:
    method: str
    records: list[Record] = field(default_factory=list)

    def best(self) -> Optional[Record]:
        """The first evaluated configuration with the highest finite fitness."""
        valid = [r for r in self.records if math.isfinite(r.fitness)]
        return max(valid, key=lambda r: r.fitness) if valid else None

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method,
                "records": [{"index": r.index, "generation": r.generation, "cfg": r.cfg.to_dict(),
                             "fitness": r.fitness, "summary": r.summary} for r in self.records]}


class _Evaluator:
    """Caches results by configuration digest; counts distinct evaluations."""

    def __init__(self, evaluate: Evaluate, fitness: Fitness, history: History) -> None:
        self.evaluate = evaluate
        self.fitness = fitness
        self.history = history
        self.cache: dict[str, tuple[float, dict]] = {}

    def __call__(self, cfgs: list[TrainConfig], generation: int) -> list[float]:
        todo = []
        for c in cfgs:
            if c.digest() not in self.cache and c.digest() not in {t.digest() for t in todo}:
                todo.append(c)
        if todo:
            for c, summ in zip(todo, self.evaluate(todo)):
                f = self.fitness(summ)
                self.cache[c.digest()] = (f, summ)
                self.history.records.append(Record(len(self.history.records), generation, c, f, summ))
        return [self.cache[c.digest()][0] for c in cfgs]

    @property
    def used(self) -> int:
        return len(self.cache)


# ---------------------------------------------------------------------- GA --

@dataclass
class GAParams:
    population: int = 10      # P
    crossover: float = 0.6    # uniform crossover probability
    mutation: float = 0.2     # per-parameter mutation probability
    elite_frac: float = 0.25  # top-25% elitism
    tournament: int = 3       # tournament size
    immigrants: float = 0.25  # share of non-elite slots filled with fresh random configurations
    seed: int = 0


def genetic_search(space: ConfigSpace, evaluate: Evaluate, fitness: Fitness, p: GAParams,
                   budget: int) -> History:
    """GA until ``budget`` distinct configurations have been evaluated."""
    if not 0 <= p.immigrants <= 1 or not 0 <= p.mutation <= 1:
        raise ValueError("mutation and immigrant fractions must lie in [0, 1]")
    rng = np.random.default_rng(p.seed)
    hist = History(method="ga")
    ev = _Evaluator(evaluate, fitness, hist)
    pop = [space.sample(rng) for _ in range(p.population)]
    n_elite = max(1, int(math.ceil(p.elite_frac * p.population)))
    n_immigrants = math.ceil(p.immigrants * (p.population - n_elite))
    gen = -1
    while True:
        gen += 1
        fresh = [c for c in pop if c.digest() not in ev.cache]
        if not fresh:  # converged population: inject random configurations so the budget is spent
            pop = pop[:n_elite] + [space.sample(rng) for _ in range(p.population - n_elite)]
            fresh = [c for c in pop if c.digest() not in ev.cache]
        room = budget - ev.used
        if room <= 0:
            break
        if len(fresh) > room:  # never exceed the budget: trim the not-yet-evaluated part
            keep = {c.digest() for c in fresh[:room]}
            pop = [c for c in pop if c.digest() in ev.cache or c.digest() in keep]
        fits = ev(pop, gen)
        if ev.used >= budget:
            break
        order = np.argsort(fits)[::-1]
        elite = [pop[i] for i in order[:n_elite]]
        children: list[TrainConfig] = []
        seen = {c.digest() for c in elite} | set(ev.cache)
        attempts = 0
        while len(children) < p.population - n_elite:
            attempts += 1
            if len(children) < n_immigrants:
                child = space.sample(rng)
            else:
                a = _tournament(pop, fits, p.tournament, rng)
                b = _tournament(pop, fits, p.tournament, rng)
                child = _offspring(space, a, b, p, rng)
            if child is None or (child.digest() in seen and attempts < 50 * p.population):
                continue
            seen.add(child.digest())
            children.append(child)
        pop = elite + children
    return hist


def _tournament(pop: list[TrainConfig], fits: list[float], k: int, rng: np.random.Generator) -> TrainConfig:
    idx = rng.choice(len(pop), size=min(k, len(pop)), replace=False)
    best = max(idx, key=lambda i: fits[i])
    return pop[int(best)]


def _offspring(space: ConfigSpace, a: TrainConfig, b: TrainConfig, p: GAParams,
               rng: np.random.Generator) -> Optional[TrainConfig]:
    va, vb = space.values_of(a), space.values_of(b)
    for _ in range(20):
        if rng.random() < p.crossover:
            vals = {k: (va[k] if rng.random() < 0.5 else vb[k]) for k in va}
        else:
            vals = dict(va)
        for dim in space.dims:
            if rng.random() < p.mutation:
                vals[dim.name] = dim.mutate(vals[dim.name], rng)
        cfg = space.build(vals)
        if cfg is not None:
            return cfg
    return None


# ---------------------------------------------------------------- baseline --

def random_search(space: ConfigSpace, evaluate: Evaluate, fitness: Fitness, budget: int, seed: int = 0,
                  batch: int = 10) -> History:
    """Uniform random sampling of ``budget`` configurations (RQ2 baseline)."""
    rng = np.random.default_rng(seed)
    hist = History(method="random")
    ev = _Evaluator(evaluate, fitness, hist)
    gen = 0
    while ev.used < budget:
        n = min(batch, budget - ev.used)
        ev([space.sample(rng) for _ in range(n)], gen)
        gen += 1
    return hist
