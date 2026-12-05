"""RQ1/RQ2: search the worst-case deviation of one optimization instance (Stage 1 + Stage 2).

    python experiments/rq1_search.py --instance liger.llama.rms_norm --gpus 0,1,2

Writes runs/<instance>/seed<seed>/{stage1,stage2,witness.json}.  The witness holds
the configuration c*, the complete 300-step input sequence X*, t*, and the
discrepancies after each stage.

RQ2 baselines use the same budget: ``--config-method random`` (random
configurations) and ``--input-method random --input-seed k`` (random directions
in Stage 2; the paper takes the median over k = 0, 1, 2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _cli import add_execution, corpus_for


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", required=True, help="an instance name from instances.csv")
    ap.add_argument("--seed", type=int, default=91001, help="search seed (GA, model initialization, data order)")
    ap.add_argument("--budget", type=int, default=40, help="Q: distinct configurations evaluated by Stage 1")
    ap.add_argument("--population", type=int, default=10, help="P: GA population size")
    ap.add_argument("--steps", type=int, default=300, help="N: training steps per evaluation")
    ap.add_argument("--config-method", choices=("ga", "random"), default="ga")
    ap.add_argument("--input-method", choices=("gradient", "random"), default="gradient")
    ap.add_argument("--input-seed", type=int, default=0)
    ap.add_argument("--corpus", help="pre-tokenized corpus under $DFUZZ_WORK/data (default: by model family)")
    ap.add_argument("--out", type=Path, default=Path("runs"))
    add_execution(ap)
    args = ap.parse_args()

    from dfuzz.pipeline import search
    from dfuzz.pool import make_pool

    out = args.out / args.instance / f"seed{args.seed}"
    if args.config_method == "random":
        out = out / "random_config"
    with make_pool(args.device, args.gpus) as pool:
        result = search(pool, out, args.instance, seed=args.seed, budget=args.budget, population=args.population,
                        steps=args.steps, corpus=args.corpus or corpus_for(args.instance), device=args.device,
                        config_method=args.config_method, input_method=args.input_method,
                        input_seed=args.input_seed)
    print(json.dumps({k: v for k, v in result.items() if k not in ("data_plan", "cfg")}, indent=1))


if __name__ == "__main__":
    main()
