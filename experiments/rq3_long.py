"""RQ3: does a detected deviation degrade the trained model?

    python experiments/rq3_long.py --witness runs/liger.nemotron.flce/seed91001/witness.json --gpus 0,1,2

Trains OFF, ON and two rounding-noise replicas for 3,000 steps under c*
(X* for the first 300 steps, then the natural continuation of the input stream)
from each of three initializations.  A seed counts as degraded when ON's final
quality (held-out probe NLL; validation loss for standalone ``liger.loss.*``
instances) is worse than OFF's by more than either noise replica differs from OFF.
If OFF or a noise replica diverges, the whole group is retrained with the learning
rate scaled by 0.3, then 0.1.  Writes ``long/seed<s>/result.json`` next to the witness.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _cli import add_execution


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--witness", type=Path, required=True)
    ap.add_argument("--seeds", default="91001,91002,91003", help="model initializations")
    ap.add_argument("--steps", type=int, default=3000)
    add_execution(ap)
    args = ap.parse_args()

    from dfuzz.pipeline import long_run, read_json
    from dfuzz.pool import make_pool

    witness = read_json(args.witness)
    seeds = [int(s) for s in args.seeds.split(",")]
    with make_pool(args.device, args.gpus) as pool:
        # One initialization per GPU worker at a time; seeds run concurrently when several GPUs are given.
        from concurrent.futures import ThreadPoolExecutor

        def one(seed: int) -> dict:
            return long_run(pool, args.witness.parent / "long" / f"seed{seed}", witness, seed,
                            steps=args.steps, device=args.device)

        with ThreadPoolExecutor(max_workers=max(1, len(args.gpus) if args.device == "cuda" else 1)) as ex:
            results = list(ex.map(one, seeds))
    for r in results:
        print(json.dumps({k: r.get(k) for k in ("subject", "seed", "status", "metric", "signed_gap",
                                                 "null_max_abs_gap", "degraded", "lr_multiplier")}))
    print(f"degraded on {sum(bool(r.get('degraded')) for r in results)}/{len(results)} initializations")


if __name__ == "__main__":
    main()
