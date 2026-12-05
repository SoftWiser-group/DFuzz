"""RQ1/RQ3: compare a worst case with its rounding-noise baseline.

    python experiments/rq1_noise.py --witness runs/liger.llama.rms_norm/seed91001/witness.json

Replays (c*, X*) with OFF, ON and two noise replicas that keep the reference
implementation but multiply the replaced operator's outputs and gradients by
random unit-roundoff factors.  Writes ``noise/result.json`` next to the witness:

    rho = Delta_ON / median(Delta_null)      (silent error: rho > 3.3; severe: rho >= 10)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _cli import add_execution


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--witness", type=Path, nargs="+", required=True)
    add_execution(ap)
    args = ap.parse_args()

    from dfuzz.pipeline import noise_ratio, read_json
    from dfuzz.pool import make_pool

    with make_pool(args.device, args.gpus) as pool:
        for path in args.witness:
            witness = read_json(path)
            if witness.get("status") != "ok":
                print(json.dumps({"witness": str(path), "status": witness.get("status")}))
                continue
            result = noise_ratio(pool, path.parent / "noise", witness, device=args.device)
            print(json.dumps(result))


if __name__ == "__main__":
    main()
