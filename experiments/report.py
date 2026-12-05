"""Collect the results under runs/ into the tables of RQ1 and RQ3.

    python experiments/report.py --runs runs --out results

Writes
  rq1_deviations.csv   one row per instance: precision of c*, t*, Delta after Stage 1 and
                       Stage 2, rounding-noise baseline, noise ratio rho, verdict
  rq1_thresholds.csv   number of instances with rho above 2, 3.3, 5 and 10
  rq3_training.csv     one row per instance and initialization: final quality of OFF and ON,
                       largest noise-replica deviation, degraded or not
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SILENT_ERROR = 3.3   # rho threshold for a silent error (Sec. 4.2)
SEVERE = 10.0        # rho threshold used to select instances for long training (RQ3)


def read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"])
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--seed", type=int, default=91001, help="search seed to report")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    rq1, rq3 = [], []
    for case in sorted(p for p in args.runs.iterdir() if p.is_dir()):
        root = case / f"seed{args.seed}"
        stage1 = read(root / "stage1" / "selection.json")
        if stage1 is None:
            continue
        witness = read(root / "witness.json") or {}
        noise = read(root / "noise" / "result.json") or {}
        rho = noise.get("rho")
        rq1.append({
            "instance": case.name,
            "status": witness.get("status", stage1["status"]),
            "precision": (stage1.get("cfg") or {}).get("precision"),
            "t_star": stage1.get("t_star"),
            "delta_stage1": stage1.get("delta", 0.0 if stage1["status"] == "no_positive_discrepancy" else None),
            "delta_stage2": witness.get("delta"),
            "delta_null": noise.get("delta_null"),
            "rho": rho,
            "silent_error": None if rho is None else rho > SILENT_ERROR,
            "severe": None if rho is None else rho >= SEVERE,
        })
        for result in sorted((root / "long").glob("seed*/result.json")):
            r = read(result)
            rq3.append({"instance": case.name, "seed": r["seed"], "status": r["status"], "metric": r["metric"],
                        "lr_multiplier": r.get("lr_multiplier"),
                        "off": (r.get("final") or {}).get("off"), "on": (r.get("final") or {}).get("on"),
                        "signed_gap": r.get("signed_gap"), "null_max_abs_gap": r.get("null_max_abs_gap"),
                        "degraded": r.get("degraded")})
    write_csv(args.out / "rq1_deviations.csv", rq1)
    rhos = [r["rho"] for r in rq1 if r["rho"] is not None]
    write_csv(args.out / "rq1_thresholds.csv",
              [{"threshold": k, "instances_above": sum(x > k for x in rhos), "measured": len(rhos),
                "searched": len(rq1)} for k in (2.0, SILENT_ERROR, 5.0, SEVERE)])
    write_csv(args.out / "rq3_training.csv", rq3)
    print(f"RQ1: {len(rq1)} instances, {sum(x > SILENT_ERROR for x in rhos)} with rho > {SILENT_ERROR}, "
          f"{sum(x >= SEVERE for x in rhos)} with rho >= {SEVERE}")
    if rq3:
        by_case: dict[str, list[bool]] = {}
        for r in rq3:
            by_case.setdefault(r["instance"], []).append(bool(r["degraded"]))
        full = sum(all(v) and len(v) == 3 for v in by_case.values())
        print(f"RQ3: {len(by_case)} instances trained, {full} degraded on all three initializations")
    print(f"tables written to {args.out}/")


if __name__ == "__main__":
    main()
