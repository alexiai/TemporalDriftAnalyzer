"""Controlled injected-shift experiments (ground truth known).

Evaluation seeds start at 10_000 and were not used while the methods and
thresholds were being developed (development used seeds < 100).

Usage:
    OMP_NUM_THREADS=1 python scripts/run_controlled.py --jobs 2
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_analyzer.experiments import run_one  # noqa: E402
from drift_analyzer.inject import LEVELS, Scenario  # noqa: E402
from drift_analyzer.schema import infer_schema  # noqa: E402

POOL = "data/processed/synthea_covid10k/pool_W1_own_vocabulary.csv"


def _job(pool, schema, scenario, seed, n):
    warnings.filterwarnings("ignore")
    return run_one(pool, schema, scenario, seed=seed, n=n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--null-seeds", type=int, default=200)
    ap.add_argument("--null-seeds-per-size", type=int, default=50)
    ap.add_argument("--out", default="results/controlled/runs.csv")
    args = ap.parse_args()

    pool = pd.read_csv(POOL, index_col=0)
    schema = infer_schema(pool)
    base = 10_000
    plan = [(Scenario("none", 0), base + i, 1000) for i in range(args.null_seeds)]
    for shift in LEVELS:
        for level in range(1, 5):
            plan += [(Scenario(shift, level, 2), base + 1000 * level + i, 1000) for i in range(args.seeds)]
    for level in range(1, 5):
        plan += [(Scenario("mixed", level, 3), base + 5000 + 1000 * level + i, 1000) for i in range(args.seeds)]
    # sample-size study: mixed shift at level 2 and the null, for smaller / larger batches
    for n in (250, 500, 2000):
        plan += [(Scenario("mixed", 2, 3), base + 20_000 + n + i, n) for i in range(args.seeds)]
        plan += [(Scenario("none", 0), base + 30_000 + n + i, n) for i in range(args.null_seeds_per_size)]

    print(f"{len(plan)} runs", flush=True)
    t0 = time.time()
    rows = Parallel(n_jobs=args.jobs, verbose=5)(delayed(_job)(pool, schema, sc, seed, n) for sc, seed, n in plan)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
