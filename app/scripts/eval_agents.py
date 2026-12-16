"""Evaluate the agent variants V0 / V1 / V2 on the 20 fixed E1 scenarios.

Usage (from app/):
    python scripts/eval_agents.py --variants V0,V1,V2 --out results/agents_eval/runs.csv
    python scripts/eval_agents.py --variants V2 --only S13

Every (scenario, variant) row is appended to runs.csv as soon as it is done; pairs already in runs.csv are
skipped, so the command can simply be run again after an interruption (e.g. the free-tier daily quota).
"""
from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_analyzer.inject import Scenario, inject  # noqa: E402
from drift_analyzer.schema import infer_schema  # noqa: E402

POOL = Path("data/processed/synthea_covid10k/pool_W1_own_vocabulary.csv")
POOL_VOCAB = Path("data/processed/synthea_covid10k/pool_vocabulary.json")
OUT = Path("results/agents_eval/runs.csv")
AGENT_RUNS = Path("results/agent_runs")
VARIANTS = ("V0", "V1", "V2")

_PLAN = ([("none", 0, 0)] * 2 + [("prevalence", 3, 2)] * 2 + [("count_increase", 3, 2)] * 2
         + [("scale", 3, 2)] * 2 + [("category_mix", 3, 2)] * 2 + [("missingness", 3, 2)] * 2
         + [("mixed", 3, 3)] * 4 + [("dependency", 4, 1)] * 4)
SCENARIOS = [{"scenario_id": f"S{i:02d}", "shift": shift, "level": level, "n_features": n, "seed": 50000 + i}
             for i, (shift, level, n) in enumerate(_PLAN, 1)]

COLUMNS = ["scenario_id", "shift", "level", "seed", "variant", "truth", "verdict", "drift_type", "status",
           "verdict_correct", "drivers", "n_drivers", "tp", "precision", "recall", "n_issues_first",
           "n_issues_final", "review_rounds", "tool_calls", "llm_calls", "tokens_in", "tokens_out", "seconds"]


def build_batches(pool: pd.DataFrame, sc: dict):
    """Sample R and C from the pool and inject the shift, exactly as experiments.run_one does."""
    schema = infer_schema(pool)
    rng = np.random.default_rng(sc["seed"])
    idx = rng.choice(len(pool), 2000, replace=False)
    ref, cur = pool.iloc[idx[:1000]], pool.iloc[idx[1000:]]
    cur, truth, log = inject(cur, ref, schema, Scenario(sc["shift"], sc["level"], sc["n_features"]), rng)
    return ref, cur, truth


def score_row(sc: dict, variant: str, truth: set[str], res: dict) -> dict:
    drivers = list(res["drivers"] or [])
    tp = len(set(drivers) & truth)
    return {
        "scenario_id": sc["scenario_id"], "shift": sc["shift"], "level": sc["level"], "seed": sc["seed"],
        "variant": variant, "truth": "|".join(sorted(truth)), "verdict": res["verdict"],
        "drift_type": res["drift_type"], "status": res["status"],
        "verdict_correct": (res["verdict"] == "drift") == (sc["shift"] != "none"),
        "drivers": "|".join(drivers), "n_drivers": len(drivers), "tp": tp,
        "precision": tp / len(drivers) if drivers else math.nan,
        "recall": tp / len(truth) if truth else math.nan,
        "n_issues_first": res["n_issues_first"], "n_issues_final": res["n_issues_final"],
        "review_rounds": res["review_rounds"], "tool_calls": res["tool_calls"], "llm_calls": res["llm_calls"],
        "tokens_in": res["tokens_in"], "tokens_out": res["tokens_out"], "seconds": round(res["seconds"], 2),
    }


def run_variant(variant: str, ref, cur, label: str, descriptions: dict, out_dir: Path) -> dict:
    from drift_analyzer.agents.graph import run_baseline, run_pipeline
    if variant == "V0":
        return run_baseline(ref, cur, label=label, descriptions=descriptions, out_dir=out_dir)
    return run_pipeline(ref, cur, label=label, descriptions=descriptions, use_reviewer=(variant == "V2"),
                        auto_approve=True, out_dir=out_dir)


def done_pairs(out: Path) -> set[tuple[str, str]]:
    if not Path(out).exists():
        return set()
    d = pd.read_csv(out, usecols=["scenario_id", "variant"])
    return set(zip(d.scenario_id, d.variant))


def evaluate(variants, *, only=None, out: Path = OUT, pool: pd.DataFrame, descriptions: dict,
             out_dir: Path = AGENT_RUNS, run_fn: Callable = run_variant) -> int:
    """Run the missing (scenario, variant) pairs and append one row each to `out`. Returns rows written."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_pairs(out)
    written = 0
    for sc in SCENARIOS:
        if only and sc["scenario_id"] not in only:
            continue
        todo = [v for v in variants if (sc["scenario_id"], v) not in done]
        if not todo:
            continue
        ref, cur, truth = build_batches(pool, sc)
        for v in todo:
            label = f"eval_{sc['scenario_id']}_{v}"
            res = run_fn(v, ref, cur, label, descriptions, out_dir)
            row = score_row(sc, v, truth, res)
            pd.DataFrame([row], columns=COLUMNS).to_csv(out, mode="a", header=not out.exists() or
                                                        out.stat().st_size == 0, index=False)
            written += 1
            print(f"{label}: verdict={row['verdict']} drivers={row['drivers'] or '-'} truth={row['truth'] or '-'} "
                  f"status={row['status']} issues {row['n_issues_first']}->{row['n_issues_final']} "
                  f"llm_calls={row['llm_calls']} {row['seconds']:.0f}s", flush=True)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variants", default="V0,V1,V2")
    ap.add_argument("--only", default=None, help="comma-separated scenario ids, e.g. S13,S17")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        sys.exit(f"unknown variants {bad}; use {list(VARIANTS)}")
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    warnings.filterwarnings("ignore")

    from drift_analyzer.agents.session import load_descriptions
    pool = pd.read_csv(POOL, index_col=0)
    out = Path(args.out)
    try:
        evaluate(variants, only=only, out=out, pool=pool, descriptions=load_descriptions(POOL_VOCAB))
    except Exception as exc:          # e.g. 429 after all retries: the daily free-tier quota is used up
        n = len(done_pairs(out))
        total = len([s for s in SCENARIOS if not only or s["scenario_id"] in only]) * len(variants)
        print(f"\nSTOPPED: {type(exc).__name__}: {str(exc)[:300]}", file=sys.stderr)
        print(f"rows in {out}: {n}; missing: {max(total - n, 0)}. The error is in the run's log.jsonl.",
              file=sys.stderr)
        print(f"Resume after the quota reset (10:00 Romanian time) with the same command:\n  python "
              f"scripts/eval_agents.py --variants {args.variants}" + (f" --only {args.only}" if args.only else "")
              + f" --out {args.out}", file=sys.stderr)
        sys.exit(1)
    print(f"{len(done_pairs(out))} rows in {out}")


if __name__ == "__main__":
    main()
