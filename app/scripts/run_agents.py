"""Run the two-agent drift analysis (analysis agent + reviewer + human approval) on a pair of CSV batches.

Usage (from app/):
    python scripts/run_agents.py --reference data/processed/synthea_covid10k/W1_2019_summer.csv \
        --current data/processed/synthea_covid10k/W2_2019_autumn.csv --disjoint-seed 7 \
        --vocabulary data/processed/synthea_covid10k/vocabulary.json --label control

Writes results/agent_runs/<label>/: findings.json, review.json, decision.json, report.md, log.jsonl.
The LLM settings and the API key come from app/.env (see .env.example).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_analyzer.agents.config import MissingAPIKeyError  # noqa: E402
from drift_analyzer.agents.graph import run_pipeline  # noqa: E402
from drift_analyzer.agents.session import load_descriptions  # noqa: E402
from drift_analyzer.synthea import disjoint_patients  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reference", required=True, help="CSV of the reference batch R")
    ap.add_argument("--current", required=True, help="CSV of the current batch C")
    ap.add_argument("--id-column", default="patient_id")
    ap.add_argument("--disjoint-seed", type=int, default=None,
                    help="if given, patients present in both batches are kept in only one (disjoint_patients)")
    ap.add_argument("--vocabulary", default=None, help="vocabulary.json, for readable feature names")
    ap.add_argument("--label", required=True, help="run id: the output folder results/agent_runs/<label>/")
    ap.add_argument("--no-reviewer", action="store_true", help="V1: no reviewer agent and no review loop")
    ap.add_argument("--auto-approve", action="store_true", help="no question to the human (decision auto_approved)")
    ap.add_argument("--reviewer-name", default=None, help="name stored with the human decision (default: OS user)")
    ap.add_argument("--out-dir", default="results/agent_runs")
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    ref = pd.read_csv(args.reference, index_col=args.id_column)
    cur = pd.read_csv(args.current, index_col=args.id_column)
    if args.disjoint_seed is not None:
        ref, cur = disjoint_patients(ref, cur, seed=args.disjoint_seed)
    print(f"R: {args.reference} ({len(ref)} patients) | C: {args.current} ({len(cur)} patients)", flush=True)
    try:
        res = run_pipeline(ref, cur, label=args.label, descriptions=load_descriptions(args.vocabulary),
                           use_reviewer=not args.no_reviewer, auto_approve=args.auto_approve,
                           reviewer_name=args.reviewer_name, out_dir=Path(args.out_dir),
                           ref_path=args.reference, cur_path=args.current)
    except MissingAPIKeyError as exc:
        sys.exit(str(exc))
    print(f"verdict={res['verdict']} drift_type={res['drift_type']} drivers={res['drivers']}")
    print(f"status={res['status']} decision={res['decision']} review_rounds={res['review_rounds']} "
          f"issues_final={res['n_issues_final']}")
    print(f"tool_calls={res['tool_calls']} llm_calls={res['llm_calls']} tokens_in={res['tokens_in']} "
          f"tokens_out={res['tokens_out']} seconds={res['seconds']:.1f}")
    print(f"-> {Path(args.out_dir) / res['run_id']}")


if __name__ == "__main__":
    main()
