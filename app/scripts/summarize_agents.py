"""Summary of the agent evaluation: one row per variant x shift group.

Usage (from app/):
    python scripts/summarize_agents.py --runs results/agents_eval/runs.csv --out results/agents_eval/summary.csv

n_issues_final mixes two things: for V1 it holds only validator issues, for V2 validator plus reviewer issues.
The final issues of each run are therefore also read from results/agent_runs/eval_<scenario>_<variant>/review.json
and split: share_clean_validator compares V1 and V2 on the validator alone (H3).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

VALIDATOR_CODE = re.compile(r"^V(?:[1-9]|1[01])$")      # V1–V11
REVIEWER_CODES = {"Q1", "Q2", "Q3", "Q4"}
NOT_COUNTED = {"budget_exhausted"}
REVIEW_COLUMNS = ["n_validator_issues_final", "n_reviewer_issues_final", "reviewer_invalid_codes"]
SINGLE = {"prevalence", "count_increase", "scale", "category_mix", "missingness"}
GROUP_ORDER = ["none", "single", "mixed", "dependency"]


def shift_group(shift: str) -> str:
    return "single" if shift in SINGLE else shift


def _n_truth(truth) -> int:
    if not isinstance(truth, str) or truth == "":
        return 0
    return len(truth.split("|"))


def issue_breakdown(issues: list[dict]) -> dict:
    """Split the final issues of a run: validator (V1–V11) vs reviewer (everything else except
    budget_exhausted), and count reviewer issues whose code is outside Q1–Q4."""
    codes = [str(i.get("code", "")).strip() for i in issues]
    validator = [c for c in codes if VALIDATOR_CODE.match(c)]
    reviewer = [c for c in codes if not VALIDATOR_CODE.match(c) and c not in NOT_COUNTED]
    return {"n_validator_issues_final": len(validator), "n_reviewer_issues_final": len(reviewer),
            "reviewer_invalid_codes": sum(c not in REVIEWER_CODES for c in reviewer)}


def add_review_columns(runs: pd.DataFrame, agent_runs_dir: Path) -> pd.DataFrame:
    """Read results/agent_runs/eval_<scenario_id>_<variant>/review.json for every row."""
    rows = []
    for sid, variant in zip(runs["scenario_id"], runs["variant"]):
        path = Path(agent_runs_dir) / f"eval_{sid}_{variant}" / "review.json"
        if path.exists():
            rows.append(issue_breakdown(json.loads(path.read_text())["issues"]))
        else:
            print(f"warning: {path} not found")
            rows.append({c: math.nan for c in REVIEW_COLUMNS})
    return pd.concat([runs.reset_index(drop=True), pd.DataFrame(rows, columns=REVIEW_COLUMNS)], axis=1)


def _ratio(num: float, den: float) -> float:
    return num / den if den else math.nan


def summarize(runs: pd.DataFrame, agent_runs_dir: Path | None = None) -> pd.DataFrame:
    """One row per variant x shift group. With agent_runs_dir, the final issues of each run are read from its
    review.json and split into validator and reviewer issues, so that V1 and V2 can be compared (H3)."""
    r = add_review_columns(runs, agent_runs_dir) if agent_runs_dir is not None else runs.copy()
    r["shift_group"] = r["shift"].map(shift_group)
    r["n_truth"] = r["truth"].map(_n_truth)
    rows = []
    for (variant, group), g in r.groupby(["variant", "shift_group"], sort=False):
        row = {
            "variant": variant, "shift_group": group, "n_runs": len(g),
            "verdict_accuracy": g["verdict_correct"].astype(bool).mean(),
            "precision_micro": _ratio(g["tp"].sum(), g["n_drivers"].sum()),
            "recall_micro": _ratio(g["tp"].sum(), g["n_truth"].sum()),
            "false_drivers_none": int(g["n_drivers"].sum()) if group == "none" else math.nan,
            "issues_first_mean": g["n_issues_first"].mean(),
            "issues_final_mean": g["n_issues_final"].mean(),
            "share_clean_final": (g["n_issues_final"] == 0).mean(),
            "tokens_in_mean": g["tokens_in"].mean(),
            "tokens_out_mean": g["tokens_out"].mean(),
            "seconds_mean": g["seconds"].mean(),
        }
        if agent_runs_dir is not None:
            row["share_clean_validator"] = (g["n_validator_issues_final"] == 0).mean()
            for c in REVIEW_COLUMNS:
                row[f"{c}_mean"] = g[c].mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_g"] = out["shift_group"].map({g: i for i, g in enumerate(GROUP_ORDER)})
    return out.sort_values(["variant", "_g"]).drop(columns="_g").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default="results/agents_eval/runs.csv")
    ap.add_argument("--out", default="results/agents_eval/summary.csv")
    ap.add_argument("--agent-runs", default="results/agent_runs",
                    help="folder with the eval_<scenario>_<variant>/review.json files")
    args = ap.parse_args()
    runs = pd.read_csv(args.runs, keep_default_na=False, na_values=[""])
    runs["truth"] = runs["truth"].fillna("")
    s = summarize(runs, agent_runs_dir=Path(args.agent_runs))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    s.round(4).to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s.round(3).to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
