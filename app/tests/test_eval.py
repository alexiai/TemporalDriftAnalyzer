"""Evaluation of the agent variants on the 20 fixed E1 scenarios."""
from __future__ import annotations

import math
import sys
import warnings

import pandas as pd
import pytest

from conftest import APP

sys.path.insert(0, str(APP / "scripts"))
import eval_agents  # noqa: E402
import summarize_agents  # noqa: E402

EXPECTED = (
    [("S01", "none", 0, 0, 50001), ("S02", "none", 0, 0, 50002)]
    + [(f"S{i:02d}", shift, 3, 2, 50000 + i) for i, shift in
       zip(range(3, 13), ["prevalence"] * 2 + ["count_increase"] * 2 + ["scale"] * 2 + ["category_mix"] * 2
           + ["missingness"] * 2)]
    + [(f"S{i:02d}", "mixed", 3, 3, 50000 + i) for i in range(13, 17)]
    + [(f"S{i:02d}", "dependency", 4, 1, 50000 + i) for i in range(17, 21)]
)


def test_scenario_table():
    got = [(s["scenario_id"], s["shift"], s["level"], s["n_features"], s["seed"]) for s in eval_agents.SCENARIOS]
    assert got == EXPECTED


def _res(verdict, drivers):
    return {"verdict": verdict, "drift_type": "x", "status": "not_reviewed", "drivers": drivers,
            "n_issues_first": 0, "n_issues_final": 0, "review_rounds": 0, "tool_calls": 0, "llm_calls": 0,
            "tokens_in": 0, "tokens_out": 0, "seconds": 1.0}


def test_scoring_handmade_rows():
    sc = {s["scenario_id"]: s for s in eval_agents.SCENARIOS}
    # 1) no shift, empty truth, no drivers
    r = eval_agents.score_row(sc["S01"], "V0", set(), _res("no_drift", []))
    assert r["verdict_correct"] is True and r["tp"] == 0 and r["n_drivers"] == 0
    assert r["truth"] == "" and r["drivers"] == ""
    assert math.isnan(r["precision"]) and math.isnan(r["recall"])
    # 2) two injected features, one found, one false driver
    r = eval_agents.score_row(sc["S03"], "V1", {"dx_a", "dx_b"}, _res("drift", ["dx_a", "dx_c"]))
    assert r["verdict_correct"] is True and r["tp"] == 1 and r["n_drivers"] == 2
    assert r["precision"] == 0.5 and r["recall"] == 0.5
    assert r["truth"] == "dx_a|dx_b" and r["drivers"] == "dx_a|dx_c"
    # 3) dependency shift: drift found, but no driver localised
    r = eval_agents.score_row(sc["S17"], "V0", {"age_years"}, _res("drift", []))
    assert r["verdict_correct"] is True and r["tp"] == 0
    assert math.isnan(r["precision"]) and r["recall"] == 0.0
    # a missed shift is a wrong verdict
    assert eval_agents.score_row(sc["S05"], "V0", {"n_x"}, _res("no_drift", []))["verdict_correct"] is False
    assert list(r) == eval_agents.COLUMNS


def test_resume_skips_done_pairs(tmp_path, pool):
    out = tmp_path / "runs.csv"
    calls = []

    def fake_run(variant, ref, cur, label, descriptions, out_dir):
        calls.append(label)
        return _res("no_drift", [])

    eval_agents.evaluate(["V0"], only=["S01"], out=out, pool=pool, descriptions={}, out_dir=tmp_path, run_fn=fake_run)
    assert calls == ["eval_S01_V0"]
    eval_agents.evaluate(["V0", "V1"], only=["S01"], out=out, pool=pool, descriptions={}, out_dir=tmp_path,
                         run_fn=fake_run)
    assert calls == ["eval_S01_V0", "eval_S01_V1"]
    rows = pd.read_csv(out)
    assert list(zip(rows.scenario_id, rows.variant)) == [("S01", "V0"), ("S01", "V1")]


def test_v0_end_to_end_offline(tmp_path, pool):
    from conftest import POOL_VOCAB
    from drift_analyzer.agents.report import REPORT_FILES
    from drift_analyzer.agents.session import load_descriptions

    out = tmp_path / "runs.csv"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eval_agents.evaluate(["V0"], only=["S01", "S17"], out=out, pool=pool,
                             descriptions=load_descriptions(POOL_VOCAB), out_dir=tmp_path / "agent_runs")
    rows = pd.read_csv(out, keep_default_na=False)
    assert len(rows) == 2 and list(rows.columns) == eval_agents.COLUMNS
    s01, s17 = rows.iloc[0], rows.iloc[1]
    assert s01.verdict == "no_drift" and s01.verdict_correct and s01.status == "not_reviewed"
    assert s17.verdict == "drift" and s17.drift_type == "dependency" and s17.truth == "age_years"
    assert s17.n_drivers == 0 and float(s17.recall) == 0.0          # H1: V0 cannot localise a dependency shift
    for sid in ("S01", "S17"):
        run_dir = tmp_path / "agent_runs" / f"eval_{sid}_V0"
        assert sorted(p.name for p in run_dir.iterdir()) == sorted(REPORT_FILES)


def test_summary_micro_averages():
    rows = pd.DataFrame([
        {"variant": "V1", "shift": "none", "verdict_correct": True, "tp": 0, "n_drivers": 1, "truth": "",
         "n_issues_first": 2, "n_issues_final": 0},
        {"variant": "V1", "shift": "prevalence", "verdict_correct": True, "tp": 2, "n_drivers": 2,
         "truth": "a|b", "n_issues_first": 1, "n_issues_final": 1},
        {"variant": "V1", "shift": "scale", "verdict_correct": False, "tp": 0, "n_drivers": 1, "truth": "c|d",
         "n_issues_first": 0, "n_issues_final": 0},
    ]).assign(tokens_in=10, tokens_out=1, seconds=2.0)
    s = summarize_agents.summarize(rows).set_index(["variant", "shift_group"])
    single = s.loc[("V1", "single")]
    assert single.n_runs == 2 and single.verdict_accuracy == 0.5
    assert single.precision_micro == pytest.approx(2 / 3) and single.recall_micro == pytest.approx(2 / 4)
    assert single.share_clean_final == 0.5 and single.issues_first_mean == 0.5
    none = s.loc[("V1", "none")]
    assert none.false_drivers_none == 1 and math.isnan(none.recall_micro)


def test_issue_breakdown_by_code():
    issues = [{"code": "V7"}, {"code": "V11"}, {"code": "Q1"}, {"code": "missing_driver"},
              {"code": "budget_exhausted"}, {"code": "Q"}, {"code": "V12"}]
    b = summarize_agents.issue_breakdown(issues)
    assert b == {"n_validator_issues_final": 2, "n_reviewer_issues_final": 4, "reviewer_invalid_codes": 3}
    assert summarize_agents.issue_breakdown([]) == {"n_validator_issues_final": 0, "n_reviewer_issues_final": 0,
                                                    "reviewer_invalid_codes": 0}


def test_summary_separates_validator_and_reviewer_issues(tmp_path):
    import json
    reviews = {
        "eval_S03_V1": [{"code": "V9", "driver_rank": 1, "message": "m"}],
        "eval_S03_V2": [{"code": "Q1", "driver_rank": None, "message": "m"},
                        {"code": "missing_driver", "driver_rank": None, "message": "m"}],
        "eval_S04_V2": [],
    }
    for run_id, issues in reviews.items():
        (tmp_path / run_id).mkdir()
        (tmp_path / run_id / "review.json").write_text(json.dumps({"status": "x", "review_round": 0,
                                                                   "issues": issues}))
    base = {"shift": "prevalence", "verdict_correct": True, "tp": 1, "n_drivers": 1, "truth": "a|b",
            "n_issues_first": 1, "tokens_in": 10, "tokens_out": 1, "seconds": 2.0}
    rows = pd.DataFrame([{**base, "scenario_id": "S03", "variant": "V1", "n_issues_final": 1},
                         {**base, "scenario_id": "S03", "variant": "V2", "n_issues_final": 2},
                         {**base, "scenario_id": "S04", "variant": "V2", "n_issues_final": 0}])
    s = summarize_agents.summarize(rows, agent_runs_dir=tmp_path).set_index(["variant", "shift_group"])
    v1, v2 = s.loc[("V1", "single")], s.loc[("V2", "single")]
    assert v1.share_clean_final == 0 and v1.share_clean_validator == 0
    assert v2.share_clean_final == 0.5 and v2.share_clean_validator == 1.0      # reviewer issues no longer count
    assert v1.n_validator_issues_final_mean == 1 and v1.n_reviewer_issues_final_mean == 0
    assert v2.n_validator_issues_final_mean == 0 and v2.n_reviewer_issues_final_mean == 1
    assert v2.reviewer_invalid_codes_mean == 0.5
