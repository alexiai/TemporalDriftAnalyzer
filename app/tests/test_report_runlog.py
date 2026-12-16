"""The 5 run files, report.md structure, log.jsonl keys and the human decision."""
from __future__ import annotations

import json
import warnings

import pytest

from drift_analyzer.agents.nodes import make_decision
from drift_analyzer.agents.report import REPORT_FILES, write_report
from drift_analyzer.agents.runlog import LOG_KEYS, RunLog
from drift_analyzer.agents.validator import baseline_findings

HEADINGS = ["# Drift report – ", "## Verdict", "## Detectors", "## Drivers", "## Subgroups", "## Review",
            "## Human decision", "## Provenance"]
LAST_LINE = "Evidence only: drift in the input data does not show that any model became less accurate."


def write(tmp_path, s03_session, decision):
    session, summary, _ = s03_session
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        findings = baseline_findings(session).model_dump()
    out = tmp_path / "unit_run"
    log = RunLog("unit_run", out / "log.jsonl")
    log.log("core_analysis", "node_start")
    log.log("analysis_agent", "llm_call", name="analysis_agent", args={"tool_choice": None}, tokens_in=10,
            tokens_out=2, duration_s=0.1)
    log.log("tools", "tool_call", name="get_feature_detail", args={"feature": "age_years"},
            result={"feature": "age_years"}, duration_s=0.01)
    write_report(out, run_id="unit_run", label="unit", session=session, core_summary=summary, findings=findings,
                 status="approved_by_reviewer", review_round=0, issues=[], decision=decision,
                 provenance={"model": "stub", "ref_path": "R.csv", "cur_path": "C.csv", "tool_calls": 1,
                             "llm_calls": 1, "tokens_in": 10, "tokens_out": 2, "seconds": 1.5}, log=log)
    return out


@pytest.fixture()
def auto_decision():
    return make_decision("approved_by_reviewer", auto_approve=True, reviewer_name="tester")


def test_exactly_five_files(tmp_path, s03_session, auto_decision):
    out = write(tmp_path, s03_session, auto_decision)
    assert sorted(p.name for p in out.iterdir()) == sorted(REPORT_FILES)
    assert len(REPORT_FILES) == 5


def test_report_headings_and_last_line(tmp_path, s03_session, auto_decision):
    out = write(tmp_path, s03_session, auto_decision)
    text = (out / "report.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    positions = []
    for h in HEADINGS:
        hits = [i for i, line in enumerate(lines) if line.startswith(h) and (h.startswith("# ") or line == h)]
        assert hits, f"missing heading {h!r}"
        positions.append(hits[0])
    assert positions == sorted(positions)
    assert lines[0] == "# Drift report – unit"
    assert text.rstrip("\n").splitlines()[-1] == LAST_LINE


def test_log_lines_have_all_keys(tmp_path, s03_session, auto_decision):
    out = write(tmp_path, s03_session, auto_decision)
    events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(events) >= 3
    for e in events:
        assert set(LOG_KEYS) <= set(e)
        assert e["event"] in {"node_start", "node_end", "llm_call", "tool_call", "validation", "review",
                              "human_decision", "error"}
        assert e["result_preview"] is None or len(e["result_preview"]) <= 500
    assert set(LOG_KEYS) == {"ts", "run_id", "node", "event", "name", "args", "result_preview", "tokens_in",
                             "tokens_out", "duration_s"}


def test_auto_approve_decision(tmp_path, s03_session, auto_decision):
    out = write(tmp_path, s03_session, auto_decision)
    d = json.loads((out / "decision.json").read_text())
    assert d["decision"] == "auto_approved"
    assert set(d) == {"decision", "comment", "reviewer_name", "timestamp", "status_before"}
    assert d["reviewer_name"] == "tester" and d["status_before"] == "approved_by_reviewer"


def test_interactive_decisions(tmp_path, s03_session):
    answers = iter(["x", "c", "looks fine"])
    d = make_decision("failed_review", auto_approve=False, reviewer_name="ana", input_fn=lambda _: next(answers))
    assert d["decision"] == "approved_with_comment" and d["comment"] == "looks fine"
    answers = iter(["r", "wrong drivers"])
    d = make_decision("failed_review", auto_approve=False, reviewer_name="ana", input_fn=lambda _: next(answers))
    assert d["decision"] == "rejected" and d["comment"] == "wrong drivers"
    out = write(tmp_path, s03_session, d)
    assert "REJECTED" in (out / "report.md").read_text(encoding="utf-8")
    d = make_decision("failed_review", auto_approve=False, reviewer_name="ana", input_fn=lambda _: "a")
    assert d["decision"] == "approved" and d["comment"] == ""
