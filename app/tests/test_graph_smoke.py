"""One real end-to-end run with the Gemini free tier on S13 (skipped without an API key)."""
from __future__ import annotations

import json
import warnings

import pytest

from conftest import POOL_VOCAB, build_scenario
from drift_analyzer.agents.config import has_api_key
from drift_analyzer.agents.graph import run_pipeline
from drift_analyzer.agents.report import REPORT_FILES
from drift_analyzer.agents.schemas import Findings
from drift_analyzer.agents.session import load_descriptions

pytestmark = [pytest.mark.llm, pytest.mark.skipif(not has_api_key(), reason="no API key in app/.env")]


def test_end_to_end(pool, tmp_path):
    ref, cur, _ = build_scenario(pool, "mixed", 3, 3, 50013)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_pipeline(ref, cur, label="smoke_S13", descriptions=load_descriptions(POOL_VOCAB),
                           auto_approve=True, out_dir=tmp_path)
    run_dir = tmp_path / "smoke_S13"
    for name in REPORT_FILES:
        assert (run_dir / name).exists(), name
    Findings.model_validate_json((run_dir / "findings.json").read_text())
    assert res["status"] in {"approved_by_reviewer", "failed_review"}
    assert res["llm_calls"] <= 12
    events = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    n_llm = sum(e["event"] == "llm_call" for e in events)
    t_in = sum(e["tokens_in"] or 0 for e in events if e["event"] == "llm_call")
    t_out = sum(e["tokens_out"] or 0 for e in events if e["event"] == "llm_call")
    print(f"\nSMOKE llm_call={n_llm} tokens_in={t_in} tokens_out={t_out} status={res['status']} "
          f"rounds={res['review_rounds']} issues_first={res['n_issues_first']} issues_final={res['n_issues_final']} "
          f"tool_calls={res['tool_calls']} drivers={res['drivers']} seconds={res['seconds']:.0f} dir={run_dir}")
