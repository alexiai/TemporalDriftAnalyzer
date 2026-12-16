"""The whole LangGraph run on S03 with a scripted stub LLM (offline, no key, no cost)."""
from __future__ import annotations

import json
import warnings

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from conftest import POOL_VOCAB
from drift_analyzer.agents.graph import run_pipeline
from drift_analyzer.agents.report import REPORT_FILES
from drift_analyzer.agents.schemas import Issue, ReviewResult
from drift_analyzer.agents.session import Session, load_descriptions, run_core_analysis
from drift_analyzer.agents.tools import c2st_without_feature
from drift_analyzer.agents.validator import baseline_findings
from drift_analyzer.schema import infer_schema
from stub_llm import StubLLM, ai

APPROVE = ReviewResult(decision="approve", issues=[], feedback="All checks pass.")


@pytest.fixture(scope="module")
def s03_plan(s03_batches):
    """What a correct agent sees and submits on S03: R1 detail calls, R3 c2st call, R4 subgroups, R7 findings."""
    ref, cur, _ = s03_batches
    session = Session(ref=ref, cur=cur, schema=infer_schema(ref), descriptions=load_descriptions(POOL_VOCAB))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        summary = run_core_analysis(session)
        top_imp = summary["top_importance"][0]["feature"]
        c2st_without_feature(session, top_imp)
        findings = baseline_findings(session)            # R7 evidence fixed from the c2st_without_feature result
    drifted = [r["feature"] for r in summary["top_ranked"] if r["drift_holm"]][:5]
    return {"drifted": drifted, "top_imp": top_imp, "findings": findings.model_dump()}


def analysis_turns(plan: dict) -> list[AIMessage]:
    return [
        ai(*[("get_feature_detail", {"feature": f}) for f in plan["drifted"]]),
        ai(("c2st_without_feature", {"feature": plan["top_imp"]})),
        ai(("subgroup_drift", {"column": "age_band"}), ("subgroup_drift", {"column": "gender"})),
    ]


def run(s03_batches, llm, tmp_path, **kw):
    ref, cur, _ = s03_batches
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_pipeline(ref, cur, label="s03_offline", descriptions=load_descriptions(POOL_VOCAB),
                            auto_approve=True, out_dir=tmp_path, llm=llm, **kw)


def test_case1_clean_run(s03_batches, s03_plan, tmp_path):
    llm = StubLLM(analysis_turns(s03_plan) + [ai(("submit_findings", {"findings": s03_plan["findings"]}))], [APPROVE])
    res = run(s03_batches, llm, tmp_path)
    assert res["status"] == "approved_by_reviewer"
    assert res["review_rounds"] == 0
    assert res["n_issues_first"] == 0 and res["n_issues_final"] == 0
    assert res["verdict"] == "drift" and res["drift_type"] == "marginal"
    assert res["drivers"] == [d["feature"] for d in s03_plan["findings"]["drivers"]]
    assert res["decision"] == "auto_approved"
    assert res["llm_calls"] == 5 and res["tool_calls"] == len(s03_plan["drifted"]) + 3
    assert res["tokens_in"] == 5000 and res["tokens_out"] == 250
    run_dir = tmp_path / "s03_offline"
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(REPORT_FILES)
    events = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    assert sum(e["event"] == "llm_call" for e in events) == 5
    assert sum(e["event"] == "tool_call" for e in events) == res["tool_calls"]
    first = llm.agent_inputs[0]
    assert any(isinstance(m, HumanMessage) and m.content.startswith("CORE ANALYSIS SUMMARY:\n") for m in first)


def test_case2_one_revision(s03_batches, s03_plan, tmp_path):
    wrong = json.loads(json.dumps(s03_plan["findings"]))
    wrong["drivers"][0]["claim"]["cur_value"] += 0.01
    turns = analysis_turns(s03_plan) + [ai(("submit_findings", {"findings": wrong})),
                                        ai(("submit_findings", {"findings": s03_plan["findings"]}))]
    revise = ReviewResult(decision="revise", issues=[Issue(code="V7", driver_rank=1, message="wrong cur_value")],
                          feedback="Copy cur_value of driver 1 exactly from get_feature_detail.")
    llm = StubLLM(turns, [revise, APPROVE])
    res = run(s03_batches, llm, tmp_path)
    assert res["n_issues_first"] >= 1
    assert res["review_rounds"] == 1
    assert res["n_issues_final"] == 0
    assert res["status"] == "approved_by_reviewer"
    feedback = [m for m in llm.agent_inputs[-1] if isinstance(m, HumanMessage)
                and m.content.startswith("REVIEW FEEDBACK (round 1):\n")]
    assert len(feedback) == 1 and feedback[0].content.endswith("\nFix every issue and call submit_findings again.")
    review = json.loads((tmp_path / "s03_offline" / "review.json").read_text())
    assert review == {"status": "approved_by_reviewer", "review_round": 1, "issues": []}


def test_nudge_then_forced_submit(s03_batches, s03_plan, tmp_path):
    turns = [AIMessage(content="Thinking.", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}),
             AIMessage(content="Still thinking.", usage_metadata={"input_tokens": 1, "output_tokens": 1,
                                                                  "total_tokens": 2}),
             ai(("submit_findings", {"findings": s03_plan["findings"]}))]
    llm = StubLLM(turns)
    res = run(s03_batches, llm, tmp_path, use_reviewer=False)
    nudges = [m for m in llm.agent_inputs[-1] if isinstance(m, HumanMessage)
              and m.content == "You must call submit_findings now."]
    assert len(nudges) == 1
    assert llm.bind_calls[1].get("tool_choice") is None
    assert llm.bind_calls[2].get("tool_choice") == "submit_findings"
    assert res["status"] == "not_reviewed" and res["llm_calls"] == 3
    assert res["n_issues_first"] == res["n_issues_final"] >= 1          # no subgroup calls -> V11, no loop


def test_llm_budget_stops_the_run(s03_batches, tmp_path):
    turns = [ai(("get_feature_detail", {"feature": "age_years"})) for _ in range(12)]
    llm = StubLLM(turns)
    res = run(s03_batches, llm, tmp_path, use_reviewer=False)
    assert res["llm_calls"] == 12
    assert res["status"] == "failed_review"
    review = json.loads((tmp_path / "s03_offline" / "review.json").read_text())
    assert any(i["code"] == "budget_exhausted" for i in review["issues"])
    assert res["tool_calls"] <= 8


@pytest.mark.parametrize("web", [True, False])
def test_human_reanalysis(s03_batches, s03_plan, tmp_path, web):
    turns = analysis_turns(s03_plan) + [ai(("submit_findings", {"findings": s03_plan["findings"]}))]
    answers = iter(["r", "", "Check threshold", "r", "Still uncertain"])
    model = StubLLM(turns + analysis_turns(s03_plan) + [ai(("submit_findings", {"findings": s03_plan["findings"]})) for _ in range(3)], [APPROVE]*4)
    job = run_pipeline(*s03_batches[:2], label="retry", descriptions=load_descriptions(POOL_VOCAB),
                       out_dir=tmp_path, llm=model,
                       input_fn=None if web else lambda _: next(answers))
    if web:
        assert job.start()["version"] == 1
        with pytest.raises(ValueError):
            job.decide("r","Ana"," ",1)
        assert job.decide("r","Ana","Check threshold",1,{"kind":"threshold","target":"bonferroni"})["alpha"] == .0125
        with pytest.raises(ValueError):
            job.decide("a","Ana","",1)
        assert job.decide("r","Ana","Still uncertain",2)["done"]
    assert "Check threshold" in model.agent_inputs[len(turns)][-1].content
    assert len(model.agent_inputs[len(turns)]) == 3
    if web:
        assert "Check threshold" in job.reports[-1]
        return
    out = tmp_path / "retry"
    history = json.loads((out/"decision.json").read_text())["history"]
    assert [r["alpha"] for r in history] == [.05,.0125]
    assert "Check threshold" in (out/"report.md").read_text(encoding="utf8")
    assert all((out/f"findings_v{i}.json").exists() for i in [1,2])
