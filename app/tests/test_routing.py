"""The pure functions that choose the next node, one test per transition of the graph."""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from drift_analyzer.agents.nodes import check_budget, route_after_agent, route_after_review, route_after_validate
from stub_llm import ai


def state(**kw) -> dict:
    base = {"messages": [HumanMessage("CORE ANALYSIS SUMMARY:\n{}")], "tool_calls_used": 0, "llm_calls": 0,
            "issues": [], "review_round": 0, "status": "not_reviewed", "use_reviewer": True}
    base.update(kw)
    return base


def test_tool_call_goes_to_tools():
    s = state(messages=[ai(("get_feature_detail", {"feature": "age_years"}))])
    assert route_after_agent(s) == "tools"


def test_submit_findings_goes_to_validate():
    s = state(messages=[ai(("submit_findings", {"findings": {}}))])
    assert route_after_agent(s) == "validate"


def test_no_tool_call_goes_back_to_agent():
    s = state(messages=[AIMessage(content="I think there is drift.")])
    assert route_after_agent(s) == "analysis_agent"


def test_no_reviewer_goes_to_human():
    assert route_after_validate(state(use_reviewer=False)) == "human_approval"
    assert route_after_validate(state(use_reviewer=True)) == "reviewer"


def test_revise_below_limit_goes_back_to_agent():
    nxt, update = route_after_review(state(review_round=1), "revise", max_review_rounds=2)
    assert nxt == "analysis_agent"
    assert update["review_round"] == 2


def test_revise_at_limit_fails_review():
    nxt, update = route_after_review(state(review_round=2), "revise", max_review_rounds=2)
    assert nxt == "human_approval"
    assert update["status"] == "failed_review"


def test_approve_goes_to_human():
    nxt, update = route_after_review(state(review_round=0), "approve", max_review_rounds=2)
    assert nxt == "human_approval" and update["status"] == "approved_by_reviewer"


def test_llm_budget_exhausted():
    assert check_budget(state(llm_calls=11), max_llm_calls=12) is None
    nxt, update = check_budget(state(llm_calls=12), max_llm_calls=12)
    assert nxt == "human_approval"
    assert update["status"] == "failed_review"
    assert any(i["code"] == "budget_exhausted" for i in update["issues"])
