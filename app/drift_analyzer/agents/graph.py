"""The LangGraph StateGraph and run_pipeline().

START → core_analysis → analysis_agent ⇄ tools
                              │ submit_findings
                              ▼
                           validate ──(use_reviewer = False)──► human_approval
                              ▼
                           reviewer ──(revise and review_round < 2)──► analysis_agent
                              ▼ approve or review_round = 2
                        human_approval → first rejection: revision_router → analysis_agent, otherwise write_report → END
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from langgraph.graph import END, START, StateGraph

from ..schema import infer_schema
from .config import ENV_FILE, build_llm, load_settings
from .nodes import AgentNodes, RunState, make_decision
from .report import clear_run_dir, render_report, write_report
from .runlog import RunLog
from .session import Session, run_core_analysis
from .validator import baseline_findings, validate

RECURSION_LIMIT = 100


def build_graph(nodes: AgentNodes, saver=None):
    g = StateGraph(RunState)
    w = nodes.logged
    g.add_node("core_analysis", w("core_analysis", nodes.core_analysis))
    g.add_node("analysis_agent", w("analysis_agent", nodes.analysis_agent),
               destinations=("tools", "validate", "analysis_agent", "human_approval"))
    g.add_node("tools", w("tools", nodes.tools_node))
    g.add_node("validate", w("validate", nodes.validate_node), destinations=("reviewer", "human_approval"))
    g.add_node("reviewer", w("reviewer", nodes.reviewer), destinations=("analysis_agent", "human_approval"))
    g.add_node("human_approval", w("human_approval", nodes.human_approval))
    g.add_node("write_report", w("write_report", nodes.write_report))
    g.add_edge(START, "core_analysis")
    g.add_edge("core_analysis", "analysis_agent")
    g.add_edge("tools", "analysis_agent")
    g.add_node("revision_router", w("revision_router", nodes.revision_router))
    g.add_conditional_edges("human_approval", lambda s: "revision_router"
                            if len(s["history"]) == 1 and s["decision"].get("revision")
                            else "write_report", ["revision_router", "write_report"])
    g.add_edge("revision_router", "analysis_agent")
    g.add_edge("write_report", END)
    return g.compile(checkpointer=saver)


def _model_label(llm, default: str) -> str:
    if llm is None:
        return default
    return getattr(llm, "model", None) or getattr(llm, "model_name", None) or type(llm).__name__


def run_pipeline(ref: pd.DataFrame, cur: pd.DataFrame, *, label: str, descriptions: dict[str, str],
                 use_reviewer: bool = True, auto_approve: bool = False, reviewer_name: str | None = None,
                 seed: int = 7, alpha: float = 0.05, out_dir: Path = Path("results/agent_runs"), llm=None,
                 ref_path: str | None = None, cur_path: str | None = None, input_fn=input,
                 env_file: Path | None = ENV_FILE) -> dict | ReviewRun:
    """Run the graph and return: run_id, verdict, drift_type, drivers, status, decision, n_issues_first,
    n_issues_final, review_rounds, tool_calls, llm_calls, tokens_in, tokens_out, seconds.

    llm=None builds the real model from app/.env; tests pass a stub. Use input_fn=None for an in-memory ReviewRun. CLI results go to out_dir/<run_id>/."""
    t0 = time.perf_counter()
    settings = load_settings(env_file)
    model = _model_label(llm, settings.model)
    if llm is None:
        llm = build_llm(settings, env_file)
    run_id = label
    out = Path(out_dir) / run_id
    if input_fn is not None:
        out.mkdir(parents=True, exist_ok=True)
        clear_run_dir(out)
    log = RunLog(run_id, out / "log.jsonl" if input_fn is not None else None)
    reports = []
    session = Session(ref=ref, cur=cur, schema=infer_schema(ref), descriptions=descriptions, seed=seed, alpha=alpha)

    def finish(state) -> None:
        kwargs = dict(run_id=run_id, label=label, session=session, core_summary=state["core_summary"],
                     findings=state["findings"], status=state["status"], review_round=state["review_round"],
                     issues=state["issues"], decision=state["decision"],
                     provenance={"web": input_fn is None, "model": model, "ref_path": ref_path or "(in memory)",
                                 "cur_path": cur_path or "(in memory)", "tool_calls": state["tool_calls_used"],
                                 "llm_calls": state["llm_calls"], "tokens_in": state["tokens_in"],
                                 "tokens_out": state["tokens_out"], "seconds": time.perf_counter() - t0})

        if input_fn is None:
            reports.append(render_report(**kwargs))
        else:
            write_report(out, log=log, **kwargs)

    nodes = AgentNodes(session=session, llm=llm, settings=settings, log=log, finish=finish,
                       reviewer_name=reviewer_name, input_fn=input_fn, report_path=str(out / "report.md"))
    init: RunState = {
        "run_id": run_id, "label": label, "history": [], "core_summary": {}, "messages": [],
        "tool_calls_used": 0, "llm_calls": 0, "tools_called": [], "findings": None, "n_issues_first": None,
        "issues": [], "review_round": 0, "status": "not_reviewed", "decision": None, "use_reviewer": use_reviewer,
        "auto_approve": auto_approve, "tokens_in": 0, "tokens_out": 0,
    }
    if input_fn is None:
        return ReviewRun(nodes, init, reports)
    final = build_graph(nodes).invoke(init, config={"recursion_limit": RECURSION_LIMIT})
    f = final["findings"] or {}
    drivers = [d.get("feature") for d in (f.get("drivers") or []) if isinstance(d, dict)]
    return {
        "run_id": run_id, "verdict": f.get("verdict"), "drift_type": f.get("drift_type"), "drivers": drivers,
        "status": final["status"], "decision": (final["decision"] or {}).get("decision"),
        "n_issues_first": final["n_issues_first"], "n_issues_final": len(final["issues"]),
        "review_rounds": final["review_round"], "tool_calls": final["tool_calls_used"],
        "llm_calls": final["llm_calls"], "tokens_in": final["tokens_in"], "tokens_out": final["tokens_out"],
        "seconds": time.perf_counter() - t0,
    }


def run_baseline(ref: pd.DataFrame, cur: pd.DataFrame, *, label: str, descriptions: dict[str, str],
                 reviewer_name: str | None = None, seed: int = 7, alpha: float = 0.05,
                 out_dir: Path = Path("results/agent_runs"), ref_path: str | None = None,
                 cur_path: str | None = None) -> dict:
    """V0: deterministic findings by R5–R8 with template text, no LLM, no c2st_without_feature, no
    subgroups, status not_reviewed, auto-approved. Writes the same 5 files and returns the same keys as
    run_pipeline. The validator runs once to count issues; V11 (subgroups skipped) is left out because V0 has
    no subgroup step by definition."""
    t0 = time.perf_counter()
    run_id = label
    out = Path(out_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    clear_run_dir(out)
    log = RunLog(run_id, out / "log.jsonl")
    session = Session(ref=ref, cur=cur, schema=infer_schema(ref), descriptions=descriptions, seed=seed, alpha=alpha)
    log.log("core_analysis", "node_start")
    summary = run_core_analysis(session)
    log.log("core_analysis", "node_end", duration_s=time.perf_counter() - t0)
    findings = baseline_findings(session)
    issues = [i.model_dump() for i in validate(findings, session, tools_called=[]) if i.code != "V11"]
    log.log("validate", "validation", name="validator", args={"tools_called": []},
            result={"n_issues": len(issues), "codes": [i["code"] for i in issues]})
    decision = make_decision("not_reviewed", auto_approve=True, reviewer_name=reviewer_name)
    log.log("human_approval", "human_decision", name=decision["reviewer_name"],
            args={"status_before": "not_reviewed"}, result=decision)
    f = findings.model_dump()
    write_report(out, run_id=run_id, label=label, session=session, core_summary=summary, findings=f,
                 status="not_reviewed", review_round=0, issues=issues, decision=decision, log=log,
                 provenance={"model": "none (V0 deterministic baseline)", "ref_path": ref_path or "(in memory)",
                             "cur_path": cur_path or "(in memory)", "tool_calls": 0, "llm_calls": 0,
                             "tokens_in": 0, "tokens_out": 0, "seconds": time.perf_counter() - t0})
    return {"run_id": run_id, "verdict": f["verdict"], "drift_type": f["drift_type"],
            "drivers": [d["feature"] for d in f["drivers"]], "status": "not_reviewed",
            "decision": decision["decision"], "n_issues_first": len(issues), "n_issues_final": len(issues),
            "review_rounds": 0, "tool_calls": 0, "llm_calls": 0, "tokens_in": 0, "tokens_out": 0,
            "seconds": time.perf_counter() - t0}

class ReviewRun:
    """One isolated, resumable human review. Keep data frames outside checkpoints."""
    def __init__(self, nodes, init, reports):
        self.reports = reports
        self.session = nodes.session
        from langgraph.checkpoint.memory import InMemorySaver
        self.graph = build_graph(nodes, InMemorySaver())
        self.init = init
        self.config = {"configurable": {"thread_id": "review"}, "recursion_limit": RECURSION_LIMIT}

    def start(self):
        self.graph.invoke(self.init, self.config)
        return self.snapshot()

    def decide(self, choice, name, comment, version, revision=None):
        from langgraph.types import Command
        state = self.snapshot()
        if (state["done"] or version != state["version"] or choice not in ("a","c","r")
                or not name.strip() or (choice != "a" and not comment.strip())):
            raise ValueError("Invalid or stale decision")
        if revision is not None:
            from .revision import plan
            if version != 1 or choice != "r":
                raise ValueError("Invalid revision")
            plan(self.session, revision)
        self.graph.invoke(Command(resume=dict(choice=choice, name=name.strip(), comment=comment.strip(),
                                              revision=revision)), self.config)
        return self.snapshot()

    def snapshot(self):
        snap = self.graph.get_state(self.config)
        s = snap.values
        from .revision import options
        return dict(groups=options(self.session), investigation=s.get("investigation"),
                    version=len(s["history"]) + int(bool(snap.next)), done=not snap.next,
                    findings=s["findings"], issues=s["issues"], status=s["status"], history=s["history"],
                    alpha=s["core_summary"]["alpha"])
