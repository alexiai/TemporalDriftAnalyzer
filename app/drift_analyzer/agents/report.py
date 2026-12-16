"""The 5 files of a run: findings.json, review.json, decision.json, report.md (+ log.jsonl from RunLog)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .runlog import RunLog
from .session import Session
from .validator import fmt_num, fmt_value

REPORT_FILES = ("findings.json", "review.json", "decision.json", "report.md", "log.jsonl")
LAST_LINE = "Evidence only: drift in the input data does not show that any model became less accurate."
MODEL_NAMES = {"logreg": "C2ST logistic regression", "tree": "C2ST decision tree", "hgb": "C2ST gradient boosting"}


def clear_run_dir(out: Path) -> None:
    """A run folder that already exists is overwritten: remove only the 5 run files, nothing else."""
    for name in (*REPORT_FILES, "findings_v1.json", "findings_v2.json"):
        p = Path(out) / name
        if p.exists():
            p.unlink()


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _p(p) -> str:
    if p is None:
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3g}"


def render_report(*, run_id: str, label: str, session: Session, core_summary: dict, findings: dict | None,
                  status: str, review_round: int, issues: list[dict], decision: dict, provenance: dict) -> str:
    rejected = decision.get("decision") == "rejected"
    L = [f"# Drift report – {label}" + (" (REJECTED)" if rejected else ""), ""]
    L += [f"- Date: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
          f"- Run id: `{run_id}`",
          f"- LLM model: `{provenance.get('model')}`",
          f"- Seed: {session.seed}",
          f"- α: {session.alpha}",
          f"- Reference (R): `{provenance.get('ref_path')}` ({len(session.ref)} patients)",
          f"- Current (C): `{provenance.get('cur_path')}` ({len(session.cur)} patients)", ""]
    if rejected:
        L += ["> **REJECTED** by the human reviewer. This report is not approved.", ""]

    L += ["## Verdict", ""]
    if findings is None:
        L += ["No findings were submitted by the analysis agent.", ""]
    else:
        L += [f"- Verdict: **{findings.get('verdict')}**", f"- Drift type: **{findings.get('drift_type')}**", ""]
        if findings.get("summary"):
            L += [str(findings["summary"]), ""]

    L += ["## Detectors", "", "| Detector | Result |", "|---|---|",
          f"| Univariate + Holm | {core_summary['n_drifted_holm']} of {core_summary['n_features']} features drifted "
          f"(BH: {core_summary['n_drifted_bh']}) |"]
    for m, r in core_summary["c2st"].items():
        L.append(f"| {MODEL_NAMES.get(m, m)} | AUC {r['auc']}, p {_p(r['p_value'])} |")
    L.append("")

    L += ["## Drivers", ""]
    drivers = (findings or {}).get("drivers") or []
    if not drivers:
        L += ["No drivers reported.", ""]
    else:
        L += ["| Rank | Feature | Domain | Evidence | R → C | PSI | p_Holm | auc_drop |", "|---|---|---|---|---|---|---|---|"]
        for d in drivers:
            c = d.get("claim") or None
            if c:
                stat = c.get("statistic")
                what = f"share of '{c.get('category')}'" if stat == "share" else stat
                rc = f"{what}: {fmt_value(c['ref_value'], stat)} → {fmt_value(c['cur_value'], stat)}"
                psi, p = fmt_num(c["psi"]), _p(c["p_holm"])
            else:
                rc, psi, p = "–", "–", "–"
            auc = fmt_num(d["auc_drop"]) if d.get("auc_drop") is not None else "–"
            feat = d.get("feature", "")
            L.append(f"| {d.get('rank')} | {_cell(session.name(feat))} (`{feat}`) | {d.get('domain')} | "
                     f"{d.get('evidence')} | {_cell(rc)} | {psi} | {p} | {auc} |")
        L.append("")
        for d in drivers:
            L.append(f"{d.get('rank')}. **{session.name(d.get('feature', ''))}**: {d.get('explanation', '')}")
        L.append("")

    L += ["## Subgroups", ""]
    notes = (findings or {}).get("subgroup_notes") or []
    L += ([f"- {n}" for n in notes] if notes else ["No subgroup notes."]) + [""]

    L += ["## Review", "", f"- Status: {status}", f"- Review rounds: {review_round}"]
    if issues:
        L.append(f"- Remaining issues ({len(issues)}):")
        for i in issues:
            rank = f" (driver {i['driver_rank']})" if i.get("driver_rank") else ""
            L.append(f"  - {i.get('code')}{rank}: {_cell(i.get('message', ''))}")
    else:
        L.append("- Remaining issues: none")
    L.append("")

    if decision.get("history"):
        L += ["## Human review history", ""]
        for i, item in enumerate(decision["history"], 1):
            L.append(f"- v{i} (α={item['alpha']}) {item['reviewer_name']} · {item['timestamp']} · "
                     f"{item['decision']} · {item['comment']}")
        L.append("")
    if decision.get("investigation"):
        audit = decision["investigation"]
        L += ["## Revision evidence", "", audit["instruction"], audit["coverage"], "",
              "```json", json.dumps(audit["actions"], indent=2), "```", ""]
    L += ["## Human decision", "", f"- Decision: **{decision.get('decision')}**",
          f"- Comment: {decision.get('comment') or '–'}", f"- Reviewer: {decision.get('reviewer_name')}",
          f"- Time: {decision.get('timestamp')}", f"- Status before the decision: {decision.get('status_before')}", ""]

    L += ["## Provenance", "", f"- Tool calls: {provenance.get('tool_calls')}",
          f"- LLM calls: {provenance.get('llm_calls')}",
          f"- Tokens: {provenance.get('tokens_in')} in, {provenance.get('tokens_out')} out",
          f"- Duration: {provenance.get('seconds', 0):.1f} s", ("- Web session logs are temporary." if provenance.get("web") else "- Every event of the run is in `log.jsonl`."), ""]
    L.append(LAST_LINE)
    return "\n".join(L) + "\n"


def write_report(out: Path, *, run_id: str, label: str, session: Session, core_summary: dict, findings: dict | None,
                 status: str, review_round: int, issues: list[dict], decision: dict, provenance: dict,
                 log: RunLog) -> list[Path]:
    """Write the 4 files next to log.jsonl; together they are the 5 files of the run."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "findings.json").write_text(json.dumps(findings, indent=1), encoding="utf-8")
    (out / "review.json").write_text(json.dumps({"status": status, "review_round": review_round, "issues": issues},
                                                indent=1), encoding="utf-8")
    for i, item in enumerate(decision.get("history", []), 1):
        (out / f"findings_v{i}.json").write_text(json.dumps(item["findings"], indent=1), encoding="utf8")
    (out / "decision.json").write_text(json.dumps(decision, indent=1), encoding="utf-8")
    (out / "report.md").write_text(render_report(run_id=run_id, label=label, session=session,
                                                 core_summary=core_summary, findings=findings, status=status,
                                                 review_round=review_round, issues=issues, decision=decision,
                                                 provenance=provenance), encoding="utf-8")
    if not log.path.exists():
        log.path.write_text("", encoding="utf-8")
    return [out / n for n in REPORT_FILES]
