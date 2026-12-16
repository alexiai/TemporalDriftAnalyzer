"""Bounded human investigations. Only the threshold route changes the detector rule."""
from .session import run_core_analysis
from .tools import execute_tool, SUBGROUP_COLUMNS, MIN_SUBGROUP_N

FOCUS = {
    "limits": "Explain why drift alone cannot establish predictive performance loss.",
    "evidence": "Explain the evidence for the verdict without making causal claims.",
    "plain": "Rewrite the conclusion in plain language for a non-technical reader.",
}
THRESHOLDS = {"bonferroni": .0125, "strict": .01}


def options(session):
    columns = session.ref.columns.intersection(session.cur.columns)
    return [c for c in SUBGROUP_COLUMNS if
            (c in columns if c != "age_band" else
             "age_years" in columns and all(x.age_years.dtype.kind in "iuf" for x in (session.ref,session.cur)))]


def plan(session, request):
    if not isinstance(request, dict) or set(request) != {"kind", "target"}:
        raise ValueError("Choose a revision type and a target.")
    kind, target = request["kind"], request["target"]
    features = session.features.index.tolist()
    allowed = {"threshold": THRESHOLDS, "feature": features,
               "dependency": features if len(features)>1 else [],
               "subgroup": options(session), "interpretation": FOCUS}
    if not isinstance(kind,str) or not isinstance(target,str) or target not in allowed.get(kind,()):
        raise ValueError("Invalid investigation for this cohort.")
    return {"threshold": f"Reassess all four detectors at alpha {THRESHOLDS.get(target)}.",
            "feature": f"Inspect the distribution and missing values of {target}.",
            "dependency": f"Compare gradient boosting AUC with and without {target}.",
            "subgroup": f"Inspect Holm signals by {target}. Report insufficient group sizes.",
            "interpretation": FOCUS.get(target)}[kind]


def investigate(session, request, summary, log):
    instruction = plan(session, request)
    kind, target = request["kind"], request["target"]
    audit = dict(**request, instruction=instruction, before=session.alpha, actions=[], coverage="Complete")
    session.c2st_cache.clear()
    session.subgroup_cache.clear()
    if kind == "threshold":
        session.alpha = THRESHOLDS[target]
        summary = run_core_analysis(session)
        audit["actions"].append(dict(tool="core_analysis", result={
            k: summary[k] for k in ("alpha","n_drifted_holm","c2st")}))
    elif kind == "interpretation":
        audit["actions"].append(dict(tool="revise_summary",result={"focus":instruction}))
    else:
        tools = {"feature":["get_feature_detail","compare_distribution"],
                 "dependency":["c2st_without_feature"], "subgroup":["subgroup_drift"]}[kind]
        args = {"column" if kind=="subgroup" else "feature":target}
        for tool in tools:
            result = execute_tool(session, tool, args)
            if "error" in result:
                raise ValueError("Investigation failed: " + tool)
            audit["actions"].append(dict(tool=tool, result=result))
            log.log("revision_router","tool_call",name=tool,args=args,result=result)
        if kind=="subgroup":
            groups=result["groups"]
            n=sum(not g["insufficient"] for g in groups)
            audit.update(minimum=MIN_SUBGROUP_N,coverage="Insufficient data" if not n else
                         "Partial" if n<len(groups) else "Complete")
    audit["after"]=session.alpha
    log.log("revision_router","human_rerun",result=audit)
    session.revision_evidence = audit["actions"]
    return summary, audit

