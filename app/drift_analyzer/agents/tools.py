"""The deterministic tools the analysis agent may call.

Each tool is a plain function over the Session (used by the tests and the graph) and a LangChain
StructuredTool with Pydantic-validated arguments (bound to the LLM). Tools never raise on bad input:
they return {"error": ...} so that the agent can correct itself.
"""
from __future__ import annotations

import json
from typing import Literal

import numpy as np
import pandas as pd
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..c2st import c2st
from ..univariate import category_proportions, feature_level, feature_tests
from .schemas import Findings
from .session import Session, p3, r4, ranked_row

AGE_BANDS = ["0-17", "18-44", "45-64", "65+"]
SUBGROUP_COLUMNS = ("gender", "age_band", "insurance")
MIN_SUBGROUP_N = 200
AUC_DROP_MIN = 0.02          # R7/R8: a feature "carries" C2ST signal when removing it lowers the AUC by this much


def unknown_feature(session: Session) -> dict:
    top = session.report.features.sort_values("rank").feature.head(10).tolist()
    return {"error": "unknown feature", "valid_features": top}


def _known(session: Session, feature: str) -> bool:
    return feature in set(session.report.features.feature)


def _common_schema(session: Session, drop: str | None = None):
    return [s for s in session.schema
            if s.name in session.ref.columns and s.name in session.cur.columns and s.name != drop]


# ---------------------------------------------------------------- tools
def get_feature_detail(session: Session, feature: str) -> dict:
    if not _known(session, feature):
        return unknown_feature(session)
    row = session.report.features.set_index("feature", drop=False).loc[feature]
    out = ranked_row(session, row)
    out.update({
        "test": row["test"], "statistic": r4(row["statistic"]), "p_value": p3(row["p_value"]),
        "p_bh": p3(row["p_bh"]), "smd": r4(row["smd"]), "missing_ref": r4(row["missing_ref"]),
        "missing_cur": r4(row["missing_cur"]), "missingness_drift": bool(row["missingness_drift"]),
    })
    return out


def _quantiles(x: pd.Series) -> dict:
    v = x.astype(float).dropna().to_numpy()
    if len(v) == 0:
        return {k: None for k in ("mean", "p05", "p25", "p50", "p75", "p95")}
    q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"mean": r4(v.mean()), **{k: r4(val) for k, val in zip(("p05", "p25", "p50", "p75", "p95"), q)}}


def compare_distribution(session: Session, feature: str) -> dict:
    if not _known(session, feature):
        return unknown_feature(session)
    kind = session.features.loc[feature, "kind"]
    a, b = session.ref[feature], session.cur[feature]
    out = {"feature": feature, "name": session.name(feature), "kind": kind}
    if kind == "numeric":
        out.update(ref=_quantiles(a), cur=_quantiles(b))
    elif kind == "binary":
        xa, xb = a.dropna().astype(int), b.dropna().astype(int)
        out.update(ref_prevalence=r4(xa.mean()) if len(xa) else None,
                   cur_prevalence=r4(xb.mean()) if len(xb) else None)
    else:
        r_p, c_p, cats = category_proportions(a, b)
        order = sorted(range(len(cats)), key=lambda i: -(r_p[i] + c_p[i]))[:6]
        out["shares"] = [{"category": str(cats[i]), "ref_share": r4(r_p[i]), "cur_share": r4(c_p[i])} for i in order]
    return out


def c2st_without_feature(session: Session, feature: str) -> dict:
    """Refit C2ST gradient boosting without one feature, with the same seed (hence the same train/test split
    as session.report.classifiers['hgb'])."""
    if not _known(session, feature):
        return unknown_feature(session)
    if feature in session.c2st_cache:
        return session.c2st_cache[feature]
    res = c2st(session.ref, session.cur, _common_schema(session, drop=feature), model="hgb", seed=session.seed)
    auc_full = r4(session.report.classifiers["hgb"].auc)
    auc_without = r4(res.auc)
    out = {"feature": feature, "auc_full": auc_full, "auc_without": auc_without,
           "auc_drop": round(auc_full - auc_without, 4)}
    session.c2st_cache[feature] = out
    return out


def age_band(age: pd.Series) -> pd.Series:
    """0-17, 18-44, 45-64, 65+ from age_years (newborns with slightly negative ages fall in 0-17)."""
    return pd.cut(age.astype(float), [-np.inf, 18, 45, 65, np.inf], right=False, labels=AGE_BANDS).astype(object)


def subgroup_drift(session: Session, column: str) -> dict:
    """Feature tests run separately inside each subgroup (Holm within the subgroup)."""
    if column not in SUBGROUP_COLUMNS:
        return {"error": "unknown column", "valid_columns": list(SUBGROUP_COLUMNS)}
    if column in session.subgroup_cache:
        return session.subgroup_cache[column]
    if column == "age_band":
        g_ref, g_cur, groups, drop = age_band(session.ref.age_years), age_band(session.cur.age_years), AGE_BANDS, None
    else:
        g_ref, g_cur, drop = session.ref[column].astype(object), session.cur[column].astype(object), column
        groups = sorted(set(g_ref.dropna().astype(str)) | set(g_cur.dropna().astype(str)))
    schema = _common_schema(session, drop=drop)
    out = []
    for g in groups:
        r, c = session.ref[(g_ref == g).to_numpy()], session.cur[(g_cur == g).to_numpy()]
        item = {"group": g, "n_ref": int(len(r)), "n_cur": int(len(c)),
                "insufficient": bool(len(r) < MIN_SUBGROUP_N or len(c) < MIN_SUBGROUP_N),
                "n_drifted_holm": None, "top_drifted": []}
        if not item["insufficient"]:
            fl = feature_level(feature_tests(r, c, schema), session.alpha)
            drifted = fl[fl.drift_holm].sort_values(["psi", "p_holm"], ascending=[False, True], kind="stable")
            item["n_drifted_holm"] = int(len(drifted))
            item["top_drifted"] = [{"feature": d.feature, "name": session.name(d.feature), "psi": r4(d.psi),
                                    "p_holm": p3(d.p_holm)} for d in drifted.head(3).itertuples()]
        out.append(item)
    session.subgroup_cache[column] = {"column": column, "groups": out}
    return session.subgroup_cache[column]


TOOL_FUNCS = {
    "get_feature_detail": get_feature_detail,
    "compare_distribution": compare_distribution,
    "c2st_without_feature": c2st_without_feature,
    "subgroup_drift": subgroup_drift,
}


def execute_tool(session: Session, name: str, args: dict) -> dict:
    """Run one tool call requested by the LLM. Bad names or arguments become {"error": ...}, never exceptions."""
    fn = TOOL_FUNCS.get(name)
    if fn is None:
        return {"error": "unknown tool", "valid_tools": list(TOOL_FUNCS) + ["submit_findings"]}
    try:
        arg = args.get("column") if name == "subgroup_drift" else args.get("feature")
        if not isinstance(arg, str):
            return {"error": "missing or invalid argument", "args": args}
        return fn(session, arg)
    except Exception as exc:  # a tool must never crash the run
        return {"error": f"{type(exc).__name__}: {exc}"}


def tool_key(name: str, args: dict) -> str:
    """Entry of RunState.tools_called, e.g. 'c2st_without_feature:age_years'."""
    arg = args.get("column", args.get("feature", ""))
    return f"{name}:{arg}"


# ---------------------------------------------------------------- LangChain wrappers
class FeatureArg(BaseModel):
    feature: str = Field(description="exact feature name as in the summary, e.g. 'dx_840539006' or 'age_years'")


class SubgroupArg(BaseModel):
    column: Literal["gender", "age_band", "insurance"] = Field(description="column that defines the subgroups")


_DESCRIPTIONS = {
    "get_feature_detail": "Full test result of one feature: rank, test, statistic, p-values, PSI, SMD, "
                          "reference/current summary values and missing rates.",
    "compare_distribution": "Distribution of one feature in R and C: quantiles (numeric), prevalence (binary) "
                            "or category shares (categorical).",
    "c2st_without_feature": "Refit the gradient-boosting classifier two-sample test without one feature; "
                            "returns auc_full, auc_without and auc_drop = auc_full - auc_without.",
    "subgroup_drift": "Run the feature tests separately inside each subgroup of gender, age_band or insurance.",
}


def make_tools(session: Session) -> list[StructuredTool]:
    """The 4 analysis tools as LangChain StructuredTools bound to this session (JSON string results)."""
    def wrap(name):
        def run(**kwargs) -> str:
            return json.dumps(execute_tool(session, name, kwargs))
        return run

    return [StructuredTool.from_function(func=wrap(n), name=n, description=_DESCRIPTIONS[n],
                                         args_schema=SubgroupArg if n == "subgroup_drift" else FeatureArg)
            for n in TOOL_FUNCS]


class SubmitArgs(BaseModel):
    findings: Findings


def make_submit_tool() -> StructuredTool:
    """The final tool: it computes nothing; the graph's validate node takes its argument."""
    return StructuredTool.from_function(
        func=lambda findings: "submitted", name="submit_findings", args_schema=SubmitArgs,
        description="Submit the final findings (verdict, drift_type, drivers, subgroup_notes, summary). "
                    "Call it exactly once, and again only after REVIEW FEEDBACK.")
