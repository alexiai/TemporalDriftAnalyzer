"""The run session (both batches, schema, core analysis) and the deterministic core analysis."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..analyzer import DriftReport, analyze
from ..schema import FeatureSpec

# readable names of the non-code features (same text as NICE in scripts/run_natural.py)
NICE = {
    "age_years": "Age (years)", "n_encounters": "Encounters", "n_ambulatory": "Ambulatory visits",
    "n_wellness": "Wellness visits", "n_outpatient": "Outpatient visits", "n_emergency": "Emergency visits",
    "n_urgentcare": "Urgent-care visits", "n_inpatient": "Inpatient admissions", "n_procedures": "Procedures",
    "n_immunizations": "Immunizations", "inpatient_days": "Inpatient days", "max_stay_hours": "Longest stay (h)",
    "mean_visit_minutes": "Mean visit duration (min)", "total_claim_cost": "Total claim cost",
    "payer_coverage_ratio": "Payer coverage ratio", "insurance": "Insurance type",
    "n_active_conditions": "Active conditions", "n_new_conditions": "New diagnoses",
    "n_active_medications": "Active medications", "n_new_medications": "New prescriptions",
    "gender": "Gender", "race": "Race", "ethnicity": "Ethnicity",
}
MODELS = ("logreg", "tree", "hgb")


def load_descriptions(vocabulary: str | Path | None) -> dict[str, str]:
    """feature -> readable name, from a vocabulary.json (dx_/rx_ codes) plus NICE."""
    d: dict[str, str] = {}
    if vocabulary is not None:
        v = json.loads(Path(vocabulary).read_text())
        d.update({f"dx_{k}": val for k, val in v.get("conditions", {}).items()})
        d.update({f"rx_{k}": val for k, val in v.get("medications", {}).items()})
    d.update(NICE)
    return d


# ---------------------------------------------------------------- rounding: values 4 decimals, p-values 3 digits
def r4(x) -> float | None:
    """Values: 4 decimals. NaN/None -> None (valid JSON)."""
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else round(x, 4)


def p3(p) -> float | None:
    """p-values: 3 significant digits."""
    if p is None:
        return None
    p = float(p)
    return None if math.isnan(p) else float(f"{p:.3g}")


@dataclass
class Session:
    ref: pd.DataFrame                 # batch R (index = patient_id)
    cur: pd.DataFrame                 # batch C
    schema: list[FeatureSpec]         # infer_schema(ref)
    descriptions: dict[str, str]      # feature -> readable name
    seed: int = 7
    alpha: float = 0.05
    report: DriftReport | None = None
    c2st_cache: dict[str, dict] = field(default_factory=dict)
    subgroup_cache: dict[str, dict] = field(default_factory=dict)   # column -> subgroup_drift result (for V9)

    def name(self, feature: str) -> str:
        return self.descriptions.get(feature, feature)

    @property
    def features(self) -> pd.DataFrame:
        """session.report.features indexed by feature (ranking order kept)."""
        return self.report.features.set_index("feature")


def ranked_row(session: Session, row: pd.Series) -> dict:
    """The fields of one top_ranked entry of the core summary, rounded."""
    imp = row.get("importance_mean", np.nan)
    return {
        "rank": int(row["rank"]), "feature": row["feature"], "name": session.name(row["feature"]),
        "domain": row["domain"], "kind": row["kind"], "drift_holm": bool(row["drift_holm"]),
        "p_holm": p3(row["p_holm"]), "psi": r4(row["psi"]), "summary_kind": row["summary_kind"],
        "ref_value": r4(row["ref_summary"]), "cur_value": r4(row["cur_summary"]), "importance": r4(imp),
    }


def run_core_analysis(session: Session) -> dict:
    """Deterministic core analysis (not an LLM tool). Stores the report in the session and returns
    the summary that is the analysis agent's first message."""
    rep = analyze(session.ref, session.cur, session.schema, alpha=session.alpha, models=MODELS,
                  importance_model="hgb", seed=session.seed, descriptions=session.descriptions)
    session.report = rep
    f = rep.features.sort_values("rank")
    imp = f.dropna(subset=["importance_mean"]).sort_values("importance_mean", ascending=False, kind="stable")
    sc = rep.schema_summary
    return {
        "n_ref": len(session.ref), "n_cur": len(session.cur), "n_features": len(f), "alpha": session.alpha,
        "n_drifted_holm": int(f.drift_holm.sum()), "n_drifted_bh": int(f.drift_bh.sum()),
        "c2st": {m: {"auc": r4(r.auc), "p_value": (r.p_value if p3(r.p_value) == session.alpha else p3(r.p_value))} for m, r in rep.classifiers.items()},
        "top_ranked": [ranked_row(session, r) for _, r in f.head(10).iterrows()],
        "top_importance": [{"feature": r.feature, "name": session.name(r.feature), "importance": r4(r.importance_mean)}
                           for r in imp.head(5).itertuples()],
        "schema_issues": {k: list(sc[k]) for k in ("only_in_reference", "only_in_current", "type_mismatch")},
    }
