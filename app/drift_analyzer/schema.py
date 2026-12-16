"""Feature typing, domain assignment and schema/quality checks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DOMAINS = ["demographics", "utilization", "length_of_stay", "cost", "diagnoses", "medications"]

_EXPLICIT_DOMAIN = {
    "admission_type": "utilization", "drug_names": "medications", "prescription_rows": "medications",
    "age_years": "demographics", "gender": "demographics", "race": "demographics", "ethnicity": "demographics",
    "inpatient_days": "length_of_stay", "max_stay_hours": "length_of_stay", "mean_visit_minutes": "length_of_stay",
    "total_claim_cost": "cost", "payer_coverage_ratio": "cost", "insurance": "cost",
    "n_active_conditions": "diagnoses", "n_new_conditions": "diagnoses",
    "n_active_medications": "medications", "n_new_medications": "medications",
}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str      # "numeric" | "binary" | "categorical"
    domain: str


def domain_of(feature: str) -> str:
    if feature in _EXPLICIT_DOMAIN:
        return _EXPLICIT_DOMAIN[feature]
    if feature.startswith("dx_"):
        return "diagnoses"
    if feature.startswith("rx_"):
        return "medications"
    if feature.startswith("n_"):
        return "utilization"
    return "other"


def infer_schema(df: pd.DataFrame, exclude: tuple[str, ...] = ()) -> list[FeatureSpec]:
    specs = []
    for col in df.columns:
        if col in exclude:
            continue
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            kind = "categorical"
        else:
            vals = pd.unique(s.dropna())
            kind = "binary" if len(vals) <= 2 and set(np.asarray(vals, dtype=float)) <= {0.0, 1.0} and (col.startswith(("dx_", "rx_"))) else "numeric"
        specs.append(FeatureSpec(col, kind, domain_of(col)))
    return specs


def schema_check(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    """Column, type and basic quality comparison between the two batches."""
    ref_cols, cur_cols = set(ref.columns), set(cur.columns)
    common = sorted(ref_cols & cur_cols)
    type_mismatch = [c for c in common
                     if pd.api.types.is_numeric_dtype(ref[c]) != pd.api.types.is_numeric_dtype(cur[c])]
    quality = []
    for c in common:
        quality.append({
            "feature": c,
            "missing_ref": float(ref[c].isna().mean()),
            "missing_cur": float(cur[c].isna().mean()),
            "n_unique_ref": int(ref[c].nunique()),
            "n_unique_cur": int(cur[c].nunique()),
        })
    return {
        "n_ref": len(ref), "n_cur": len(cur),
        "only_in_reference": sorted(ref_cols - cur_cols),
        "only_in_current": sorted(cur_cols - ref_cols),
        "type_mismatch": type_mismatch,
        "duplicate_index_ref": int(ref.index.duplicated().sum()),
        "duplicate_index_cur": int(cur.index.duplicated().sum()),
        "quality": pd.DataFrame(quality),
    }
