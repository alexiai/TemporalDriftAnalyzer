"""Controlled shift injection with known ground truth.

Every injector changes only the columns it reports as drifted, so the
returned set of feature names is an exact ground truth for feature-level
precision / recall. The dependency injector is the exception by design: it
keeps every marginal distribution and only breaks the relation between one
feature and the rest of the record.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schema import FeatureSpec

# magnitude for levels 1..4 of each shift type
LEVELS: dict[str, list[float]] = {
    "prevalence": [0.01, 0.02, 0.05, 0.10],       # absolute increase in prevalence of a code
    "count_increase": [0.10, 0.25, 0.50, 1.00],   # relative increase in the mean of a count
    "scale": [0.05, 0.10, 0.20, 0.40],            # multiplicative inflation of a continuous value
    "category_mix": [0.02, 0.05, 0.10, 0.20],     # share of records moved to another category
    "missingness": [0.01, 0.02, 0.05, 0.10],      # share of values deleted
    "dependency": [0.10, 0.25, 0.50, 1.00],       # share of rows whose age is shuffled
}
DESCRIPTIONS = {
    "prevalence": "+{m:.0%} absolute prevalence of a diagnosis/medication code",
    "count_increase": "+{m:.0%} mean of a utilisation count (extra Poisson events)",
    "scale": "x(1+{m:.0%}) for a continuous LOS/cost/visit-duration value",
    "category_mix": "{m:.0%} of records moved to another demographic/insurance category",
    "missingness": "{m:.0%} of a feature's values set to missing",
    "dependency": "age shuffled for {m:.0%} of records (marginals unchanged)",
}
CONTINUOUS = ("inpatient_days", "max_stay_hours", "mean_visit_minutes", "total_claim_cost")


def is_count(spec: FeatureSpec, ref: pd.DataFrame) -> bool:
    """A count = numeric integer column whose name starts with n_ (encounters, conditions, ...)."""
    return spec.kind == "numeric" and spec.name.startswith("n_") and pd.api.types.is_integer_dtype(ref[spec.name])


def eligible(schema: list[FeatureSpec], ref: pd.DataFrame, shift: str) -> list[str]:
    if shift == "prevalence":
        return [s.name for s in schema if s.kind == "binary" and ref[s.name].mean() < 0.85]
    if shift == "count_increase":
        return [s.name for s in schema if is_count(s, ref) and ref[s.name].mean() >= 0.05]
    if shift == "scale":
        return [s.name for s in schema if s.name in CONTINUOUS]
    if shift == "category_mix":
        return [s.name for s in schema if s.kind == "categorical"]
    if shift == "missingness":
        return [s.name for s in schema if ref[s.name].isna().mean() < 0.05]
    if shift == "dependency":
        return ["age_years"]
    raise ValueError(shift)


def apply_shift(cur: pd.DataFrame, feature: str, shift: str, magnitude: float, rng: np.random.Generator) -> pd.DataFrame:
    out = cur.copy()
    x = out[feature]
    n = len(out)
    if shift == "prevalence":
        zeros = np.flatnonzero(x.to_numpy() == 0)
        k = min(len(zeros), int(round(magnitude * n)))
        idx = rng.choice(zeros, k, replace=False)
        out.iloc[idx, out.columns.get_loc(feature)] = 1
    elif shift == "count_increase":
        lam = magnitude * max(float(x.mean()), 1e-9)
        out[feature] = x + rng.poisson(lam, n)
    elif shift == "scale":
        out[feature] = x * (1.0 + magnitude)
    elif shift == "category_mix":
        cats = x.dropna().unique()
        k = int(round(magnitude * n))
        idx = rng.choice(n, k, replace=False)
        target = rng.choice(cats)
        # move the chosen records to one target category (e.g. a payer-mix change)
        col = out.columns.get_loc(feature)
        out.iloc[idx, col] = target
    elif shift == "missingness":
        k = int(round(magnitude * n))
        idx = rng.choice(n, k, replace=False)
        col = out.columns.get_loc(feature)
        if pd.api.types.is_numeric_dtype(out[feature]):
            out[feature] = out[feature].astype(float)
        else:
            out[feature] = out[feature].astype(object)
        out.iloc[idx, col] = np.nan
    elif shift == "dependency":
        k = int(round(magnitude * n))
        idx = rng.choice(n, k, replace=False)
        col = out.columns.get_loc(feature)
        vals = out.iloc[idx, col].to_numpy().copy()
        out.iloc[idx, col] = rng.permutation(vals)
    else:
        raise ValueError(shift)
    return out


@dataclass
class Scenario:
    shift: str            # one of LEVELS, "mixed" or "none"
    level: int            # 1..4 (0 for "none")
    n_features: int = 2


def inject(cur: pd.DataFrame, ref: pd.DataFrame, schema: list[FeatureSpec], scenario: Scenario,
           rng: np.random.Generator) -> tuple[pd.DataFrame, set[str], list[dict]]:
    """Return the shifted batch, the set of drifted features and an audit log."""
    if scenario.shift == "none":
        return cur.copy(), set(), []
    log: list[dict] = []
    truth: set[str] = set()
    out = cur
    if scenario.shift == "mixed":
        types = [t for t in LEVELS if t != "dependency"]
        plan = list(rng.choice(types, scenario.n_features, replace=False))
    else:
        plan = [scenario.shift] * (1 if scenario.shift == "dependency" else scenario.n_features)
    for shift in plan:
        candidates = [f for f in eligible(schema, ref, shift) if f not in truth]
        feature = str(rng.choice(candidates))
        magnitude = LEVELS[shift][scenario.level - 1]
        out = apply_shift(out, feature, shift, magnitude, rng)
        truth.add(feature)
        log.append({"feature": feature, "shift": shift, "magnitude": magnitude})
    return out, truth, log
