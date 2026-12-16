"""End-to-end drift analysis of a reference batch against a current batch."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .c2st import C2STResult, c2st, flag_by_importance
from .schema import FeatureSpec, infer_schema, schema_check
from .univariate import feature_level, feature_tests


@dataclass
class DriftReport:
    schema_summary: dict
    tests: pd.DataFrame                 # one row per test (value + missingness)
    features: pd.DataFrame              # one row per feature, with ranking
    classifiers: dict[str, C2STResult]
    timings: dict[str, float]
    alpha: float
    descriptions: dict[str, str] = field(default_factory=dict)

    @property
    def univariate_alarm(self) -> bool:
        return bool(self.features.drift_holm.any())

    def batch_verdict(self) -> dict[str, bool]:
        v = {"univariate_holm": self.univariate_alarm}
        for name, r in self.classifiers.items():
            v[f"c2st_{name}"] = r.p_value < self.alpha
        return v

    def top_drivers(self, k: int = 10) -> pd.DataFrame:
        return self.features.sort_values("rank").head(k)

    def explain(self, feature: str) -> str:
        """One-line 'what changed' sentence for a feature."""
        r = self.features.set_index("feature").loc[feature]
        name = self.descriptions.get(feature, feature)
        if r.kind == "numeric":
            change = f"mean {r.ref_summary:.3g} -> {r.cur_summary:.3g}"
            if np.isfinite(r.ref_summary) and r.ref_summary != 0:
                change += f" ({(r.cur_summary / r.ref_summary - 1):+.0%})"
            effect = f"KS D={r.statistic:.2f}, SMD={r.smd:+.2f}"
        elif r.kind == "binary":
            change = f"prevalence {r.ref_summary:.1%} -> {r.cur_summary:.1%}"
            effect = f"SMD={r.smd:+.2f}"
        else:
            change = f"{r.summary_kind} {r.ref_summary:.1%} -> {r.cur_summary:.1%}"
            effect = f"JS={r.get('js_distance', np.nan):.2f}"
        miss = ""
        if r.missingness_drift:
            miss = f"; missing values {r.missing_ref:.1%} -> {r.missing_cur:.1%}"
        p = r.p_holm
        ptxt = "p_Holm<0.001" if p < 1e-3 else f"p_Holm={p:.3f}"
        return f"{name} [{r.domain}]: {change}{miss}; {effect}, PSI={r.psi:.2f}, {ptxt}"


def _rank(features: pd.DataFrame, importance: pd.DataFrame | None) -> pd.DataFrame:
    f = features.copy()
    f["neglog10_p"] = -np.log10(np.clip(f.p_min, 1e-300, 1))
    if importance is not None:
        f = f.merge(importance[["feature", "importance_mean", "importance_std"]], on="feature", how="left")
    # significant features first, then by PSI (effect size), then by evidence
    f = f.sort_values(["drift_holm", "psi", "neglog10_p"], ascending=[False, False, False]).reset_index(drop=True)
    f["rank"] = np.arange(1, len(f) + 1)
    return f


def analyze(ref: pd.DataFrame, cur: pd.DataFrame, schema: list[FeatureSpec] | None = None, alpha: float = 0.05,
            models: tuple[str, ...] = ("logreg", "tree", "hgb"), importance_model: str | None = "hgb",
            seed: int = 0, descriptions: dict[str, str] | None = None) -> DriftReport:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    if schema is None:
        schema = infer_schema(ref)
    sc = schema_check(ref, cur)
    common = [s for s in schema if s.name in ref.columns and s.name in cur.columns]
    timings["schema"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    tests = feature_tests(ref, cur, common)
    feats = feature_level(tests, alpha)
    timings["univariate"] = time.perf_counter() - t1

    classifiers: dict[str, C2STResult] = {}
    importance = None
    for m in models:
        r = c2st(ref, cur, common, model=m, seed=seed, importance=(m == importance_model))
        classifiers[m] = r
        timings[f"c2st_{m}"] = r.seconds
        if r.importance is not None:
            importance = r.importance
            flagged = flag_by_importance(r.importance) if r.p_value < alpha else set()
            feats["flag_importance"] = feats.feature.isin(flagged)
    feats = _rank(feats, importance)
    timings["total"] = time.perf_counter() - t0
    return DriftReport(sc, tests, feats, classifiers, timings, alpha, descriptions or {})
