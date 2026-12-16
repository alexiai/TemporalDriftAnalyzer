"""Feature-level (univariate) drift statistics, effect sizes and corrections."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from .schema import FeatureSpec

_EPS = 1e-4


# ---------------------------------------------------------------- corrections
def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (false discovery rate control)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for i, idx in enumerate(order):
        rank = m - i
        running = min(running, p[idx] * m / rank)
        adj[idx] = running
    return adj


# ---------------------------------------------------------------- effect sizes
def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population stability index with reference-decile bins and a NaN bin.

    Bins are right-closed, (e_i, e_{i+1}], so a zero-inflated feature keeps zeros
    in their own bin instead of merging them with the positive values.
    """
    r_nan, c_nan = np.isnan(ref), np.isnan(cur)
    r, c = ref[~r_nan], cur[~c_nan]
    if len(r) == 0:
        return 0.0
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)[1:-1]))
    r_counts = np.bincount(np.searchsorted(edges, r, side="left"), minlength=len(edges) + 1)
    c_counts = np.bincount(np.searchsorted(edges, c, side="left"), minlength=len(edges) + 1)
    r_p = np.append(r_counts, r_nan.sum()) / len(ref)
    c_p = np.append(c_counts, c_nan.sum()) / len(cur)
    return _psi(r_p, c_p)


def _psi(r_p: np.ndarray, c_p: np.ndarray) -> float:
    r_p = np.clip(r_p, _EPS, None)
    c_p = np.clip(c_p, _EPS, None)
    keep = (r_p > _EPS) | (c_p > _EPS)
    return float(np.sum((c_p[keep] - r_p[keep]) * np.log(c_p[keep] / r_p[keep])))


def category_proportions(ref: pd.Series, cur: pd.Series) -> tuple[np.ndarray, np.ndarray, list]:
    r = ref.astype(object).where(ref.notna(), "__missing__")
    c = cur.astype(object).where(cur.notna(), "__missing__")
    cats = sorted(set(r) | set(c), key=str)
    r_p = r.value_counts().reindex(cats, fill_value=0).to_numpy() / len(r)
    c_p = c.value_counts().reindex(cats, fill_value=0).to_numpy() / len(c)
    return r_p, c_p, cats


def smd(ref: np.ndarray, cur: np.ndarray) -> float:
    """Standardised mean difference (current minus reference)."""
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 2 or len(cur) < 2:
        return 0.0
    sd = np.sqrt((ref.var(ddof=1) + cur.var(ddof=1)) / 2)
    return 0.0 if sd == 0 else float((cur.mean() - ref.mean()) / sd)


# ---------------------------------------------------------------- tests
def two_proportion_test(k1: int, n1: int, k2: int, n2: int) -> float:
    """Chi-square test of a 2x2 table; Fisher's exact test when counts are small."""
    table = np.array([[k1, n1 - k1], [k2, n2 - k2]])
    if table.sum(axis=0).min() == 0:
        return 1.0
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    if expected.min() < 5:
        return float(stats.fisher_exact(table)[1])
    return float(stats.chi2_contingency(table, correction=False)[1])


def categorical_test(ref: pd.Series, cur: pd.Series) -> tuple[float, float]:
    """Chi-square test of homogeneity; sparse categories are pooled first."""
    r = ref.dropna().astype(str)
    c = cur.dropna().astype(str)
    if len(r) == 0 or len(c) == 0:
        return 0.0, 1.0
    counts = pd.concat([r.value_counts().rename("r"), c.value_counts().rename("c")], axis=1).fillna(0)
    rare = counts.sum(axis=1) < 10
    if rare.any():
        pooled = counts[rare].sum()
        counts = counts[~rare]
        if pooled.sum() > 0:
            counts.loc["__rare__"] = pooled
    if len(counts) < 2:
        return 0.0, 1.0
    table = counts.to_numpy().T
    if table.shape[1] == 2:
        return 0.0, two_proportion_test(int(table[0, 0]), int(table[0].sum()), int(table[1, 0]), int(table[1].sum()))
    chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
    return float(chi2), float(p)


def feature_tests(ref: pd.DataFrame, cur: pd.DataFrame, schema: list[FeatureSpec]) -> pd.DataFrame:
    """Run one value test per feature plus a missingness test where relevant."""
    rows = []
    for spec in schema:
        a, b = ref[spec.name], cur[spec.name]
        row = {"feature": spec.name, "domain": spec.domain, "kind": spec.kind}
        if spec.kind == "numeric":
            x = a.to_numpy(dtype=float)
            y = b.to_numpy(dtype=float)
            xv, yv = x[~np.isnan(x)], y[~np.isnan(y)]
            if len(xv) and len(yv) and not (np.ptp(np.r_[xv, yv]) == 0):
                ks = stats.ks_2samp(xv, yv, method="exact" if len(xv) * len(yv) < 10_000 else "asymp")
                row.update(test="KS", statistic=float(ks.statistic), p_value=float(ks.pvalue))
                scale = np.std(np.r_[xv, yv]) or 1.0
                row["wasserstein_std"] = float(stats.wasserstein_distance(xv, yv) / scale)
            else:
                row.update(test="KS", statistic=0.0, p_value=1.0, wasserstein_std=0.0)
            row["psi"] = psi_numeric(x, y)
            row["smd"] = smd(x, y)
            row["ref_summary"] = float(np.nanmean(x)) if len(xv) else np.nan
            row["cur_summary"] = float(np.nanmean(y)) if len(yv) else np.nan
            row["summary_kind"] = "mean"
        elif spec.kind == "binary":
            xa, ya = a.dropna().astype(int), b.dropna().astype(int)
            p = two_proportion_test(int(xa.sum()), len(xa), int(ya.sum()), len(ya))
            row.update(test="chi2/Fisher", statistic=float(ya.mean() - xa.mean()) if len(xa) and len(ya) else 0.0, p_value=p)
            r_p, c_p, _ = category_proportions(a, b)
            row["psi"] = _psi(r_p, c_p)
            row["smd"] = smd(a.to_numpy(dtype=float), b.to_numpy(dtype=float))
            row["ref_summary"] = float(xa.mean()) if len(xa) else np.nan
            row["cur_summary"] = float(ya.mean()) if len(ya) else np.nan
            row["summary_kind"] = "prevalence"
        else:
            stat, p = categorical_test(a, b)
            row.update(test="chi2", statistic=stat, p_value=p)
            r_p, c_p, cats = category_proportions(a, b)
            row["psi"] = _psi(r_p, c_p)
            row["js_distance"] = float(jensenshannon(np.clip(r_p, _EPS, None), np.clip(c_p, _EPS, None), base=2))
            diff = c_p - r_p
            j = int(np.argmax(np.abs(diff)))
            row["smd"] = np.nan
            row["ref_summary"] = float(r_p[j])
            row["cur_summary"] = float(c_p[j])
            row["summary_kind"] = f"share of '{cats[j]}'"
        row["missing_ref"] = float(a.isna().mean())
        row["missing_cur"] = float(b.isna().mean())
        rows.append(row)

        if row["missing_ref"] > 0 or row["missing_cur"] > 0:
            p_miss = two_proportion_test(int(a.isna().sum()), len(a), int(b.isna().sum()), len(b))
            rows.append({"feature": spec.name, "domain": spec.domain, "kind": spec.kind, "test": "missingness",
                         "statistic": row["missing_cur"] - row["missing_ref"], "p_value": p_miss,
                         "missing_ref": row["missing_ref"], "missing_cur": row["missing_cur"]})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_value.to_numpy())
    out["p_bh"] = benjamini_hochberg(out.p_value.to_numpy())
    return out


def feature_level(tests: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Collapse value + missingness tests to one row per feature."""
    value = tests[tests.test != "missingness"].set_index("feature")
    agg = tests.groupby("feature").agg(p_min=("p_value", "min"), p_holm=("p_holm", "min"), p_bh=("p_bh", "min"))
    out = value.drop(columns=["p_holm", "p_bh"]).join(agg)
    miss = tests[tests.test == "missingness"].set_index("feature").p_holm
    out["missingness_drift"] = out.index.map(lambda f: bool(miss.get(f, 1.0) < alpha))
    out["drift_holm"] = out.p_holm < alpha
    out["drift_bh"] = out.p_bh < alpha
    out["psi_band"] = pd.cut(out.psi, [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "moderate", "major"])
    return out.reset_index()
