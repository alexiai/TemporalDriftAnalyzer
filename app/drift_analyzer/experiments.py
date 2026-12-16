"""One controlled run: sample two batches, inject a known shift, score every method."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .c2st import c2st, flag_by_importance
from .inject import Scenario, inject
from .schema import FeatureSpec
from .univariate import feature_level, feature_tests

BATCH_METHODS = ["univariate_holm", "c2st_logreg", "c2st_tree", "c2st_hgb"]
FEATURE_METHODS = ["univariate_holm", "univariate_bh", "psi_0.1", "c2st_hgb_importance"]
RANKERS = ["p_value", "psi", "c2st_importance"]


def run_one(pool: pd.DataFrame, schema: list[FeatureSpec], scenario: Scenario, seed: int, n: int = 1000,
            alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), 2 * n, replace=False)
    ref = pool.iloc[idx[:n]]
    cur = pool.iloc[idx[n:]]
    cur, truth, log = inject(cur, ref, schema, scenario, rng)

    row = {"shift": scenario.shift, "level": scenario.level, "seed": seed, "n": n,
           "truth": "|".join(sorted(truth)), "n_truth": len(truth),
           "injected": ";".join(f"{d['feature']}:{d['shift']}:{d['magnitude']}" for d in log)}

    t0 = time.perf_counter()
    tests = feature_tests(ref, cur, schema)
    feats = feature_level(tests, alpha)
    row["sec_univariate"] = time.perf_counter() - t0
    row["alarm_univariate_holm"] = bool(feats.drift_holm.any())
    row["p_univariate_holm"] = float(feats.p_holm.min())

    importance = None
    for m in ("logreg", "tree", "hgb"):
        r = c2st(ref, cur, schema, model=m, seed=seed, importance=(m == "hgb"))
        row[f"alarm_c2st_{m}"] = r.p_value < alpha
        row[f"p_c2st_{m}"] = r.p_value
        row[f"auc_c2st_{m}"] = r.auc
        row[f"sec_c2st_{m}"] = r.seconds
        if m == "hgb":
            importance = r.importance
            hgb_sig = r.p_value < alpha

    flags = {
        "univariate_holm": set(feats.feature[feats.drift_holm]),
        "univariate_bh": set(feats.feature[feats.drift_bh]),
        "psi_0.1": set(feats.feature[feats.psi > 0.1]),
        "c2st_hgb_importance": flag_by_importance(importance) if hgb_sig else set(),
    }
    for name, f in flags.items():
        row[f"tp_{name}"] = len(f & truth)
        row[f"flagged_{name}"] = len(f)

    f = feats.copy()
    f["neglog10_p"] = -np.log10(np.clip(f.p_min, 1e-300, 1))
    f = f.merge(importance[["feature", "importance_mean"]], on="feature", how="left")
    orders = {
        "p_value": f.sort_values(["neglog10_p", "psi"], ascending=False).feature.tolist(),
        "psi": f.sort_values(["psi", "neglog10_p"], ascending=False).feature.tolist(),
        "c2st_importance": f.sort_values("importance_mean", ascending=False).feature.tolist(),
    }
    k = max(len(truth), 1)
    for name, order in orders.items():
        row[f"recall_at_k_{name}"] = len(set(order[:k]) & truth) / k if truth else np.nan
        row[f"recall_at_5_{name}"] = len(set(order[:5]) & truth) / k if truth else np.nan
    return row
