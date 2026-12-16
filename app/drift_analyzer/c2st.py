"""Classifier two-sample tests (C2ST): the ML models of the drift analyzer.

A domain classifier learns to tell reference records (label 0) from current
records (label 1). It is fitted on one half of the pooled data and scored on
the other half. Under H0 (same distribution) the held-out scores of the two
groups are exchangeable, so a one-sided Mann-Whitney U test on those scores is
an exact-level test that needs no refitting; the test AUC is the effect size.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .schema import FeatureSpec

MODELS = ("logreg", "tree", "hgb")


def _onehot_preprocessor(schema: list[FeatureSpec]) -> ColumnTransformer:
    num = [s.name for s in schema if s.kind != "categorical"]
    cat = [s.name for s in schema if s.kind == "categorical"]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="__missing__")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ], sparse_threshold=0.0)


def make_model(name: str, schema: list[FeatureSpec], seed: int = 0):
    if name == "logreg":
        return Pipeline([("prep", _onehot_preprocessor(schema)),
                         ("clf", LogisticRegression(C=0.5, max_iter=3000))])
    if name == "tree":
        return Pipeline([("prep", _onehot_preprocessor(schema)),
                         ("clf", DecisionTreeClassifier(max_depth=4, min_samples_leaf=25, random_state=seed))])
    if name == "hgb":
        # categorical columns are passed as pandas 'category' dtype; NaN handled natively
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
                                              min_samples_leaf=20, l2_regularization=1.0,
                                              categorical_features="from_dtype", random_state=seed)
    raise ValueError(name)


def _prepare(ref: pd.DataFrame, cur: pd.DataFrame, schema: list[FeatureSpec]) -> tuple[pd.DataFrame, np.ndarray]:
    cols = [s.name for s in schema]
    X = pd.concat([ref[cols], cur[cols]], ignore_index=True)
    for s in schema:
        if s.kind == "categorical":
            X[s.name] = X[s.name].astype("category")
        else:
            X[s.name] = X[s.name].astype(float)
    y = np.r_[np.zeros(len(ref), dtype=int), np.ones(len(cur), dtype=int)]
    return X, y


@dataclass
class C2STResult:
    model: str
    auc: float
    p_value: float
    accuracy: float
    p_value_accuracy: float
    n_test: int
    seconds: float
    importance: pd.DataFrame | None = field(default=None, repr=False)


def c2st(ref: pd.DataFrame, cur: pd.DataFrame, schema: list[FeatureSpec], model: str = "hgb",
         seed: int = 0, test_size: float = 0.5, importance: bool = False, n_repeats: int = 3) -> C2STResult:
    t0 = time.perf_counter()
    X, y = _prepare(ref, cur, schema)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    est = make_model(model, schema, seed)
    if model != "hgb":
        X_tr_m, X_te_m = X_tr.copy(), X_te.copy()
        for s in schema:
            if s.kind == "categorical":
                X_tr_m[s.name] = X_tr_m[s.name].astype(object)
                X_te_m[s.name] = X_te_m[s.name].astype(object)
    else:
        X_tr_m, X_te_m = X_tr, X_te
    est.fit(X_tr_m, y_tr)
    score = est.predict_proba(X_te_m)[:, 1]
    auc = roc_auc_score(y_te, score)
    # exact-level test on held-out scores: are current records scored higher?
    p = stats.mannwhitneyu(score[y_te == 1], score[y_te == 0], alternative="greater").pvalue
    # Lopez-Paz & Oquab accuracy test: Binomial(n_test, 1/2) under H0 (balanced batches)
    correct = int(((score > 0.5).astype(int) == y_te).sum())
    acc = correct / len(y_te)
    p_acc = stats.binomtest(correct, len(y_te), 0.5, alternative="greater").pvalue
    imp = None
    if importance:
        r = permutation_importance(est, X_te_m, y_te, scoring="roc_auc", n_repeats=n_repeats, random_state=seed)
        imp = pd.DataFrame({"feature": [s.name for s in schema], "importance_mean": r.importances_mean,
                            "importance_std": r.importances_std}).sort_values("importance_mean", ascending=False)
    return C2STResult(model, float(auc), float(p), float(acc), float(p_acc), len(y_te),
                      time.perf_counter() - t0, imp)


def flag_by_importance(imp: pd.DataFrame, min_drop: float = 0.005) -> set[str]:
    """Features whose permutation clearly lowers held-out AUC."""
    ok = (imp.importance_mean >= min_drop) & (imp.importance_mean - 2 * imp.importance_std > 0)
    return set(imp.loc[ok, "feature"])
