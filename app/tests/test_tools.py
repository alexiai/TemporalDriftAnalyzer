"""The core analysis summary and the analysis-agent tools."""
from __future__ import annotations

import pytest

from drift_analyzer.agents.tools import c2st_without_feature, compare_distribution, get_feature_detail, subgroup_drift

TOP_RANKED_KEYS = {"rank", "feature", "name", "domain", "kind", "drift_holm", "p_holm", "psi", "summary_kind",
                   "ref_value", "cur_value", "importance"}


def test_core_summary_keys(s03_session):
    _, summary, _ = s03_session
    assert {"n_ref", "n_cur", "n_features", "alpha", "n_drifted_holm", "n_drifted_bh", "c2st", "top_ranked",
            "top_importance", "schema_issues"} <= set(summary)
    assert set(summary["c2st"]) == {"logreg", "tree", "hgb"}
    for m in summary["c2st"].values():
        assert set(m) == {"auc", "p_value"}
    assert len(summary["top_ranked"]) == 10
    for row in summary["top_ranked"]:
        assert TOP_RANKED_KEYS <= set(row)
    assert [r["rank"] for r in summary["top_ranked"]] == list(range(1, 11))
    assert len(summary["top_importance"]) == 5
    for row in summary["top_importance"]:
        assert set(row) == {"feature", "name", "importance"}
    assert set(summary["schema_issues"]) == {"only_in_reference", "only_in_current", "type_mismatch"}
    assert summary["n_ref"] == 1000 and summary["n_cur"] == 1000 and summary["n_features"] == 63


def test_unknown_feature(s03_session):
    session, summary, _ = s03_session
    out = get_feature_detail(session, "nu_exista")
    assert isinstance(out, dict)
    assert out["error"] == "unknown feature"
    assert out["valid_features"] == [r["feature"] for r in summary["top_ranked"]]


def test_compare_distribution_binary(s03_session):
    session, _, truth = s03_session
    feats = session.report.features.set_index("feature")
    feature = sorted(truth)[0]                     # an injected dx_/rx_ code
    assert feats.loc[feature, "kind"] == "binary"
    out = compare_distribution(session, feature)
    assert out["ref_prevalence"] == round(float(feats.loc[feature, "ref_summary"]), 4)
    assert out["cur_prevalence"] == round(float(feats.loc[feature, "cur_summary"]), 4)


def test_c2st_without_feature_cache(s03_session):
    session, summary, _ = s03_session
    feature = summary["top_importance"][0]["feature"]
    out = c2st_without_feature(session, feature)
    assert feature in session.c2st_cache
    assert session.c2st_cache[feature] == out
    assert out["auc_full"] == round(session.report.classifiers["hgb"].auc, 4)
    assert out["auc_drop"] == pytest.approx(out["auc_full"] - out["auc_without"], abs=1e-9)


def test_subgroup_age_band(s03_session):
    session, _, _ = s03_session
    out = subgroup_drift(session, "age_band")
    groups = out["groups"]
    assert [g["group"] for g in groups] == ["0-17", "18-44", "45-64", "65+"]
    assert sum(g["n_ref"] for g in groups) == len(session.ref)
    assert sum(g["n_cur"] for g in groups) == len(session.cur)
    for g in groups:
        assert g["insufficient"] == (g["n_ref"] < 200 or g["n_cur"] < 200)
        if g["insufficient"]:
            assert g["n_drifted_holm"] is None and g["top_drifted"] == []
        else:
            assert isinstance(g["n_drifted_holm"], int)
            assert len(g["top_drifted"]) <= 3


def test_subgroup_gender(s03_session):
    session, _, _ = s03_session
    out = subgroup_drift(session, "gender")
    assert "error" not in out
    assert [g["group"] for g in out["groups"]] == ["F", "M"]
    assert sum(g["n_ref"] for g in out["groups"]) == len(session.ref)
