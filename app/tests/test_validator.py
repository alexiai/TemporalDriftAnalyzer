"""Deterministic validator V1–V11 and the V0 baseline."""
from __future__ import annotations

import warnings

import pytest

from drift_analyzer.agents.schemas import Claim, Driver, Findings
from drift_analyzer.agents.validator import baseline_findings, validate

SUBGROUPS = ["subgroup_drift:age_band", "subgroup_drift:gender"]


def codes(issues) -> set[str]:
    return {i.code for i in issues}


@pytest.fixture()
def base(s03_session) -> tuple:
    session, _, _ = s03_session
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = baseline_findings(session)
    return session, f


def check(findings, session, tools_called=SUBGROUPS):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return validate(findings, session, tools_called=tools_called)


def test_baseline_is_clean(base):
    session, f = base
    assert isinstance(f, Findings)
    assert f.verdict == "drift" and f.drift_type == "marginal" and len(f.drivers) == 2
    assert check(f, session) == []


def test_wrong_value(base):
    session, f = base
    bad = f.model_copy(deep=True)
    bad.drivers[0].claim.cur_value += 0.01
    assert "V7" in codes(check(bad, session))


def test_unsupported_driver(base):
    session, f = base
    feats = session.report.features.sort_values("rank")
    row = feats[~feats.drift_holm].iloc[0]
    bad = f.model_copy(deep=True)
    bad.drivers.append(Driver(
        rank=len(bad.drivers) + 1, feature=row.feature, domain=row.domain, evidence="univariate",
        claim=Claim(feature=row.feature, statistic="mean" if row.kind == "numeric" else "prevalence",
                    ref_value=row.ref_summary, cur_value=row.cur_summary, psi=row.psi, p_holm=row.p_holm),
        explanation="This feature changed."))
    assert {"V5", "V6"} <= codes(check(bad, session))


def test_unsupported_number(base):
    session, f = base
    bad = f.model_copy(deep=True)
    bad.summary += " 42.7%"
    assert "V9" in codes(check(bad, session))


def test_verdict_flip(base):
    session, f = base
    bad = f.model_copy(deep=True)
    bad.verdict = "no_drift"
    assert "V2" in codes(check(bad, session))


def test_too_long(base):
    session, f = base
    bad = f.model_copy(deep=True)
    bad.drivers[0].explanation = " ".join(["word"] * 41)
    assert "V10" in codes(check(bad, session))


def test_subgroup_skipped(base):
    session, f = base
    assert f.verdict == "drift"
    assert "V11" in codes(check(f, session, tools_called=[]))


def test_schema_invalid(base):
    session, f = base
    raw = f.model_dump()
    del raw["verdict"]
    assert codes(check(raw, session)) == {"V1"}
