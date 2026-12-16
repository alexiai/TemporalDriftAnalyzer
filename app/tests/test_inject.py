"""E1: the injector changes exactly the features it reports (exact ground truth)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_analyzer.inject import LEVELS, Scenario, inject  # noqa: E402
from drift_analyzer.schema import infer_schema  # noqa: E402

POOL = Path(__file__).resolve().parents[1] / "data/processed/synthea_covid10k/pool_W1_own_vocabulary.csv"


@pytest.fixture(scope="module")
def pool() -> pd.DataFrame:
    if not POOL.exists():
        pytest.skip("run scripts/build_profiles.py first")
    return pd.read_csv(POOL, index_col=0)


@pytest.mark.parametrize("shift", [s for s in LEVELS if s != "dependency"] + ["mixed"])
def test_only_reported_features_change(pool, shift):
    rng = np.random.default_rng(0)
    ref, cur = pool.iloc[:1000], pool.iloc[1000:2000]
    schema = infer_schema(ref)
    n = 3 if shift == "mixed" else 2
    shifted, truth, log = inject(cur, ref, schema, Scenario(shift, 4, n), rng)
    changed = {c for c in cur.columns if not cur[c].equals(shifted[c])}
    assert changed == truth
    assert len(truth) == n and len(log) == n


def test_dependency_keeps_marginal(pool):
    rng = np.random.default_rng(0)
    ref, cur = pool.iloc[:1000], pool.iloc[1000:2000]
    shifted, truth, _ = inject(cur, ref, infer_schema(ref), Scenario("dependency", 4), rng)
    assert truth == {"age_years"}
    assert sorted(shifted.age_years) == sorted(cur.age_years)


def test_none_changes_nothing(pool):
    ref, cur = pool.iloc[:1000], pool.iloc[1000:2000]
    shifted, truth, _ = inject(cur, ref, infer_schema(ref), Scenario("none", 0), np.random.default_rng(0))
    assert truth == set() and shifted.equals(cur)
