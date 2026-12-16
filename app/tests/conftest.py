"""Shared fixtures: E1 scenarios built exactly as in the agent evaluation (offline, no API key)."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from drift_analyzer.inject import Scenario, inject  # noqa: E402
from drift_analyzer.schema import infer_schema  # noqa: E402

PROC = APP / "data/processed/synthea_covid10k"
POOL = PROC / "pool_W1_own_vocabulary.csv"
POOL_VOCAB = PROC / "pool_vocabulary.json"


@pytest.fixture(scope="session")
def pool() -> pd.DataFrame:
    if not POOL.exists():
        pytest.skip("run scripts/build_profiles.py first")
    return pd.read_csv(POOL, index_col=0)


def build_scenario(pool: pd.DataFrame, shift: str, level: int, n_features: int, seed: int):
    """Sample R and C from the pool and inject the shift, exactly as experiments.run_one does."""
    schema = infer_schema(pool)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), 2000, replace=False)
    ref, cur = pool.iloc[idx[:1000]], pool.iloc[idx[1000:]]
    cur, truth, log = inject(cur, ref, schema, Scenario(shift, level, n_features), rng)
    return ref, cur, truth


@pytest.fixture(scope="session")
def s03_batches(pool):
    """S03: prevalence, level 3, 2 features, seed 50003."""
    return build_scenario(pool, "prevalence", 3, 2, 50003)


@pytest.fixture(scope="session")
def s03_session(s03_batches):
    """A Session on S03 with the core analysis already run. Returns (session, core_summary, truth)."""
    from drift_analyzer.agents.session import Session, load_descriptions, run_core_analysis

    ref, cur, truth = s03_batches
    session = Session(ref=ref, cur=cur, schema=infer_schema(ref), descriptions=load_descriptions(POOL_VOCAB))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        summary = run_core_analysis(session)
    return session, summary, truth


def pytest_configure(config):
    config.addinivalue_line("markers", "llm: calls the real LLM (needs the API key in app/.env; uses free-tier quota)")
