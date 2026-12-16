"""Settings and API key handling."""
from __future__ import annotations

import pytest

from drift_analyzer.agents.config import EXAMPLE_FILE, MissingAPIKeyError, has_api_key, load_settings, require_api_key

MODEL = "google_genai:gemini-3.1-flash-lite"


def test_missing_key_message(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f"GOOGLE_API_KEY=\nLLM_MODEL={MODEL}\n")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError) as exc:
        require_api_key(MODEL, env_file=env)
    assert str(exc.value) == "Missing API key for google_genai: set it in app/.env"
    assert has_api_key(env_file=env) is False


def test_limits_from_env_example():
    s = load_settings(EXAMPLE_FILE)
    assert (s.max_tool_calls, s.max_review_rounds, s.max_llm_calls) == (8, 2, 12)
    assert s.max_retries == 6 and s.requests_per_minute == 10
    assert s.model == MODEL
    assert (s.temperature, s.max_tokens, s.timeout_s) == (0, 2000, 120)


def test_defaults_without_env_file(tmp_path):
    assert load_settings(tmp_path / "missing.env") == load_settings(EXAMPLE_FILE)
