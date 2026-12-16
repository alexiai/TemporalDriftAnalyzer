"""Settings from app/.env. The API key is only ever read here, inside Python; it is never
printed, logged or written anywhere."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

APP_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = APP_DIR / ".env"
EXAMPLE_FILE = APP_DIR / ".env.example"

DEFAULTS = {
    "LLM_MODEL": "google_genai:gemini-3.1-flash-lite",
    "LLM_TEMPERATURE": "0",
    "LLM_MAX_TOKENS": "2000",
    "LLM_TIMEOUT_S": "120",
    "LLM_MAX_RETRIES": "6",
    "LLM_REQUESTS_PER_MINUTE": "10",
    "MAX_TOOL_CALLS": "8",
    "MAX_REVIEW_ROUNDS": "2",
    "MAX_LLM_CALLS": "12",
}
PROVIDER_KEYS = {"google_genai": "GOOGLE_API_KEY"}


class MissingAPIKeyError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    model: str
    temperature: float
    max_tokens: int
    timeout_s: float
    max_retries: int
    requests_per_minute: float
    max_tool_calls: int
    max_review_rounds: int
    max_llm_calls: int


def _values(env_file: Path | None) -> dict[str, str]:
    vals = dict(DEFAULTS)
    if env_file is not None and Path(env_file).exists():
        vals.update({k: v for k, v in dotenv_values(env_file).items() if k in DEFAULTS and v not in (None, "")})
    return vals


def load_settings(env_file: Path | None = ENV_FILE) -> Settings:
    """Model parameters and run limits. Missing entries fall back to the .env.example defaults."""
    v = _values(env_file)
    return Settings(
        model=v["LLM_MODEL"], temperature=float(v["LLM_TEMPERATURE"]), max_tokens=int(v["LLM_MAX_TOKENS"]),
        timeout_s=float(v["LLM_TIMEOUT_S"]), max_retries=int(v["LLM_MAX_RETRIES"]),
        requests_per_minute=float(v["LLM_REQUESTS_PER_MINUTE"]), max_tool_calls=int(v["MAX_TOOL_CALLS"]),
        max_review_rounds=int(v["MAX_REVIEW_ROUNDS"]), max_llm_calls=int(v["MAX_LLM_CALLS"]),
    )


def provider_of(model: str) -> str:
    return model.split(":", 1)[0] if ":" in model else "google_genai"


def _key_present(model: str, env_file: Path | None) -> bool:
    var = PROVIDER_KEYS.get(provider_of(model))
    if var is None:
        return True                       # unknown provider: let its client complain
    if os.environ.get(var):
        return True
    return bool(env_file is not None and Path(env_file).exists() and dotenv_values(env_file).get(var))


def has_api_key(env_file: Path | None = ENV_FILE, model: str | None = None) -> bool:
    """True if the key of the configured provider is set (the value itself is never returned)."""
    return _key_present(model or load_settings(env_file).model, env_file)


def require_api_key(model: str, env_file: Path | None = ENV_FILE) -> None:
    if not _key_present(model, env_file):
        raise MissingAPIKeyError(f"Missing API key for {provider_of(model)}: set it in app/.env")


def build_llm(settings: Settings | None = None, env_file: Path | None = ENV_FILE):
    """The real chat model: retries plus a client-side rate limiter under the free-tier RPM."""
    from langchain.chat_models import init_chat_model
    from langchain_core.rate_limiters import InMemoryRateLimiter

    settings = settings or load_settings(env_file)
    require_api_key(settings.model, env_file)
    if env_file is not None and Path(env_file).exists():
        load_dotenv(env_file, override=False)      # the provider client reads its key from the process environment
    limiter = InMemoryRateLimiter(requests_per_second=settings.requests_per_minute / 60, max_bucket_size=1)
    return init_chat_model(settings.model, temperature=settings.temperature, max_tokens=settings.max_tokens,
                           timeout=settings.timeout_s, max_retries=settings.max_retries, rate_limiter=limiter)
