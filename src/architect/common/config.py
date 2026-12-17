"""Runtime configuration, read once from the environment."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
VAR_DIR = PROJECT_ROOT / "var"


class ConfigError(RuntimeError):
    """The environment is missing something the program needs."""


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    model: str = "gemini-3.1-flash-lite"
    timeout_seconds: float = 60.0
    max_retries: int = 4
    requests_per_minute: int = 10

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env")
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ConfigError("GEMINI_API_KEY is not set. Copy .env.example to .env and fill it.")
        return cls(
            api_key=api_key,
            model=os.getenv("GEMINI_MODEL") or cls.model,
            timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS") or cls.timeout_seconds),
            max_retries=int(os.getenv("LLM_MAX_RETRIES") or cls.max_retries),
            requests_per_minute=int(
                os.getenv("LLM_REQUESTS_PER_MINUTE") or cls.requests_per_minute
            ),
        )
