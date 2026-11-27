from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

# src/.env (never committed, see .env.example). Real environment variables win over the file.
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ENV_FILE), env_file_encoding="utf-8", extra="ignore")

    # Optional: the dashboard works without it, only the Gemini "Analysis" buttons need it.
    GOOGLE_API_KEY: Optional[str] = None
    # Vision-capable, free-tier model (ai.google.dev model list, Nov 2026). Override in src/.env if it changes.
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    FILE_ALLOWED_TYPES: List[str] = ["csv", "xlsx", "xls", "json"]
    FILE_MAX_SIZE: int = 200
    SQL_MAX_ROWS: int = 100000
    SQL_TIMEOUT_SECONDS: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()
