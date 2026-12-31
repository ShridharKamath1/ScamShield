"""Application configuration powered by pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized environment-driven configuration for ScamShield."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "ScamShield"
    app_env: str = "development"
    app_version: str = "1.0.0"

    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    max_message_length: int = Field(default=2000, ge=50, le=10000)
    min_message_length: int = Field(default=1, ge=1, le=50)

    database_path: str = str(PROJECT_ROOT / "data" / "scamshield.db")
    store_raw_messages: bool = False

    model_path: str = str(PROJECT_ROOT / "models" / "scamshield_model.joblib")
    metadata_path: str = str(PROJECT_ROOT / "models" / "model_metadata.json")
    metrics_path: str = str(PROJECT_ROOT / "models" / "evaluation_metrics.json")
    data_raw_dir: str = str(PROJECT_ROOT / "data" / "raw")
    data_processed_dir: str = str(PROJECT_ROOT / "data" / "processed")

    custom_allowlist_domains: str = ""
    custom_blocklist_domains: str = ""

    @property
    def cors_origins_list(self) -> List[str]:
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return origins or ["http://localhost:8000", "http://127.0.0.1:8000"]

    @property
    def allowlist_domains(self) -> List[str]:
        return [d.strip().lower() for d in self.custom_allowlist_domains.split(",") if d.strip()]

    @property
    def blocklist_domains(self) -> List[str]:
        return [d.strip().lower() for d in self.custom_blocklist_domains.split(",") if d.strip()]

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return (PROJECT_ROOT / path).resolve()

    @property
    def sqlite_url(self) -> str:
        db_file = self.resolve_path(self.database_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_file.as_posix()}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
