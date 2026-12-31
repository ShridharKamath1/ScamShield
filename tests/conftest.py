"""Shared pytest fixtures using an isolated temporary SQLite database."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def test_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("scamshield_test_db") / "test.db"


@pytest.fixture()
def client(test_db_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a FastAPI TestClient wired to a fresh isolated SQLite file."""
    monkeypatch.setenv("DATABASE_PATH", str(test_db_path))
    monkeypatch.setenv("STORE_RAW_MESSAGES", "false")

    from backend.config import get_settings
    from backend.database.models import Base
    from backend.database.session import get_engine, reset_engine
    from backend.main import create_app

    get_settings.cache_clear()
    reset_engine()

    # Clean tables before each test for isolation
    engine = get_engine()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    app = create_app()
    with TestClient(app) as tc:
        yield tc

    reset_engine()
    get_settings.cache_clear()
