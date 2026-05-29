"""Shared pytest fixtures for the AGORA test suite."""

from __future__ import annotations

import pytest

from agora.config import Settings


@pytest.fixture
def anyio_backend() -> str:
    """Run anyio-based async tests on asyncio only."""
    return "asyncio"


@pytest.fixture
def settings() -> Settings:
    """A Settings instance with deterministic test defaults (no env file)."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://agora:agora@localhost:5432/agora_test",
        scarcity_seed=1234,
        max_sim_days=3,
    )
