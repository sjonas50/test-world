"""Typed runtime configuration loaded from environment variables.

All settings come from the process environment (optionally via a local ``.env``
file). Secrets (API keys) are optional at import time so the package can be
imported and linted without credentials; runtime components that need a key
validate its presence when they are constructed.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ScarcityScheduleKind = Literal["fixed", "cyclic", "stochastic"]


class Settings(BaseSettings):
    """Process-wide configuration for an AGORA run.

    Attributes mirror the environment variables documented in
    ``docs/architecture.md``. Field names are lower-case; the env var names are
    their upper-case equivalents (case-insensitive lookup).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Inference providers (optional at import; required by the gateway) ---
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    google_api_key: str | None = None
    xai_api_key: str | None = None

    # --- Model pins (exact ids, no rolling aliases) ---
    model_opus: str = "claude-opus-4-7"
    model_sonnet: str = "claude-sonnet-4-6"
    model_gpt: str = "gpt-5.5-2026-04-23"
    model_gemini: str = "gemini-3.1-pro"
    model_grok: str = "grok-4.3"
    model_gemma: str = "gemma-4-31b"

    # --- Local inference ---
    vllm_base_url: str = "http://localhost:8000/v1"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # --- Data stores ---
    database_url: str = "postgresql://agora:agora@localhost:5432/agora"
    falkordb_url: str = "redis://localhost:6379"

    # --- Tick / time model ---
    ticks_per_day: int = 24
    reflect_every: int = 6
    tick_deadline_secs: float = 30.0
    checkpoint_every: int = 24

    # --- Scarcity schedule ---
    scarcity_schedule: ScarcityScheduleKind = "cyclic"
    scarcity_seed: int = 42
    scarcity_cycle_period: int = 48
    scarcity_shock_rate: float = 0.05

    # --- Memory retrieval weights ---
    memory_alpha: float = Field(default=0.35, description="recency weight")
    memory_beta: float = Field(default=0.35, description="importance weight")
    memory_gamma: float = Field(default=0.30, description="relevance (cosine) weight")
    memory_top_k: int = 20

    # --- Run configuration ---
    run_id: str | None = None
    max_sim_days: int = 3
    log_level: str = "INFO"
    observation_leiden_every: int = 24

    # --- Replay / audit ---
    replay_cosine_threshold: float = 0.92


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide :class:`Settings`, cached after first load."""
    return Settings()
