"""Run-level orchestration models: metadata, per-tick state, and wake sets.

``ScarcityScheduleConfig`` lives in :mod:`agora.models.world` (next to
``GenesisConfig``) to keep the import graph acyclic; it is re-exported here for
convenience since it is conceptually run configuration.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from agora.models.common import AgentId
from agora.models.world import GenesisConfig, ScarcityScheduleConfig

__all__ = [
    "RunMetadata",
    "RunStatus",
    "ScarcityScheduleConfig",
    "TickState",
    "WakeSet",
]


class RunStatus(BaseModel):
    """Lifecycle status of a run."""

    state: str = "created"  # created | running | paused | finished | invalid
    invalid_reason: str = ""  # e.g. detected model swap, canary failure


class RunMetadata(BaseModel):
    """Top-level record of a simulation run, written at genesis."""

    run_id: str
    genesis: GenesisConfig
    status: RunStatus = Field(default_factory=RunStatus)
    created_at: datetime | None = None
    # Provider knowledge-cutoff / fingerprint notes recorded for honesty in
    # the writeup (e.g. Grok's differing cutoff, model fingerprints).
    provider_notes: dict[str, str] = Field(default_factory=dict)


class WakeSet(BaseModel):
    """The set of agents to wake on a given tick, with reasons (for audit)."""

    tick: int
    agent_ids: list[AgentId] = Field(default_factory=list)
    reasons: dict[AgentId, list[str]] = Field(default_factory=dict)

    def __contains__(self, agent_id: object) -> bool:
        return agent_id in self.agent_ids


class TickState(BaseModel):
    """Durable orchestrator state carried between ticks.

    Designed so a Temporal ``WorldTickWorkflow`` can hold it as workflow state
    at M2 without changes to the M0-1 async loop.
    """

    run_id: str
    tick: int = 0
    max_tick: int
    wake_set: WakeSet
    scheduled_wakeups: dict[AgentId, int] = Field(default_factory=dict)
    paused: bool = False
