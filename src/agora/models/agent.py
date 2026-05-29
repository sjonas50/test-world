"""The agent contract: the wire interface between the world server and any
agent runtime, regardless of the underlying model.

Crucially, :class:`Perception` contains nothing exogenous — its entire field
set is sim-internal. This is enforced by a test (the field allowlist) so the
"no outside information" guarantee cannot silently regress.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agora.models.affordances import Affordance
from agora.models.common import (
    AgentId,
    ChannelId,
    Enforcement,
    LocaleId,
    ReceiptId,
    RuleId,
)


class SelfState(BaseModel):
    """An agent's view of itself: needs, inventory, location, identity."""

    agent_id: AgentId
    locale: LocaleId
    needs: dict[str, float] = Field(default_factory=dict)
    inventory: dict[str, float] = Field(default_factory=dict)
    balances: dict[str, float] = Field(default_factory=dict)


class EntityView(BaseModel):
    """What an agent can perceive about another entity in range."""

    agent_id: AgentId
    locale: LocaleId
    visible_inventory: dict[str, float] = Field(default_factory=dict)


class Message(BaseModel):
    """A message addressed to or broadcast near the perceiving agent."""

    sender: AgentId
    to: str  # AgentId | BROADCAST | ChannelId
    content: str
    tick: int
    channel_id: ChannelId | None = None


class ChannelDelta(BaseModel):
    """An update on a channel the agent can see."""

    channel_id: ChannelId
    name: str
    new_messages: list[Message] = Field(default_factory=list)


class RuleView(BaseModel):
    """A rule currently in force / visible in the agent's locale."""

    rule_id: RuleId
    description: str
    enforcement: Enforcement
    registered_by: AgentId | None = None


class Signal(BaseModel):
    """A world signal, e.g. a need-threshold crossing."""

    name: str  # e.g. "need_threshold", "resource_depleted"
    payload: dict = Field(default_factory=dict)


class Perception(BaseModel):
    """Everything an agent senses on a tick. Entirely sim-internal — NOTHING
    here is exogenous (no web, no real clock, no real-world data)."""

    tick: int
    self_state: SelfState
    local_entities: list[EntityView] = Field(default_factory=list)
    inbox: list[Message] = Field(default_factory=list)
    channel_updates: list[ChannelDelta] = Field(default_factory=list)
    visible_rules: list[RuleView] = Field(default_factory=list)
    world_signals: list[Signal] = Field(default_factory=list)


# The exact set of fields Perception is allowed to carry. The allowlist test
# asserts Perception never grows an exogenous field by accident.
PERCEPTION_ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "tick",
        "self_state",
        "local_entities",
        "inbox",
        "channel_updates",
        "visible_rules",
        "world_signals",
    }
)


class Intent(BaseModel):
    """An agent's submitted action for a tick: exactly one affordance.

    ``intent_seq`` is monotone per agent and, together with ``agent_id`` and the
    receipt content hash, gives the deterministic PHASE-4 resolution order.
    ``rationale_ref`` links to the REASONING receipt in Engram.
    """

    agent_id: AgentId
    tick: int
    intent_seq: int = Field(ge=0)
    action: Affordance
    rationale_ref: ReceiptId | None = None


class Sleep(BaseModel):
    """The agent chooses to park this tick — no intent, zero inference cost
    downstream."""

    agent_id: AgentId
    tick: int
    # Optional deliberate wake-up tick (self-scheduled planning).
    wake_at: int | None = None


@runtime_checkable
class AgentContract(Protocol):
    """The interface every agent runtime implements, regardless of model."""

    async def perceive(self, p: Perception) -> None:
        """Ingest a perception and write it to memory."""
        ...

    async def reflect(self) -> None:
        """Synthesise higher-level beliefs (runs periodically)."""
        ...

    async def decide(self) -> Intent | Sleep:
        """Produce exactly one action, or park."""
        ...
