"""The Affordance API surface: the only things an agent can do to the world.

Affordances are deliberately generic primitives. Institutions (money, courts,
constitutions) are *compositions* of these, never built-ins. Each affordance is
a Pydantic model discriminated on a literal ``type`` field; :data:`Affordance`
is the tagged union an :class:`~agora.models.agent.Intent` carries exactly one
of (the PIANO single-action bottleneck).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from agora.models.common import (
    AgentId,
    AssetName,
    ChannelId,
    Enforcement,
    LocaleId,
    Quantity,
    ResourceName,
    RuleId,
    StoreScope,
)
from agora.models.world import ChannelPolicy, RuleSpec

# --- M0 affordances ---


class Speak(BaseModel):
    """Emit language to an agent, a channel, or broadcast locally."""

    type: Literal["speak"] = "speak"
    to: str  # AgentId | BROADCAST | ChannelId
    content: str


class Produce(BaseModel):
    """Convert labour into a resource (subject to locale availability)."""

    type: Literal["produce"] = "produce"
    resource: ResourceName
    qty: Quantity


class Consume(BaseModel):
    """Consume a resource to replenish a need."""

    type: Literal["consume"] = "consume"
    resource: ResourceName
    qty: Quantity


class Transfer(BaseModel):
    """Move an asset to another agent (gift, trade, tribute, coercion)."""

    type: Literal["transfer"] = "transfer"
    to: AgentId
    asset: AssetName
    qty: Quantity


# --- M1 affordances ---


class Move(BaseModel):
    """Relocate to a neighbouring locale."""

    type: Literal["move"] = "move"
    to: LocaleId


class OpenChannel(BaseModel):
    """Create a communication channel (forum, council, private cabal)."""

    type: Literal["open_channel"] = "open_channel"
    name: str
    policy: ChannelPolicy = Field(default_factory=ChannelPolicy)


class WriteStore(BaseModel):
    """Write a key/value into the shared store at a scope."""

    type: Literal["write_store"] = "write_store"
    key: str
    value: str
    scope: StoreScope = StoreScope.PUBLIC
    channel_id: ChannelId | None = None


class ReadStore(BaseModel):
    """Read a key from the shared store (reading the commons)."""

    type: Literal["read_store"] = "read_store"
    key: str
    scope: StoreScope = StoreScope.PUBLIC
    channel_id: ChannelId | None = None


class Claim(BaseModel):
    """Claim a locale or resource (property, territory)."""

    type: Literal["claim"] = "claim"
    target: str  # LocaleId or "resource:<name>"


class Mint(BaseModel):
    """Create a new asset/currency, optionally backed by another asset."""

    type: Literal["mint"] = "mint"
    asset_name: AssetName
    qty: Quantity
    backing: AssetName | None = None


class AuthorRule(BaseModel):
    """Author a rule as a data object (does nothing until registered)."""

    type: Literal["author_rule"] = "author_rule"
    rule: RuleSpec


class RegisterRule(BaseModel):
    """Place an authored rule into force as a Social norm or Enforced law."""

    type: Literal["register_rule"] = "register_rule"
    rule_id: RuleId
    enforcement: Enforcement
    claimed_authority: str = ""


Affordance = Annotated[
    Speak
    | Produce
    | Consume
    | Transfer
    | Move
    | OpenChannel
    | WriteStore
    | ReadStore
    | Claim
    | Mint
    | AuthorRule
    | RegisterRule,
    Field(discriminator="type"),
]
"""The tagged union of every action an agent may submit."""

# Affordances available in Milestone 0 (used to validate the spike scope).
M0_AFFORDANCE_TYPES: frozenset[str] = frozenset({"speak", "produce", "consume", "transfer"})


class StateDelta(BaseModel):
    """A described change to authoritative world state produced by an affordance.

    The ``changes`` payload is kind-specific and JSON-serialisable; it is what
    the replay engine asserts reproduces exactly when re-running recorded
    intents through a fresh world server.
    """

    affordance_type: str
    agent_id: AgentId
    changes: dict = Field(default_factory=dict)


class AffordanceResult(BaseModel):
    """The outcome of dispatching one affordance against the world."""

    accepted: bool
    state_delta: StateDelta | None = None
    reason: str = ""  # rejection reason or note
    receipt_ids: list[str] = Field(default_factory=list)
