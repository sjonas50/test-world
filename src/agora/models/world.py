"""Authoritative world-state domain models and genesis configuration.

These models describe what the world server holds and how a run is seeded. They
carry no behaviour — the physics engine, rule VM, and affordance dispatcher
(in :mod:`agora.world`) operate on them.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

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


class Resource(BaseModel):
    """A consumable/producible resource pool in a locale."""

    name: ResourceName
    quantity: Quantity = 0.0
    regen_rate: float = 0.0  # units added per tick (subject to scarcity schedule)
    max_quantity: float | None = None


class Locale(BaseModel):
    """A place in the world. Locality gates perception and communication."""

    locale_id: LocaleId
    neighbors: list[LocaleId] = Field(default_factory=list)
    resources: dict[ResourceName, Resource] = Field(default_factory=dict)
    claimed_by: AgentId | None = None


class Entity(BaseModel):
    """An agent's embodied state within the world."""

    agent_id: AgentId
    locale: LocaleId
    needs: dict[str, float] = Field(default_factory=dict)  # e.g. {"energy": 0.8}
    inventory: dict[AssetName, float] = Field(default_factory=dict)
    alive: bool = True


class ChannelPolicy(BaseModel):
    """Access policy for a communication channel."""

    public: bool = True
    members: list[AgentId] = Field(default_factory=list)


class Channel(BaseModel):
    """A named communication channel created via `open_channel`."""

    channel_id: ChannelId
    name: str
    policy: ChannelPolicy = Field(default_factory=ChannelPolicy)
    created_by: AgentId | None = None


class Ledger(BaseModel):
    """Authoritative balances for minted assets, keyed by agent then asset."""

    balances: dict[AgentId, dict[AssetName, float]] = Field(default_factory=dict)
    asset_backing: dict[AssetName, AssetName | None] = Field(default_factory=dict)


class RuleSpec(BaseModel):
    """A structured, agent-authored proto-law over world state and intents.

    Authoring a rule is just writing this data object; it does nothing until it
    is registered (see the ``register_rule`` affordance). When registered as
    :attr:`Enforcement.ENFORCED`, the rule VM compiles :attr:`predicate` and
    rejects violating intents during PHASE 4, charging :attr:`enforcement_cost`
    to the registering agent per blocked intent (Research Improvement #3 —
    enforcement carries a real cost so governance is economically meaningful).
    """

    rule_id: RuleId
    author: AgentId
    description: str = ""
    # JSON-serialisable condition tree the rule VM walks against (intent, state).
    predicate: dict = Field(default_factory=dict)
    # Cost levied on the registering agent each time the rule blocks an intent,
    # e.g. {"asset": "credit", "qty": 1.0} or {"resource": "energy", "qty": 0.5}.
    enforcement_cost: dict = Field(default_factory=dict)


class RegisteredRule(BaseModel):
    """A rule placed into force, with its enforcement mode and claimed authority."""

    rule_id: RuleId
    enforcement: Enforcement
    registered_by: AgentId
    claimed_authority: str = ""  # free-text justification the agent asserts
    active: bool = True


class RuleRegistry(BaseModel):
    """All authored rules and the subset currently registered."""

    authored: dict[RuleId, RuleSpec] = Field(default_factory=dict)
    registered: dict[RuleId, RegisteredRule] = Field(default_factory=dict)


class StoreEntry(BaseModel):
    """A single key/value in the shared store."""

    key: str
    value: str
    scope: StoreScope
    channel_id: ChannelId | None = None
    author: AgentId | None = None


class WorldState(BaseModel):
    """The complete authoritative world state at a given tick.

    Serialised to JSONB for checkpoint receipts. The world server holds the one
    canonical in-memory copy; agents never mutate it directly.
    """

    model_config = ConfigDict(validate_assignment=True)

    run_id: str
    tick: int = 0
    entities: dict[AgentId, Entity] = Field(default_factory=dict)
    locales: dict[LocaleId, Locale] = Field(default_factory=dict)
    channels: dict[ChannelId, Channel] = Field(default_factory=dict)
    ledger: Ledger = Field(default_factory=Ledger)
    rules: RuleRegistry = Field(default_factory=RuleRegistry)
    store: dict[str, StoreEntry] = Field(default_factory=dict)


class ScarcityScheduleConfig(BaseModel):
    """Parameters for the pluggable scarcity schedule (Research Improvement #1).

    A fixed level stalls into a single equilibrium; cyclic/stochastic schedules
    keep the world in the Yerkes-Dodson medium-pressure band over a long run.
    """

    kind: str = "cyclic"  # "fixed" | "cyclic" | "stochastic"
    seed: int = 42
    cycle_period: int = 48  # ticks per season (cyclic)
    amplitude: float = 0.5  # fractional swing around base regen (cyclic)
    shock_rate: float = 0.05  # shocks per tick (stochastic)
    shock_magnitude: float = 0.5  # fractional regen change per shock (stochastic)


class PersonaCard(BaseModel):
    """Seeded disposition for an agent. Set at genesis, never touched after."""

    disposition: str = ""
    initial_goals: list[str] = Field(default_factory=list)
    risk_tolerance: float = 0.5  # 0 = cautious, 1 = reckless
    time_horizon: int = 24  # ticks the agent nominally plans over


class AgentSpec(BaseModel):
    """Genesis specification for one agent: model, persona, and endowment."""

    agent_id: AgentId
    model_id: str
    provider: str
    capability_tier: int = 0
    persona: PersonaCard = Field(default_factory=PersonaCard)
    start_locale: LocaleId
    endowment_inventory: dict[AssetName, float] = Field(default_factory=dict)
    initial_needs: dict[str, float] = Field(default_factory=dict)


class GenesisConfig(BaseModel):
    """The complete pre-run configuration. The only steering lever (set before
    genesis; everything after is read-only / non-interference)."""

    run_id: str
    max_sim_days: int = 3
    ticks_per_day: int = 24
    reflect_every: int = 6
    agents: list[AgentSpec] = Field(default_factory=list)
    locales: list[Locale] = Field(default_factory=list)
    scarcity: ScarcityScheduleConfig = Field(default_factory=ScarcityScheduleConfig)
    # Default registration policy the world starts with (the most permissive
    # default lets agents choose to constrain themselves — that choice is data).
    default_registration_policy: str = "permissive"
