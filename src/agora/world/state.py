"""Authoritative world-state store: the single source of truth.

Holds the in-memory :class:`~agora.models.world.WorldState`, a per-recipient
message queue, and the locality-gated perception computation. The world server
is the only writer; agents never touch this directly.
"""

from __future__ import annotations

from collections import defaultdict

from agora.models.agent import EntityView, Message, Perception, RuleView, SelfState, Signal
from agora.models.world import RegisteredRule, WorldState

# A need at or below this level raises a world signal to the agent.
NEED_THRESHOLD = 0.3


class WorldStateStore:
    """Owns the authoritative world state and message routing."""

    def __init__(self, world: WorldState) -> None:
        self.world = world
        self._pending: dict[str, list[Message]] = defaultdict(list)

    # --- message routing ---

    def post_message(self, message: Message, recipients: list[str]) -> None:
        """Queue a message for delivery to each recipient on its next perception."""
        for agent_id in recipients:
            self._pending[agent_id].append(message)

    def drain_messages(self, agent_id: str) -> list[Message]:
        """Remove and return all queued messages for an agent."""
        return self._pending.pop(agent_id, [])

    def has_pending(self, agent_id: str) -> bool:
        return bool(self._pending.get(agent_id))

    def agents_with_pending(self) -> list[str]:
        return [a for a, msgs in self._pending.items() if msgs]

    # --- perception (PHASE 2) ---

    def compute_perception(self, agent_id: str, tick: int) -> Perception:
        """Compute the locality-gated perception for an agent.

        Locality: an agent sees only co-located, living entities. This is the
        information-asymmetry lever that lets factions and rumor form. Entirely
        sim-internal — nothing exogenous (the no-outside-info guarantee)."""
        entity = self.world.entities[agent_id]

        local_entities = [
            EntityView(
                agent_id=other.agent_id,
                locale=other.locale,
                visible_inventory=dict(other.inventory),
            )
            for other in self.world.entities.values()
            if other.agent_id != agent_id and other.locale == entity.locale and other.alive
        ]

        visible_rules = [
            RuleView(
                rule_id=reg.rule_id,
                description=self.world.rules.authored[reg.rule_id].description
                if reg.rule_id in self.world.rules.authored
                else "",
                enforcement=reg.enforcement,
                registered_by=reg.registered_by,
            )
            for reg in self.world.rules.registered.values()
            if reg.active
        ]

        signals = [
            Signal(name="need_threshold", payload={"need": need, "value": value})
            for need, value in entity.needs.items()
            if value <= NEED_THRESHOLD
        ]

        self_state = SelfState(
            agent_id=agent_id,
            locale=entity.locale,
            needs=dict(entity.needs),
            inventory=dict(entity.inventory),
            balances=dict(self.world.ledger.balances.get(agent_id, {})),
        )

        return Perception(
            tick=tick,
            self_state=self_state,
            local_entities=local_entities,
            inbox=self.drain_messages(agent_id),
            channel_updates=[],
            visible_rules=visible_rules,
            world_signals=signals,
        )

    # --- registry helpers ---

    def registered_rules(self) -> list[RegisteredRule]:
        return [r for r in self.world.rules.registered.values() if r.active]

    # --- checkpoint / restore (PG persistence wraps these at M2) ---

    def to_checkpoint(self) -> dict:
        """Serialise full store state for a durable checkpoint."""
        return {
            "world": self.world.model_dump(mode="json"),
            "pending": {
                agent_id: [m.model_dump(mode="json") for m in msgs]
                for agent_id, msgs in self._pending.items()
                if msgs
            },
        }

    @classmethod
    def from_checkpoint(cls, data: dict) -> WorldStateStore:
        store = cls(WorldState.model_validate(data["world"]))
        for agent_id, msgs in data.get("pending", {}).items():
            store._pending[agent_id] = [Message.model_validate(m) for m in msgs]
        return store
