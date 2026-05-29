"""PHASE 5 — compute who is awake next tick.

Idle agents are parked (zero inference). An agent wakes next tick if it is still
engaged (acted this tick), has a message waiting, has a need below threshold
(recurring pressure → sustained activity), or scheduled itself to wake. This is
the core economic lever: cost scales with interaction volume, not population.
"""

from __future__ import annotations

from agora.models.common import AgentId
from agora.models.run import WakeSet
from agora.world.state import WorldStateStore

# A need at or below this level wakes an agent (recurring-need pressure).
LOW_ENERGY = 0.5


def compute_wake_set(
    store: WorldStateStore,
    tick_next: int,
    *,
    acted: set[AgentId],
    scheduled_wakeups: dict[AgentId, int],
) -> WakeSet:
    """Compute the wake set for ``tick_next``."""
    reasons: dict[AgentId, list[str]] = {}

    def _add(agent_id: AgentId, reason: str) -> None:
        reasons.setdefault(agent_id, []).append(reason)

    for agent_id in acted:
        _add(agent_id, "engaged")
    for agent_id in store.agents_with_pending():
        _add(agent_id, "pending_message")
    for agent_id, entity in store.world.entities.items():
        if entity.alive and entity.needs.get("energy", 1.0) <= LOW_ENERGY:
            _add(agent_id, "need_threshold")
    for agent_id, wake_at in scheduled_wakeups.items():
        if wake_at == tick_next:
            _add(agent_id, "scheduled")

    return WakeSet(tick=tick_next, agent_ids=sorted(reasons), reasons=reasons)
