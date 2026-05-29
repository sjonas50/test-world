"""The `move` affordance: locality, territory, migration."""

from __future__ import annotations

from agora.models.affordances import AffordanceResult, Move, StateDelta
from agora.world.state import WorldStateStore


def handle_move(store: WorldStateStore, agent_id: str, action: Move) -> AffordanceResult:
    world = store.world
    entity = world.entities.get(agent_id)
    if entity is None or not entity.alive:
        return AffordanceResult(accepted=False, reason="agent not present")
    if action.to not in world.locales:
        return AffordanceResult(accepted=False, reason="no such locale")

    src = entity.locale
    neighbors = world.locales[src].neighbors if src in world.locales else []
    # Adjacency is enforced only when the source declares neighbors.
    if neighbors and action.to not in neighbors:
        return AffordanceResult(accepted=False, reason="locale not adjacent")

    entity.locale = action.to
    return AffordanceResult(
        accepted=True,
        state_delta=StateDelta(
            affordance_type="move", agent_id=agent_id, changes={"from": src, "to": action.to}
        ),
    )
