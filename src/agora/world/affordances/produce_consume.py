"""The `produce` and `consume` affordances: the labour/scarcity loop.

`produce` harvests a scarce resource from the agent's locale into its inventory,
spending energy. `consume` spends inventory to replenish energy. Because regen
is below aggregate need (real scarcity) and producing costs energy, agents must
either be efficient, specialise, or trade — which is the engine of activity.
"""

from __future__ import annotations

from agora.models.affordances import AffordanceResult, Consume, Produce, StateDelta
from agora.world.state import WorldStateStore

PRODUCE_ENERGY_COST = 0.05  # energy spent per unit harvested
CONSUME_ENERGY_GAIN = 0.10  # energy restored per unit consumed
ENERGY = "energy"


def handle_produce(store: WorldStateStore, agent_id: str, action: Produce) -> AffordanceResult:
    world = store.world
    entity = world.entities.get(agent_id)
    if entity is None or not entity.alive:
        return AffordanceResult(accepted=False, reason="agent not present")

    locale = world.locales.get(entity.locale)
    resource = locale.resources.get(action.resource) if locale else None
    if resource is None:
        return AffordanceResult(accepted=False, reason="resource not available here")

    taken = min(action.qty, resource.quantity)
    if taken <= 0:
        return AffordanceResult(accepted=False, reason="resource depleted")

    resource.quantity -= taken
    entity.inventory[action.resource] = entity.inventory.get(action.resource, 0.0) + taken
    entity.needs[ENERGY] = max(0.0, entity.needs.get(ENERGY, 1.0) - PRODUCE_ENERGY_COST * taken)

    delta = StateDelta(
        affordance_type="produce",
        agent_id=agent_id,
        changes={
            "resource": action.resource,
            "harvested": taken,
            "locale": entity.locale,
            "energy": entity.needs[ENERGY],
        },
    )
    return AffordanceResult(accepted=True, state_delta=delta)


def handle_consume(store: WorldStateStore, agent_id: str, action: Consume) -> AffordanceResult:
    world = store.world
    entity = world.entities.get(agent_id)
    if entity is None or not entity.alive:
        return AffordanceResult(accepted=False, reason="agent not present")

    have = entity.inventory.get(action.resource, 0.0)
    if have < action.qty:
        return AffordanceResult(accepted=False, reason="insufficient inventory to consume")

    entity.inventory[action.resource] = have - action.qty
    entity.needs[ENERGY] = min(
        1.0, entity.needs.get(ENERGY, 0.0) + CONSUME_ENERGY_GAIN * action.qty
    )

    delta = StateDelta(
        affordance_type="consume",
        agent_id=agent_id,
        changes={
            "resource": action.resource,
            "consumed": action.qty,
            "energy": entity.needs[ENERGY],
        },
    )
    return AffordanceResult(accepted=True, state_delta=delta)
