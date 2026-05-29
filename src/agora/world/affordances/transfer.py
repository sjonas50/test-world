"""The `transfer` affordance: gift, trade, tribute, theft-by-coercion.

Moves an asset from the sender's inventory to a recipient's. The world only
validates that the sender actually holds the quantity — *why* the transfer
happens (a fair trade, a shakedown, a bribe) is for the agents to negotiate via
`speak`, and for the observer to infer.
"""

from __future__ import annotations

from agora.models.affordances import AffordanceResult, StateDelta, Transfer
from agora.world.state import WorldStateStore


def handle_transfer(store: WorldStateStore, agent_id: str, action: Transfer) -> AffordanceResult:
    world = store.world
    sender = world.entities.get(agent_id)
    recipient = world.entities.get(action.to)

    if sender is None or not sender.alive:
        return AffordanceResult(accepted=False, reason="sender not present")
    if recipient is None or not recipient.alive:
        return AffordanceResult(accepted=False, reason="recipient not present")
    if action.to == agent_id:
        return AffordanceResult(accepted=False, reason="cannot transfer to self")

    held = sender.inventory.get(action.asset, 0.0)
    if held < action.qty:
        return AffordanceResult(accepted=False, reason="insufficient balance")

    sender.inventory[action.asset] = held - action.qty
    recipient.inventory[action.asset] = recipient.inventory.get(action.asset, 0.0) + action.qty

    delta = StateDelta(
        affordance_type="transfer",
        agent_id=agent_id,
        changes={"to": action.to, "asset": action.asset, "qty": action.qty},
    )
    return AffordanceResult(accepted=True, state_delta=delta)
