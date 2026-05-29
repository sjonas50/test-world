"""The `mint` affordance: agents invent currency, tokens, and credit."""

from __future__ import annotations

from agora.models.affordances import AffordanceResult, Mint, StateDelta
from agora.world.state import WorldStateStore


def handle_mint(store: WorldStateStore, agent_id: str, action: Mint) -> AffordanceResult:
    world = store.world
    entity = world.entities.get(agent_id)
    if entity is None or not entity.alive:
        return AffordanceResult(accepted=False, reason="agent not present")

    # Minted assets land in the minter's inventory; backing is recorded for audit.
    entity.inventory[action.asset_name] = entity.inventory.get(action.asset_name, 0.0) + action.qty
    world.ledger.asset_backing[action.asset_name] = action.backing

    return AffordanceResult(
        accepted=True,
        state_delta=StateDelta(
            affordance_type="mint",
            agent_id=agent_id,
            changes={"asset": action.asset_name, "qty": action.qty, "backing": action.backing},
        ),
    )
