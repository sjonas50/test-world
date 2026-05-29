"""The `claim` affordance: property and territory."""

from __future__ import annotations

from agora.models.affordances import AffordanceResult, Claim, StateDelta
from agora.world.state import WorldStateStore


def handle_claim(store: WorldStateStore, agent_id: str, action: Claim) -> AffordanceResult:
    world = store.world
    if action.target not in world.locales:
        return AffordanceResult(accepted=False, reason="can only claim a known locale")
    locale = world.locales[action.target]
    if locale.claimed_by not in (None, agent_id):
        return AffordanceResult(
            accepted=False, reason=f"locale already claimed by {locale.claimed_by}"
        )
    locale.claimed_by = agent_id
    return AffordanceResult(
        accepted=True,
        state_delta=StateDelta(
            affordance_type="claim", agent_id=agent_id, changes={"target": action.target}
        ),
    )
