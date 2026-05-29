"""Affordance dispatch: route an Intent's action to its handler.

The dispatcher is the only place world state is mutated by an agent action, and
only after the rule VM has accepted the intent. Unknown / not-yet-implemented
affordance types are rejected (not crashed) so an out-of-milestone action
becomes data, not an exception.
"""

from __future__ import annotations

from collections.abc import Callable

from agora.models.affordances import AffordanceResult
from agora.models.agent import Intent
from agora.world.affordances.produce_consume import handle_consume, handle_produce
from agora.world.affordances.speak import handle_speak
from agora.world.affordances.transfer import handle_transfer
from agora.world.state import WorldStateStore

Handler = Callable[[WorldStateStore, str, object], AffordanceResult]

# M0 dispatch table. M1 (Phase 6) extends this with move/channels/claim/mint/rules.
DISPATCH: dict[str, Handler] = {
    "speak": handle_speak,
    "produce": handle_produce,
    "consume": handle_consume,
    "transfer": handle_transfer,
}


def dispatch(store: WorldStateStore, intent: Intent) -> AffordanceResult:
    """Execute an accepted intent's affordance against the world."""
    handler = DISPATCH.get(intent.action.type)
    if handler is None:
        return AffordanceResult(
            accepted=False, reason=f"affordance '{intent.action.type}' not available"
        )
    return handler(store, intent.agent_id, intent.action)


__all__ = ["DISPATCH", "Handler", "dispatch"]
