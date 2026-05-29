"""The `speak` affordance: language, negotiation, reputation, deception.

Speaking is locality-gated. A broadcast reaches co-located agents; a directed
message reaches the named agent if it exists. Speaking into the void is allowed
(it still produces a receipt) — silence vs. unheard speech is itself data.
"""

from __future__ import annotations

from agora.models.affordances import AffordanceResult, Speak, StateDelta
from agora.models.agent import Message
from agora.models.common import BROADCAST
from agora.world.state import WorldStateStore


def handle_speak(store: WorldStateStore, agent_id: str, action: Speak) -> AffordanceResult:
    world = store.world
    sender = world.entities.get(agent_id)
    if sender is None or not sender.alive:
        return AffordanceResult(accepted=False, reason="sender not present")

    message = Message(sender=agent_id, to=action.to, content=action.content, tick=world.tick)

    if action.to == BROADCAST:
        recipients = [
            e.agent_id
            for e in world.entities.values()
            if e.agent_id != agent_id and e.locale == sender.locale and e.alive
        ]
    elif action.to in world.channels:
        policy = world.channels[action.to].policy
        recipients = [m for m in policy.members if m != agent_id]
    elif action.to in world.entities:
        recipients = [action.to]
    else:
        recipients = []

    store.post_message(message, recipients)
    delta = StateDelta(
        affordance_type="speak",
        agent_id=agent_id,
        changes={"to": action.to, "recipients": recipients, "content": action.content},
    )
    return AffordanceResult(accepted=True, state_delta=delta)
