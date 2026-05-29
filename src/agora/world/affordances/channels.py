"""Channel + shared-store affordances: forums, councils, archives, the commons.

`open_channel` creates a named channel (the creator is auto-enrolled).
`write_store`/`read_store` are the shared knowledge substrate from which ledgers,
constitutions, and archives can be composed.
"""

from __future__ import annotations

from agora.models.affordances import (
    AffordanceResult,
    OpenChannel,
    ReadStore,
    StateDelta,
    WriteStore,
)
from agora.models.world import Channel, StoreEntry
from agora.world.state import WorldStateStore


def handle_open_channel(
    store: WorldStateStore, agent_id: str, action: OpenChannel
) -> AffordanceResult:
    world = store.world
    channel_id = action.name
    if channel_id in world.channels:
        return AffordanceResult(accepted=False, reason="channel already exists")
    policy = action.policy
    if agent_id not in policy.members:
        policy.members.append(agent_id)
    world.channels[channel_id] = Channel(
        channel_id=channel_id, name=action.name, policy=policy, created_by=agent_id
    )
    return AffordanceResult(
        accepted=True,
        state_delta=StateDelta(
            affordance_type="open_channel",
            agent_id=agent_id,
            changes={"channel_id": channel_id, "members": list(policy.members)},
        ),
    )


def handle_write_store(
    store: WorldStateStore, agent_id: str, action: WriteStore
) -> AffordanceResult:
    store.world.store[action.key] = StoreEntry(
        key=action.key,
        value=action.value,
        scope=action.scope,
        channel_id=action.channel_id,
        author=agent_id,
    )
    return AffordanceResult(
        accepted=True,
        state_delta=StateDelta(
            affordance_type="write_store",
            agent_id=agent_id,
            changes={"key": action.key, "scope": action.scope, "value": action.value},
        ),
    )


def handle_read_store(store: WorldStateStore, agent_id: str, action: ReadStore) -> AffordanceResult:
    entry = store.world.store.get(action.key)
    return AffordanceResult(
        accepted=True,
        state_delta=StateDelta(
            affordance_type="read_store",
            agent_id=agent_id,
            changes={"key": action.key, "value": entry.value if entry else None},
        ),
    )
