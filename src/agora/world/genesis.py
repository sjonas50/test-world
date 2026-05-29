"""Build initial world state from a :class:`GenesisConfig`.

Genesis is the only steering lever (non-interference after this point). Agents
start with their seeded locale, endowment inventory, and needs; asymmetric
endowments here are what seed exchange and inequality downstream.
"""

from __future__ import annotations

from agora.models.world import Entity, GenesisConfig, WorldState
from agora.world.state import WorldStateStore

DEFAULT_NEEDS = {"energy": 1.0}


def build_world_state(genesis: GenesisConfig) -> WorldState:
    """Construct the tick-0 authoritative world state."""
    entities = {
        spec.agent_id: Entity(
            agent_id=spec.agent_id,
            locale=spec.start_locale,
            needs=dict(spec.initial_needs) or dict(DEFAULT_NEEDS),
            inventory=dict(spec.endowment_inventory),
        )
        for spec in genesis.agents
    }
    # Deep-copy locales: the world server mutates resource quantities in place,
    # and genesis must stay immutable so a later replay rebuilds from the same
    # initial conditions (not a run-mutated copy).
    locales = {loc.locale_id: loc.model_copy(deep=True) for loc in genesis.locales}
    return WorldState(
        run_id=genesis.run_id,
        tick=0,
        entities=entities,
        locales=locales,
    )


def build_store(genesis: GenesisConfig) -> WorldStateStore:
    """Construct a :class:`WorldStateStore` seeded from genesis."""
    return WorldStateStore(build_world_state(genesis))
