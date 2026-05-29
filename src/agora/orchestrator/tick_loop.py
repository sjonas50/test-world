"""The tick orchestrator — drives the deterministic 5-phase loop.

Written as plain asyncio for M0-1. ``run_single_tick`` is the unit a Temporal
``WorldTickWorkflow`` wraps as an Activity at M2 without logic changes;
``run`` is the M0-1 driver. The phase order and intra-tick determinism (intent
resolution sorted in the world server) are what make replay reproducible.
"""

from __future__ import annotations

from collections.abc import Callable

from agora.agent.graph import CognitionGraph
from agora.agent.memory import MemoryStore
from agora.agent.nodes import CognitionServices
from agora.agent.runner import AgentRunner
from agora.engram.store import EngramStore
from agora.inference.client import InferenceClient, LiteLLMClient
from agora.logging import get_logger
from agora.models.agent import Intent
from agora.models.run import TickState, WakeSet
from agora.models.world import AgentSpec, GenesisConfig
from agora.orchestrator.wake_set import compute_wake_set
from agora.world.genesis import build_store
from agora.world.physics import build_schedule
from agora.world.server import WorldServer

log = get_logger("orchestrator")

# Maps an agent's genesis spec to the inference client that backs it.
ClientFactory = Callable[[AgentSpec], InferenceClient]


def initial_tick_state(genesis: GenesisConfig) -> TickState:
    """Tick-0 state: every agent awake (bootstrap), counting toward max_tick."""
    agent_ids = [spec.agent_id for spec in genesis.agents]
    max_tick = genesis.max_sim_days * genesis.ticks_per_day
    return TickState(
        run_id=genesis.run_id,
        tick=0,
        max_tick=max_tick,
        wake_set=WakeSet(tick=0, agent_ids=agent_ids),
    )


class Simulation:
    """Owns the world server and per-agent runners; advances the clock."""

    def __init__(
        self,
        run_id: str,
        world: WorldServer,
        runners: dict[str, AgentRunner],
        store_world,
    ) -> None:
        self.run_id = run_id
        self.world = world
        self.runners = runners
        self._store = store_world

    async def run_single_tick(self, state: TickState) -> TickState:
        """Advance exactly one tick through PHASE 1-5 and return the next state."""
        tick = state.tick

        # PHASE 1 — PHYSICS (deterministic, no inference)
        await self.world.apply_physics(tick)

        # PHASE 2 — PERCEIVE (only awake agents)
        perceptions = {
            agent_id: await self.world.emit_perception(agent_id, tick)
            for agent_id in state.wake_set.agent_ids
        }

        # PHASE 3 — ACT (awake agents run cognition; parked agents cost nothing)
        intents: list[Intent] = []
        acted: set[str] = set()
        scheduled = dict(state.scheduled_wakeups)
        for agent_id in state.wake_set.agent_ids:
            outcome = await self.runners[agent_id].step(perceptions[agent_id], current_tick=tick)
            if isinstance(outcome, Intent):
                intents.append(outcome)
                acted.add(agent_id)
            elif outcome.wake_at is not None:
                scheduled[agent_id] = outcome.wake_at

        # PHASE 4 — RESOLVE (deterministic order inside the world server)
        await self.world.resolve_intents(intents)

        # PHASE 5 — WAKE-SET
        next_wake = compute_wake_set(
            self._store, tick + 1, acted=acted, scheduled_wakeups=scheduled
        )
        log.info(
            "tick_complete",
            tick=tick,
            awake=len(state.wake_set.agent_ids),
            intents=len(intents),
            next_awake=len(next_wake.agent_ids),
        )
        return state.model_copy(
            update={"tick": tick + 1, "wake_set": next_wake, "scheduled_wakeups": scheduled}
        )

    async def run(self, state: TickState | None = None) -> TickState:
        """Run from ``state`` (or genesis-derived initial) until max_tick/paused."""
        assert state is not None, "provide an initial TickState (see build_simulation)"
        while state.tick < state.max_tick and not state.paused:
            state = await self.run_single_tick(state)
        return state


def default_client_factory(settings) -> ClientFactory:
    """A factory that backs every agent with a live LiteLLM client."""

    def factory(spec: AgentSpec) -> InferenceClient:  # pragma: no cover - needs live providers
        return LiteLLMClient(
            embedding_model=settings.embedding_model, vllm_base_url=settings.vllm_base_url
        )

    return factory


def build_simulation(
    genesis: GenesisConfig,
    engram: EngramStore,
    client_factory: ClientFactory,
) -> tuple[Simulation, TickState]:
    """Assemble a Simulation and its initial TickState from genesis.

    ``client_factory`` maps an AgentSpec to an InferenceClient (inject a fake in
    tests; the default routes through LiteLLM)."""
    store = build_store(genesis)
    schedule = build_schedule(genesis.scarcity)
    world = WorldServer(genesis.run_id, store, schedule, engram)

    runners: dict[str, AgentRunner] = {}
    for spec in genesis.agents:
        client = client_factory(spec)
        services = CognitionServices(
            run_id=genesis.run_id,
            agent_id=spec.agent_id,
            model_id=spec.model_id,
            provider=spec.provider,
            capability_tier=spec.capability_tier,
            inference=client,
            memory=MemoryStore(engram, client),
            reflect_every=genesis.reflect_every,
            persona_goals=tuple(spec.persona.initial_goals),
        )
        runners[spec.agent_id] = AgentRunner(
            genesis.run_id,
            spec.agent_id,
            spec.model_id,
            spec.provider,
            spec.capability_tier,
            CognitionGraph(services),
            engram,
        )

    sim = Simulation(genesis.run_id, world, runners, store)
    return sim, initial_tick_state(genesis)
