"""Phase 5 gate: 5-phase tick order, receipt ordering invariant, and the
zero-cost-idle property (parked agents run no inference)."""

from __future__ import annotations

from uuid import uuid4

from agora.engram import InMemoryEngramStore
from agora.inference import FakeInferenceClient
from agora.models.receipts import ReceiptKind
from agora.models.run import WakeSet
from agora.models.world import (
    AgentSpec,
    GenesisConfig,
    Locale,
    Resource,
    ScarcityScheduleConfig,
)
from agora.orchestrator import build_simulation

SPEAK = '{"type": "speak", "to": "broadcast", "content": "hi"}'


def _two_agent_genesis() -> GenesisConfig:
    return GenesisConfig(
        run_id=str(uuid4()),
        max_sim_days=1,
        ticks_per_day=2,
        reflect_every=6,
        agents=[
            AgentSpec(
                agent_id="a0", model_id="gemma-4-31b", provider="local-vllm", start_locale="town"
            ),
            AgentSpec(
                agent_id="a1",
                model_id="claude-sonnet-4-6",
                provider="anthropic",
                start_locale="town",
            ),
        ],
        locales=[
            Locale(
                locale_id="town",
                resources={"grain": Resource(name="grain", quantity=20.0, regen_rate=1.0)},
            )
        ],
        scarcity=ScarcityScheduleConfig(kind="fixed"),
    )


def _build():
    genesis = _two_agent_genesis()
    engram = InMemoryEngramStore()
    clients: dict[str, FakeInferenceClient] = {}

    def factory(spec):
        client = FakeInferenceClient(responder=lambda _m: SPEAK)
        clients[spec.agent_id] = client
        return client

    sim, state = build_simulation(genesis, engram, factory)
    return genesis, engram, sim, state, clients


async def test_single_tick_runs_five_phases_in_order() -> None:
    genesis, engram, sim, state, _ = _build()
    await sim.run_single_tick(state)

    receipts = await engram.all_in_order(genesis.run_id)
    phases = [(r.tick, int(r.phase)) for r in receipts]
    assert phases == sorted(phases)  # canonical ordering invariant

    by_kind_phase = {(r.kind, int(r.phase)) for r in receipts}
    assert (ReceiptKind.PHYSICS, 1) in by_kind_phase
    assert (ReceiptKind.PERCEPTION, 2) in by_kind_phase
    assert (ReceiptKind.INTENT, 3) in by_kind_phase
    assert (ReceiptKind.RESOLUTION, 4) in by_kind_phase


async def test_idle_agent_consumes_zero_inference() -> None:
    _genesis, _engram, sim, state, clients = _build()
    # Only a0 is awake this tick; a1 is parked.
    only_a0 = state.model_copy(update={"wake_set": WakeSet(tick=0, agent_ids=["a0"])})
    await sim.run_single_tick(only_a0)

    assert clients["a0"].calls  # awake agent ran cognition
    assert clients["a1"].calls == []  # parked agent made no model calls


async def test_next_wake_set_includes_engaged_agents() -> None:
    _genesis, _engram, sim, state, _ = _build()
    next_state = await sim.run_single_tick(state)
    # Both agents acted (spoke) -> both stay engaged next tick.
    assert set(next_state.wake_set.agent_ids) == {"a0", "a1"}
    assert next_state.tick == 1


async def test_tick_advances_and_physics_logged_each_tick() -> None:
    genesis, engram, sim, state, _ = _build()
    state = await sim.run_single_tick(state)
    state = await sim.run_single_tick(state)
    physics = await engram.query(genesis.run_id, kinds=frozenset({ReceiptKind.PHYSICS}))
    assert {r.tick for r in physics} == {0, 1}
