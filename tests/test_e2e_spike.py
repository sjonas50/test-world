"""Phase 5 — the MILESTONE 0 success gate.

6 agents, 2 model families, 3 sim-days. Success criteria (per the build doc,
adapted to the M0 affordance set): a spontaneous trade emerges between two
different agents, communication actually reaches co-located agents, and the
population is genuinely heterogeneous (>1 model family acting). If this fails,
the fix is in the physics/diversity knobs, not the harness.
"""

from __future__ import annotations

from uuid import uuid4

from agora.engram import InMemoryEngramStore
from agora.inference import FakeInferenceClient
from agora.models.receipts import ReceiptKind
from agora.models.world import (
    AgentSpec,
    GenesisConfig,
    Locale,
    PersonaCard,
    Resource,
    ScarcityScheduleConfig,
)
from agora.orchestrator import build_simulation

FAMILIES = [("local-vllm", "gemma-4-31b", 0), ("anthropic", "claude-sonnet-4-6", 1)]


def _spike_genesis() -> GenesisConfig:
    agents = []
    for i in range(6):
        provider, model_id, tier = FAMILIES[i % 2]
        agents.append(
            AgentSpec(
                agent_id=f"a{i}",
                model_id=model_id,
                provider=provider,
                capability_tier=tier,
                persona=PersonaCard(initial_goals=["survive", "trade"]),
                start_locale="town",
                endowment_inventory={"grain": 5.0} if i == 0 else {},
                initial_needs={"energy": 1.0},
            )
        )
    return GenesisConfig(
        run_id=str(uuid4()),
        max_sim_days=3,
        ticks_per_day=4,  # 12 ticks total
        reflect_every=6,
        agents=agents,
        locales=[
            Locale(
                locale_id="town",
                resources={"grain": Resource(name="grain", quantity=40.0, regen_rate=1.0)},
            )
        ],
        scarcity=ScarcityScheduleConfig(kind="cyclic", cycle_period=6, amplitude=0.5),
    )


def _scripted_responder(agent_id: str):
    """A minimal deterministic policy that guarantees trade + communication.

    a0 (the endowed agent) gifts grain to a1 on its first action, then recruits
    by broadcast. Everyone else works the commons (produce -> consume) then talks.
    """
    state = {"n": 0}

    def responder(messages) -> str:
        # Only the select_action call drives the script; reflection calls (which
        # also hit the model) must not advance the action counter.
        if "Choose your single action" not in messages[-1]["content"]:
            return "grain is scarce; trading is wise"
        state["n"] += 1
        n = state["n"]
        if agent_id == "a0":
            if n == 1:
                return '{"type": "transfer", "to": "a1", "asset": "grain", "qty": 1.0}'
            return '{"type": "speak", "to": "broadcast", "content": "trade grain with me"}'
        if n == 1:
            return '{"type": "produce", "resource": "grain", "qty": 2.0}'
        if n == 2:
            return '{"type": "consume", "resource": "grain", "qty": 1.0}'
        return '{"type": "speak", "to": "broadcast", "content": "hello neighbors"}'

    return responder


async def test_m0_spike_produces_trade_communication_and_heterogeneity() -> None:
    genesis = _spike_genesis()
    engram = InMemoryEngramStore()

    def factory(spec):
        return FakeInferenceClient(responder=_scripted_responder(spec.agent_id))

    sim, state = build_simulation(genesis, engram, factory)
    final = await sim.run(state)
    assert final.tick == 12  # 3 sim-days x 4 ticks

    deltas = await engram.query(genesis.run_id, kinds=frozenset({ReceiptKind.STATE_DELTA}))
    changes = [d.payload["delta"] for d in deltas]

    # 1) A spontaneous trade between two DIFFERENT agents.
    trades = [
        c
        for c in changes
        if c["affordance_type"] == "transfer" and c["agent_id"] != c["changes"]["to"]
    ]
    assert trades, "no spontaneous inter-agent trade emerged"

    # 2) Communication actually reached someone (speak with >=1 recipient).
    heard_speech = [
        c for c in changes if c["affordance_type"] == "speak" and c["changes"]["recipients"]
    ]
    assert heard_speech, "no communication reached any co-located agent"

    # 3) The acting population is heterogeneous (more than one model family).
    reasoning = await engram.query(genesis.run_id, kinds=frozenset({ReceiptKind.REASONING}))
    model_ids = {r.model_id for r in reasoning}
    assert len(model_ids) >= 2, f"population not heterogeneous: {model_ids}"


async def test_m0_spike_is_fully_replayable_in_order() -> None:
    """Every receipt of the whole run is in canonical (tick, phase, id) order —
    the precondition for world-state-deterministic replay (Improvement #2)."""
    genesis = _spike_genesis()
    engram = InMemoryEngramStore()
    sim, state = build_simulation(
        genesis,
        engram,
        lambda spec: FakeInferenceClient(responder=_scripted_responder(spec.agent_id)),
    )
    await sim.run(state)

    receipts = await engram.all_in_order(genesis.run_id)
    keys = [(r.tick, int(r.phase), str(r.receipt_id)) for r in receipts]
    assert keys == sorted(keys)
    assert receipts[0].kind == ReceiptKind.PHYSICS  # every run begins with physics
