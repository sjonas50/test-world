"""Phase 6 gate: replay determinism (Research Improvement #2).

World-state replay must reproduce STATE_DELTAs exactly; cognition replay is
validated by embedding cosine similarity, not string equality."""

from __future__ import annotations

from uuid import uuid4

import pytest

from agora.engram import InMemoryEngramStore
from agora.inference import FakeInferenceClient
from agora.models.world import (
    AgentSpec,
    GenesisConfig,
    Locale,
    Resource,
    ScarcityScheduleConfig,
)
from agora.orchestrator import build_simulation
from agora.replay import ReplayEngine, cognition_equivalent


def _genesis(kind: str = "stochastic") -> GenesisConfig:
    return GenesisConfig(
        run_id=str(uuid4()),
        max_sim_days=2,
        ticks_per_day=4,
        reflect_every=6,
        agents=[
            AgentSpec(
                agent_id=f"a{i}",
                model_id="gemma-4-31b" if i % 2 else "claude-sonnet-4-6",
                provider="local-vllm" if i % 2 else "anthropic",
                start_locale="town",
                endowment_inventory={"grain": 5.0} if i == 0 else {},
                initial_needs={"energy": 1.0},
            )
            for i in range(4)
        ],
        locales=[
            Locale(
                locale_id="town",
                resources={"grain": Resource(name="grain", quantity=40.0, regen_rate=1.0)},
            )
        ],
        scarcity=ScarcityScheduleConfig(kind=kind, seed=123, shock_rate=0.3, shock_magnitude=0.4),
    )


def _responder(_messages) -> str:
    if "Choose your single action" not in _messages[-1]["content"]:
        return "noted"
    return '{"type": "produce", "resource": "grain", "qty": 1.0}'


async def _run(genesis: GenesisConfig) -> InMemoryEngramStore:
    engram = InMemoryEngramStore()
    sim, state = build_simulation(
        genesis, engram, lambda spec: FakeInferenceClient(responder=_responder)
    )
    await sim.run(state)
    return engram


async def test_world_state_replay_is_bit_identical() -> None:
    genesis = _genesis(kind="stochastic")
    engram = await _run(genesis)

    report = await ReplayEngine(engram).replay_world(genesis)
    assert report.world_state_deterministic, report.first_mismatch
    assert report.original_delta_count == report.replayed_delta_count
    assert report.original_delta_count > 0


async def test_replay_detects_a_divergent_run() -> None:
    # Replaying run A's receipts under a genesis with starved resources must NOT
    # reproduce the deltas (harvests get capped differently) — the check has teeth.
    genesis_a = _genesis(kind="stochastic")
    engram = await _run(genesis_a)

    starved = genesis_a.model_copy(deep=True)
    starved.locales[0].resources["grain"].quantity = 2.0  # far less than what A had
    starved.locales[0].resources["grain"].regen_rate = 0.0
    report = await ReplayEngine(engram).replay_world(starved)
    # Different initial resource -> harvested amounts diverge -> not deterministic.
    assert not report.world_state_deterministic


async def test_cognition_equivalence_by_cosine_not_string() -> None:
    client = FakeInferenceClient()
    # Identical text -> cosine 1.0 >= threshold (equivalent despite re-derivation).
    ok, sim = await cognition_equivalent(
        "trade grain now", "trade grain now", client, threshold=0.92
    )
    assert ok and sim == pytest.approx(1.0)
    # Very different text -> below threshold (the hash-embedder makes them distinct).
    ok2, _sim2 = await cognition_equivalent(
        "trade grain now", "completely unrelated zzz", client, threshold=0.92
    )
    assert not ok2
