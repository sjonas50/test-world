"""Phase 6: observation plane — social-graph edges, Leiden factions, metrics."""

from __future__ import annotations

import pytest

from agora.observation import (
    SocialEdge,
    economy_summary,
    gini,
    run_leiden,
)
from agora.observation.graph_sync import build_social_edges


def test_leiden_finds_two_clear_communities() -> None:
    # Two dense cliques joined by a single bridge edge -> two communities.
    cluster_a = [("a1", "a2"), ("a2", "a3"), ("a3", "a1")]
    cluster_b = [("b1", "b2"), ("b2", "b3"), ("b3", "b1")]
    bridge = [("a1", "b1")]
    edges = [SocialEdge(src=s, dst=d, kind="speak") for s, d in cluster_a + cluster_b + bridge]

    result = run_leiden(edges)
    assert result.n_communities == 2
    # Members of cluster A share a community distinct from cluster B.
    assert result.communities["a2"] == result.communities["a3"]
    assert result.communities["b2"] == result.communities["b3"]
    assert result.communities["a2"] != result.communities["b2"]
    assert result.modularity > 0.0


def test_leiden_empty_graph() -> None:
    result = run_leiden([])
    assert result.n_communities == 0
    assert result.communities == {}


def test_gini_equal_and_unequal() -> None:
    assert gini([1, 1, 1, 1]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 100]) > 0.6  # highly concentrated
    assert gini([]) == 0.0


async def test_build_social_edges_and_economy_from_a_run() -> None:
    from uuid import uuid4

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

    genesis = GenesisConfig(
        run_id=str(uuid4()),
        max_sim_days=2,
        ticks_per_day=3,
        agents=[
            AgentSpec(
                agent_id="a0",
                model_id="m",
                provider="local-vllm",
                start_locale="town",
                endowment_inventory={"grain": 9.0},
            ),
            AgentSpec(agent_id="a1", model_id="m", provider="local-vllm", start_locale="town"),
        ],
        locales=[
            Locale(locale_id="town", resources={"grain": Resource(name="grain", quantity=9.0)})
        ],
        scarcity=ScarcityScheduleConfig(kind="fixed"),
    )

    def responder(messages) -> str:
        if "Choose your single action" not in messages[-1]["content"]:
            return "noted"
        return '{"type": "transfer", "to": "a1", "asset": "grain", "qty": 1.0}'

    engram = InMemoryEngramStore()
    sim, state = build_simulation(
        genesis, engram, lambda spec: FakeInferenceClient(responder=responder)
    )
    await sim.run(state)

    edges = await build_social_edges(engram, genesis.run_id)
    assert any(e.kind == "transfer" and e.src == "a0" and e.dst == "a1" for e in edges)

    econ = await economy_summary(engram, genesis.run_id)
    assert econ["transfers"] >= 1
    assert econ["transfer_volume"] >= 1.0
