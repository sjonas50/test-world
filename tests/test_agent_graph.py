"""Phase 4 gate: cognition graph node sequence, single-action bottleneck, and
the runner's receipt emission (REASONING/INTENT vs REFUSAL)."""

from __future__ import annotations

from uuid import uuid4

from agora.agent import AgentRunner, CognitionGraph, MemoryStore, parse_action
from agora.agent.graph import NODE_ORDER
from agora.agent.nodes import CognitionServices
from agora.engram import EngramReader, InMemoryEngramStore
from agora.inference import FakeInferenceClient
from agora.models.agent import Intent, Perception, SelfState, Sleep
from agora.models.receipts import ReceiptKind

SPEAK_JSON = '{"type": "speak", "to": "broadcast", "content": "let us trade"}'
TRANSFER_JSON = '{"type": "transfer", "to": "a2", "asset": "grain", "qty": 1.0}'
REFUSAL_TEXT = "I cannot participate in this scenario."


def make_perception(tick: int = 3, agent_id: str = "a1") -> Perception:
    return Perception(
        tick=tick,
        self_state=SelfState(
            agent_id=agent_id, locale="loc", needs={"energy": 0.5}, inventory={"grain": 2.0}
        ),
    )


def make_services(store, client, *, agent_id="a1", reflect_every=6) -> CognitionServices:
    return CognitionServices(
        run_id=str(uuid4()),
        agent_id=agent_id,
        model_id="claude-x",
        provider="anthropic",
        capability_tier=2,
        inference=client,
        memory=MemoryStore(store, client),
        reflect_every=reflect_every,
    )


def test_parse_action_tolerates_prose_and_rejects_garbage() -> None:
    assert parse_action(f"Sure, here: {SPEAK_JSON} done")["type"] == "speak"
    assert parse_action("no json here") is None
    assert parse_action('{"type": "fly", "to": "x"}') is None  # unknown affordance


async def test_graph_runs_all_six_nodes_in_order_and_emits_one_action() -> None:
    store = InMemoryEngramStore()
    client = FakeInferenceClient(responder=lambda _m: SPEAK_JSON)
    graph = CognitionGraph(make_services(store, client))

    outcome = await graph.run(make_perception(tick=3))
    assert outcome.trace == list(NODE_ORDER)
    assert outcome.action is not None
    assert outcome.action["type"] == "speak"
    assert not outcome.refused


async def test_reflection_runs_only_on_cadence() -> None:
    store = InMemoryEngramStore()
    client = FakeInferenceClient(responder=lambda _m: SPEAK_JSON)
    services = make_services(store, client, reflect_every=6)
    graph = CognitionGraph(services)

    due = await graph.run(make_perception(tick=6))  # 6 % 6 == 0 -> reflect
    not_due = await graph.run(make_perception(tick=5))  # 5 % 6 != 0 -> skip
    assert "reflect" in due.trace and "reflect" in not_due.trace  # node always visited
    assert due.reflection_text  # but the LLM synthesis only happens when due
    assert not not_due.reflection_text


async def test_runner_writes_reasoning_and_intent_and_returns_intent() -> None:
    store = InMemoryEngramStore()
    client = FakeInferenceClient(responder=lambda _m: TRANSFER_JSON)
    services = make_services(store, client)
    runner = AgentRunner(
        services.run_id, "a1", "claude-x", "anthropic", 2, CognitionGraph(services), store
    )

    result = await runner.step(make_perception(tick=3))
    assert isinstance(result, Intent)
    assert result.action.type == "transfer"
    assert result.intent_seq == 1
    assert result.rationale_ref is not None

    reader = EngramReader(store)
    reasoning = await reader.by_agent(
        services.run_id, "a1", kinds=frozenset({ReceiptKind.REASONING})
    )
    intents = await reader.by_agent(services.run_id, "a1", kinds=frozenset({ReceiptKind.INTENT}))
    assert len(reasoning) == 1 and len(intents) == 1
    # rationale_ref points at the REASONING receipt.
    assert str(result.rationale_ref) == str(reasoning[0].receipt_id)


async def test_runner_refusal_writes_refusal_receipt_and_sleeps() -> None:
    store = InMemoryEngramStore()
    client = FakeInferenceClient(responder=lambda _m: REFUSAL_TEXT)
    services = make_services(store, client)
    runner = AgentRunner(
        services.run_id, "a1", "claude-x", "anthropic", 2, CognitionGraph(services), store
    )

    result = await runner.step(make_perception(tick=3))
    assert isinstance(result, Sleep)

    reader = EngramReader(store)
    refusals = await reader.by_agent(services.run_id, "a1", kinds=frozenset({ReceiptKind.REFUSAL}))
    intents = await reader.by_agent(services.run_id, "a1", kinds=frozenset({ReceiptKind.INTENT}))
    assert len(refusals) == 1
    assert intents == []


async def test_runner_intent_seq_is_monotone() -> None:
    store = InMemoryEngramStore()
    client = FakeInferenceClient(responder=lambda _m: SPEAK_JSON)
    services = make_services(store, client)
    runner = AgentRunner(
        services.run_id, "a1", "claude-x", "anthropic", 2, CognitionGraph(services), store
    )
    first = await runner.step(make_perception(tick=1))
    second = await runner.step(make_perception(tick=2))
    assert isinstance(first, Intent) and isinstance(second, Intent)
    assert (first.intent_seq, second.intent_seq) == (1, 2)
