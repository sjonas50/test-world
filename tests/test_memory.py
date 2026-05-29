"""Phase 4 gate: Smallville memory scoring and retrieval."""

from __future__ import annotations

from uuid import uuid4

import pytest

from agora.agent.memory import MemoryStore, cosine, importance_of
from agora.engram import EmbeddingWorker, InMemoryEngramStore
from agora.inference import FakeInferenceClient
from agora.models.common import Phase
from agora.models.receipts import ReceiptIn, ReceiptKind


def test_cosine_basics() -> None:
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([], [1, 2]) == 0.0
    assert cosine([1, 2], [1, 2, 3]) == 0.0  # mismatched lengths


def test_importance_uses_explicit_then_default() -> None:
    explicit = ReceiptIn(
        run_id="r",
        tick=1,
        kind=ReceiptKind.PERCEPTION,
        phase=Phase.PERCEIVE,
        payload={"importance": 0.9},
    )
    # importance_of takes a ReceiptOut; fabricate via model_copy on a finalized one.
    from agora.engram.store import _finalize

    assert importance_of(_finalize(explicit)) == pytest.approx(0.9)
    default = _finalize(
        ReceiptIn(run_id="r", tick=1, kind=ReceiptKind.REFLECTION, phase=Phase.ACT, payload={})
    )
    assert importance_of(default) == pytest.approx(0.8)


async def _seed(store: InMemoryEngramStore, run_id: str, agent_id: str) -> None:
    # A recent, important reflection vs. an old, low-importance perception.
    await store.append(
        ReceiptIn(
            run_id=run_id,
            tick=10,
            kind=ReceiptKind.REFLECTION,
            phase=Phase.ACT,
            agent_id=agent_id,
            payload={"text": "grain is scarce; trade for it", "beliefs": [], "importance": 0.9},
        )
    )
    await store.append(
        ReceiptIn(
            run_id=run_id,
            tick=1,
            kind=ReceiptKind.PERCEPTION,
            phase=Phase.PERCEIVE,
            agent_id=agent_id,
            payload={"perception": {"inbox": [{"content": "hello neighbor"}]}, "importance": 0.1},
        )
    )


async def test_retrieve_ranks_recent_important_first() -> None:
    store = InMemoryEngramStore()
    run_id, agent_id = str(uuid4()), "a1"
    await _seed(store, run_id, agent_id)

    client = FakeInferenceClient()
    # Populate embeddings so the relevance term is exercised.
    worker = EmbeddingWorker(store, client.embed, batch_size=8)
    await worker.drain(run_id)

    memory = MemoryStore(store, client, alpha=0.4, beta=0.4, gamma=0.2)
    results = await memory.retrieve(
        run_id, agent_id, "what about grain?", current_tick=11, top_k=10
    )

    assert len(results) == 2
    # The recent, high-importance reflection should outrank the old perception.
    assert "grain" in results[0].text
    assert results[0].score > results[1].score


async def test_retrieve_empty_when_no_memories() -> None:
    store = InMemoryEngramStore()
    memory = MemoryStore(store, FakeInferenceClient())
    assert await memory.retrieve(str(uuid4()), "a1", "q", current_tick=1) == []


async def test_recency_decays_with_tick_distance() -> None:
    store = InMemoryEngramStore()
    run_id, agent_id = str(uuid4()), "a1"
    await _seed(store, run_id, agent_id)
    client = FakeInferenceClient()
    memory = MemoryStore(store, client, alpha=1.0, beta=0.0, gamma=0.0)

    near = await memory.retrieve(run_id, agent_id, "q", current_tick=10, top_k=10)
    far = await memory.retrieve(run_id, agent_id, "q", current_tick=1000, top_k=10)
    near_scores = {m.receipt.receipt_id: m.recency for m in near}
    far_scores = {m.receipt.receipt_id: m.recency for m in far}
    # Every memory is less recent (lower recency) when current_tick is far away.
    for rid, recency in far_scores.items():
        assert recency <= near_scores[rid]


async def test_write_importance_parses_number() -> None:
    client = FakeInferenceClient(responder=lambda _m: "0.7")
    memory = MemoryStore(store=InMemoryEngramStore(), inference=client)
    assert await memory.write_importance("a pivotal event") == pytest.approx(0.7)
    # Non-numeric model output falls back to a neutral 0.5.
    client2 = FakeInferenceClient(responder=lambda _m: "very important indeed")
    memory2 = MemoryStore(store=InMemoryEngramStore(), inference=client2)
    assert await memory2.write_importance("x") == pytest.approx(0.5)
