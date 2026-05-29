"""Phase 2 gate: append-only log round-trips, scoped writes, ordering, and the
embedding pipeline. Runs against the in-memory store always, and against
Postgres when DATABASE_URL is reachable (skipped otherwise)."""

from __future__ import annotations

import os
from uuid import uuid4

import pytest

from agora.engram import (
    EmbeddingWorker,
    EngramReader,
    EngramWriter,
    InMemoryEngramStore,
    PostgresEngramStore,
    ScopeError,
)
from agora.models.common import Phase
from agora.models.receipts import MEMORY_KINDS, ReceiptIn, ReceiptKind

PG_DSN = os.environ.get("AGORA_TEST_DATABASE_URL", "postgresql://agora:agora@localhost:5432/agora")


def make_receipt(
    run_id: str, *, tick: int, kind: ReceiptKind, phase: Phase, agent_id=None, payload=None
):
    return ReceiptIn(
        run_id=run_id,
        tick=tick,
        kind=kind,
        phase=phase,
        agent_id=agent_id,
        payload=payload or {"note": f"{kind}@{tick}"},
    )


@pytest.fixture(params=["memory", "postgres"])
async def store(request):
    """Yield each available store backend; skip Postgres if unreachable."""
    if request.param == "memory":
        yield InMemoryEngramStore()
        return
    try:
        pg = await PostgresEngramStore.connect(PG_DSN)
        await pg.migrate()
    except Exception as exc:  # pragma: no cover - depends on local infra
        pytest.skip(f"postgres not reachable: {exc}")
    try:
        yield pg
    finally:
        await pg.close()


async def test_append_assigns_server_fields_and_hash(store) -> None:
    run_id = str(uuid4())
    r = make_receipt(run_id, tick=1, kind=ReceiptKind.PHYSICS, phase=Phase.PHYSICS)
    out = await store.append(r)
    assert out.receipt_id is not None
    assert out.created_at is not None
    assert out.content_hash == r.compute_hash()
    # Round trip by id.
    fetched = await store.get(out.receipt_id)
    assert fetched is not None
    assert fetched.payload == r.payload
    assert fetched.content_hash == out.content_hash


async def test_query_filters(store) -> None:
    run_id = str(uuid4())
    await store.append(make_receipt(run_id, tick=1, kind=ReceiptKind.PHYSICS, phase=Phase.PHYSICS))
    await store.append(
        make_receipt(run_id, tick=1, kind=ReceiptKind.INTENT, phase=Phase.ACT, agent_id="a1")
    )
    await store.append(
        make_receipt(run_id, tick=2, kind=ReceiptKind.INTENT, phase=Phase.ACT, agent_id="a2")
    )

    by_agent = await store.query(run_id, agent_id="a1")
    assert [r.agent_id for r in by_agent] == ["a1"]

    by_kind = await store.query(run_id, kinds=frozenset({ReceiptKind.INTENT}))
    assert len(by_kind) == 2

    by_tick = await store.query(run_id, tick=2)
    assert len(by_tick) == 1 and by_tick[0].agent_id == "a2"


async def test_all_in_order_is_sorted(store) -> None:
    run_id = str(uuid4())
    # Insert out of order; expect canonical (tick, phase, id) ordering back.
    await store.append(make_receipt(run_id, tick=2, kind=ReceiptKind.PHYSICS, phase=Phase.PHYSICS))
    await store.append(
        make_receipt(run_id, tick=1, kind=ReceiptKind.RESOLUTION, phase=Phase.RESOLVE)
    )
    await store.append(make_receipt(run_id, tick=1, kind=ReceiptKind.PHYSICS, phase=Phase.PHYSICS))

    ordered = await store.all_in_order(run_id)
    keys = [(r.tick, int(r.phase)) for r in ordered]
    assert keys == sorted(keys)
    assert keys[0] == (1, int(Phase.PHYSICS))


async def test_memory_candidates_only_memory_kinds(store) -> None:
    run_id = str(uuid4())
    await store.append(
        make_receipt(
            run_id, tick=1, kind=ReceiptKind.PERCEPTION, phase=Phase.PERCEIVE, agent_id="a1"
        )
    )
    await store.append(
        make_receipt(run_id, tick=1, kind=ReceiptKind.INTENT, phase=Phase.ACT, agent_id="a1")
    )
    reader = EngramReader(store)
    cands = await reader.memory_candidates(run_id, "a1")
    assert {r.kind for r in cands} <= MEMORY_KINDS
    assert all(r.kind != ReceiptKind.INTENT for r in cands)


async def test_embedding_pipeline(store) -> None:
    run_id = str(uuid4())
    await store.append(
        make_receipt(
            run_id,
            tick=1,
            kind=ReceiptKind.REFLECTION,
            phase=Phase.ACT,
            agent_id="a1",
            payload={"text": "I believe grain is scarce", "beliefs": []},
        )
    )
    pending_before = await store.pending_embeddings(run_id)
    assert len(pending_before) == 1

    async def fake_embed(texts: list[str]) -> list[list[float]]:
        return [[float(len(t))] + [0.0] * 1535 for t in texts]

    worker = EmbeddingWorker(store, fake_embed, batch_size=8)
    embedded = await worker.drain(run_id)
    assert embedded == 1
    pending_after = await store.pending_embeddings(run_id)
    assert pending_after == []


# --- Writer scope enforcement (in-memory only; logic is backend-independent) ---


async def test_world_writer_rejects_agent_kinds() -> None:
    store = InMemoryEngramStore()
    writer = EngramWriter.for_world(store)
    run_id = str(uuid4())
    # World may write PHYSICS.
    await writer.append(make_receipt(run_id, tick=1, kind=ReceiptKind.PHYSICS, phase=Phase.PHYSICS))
    # World may NOT forge a REASONING receipt.
    with pytest.raises(ScopeError):
        await writer.append(
            make_receipt(run_id, tick=1, kind=ReceiptKind.REASONING, phase=Phase.ACT, agent_id="a1")
        )


async def test_agent_writer_cannot_write_for_another_agent() -> None:
    store = InMemoryEngramStore()
    writer = EngramWriter.for_agent(store, "a1")
    run_id = str(uuid4())
    await writer.append(
        make_receipt(run_id, tick=1, kind=ReceiptKind.REASONING, phase=Phase.ACT, agent_id="a1")
    )
    with pytest.raises(ScopeError):
        await writer.append(
            make_receipt(run_id, tick=1, kind=ReceiptKind.REASONING, phase=Phase.ACT, agent_id="a2")
        )


def test_store_exposes_no_delete_or_update_api() -> None:
    """Append-only: there is no public method to delete or rewrite content."""
    store = InMemoryEngramStore()
    assert not hasattr(store, "delete")
    assert not hasattr(store, "update")
    assert not hasattr(store, "remove")
