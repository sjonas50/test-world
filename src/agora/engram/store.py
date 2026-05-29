"""Engram storage backends.

The append-only log has one logical contract (:class:`EngramStore`) and two
implementations: :class:`PostgresEngramStore` (the real substrate, asyncpg +
pgvector) and :class:`InMemoryEngramStore` (faithful append-only semantics for
fast, hermetic tests). Neither exposes any way to mutate or delete a stored
receipt's content — the only post-write mutation is populating the derived
``payload_embedding`` index column.
"""

from __future__ import annotations

import abc
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from agora.models.receipts import MEMORY_KINDS, ReceiptIn, ReceiptKind, ReceiptOut

MIGRATION_SQL = (Path(__file__).parent / "migrations" / "0001_initial.sql").read_text()

# Canonical replay/read ordering within a run: tick, then phase, then the
# deterministic per-store insertion sequence (NOT the random receipt_id).
_ORDER_KEY = lambda r: (r.tick, int(r.phase), r.seq)  # noqa: E731


class EngramStore(abc.ABC):
    """Append-only receipt store. Reads serve memory, audit, and observation."""

    @abc.abstractmethod
    async def append(self, receipt: ReceiptIn) -> ReceiptOut:
        """Append one receipt, assigning id/content_hash/created_at."""

    async def append_many(self, receipts: list[ReceiptIn]) -> list[ReceiptOut]:
        """Append a batch in order. Default: sequential appends; overridable."""
        return [await self.append(r) for r in receipts]

    @abc.abstractmethod
    async def get(self, receipt_id: UUID) -> ReceiptOut | None:
        """Fetch a single receipt by id."""

    @abc.abstractmethod
    async def query(
        self,
        run_id: str,
        *,
        agent_id: str | None = None,
        kinds: frozenset[ReceiptKind] | None = None,
        tick: int | None = None,
    ) -> list[ReceiptOut]:
        """Return receipts for a run matching the given filters, in canonical order."""

    @abc.abstractmethod
    async def all_in_order(self, run_id: str) -> list[ReceiptOut]:
        """Return every receipt for a run in canonical (tick, phase, id) order."""

    @abc.abstractmethod
    async def set_embedding(self, receipt_id: UUID, embedding: list[float]) -> None:
        """Populate the derived payload_embedding for a memory receipt."""

    @abc.abstractmethod
    async def pending_embeddings(self, run_id: str, limit: int = 100) -> list[ReceiptOut]:
        """Memory-eligible receipts that still lack an embedding."""

    @abc.abstractmethod
    async def get_embedding(self, receipt_id: UUID) -> list[float] | None:
        """Return the stored embedding for a receipt, or None if not yet set."""


def _finalize(receipt: ReceiptIn) -> ReceiptOut:
    """Assign server fields to an incoming receipt."""
    return ReceiptOut(
        **receipt.model_dump(),
        receipt_id=uuid4(),
        content_hash=receipt.compute_hash(),
        created_at=datetime.now(UTC),
    )


class InMemoryEngramStore(EngramStore):
    """In-process append-only store. Used for tests and the M0 single-process spike."""

    def __init__(self) -> None:
        self._receipts: list[ReceiptOut] = []
        self._by_id: dict[UUID, ReceiptOut] = {}
        self._embeddings: dict[UUID, list[float]] = {}

    async def append(self, receipt: ReceiptIn) -> ReceiptOut:
        out = _finalize(receipt)
        out.seq = len(self._receipts)  # monotonic insertion sequence
        self._receipts.append(out)
        self._by_id[out.receipt_id] = out
        return out

    async def get(self, receipt_id: UUID) -> ReceiptOut | None:
        return self._by_id.get(receipt_id)

    async def query(
        self,
        run_id: str,
        *,
        agent_id: str | None = None,
        kinds: frozenset[ReceiptKind] | None = None,
        tick: int | None = None,
    ) -> list[ReceiptOut]:
        rows = [
            r
            for r in self._receipts
            if r.run_id == run_id
            and (agent_id is None or r.agent_id == agent_id)
            and (kinds is None or r.kind in kinds)
            and (tick is None or r.tick == tick)
        ]
        return sorted(rows, key=_ORDER_KEY)

    async def all_in_order(self, run_id: str) -> list[ReceiptOut]:
        return sorted((r for r in self._receipts if r.run_id == run_id), key=_ORDER_KEY)

    async def set_embedding(self, receipt_id: UUID, embedding: list[float]) -> None:
        if receipt_id not in self._by_id:
            raise KeyError(f"unknown receipt_id {receipt_id}")
        self._embeddings[receipt_id] = embedding

    async def pending_embeddings(self, run_id: str, limit: int = 100) -> list[ReceiptOut]:
        rows = [
            r
            for r in await self.query(run_id, kinds=MEMORY_KINDS)
            if r.receipt_id not in self._embeddings
        ]
        return rows[:limit]

    async def get_embedding(self, receipt_id: UUID) -> list[float] | None:
        return self._embeddings.get(receipt_id)


class PostgresEngramStore(EngramStore):
    """asyncpg-backed append-only store with pgvector embeddings.

    Construct via :meth:`connect`. Issues only INSERTs plus a single UPDATE to
    populate the derived ``payload_embedding`` column — receipt content is never
    mutated or deleted.
    """

    def __init__(self, pool) -> None:  # asyncpg.Pool
        self._pool = pool

    @classmethod
    async def connect(cls, dsn: str, *, min_size: int = 1, max_size: int = 10):
        """Open a connection pool and register the pgvector type."""
        import asyncpg  # local import: only needed when a live DB is used
        from pgvector.asyncpg import register_vector

        async def _init(conn) -> None:
            await register_vector(conn)

        pool = await asyncpg.create_pool(dsn, min_size=min_size, max_size=max_size, init=_init)
        return cls(pool)

    async def migrate(self) -> None:
        """Apply the initial schema (idempotent)."""
        async with self._pool.acquire() as conn:
            await conn.execute(MIGRATION_SQL)

    async def close(self) -> None:
        await self._pool.close()

    @staticmethod
    def _row_to_receipt(row) -> ReceiptOut:
        import json

        payload = row["payload"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return ReceiptOut(
            receipt_id=row["receipt_id"],
            seq=row["seq"],
            run_id=str(row["run_id"]),
            tick=row["tick"],
            kind=ReceiptKind(row["kind"]),
            phase=row["phase"],
            payload=payload,
            agent_id=row["agent_id"],
            model_id=row["model_id"],
            provider=row["provider"],
            capability_tier=row["capability_tier"],
            model_provenance=row["model_provenance"],
            parents=list(row["parents"]),
            content_hash=bytes(row["content_hash"]),
            sig=bytes(row["sig"]) if row["sig"] is not None else None,
            created_at=row["created_at"],
        )

    async def append(self, receipt: ReceiptIn) -> ReceiptOut:
        out = _finalize(receipt)
        await self._insert(out)
        return out

    async def append_many(self, receipts: list[ReceiptIn]) -> list[ReceiptOut]:
        outs = [_finalize(r) for r in receipts]
        async with self._pool.acquire() as conn, conn.transaction():
            for out in outs:
                await self._insert(out, conn=conn)
        return outs

    async def _insert(self, out: ReceiptOut, *, conn=None) -> None:
        import json

        sql = """
            INSERT INTO agora_receipt
                (receipt_id, run_id, tick, kind, agent_id, model_id, provider,
                 capability_tier, model_provenance, phase, payload, parents,
                 content_hash, sig, created_at)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11::jsonb,$12,$13,$14,$15)
        """
        args = (
            out.receipt_id,
            UUID(out.run_id),
            out.tick,
            str(out.kind),
            out.agent_id,
            out.model_id,
            out.provider,
            out.capability_tier,
            out.model_provenance,
            int(out.phase),
            json.dumps(out.payload, default=str),
            out.parents,
            out.content_hash,
            out.sig,
            out.created_at,
        )
        sql += " RETURNING seq"
        if conn is not None:
            out.seq = await conn.fetchval(sql, *args)
        else:
            async with self._pool.acquire() as c:
                out.seq = await c.fetchval(sql, *args)

    async def get(self, receipt_id: UUID) -> ReceiptOut | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM agora_receipt WHERE receipt_id = $1", receipt_id
            )
        return self._row_to_receipt(row) if row else None

    async def query(
        self,
        run_id: str,
        *,
        agent_id: str | None = None,
        kinds: frozenset[ReceiptKind] | None = None,
        tick: int | None = None,
    ) -> list[ReceiptOut]:
        clauses = ["run_id = $1"]
        args: list = [UUID(run_id)]
        if agent_id is not None:
            args.append(agent_id)
            clauses.append(f"agent_id = ${len(args)}")
        if kinds is not None:
            args.append([str(k) for k in kinds])
            clauses.append(f"kind = ANY(${len(args)})")
        if tick is not None:
            args.append(tick)
            clauses.append(f"tick = ${len(args)}")
        sql = f"SELECT * FROM agora_receipt WHERE {' AND '.join(clauses)} ORDER BY tick, phase, seq"
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *args)
        return [self._row_to_receipt(r) for r in rows]

    async def all_in_order(self, run_id: str) -> list[ReceiptOut]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM agora_receipt WHERE run_id = $1 ORDER BY tick, phase, seq",
                UUID(run_id),
            )
        return [self._row_to_receipt(r) for r in rows]

    async def set_embedding(self, receipt_id: UUID, embedding: list[float]) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE agora_receipt SET payload_embedding = $2 WHERE receipt_id = $1",
                receipt_id,
                embedding,
            )

    async def get_embedding(self, receipt_id: UUID) -> list[float] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT payload_embedding FROM agora_receipt WHERE receipt_id = $1", receipt_id
            )
        if row is None or row["payload_embedding"] is None:
            return None
        return list(row["payload_embedding"])

    async def pending_embeddings(self, run_id: str, limit: int = 100) -> list[ReceiptOut]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM agora_receipt WHERE run_id = $1 AND kind = ANY($2) "
                "AND payload_embedding IS NULL ORDER BY tick, phase, seq LIMIT $3",
                UUID(run_id),
                [str(k) for k in MEMORY_KINDS],
                limit,
            )
        return [self._row_to_receipt(r) for r in rows]
