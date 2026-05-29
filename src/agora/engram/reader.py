"""Typed read helpers over an :class:`EngramStore`.

Serves all three read roles: per-agent episodic memory (``memory_candidates``),
audit/replay (``in_order``), and observation (``by_kind``).
"""

from __future__ import annotations

from uuid import UUID

from agora.engram.store import EngramStore
from agora.models.receipts import MEMORY_KINDS, ReceiptKind, ReceiptOut


class EngramReader:
    """Convenience queries over the append-only log."""

    def __init__(self, store: EngramStore) -> None:
        self._store = store

    async def get(self, receipt_id: UUID) -> ReceiptOut | None:
        return await self._store.get(receipt_id)

    async def by_agent(
        self, run_id: str, agent_id: str, *, kinds: frozenset[ReceiptKind] | None = None
    ) -> list[ReceiptOut]:
        return await self._store.query(run_id, agent_id=agent_id, kinds=kinds)

    async def by_kind(self, run_id: str, kind: ReceiptKind) -> list[ReceiptOut]:
        return await self._store.query(run_id, kinds=frozenset({kind}))

    async def by_tick(self, run_id: str, tick: int) -> list[ReceiptOut]:
        return await self._store.query(run_id, tick=tick)

    async def memory_candidates(self, run_id: str, agent_id: str) -> list[ReceiptOut]:
        """The agent's own memory-eligible receipts (PERCEPTION/REASONING/REFLECTION)."""
        return await self._store.query(run_id, agent_id=agent_id, kinds=MEMORY_KINDS)

    async def in_order(self, run_id: str) -> list[ReceiptOut]:
        """All receipts for a run in canonical (tick, phase, id) order — for replay."""
        return await self._store.all_in_order(run_id)
