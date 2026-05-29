"""Scoped append facade over an :class:`EngramStore`.

The world server holds a writer scoped to world receipt kinds; each agent holds
a writer scoped to its own reasoning/intent/reflection/refusal receipts. The
scope is enforced here so a misbehaving component cannot forge, say, a
``STATE_DELTA`` it has no authority to write.
"""

from __future__ import annotations

from agora.engram.store import EngramStore
from agora.models.receipts import ReceiptIn, ReceiptKind, ReceiptOut

# Kinds the authoritative world server may write.
WORLD_KINDS: frozenset[ReceiptKind] = frozenset(
    {
        ReceiptKind.PHYSICS,
        ReceiptKind.PERCEPTION,
        ReceiptKind.RESOLUTION,
        ReceiptKind.STATE_DELTA,
    }
)

# Kinds an agent may write about itself.
AGENT_KINDS: frozenset[ReceiptKind] = frozenset(
    {
        ReceiptKind.REASONING,
        ReceiptKind.INTENT,
        ReceiptKind.REFLECTION,
        ReceiptKind.REFUSAL,
        ReceiptKind.RULE_AUTHORED,
        ReceiptKind.RULE_REGISTERED,
    }
)


class ScopeError(PermissionError):
    """Raised when a writer attempts a receipt kind outside its scope."""


class EngramWriter:
    """Append receipts, optionally restricted to an allowed set of kinds."""

    def __init__(
        self,
        store: EngramStore,
        *,
        allowed_kinds: frozenset[ReceiptKind] | None = None,
        agent_id: str | None = None,
    ) -> None:
        self._store = store
        self._allowed = allowed_kinds
        self._agent_id = agent_id

    @classmethod
    def for_world(cls, store: EngramStore) -> EngramWriter:
        return cls(store, allowed_kinds=WORLD_KINDS)

    @classmethod
    def for_agent(cls, store: EngramStore, agent_id: str) -> EngramWriter:
        return cls(store, allowed_kinds=AGENT_KINDS, agent_id=agent_id)

    def _check(self, receipt: ReceiptIn) -> None:
        if self._allowed is not None and receipt.kind not in self._allowed:
            raise ScopeError(f"writer not permitted to append kind={receipt.kind}")
        if self._agent_id is not None and receipt.agent_id not in (None, self._agent_id):
            raise ScopeError(f"agent writer {self._agent_id} cannot write for {receipt.agent_id}")

    async def append(self, receipt: ReceiptIn) -> ReceiptOut:
        self._check(receipt)
        return await self._store.append(receipt)

    async def append_many(self, receipts: list[ReceiptIn]) -> list[ReceiptOut]:
        for r in receipts:
            self._check(r)
        return await self._store.append_many(receipts)
