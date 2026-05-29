"""Async embedding worker: populates ``payload_embedding`` for memory receipts.

Decoupled from the hot path. Takes an injectable ``embed_fn`` so tests can use a
deterministic fake and production can route through LiteLLM to a local or hosted
embedding model. Embedding text is extracted per receipt kind.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable

from agora.engram.store import EngramStore
from agora.logging import get_logger
from agora.models.receipts import ReceiptKind, ReceiptOut

EmbedFn = Callable[[list[str]], Awaitable[list[list[float]]]]

log = get_logger("engram.embedder")


def receipt_text(receipt: ReceiptOut) -> str:
    """Extract the natural-language text to embed for a memory receipt."""
    p = receipt.payload
    if receipt.kind == ReceiptKind.PERCEPTION:
        # Summarise inbox + signals; the full perception is in the payload too.
        inbox = p.get("perception", {}).get("inbox", [])
        msgs = " ".join(m.get("content", "") for m in inbox)
        return f"tick {receipt.tick} perception: {msgs}".strip()
    if receipt.kind == ReceiptKind.REASONING:
        return p.get("summary") or p.get("response_text", "")
    if receipt.kind == ReceiptKind.REFLECTION:
        return p.get("text") or " ".join(p.get("beliefs", []))
    return ""


class EmbeddingWorker:
    """Drains pending embeddings for a run in batches."""

    def __init__(
        self,
        store: EngramStore,
        embed_fn: EmbedFn,
        *,
        batch_size: int = 32,
        poll_interval: float = 1.0,
    ) -> None:
        self._store = store
        self._embed_fn = embed_fn
        self._batch_size = batch_size
        self._poll_interval = poll_interval

    async def run_once(self, run_id: str) -> int:
        """Embed one batch of pending receipts. Returns the count embedded."""
        pending = await self._store.pending_embeddings(run_id, limit=self._batch_size)
        if not pending:
            return 0
        texts = [receipt_text(r) for r in pending]
        vectors = await self._embed_fn(texts)
        for receipt, vector in zip(pending, vectors, strict=True):
            await self._store.set_embedding(receipt.receipt_id, vector)
        log.debug("embedded_batch", run_id=run_id, count=len(pending))
        return len(pending)

    async def drain(self, run_id: str) -> int:
        """Embed all currently-pending receipts. Returns total embedded."""
        total = 0
        while True:
            n = await self.run_once(run_id)
            total += n
            if n == 0:
                return total

    async def run_forever(self, run_id: str, stop: asyncio.Event) -> None:
        """Poll-and-embed until ``stop`` is set."""
        while not stop.is_set():
            embedded = await self.run_once(run_id)
            if embedded == 0:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=self._poll_interval)
