"""Per-agent episodic memory: a scored query over the Engram log.

Implements the Smallville retrieval formula
``score = alpha*recency + beta*importance + gamma*relevance`` over the agent's own
PERCEPTION/REASONING/REFLECTION receipts. There is no separate memory store —
memory *is* a view of the append-only log. ``relevance`` is cosine similarity in
embedding space; ``importance`` is read from the receipt (scored at write time);
``recency`` is exponential decay in ticks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from agora.engram.reader import EngramReader
from agora.engram.store import EngramStore
from agora.inference.client import InferenceClient
from agora.models.receipts import ReceiptKind, ReceiptOut

# Default importance per kind when a receipt carries no explicit score.
_DEFAULT_IMPORTANCE = {
    ReceiptKind.REFLECTION: 0.8,
    ReceiptKind.REASONING: 0.5,
    ReceiptKind.PERCEPTION: 0.3,
}


@dataclass
class ScoredMemory:
    """A retrieved memory with its component and total scores."""

    receipt: ReceiptOut
    text: str
    recency: float
    importance: float
    relevance: float
    score: float


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity; 0.0 if either vector is empty/zero or lengths differ."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def importance_of(receipt: ReceiptOut) -> float:
    """Importance score for a receipt (explicit payload value, else per-kind default)."""
    explicit = receipt.payload.get("importance")
    if isinstance(explicit, (int, float)):
        return float(explicit)
    return _DEFAULT_IMPORTANCE.get(receipt.kind, 0.3)


def memory_text(receipt: ReceiptOut) -> str:
    """Best-effort natural-language text of a memory receipt."""
    from agora.engram.embedder import receipt_text

    return receipt_text(receipt)


class MemoryStore:
    """Scores and retrieves an agent's episodic memories from Engram."""

    def __init__(
        self,
        store: EngramStore,
        inference: InferenceClient,
        *,
        alpha: float = 0.35,
        beta: float = 0.35,
        gamma: float = 0.30,
        decay_lambda: float = 0.05,
    ) -> None:
        self._store = store
        self._reader = EngramReader(store)
        self._inference = inference
        self._alpha = alpha
        self._beta = beta
        self._gamma = gamma
        self._decay_lambda = decay_lambda

    async def write_importance(self, text: str) -> float:
        """Self-assess the importance (0..1) of a memory at write time (1 LLM call)."""
        messages = [
            {
                "role": "system",
                "content": (
                    "Rate how important the following memory is for the agent's future "
                    "decisions, from 0.0 (trivial) to 1.0 (pivotal). Reply with only the number."
                ),
            },
            {"role": "user", "content": text},
        ]
        result = await self._inference.complete(
            messages, model_id="importance-scorer", provider="local-vllm", temperature=0.0
        )
        try:
            return max(0.0, min(1.0, float(result.text.strip().split()[0])))
        except (ValueError, IndexError):
            return 0.5

    async def retrieve(
        self, run_id: str, agent_id: str, query_text: str, *, current_tick: int, top_k: int = 20
    ) -> list[ScoredMemory]:
        """Return the top-k scored memories for an agent at ``current_tick``."""
        candidates = await self._reader.memory_candidates(run_id, agent_id)
        if not candidates:
            return []

        query_vec = (await self._inference.embed([query_text]))[0]

        scored: list[ScoredMemory] = []
        for receipt in candidates:
            delta = max(0, current_tick - receipt.tick)
            recency = math.exp(-self._decay_lambda * delta)
            importance = importance_of(receipt)
            emb = await self._store.get_embedding(receipt.receipt_id)
            relevance = max(0.0, cosine(query_vec, emb)) if emb else 0.0
            total = self._alpha * recency + self._beta * importance + self._gamma * relevance
            scored.append(
                ScoredMemory(
                    receipt=receipt,
                    text=memory_text(receipt),
                    recency=recency,
                    importance=importance,
                    relevance=relevance,
                    score=total,
                )
            )

        scored.sort(key=lambda m: m.score, reverse=True)
        return scored[:top_k]
