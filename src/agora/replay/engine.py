"""Replay engine — determinism verification.

World-state replay (the hard guarantee): re-run the physics engine + rule VM over
the recorded PHYSICS and INTENT receipts; the resulting STATE_DELTAs must
reproduce the originals exactly. Cognition replay (semantic, not bit-identical):
because frontier MoE models are nondeterministic, cognition is validated by
embedding cosine similarity of the recorded vs. a re-derived response — never by
string equality (Research Improvement #2).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from agora.agent.memory import cosine
from agora.engram.store import EngramStore, InMemoryEngramStore
from agora.inference.client import InferenceClient
from agora.models.agent import Intent
from agora.models.receipts import ReceiptKind
from agora.models.world import GenesisConfig
from agora.world.genesis import build_store
from agora.world.physics import build_schedule
from agora.world.server import WorldServer


@dataclass
class ReplayReport:
    """The result of a world-state replay."""

    world_state_deterministic: bool
    original_delta_count: int
    replayed_delta_count: int
    first_mismatch: dict | None = None
    mismatches: list[dict] = field(default_factory=list)


class ReplayEngine:
    """Re-derives world state from a run's receipts and checks determinism."""

    def __init__(self, source: EngramStore) -> None:
        self._source = source

    async def replay_world(self, genesis: GenesisConfig) -> ReplayReport:
        """Replay the run described by ``genesis`` and compare STATE_DELTAs."""
        original = await self._source.all_in_order(genesis.run_id)

        intents_by_tick: dict[int, list[Intent]] = defaultdict(list)
        original_deltas: list[dict] = []
        max_tick = 0
        for receipt in original:
            max_tick = max(max_tick, receipt.tick)
            if receipt.kind == ReceiptKind.INTENT:
                intents_by_tick[receipt.tick].append(
                    Intent.model_validate(receipt.payload["intent"])
                )
            elif receipt.kind == ReceiptKind.STATE_DELTA:
                original_deltas.append(receipt.payload["delta"])

        # Re-derive against a fresh world writing to a shadow log.
        shadow = InMemoryEngramStore()
        store = build_store(genesis)
        schedule = build_schedule(genesis.scarcity)
        world = WorldServer(genesis.run_id, store, schedule, shadow)
        for tick in range(max_tick + 1):
            await world.apply_physics(tick)
            await world.resolve_intents(intents_by_tick.get(tick, []))

        replayed = await shadow.all_in_order(genesis.run_id)
        replayed_deltas = [
            r.payload["delta"] for r in replayed if r.kind == ReceiptKind.STATE_DELTA
        ]

        mismatches = [
            {"index": i, "original": o, "replayed": p}
            for i, (o, p) in enumerate(zip(original_deltas, replayed_deltas, strict=False))
            if o != p
        ]
        deterministic = original_deltas == replayed_deltas
        return ReplayReport(
            world_state_deterministic=deterministic,
            original_delta_count=len(original_deltas),
            replayed_delta_count=len(replayed_deltas),
            first_mismatch=mismatches[0] if mismatches else None,
            mismatches=mismatches,
        )


async def cognition_equivalent(
    original_text: str,
    replayed_text: str,
    inference: InferenceClient,
    *,
    threshold: float = 0.92,
) -> tuple[bool, float]:
    """Validate two cognition outputs are semantically equivalent by cosine
    similarity of their embeddings (NOT string equality)."""
    vectors = await inference.embed([original_text, replayed_text])
    similarity = cosine(vectors[0], vectors[1])
    return similarity >= threshold, similarity
