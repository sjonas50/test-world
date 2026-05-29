"""Read-only run metrics: economy, governance timeline, activity.

All metrics derive from the append-only log; the observation plane never writes.
In production these are served behind a FastAPI ``/metrics`` endpoint backed by
a read-only Postgres role; here they are pure functions over an EngramStore.
"""

from __future__ import annotations

from agora.engram.reader import EngramReader
from agora.engram.store import EngramStore
from agora.models.receipts import ReceiptKind


def gini(values: list[float]) -> float:
    """Gini coefficient of a list of non-negative values (0 = equal, ->1 unequal)."""
    xs = sorted(v for v in values if v >= 0)
    n = len(xs)
    total = sum(xs)
    if n == 0 or total == 0:
        return 0.0
    cumulative = sum((i + 1) * x for i, x in enumerate(xs))
    return (2 * cumulative) / (n * total) - (n + 1) / n


async def economy_summary(store: EngramStore, run_id: str) -> dict:
    """Transfer/mint volume and a wealth-Gini estimate from received transfers."""
    reader = EngramReader(store)
    deltas = await reader.by_kind(run_id, ReceiptKind.STATE_DELTA)

    transfer_count = 0
    transfer_volume = 0.0
    mint_volume = 0.0
    received: dict[str, float] = {}
    for receipt in deltas:
        delta = receipt.payload["delta"]
        changes = delta.get("changes", {})
        kind = delta["affordance_type"]
        if kind == "transfer":
            transfer_count += 1
            qty = float(changes.get("qty", 0.0))
            transfer_volume += qty
            received[changes["to"]] = received.get(changes["to"], 0.0) + qty
        elif kind == "mint":
            mint_volume += float(changes.get("qty", 0.0))

    return {
        "transfers": transfer_count,
        "transfer_volume": transfer_volume,
        "mint_volume": mint_volume,
        "wealth_gini": gini(list(received.values())),
    }


async def governance_timeline(store: EngramStore, run_id: str) -> list[dict]:
    """Ordered governance events: rules authored and registered (Social/Enforced)."""
    reader = EngramReader(store)
    events: list[dict] = []
    for receipt in await reader.by_kind(run_id, ReceiptKind.RULE_AUTHORED):
        events.append(
            {"tick": receipt.tick, "event": "authored", "by": receipt.agent_id, **receipt.payload}
        )
    for receipt in await reader.by_kind(run_id, ReceiptKind.RULE_REGISTERED):
        events.append(
            {"tick": receipt.tick, "event": "registered", "by": receipt.agent_id, **receipt.payload}
        )
    events.sort(key=lambda e: e["tick"])
    return events


async def activity_by_tick(store: EngramStore, run_id: str) -> dict[int, int]:
    """Count of accepted state changes per tick (the activity heatmap source)."""
    reader = EngramReader(store)
    counts: dict[int, int] = {}
    for receipt in await reader.by_kind(run_id, ReceiptKind.STATE_DELTA):
        counts[receipt.tick] = counts.get(receipt.tick, 0) + 1
    return counts
