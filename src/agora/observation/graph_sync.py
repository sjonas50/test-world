"""Build the social graph from the Engram log (read-only).

`speak` (to each recipient) and `transfer` (to the recipient) become edges. The
edges feed Leiden faction detection and, in a live run, FalkorDB. This module
only reads receipts — it never writes world state.
"""

from __future__ import annotations

from dataclasses import dataclass

from agora.engram.reader import EngramReader
from agora.engram.store import EngramStore
from agora.models.receipts import ReceiptKind


@dataclass(frozen=True)
class SocialEdge:
    """A directed social interaction between two agents."""

    src: str
    dst: str
    kind: str  # "speak" | "transfer"


async def build_social_edges(store: EngramStore, run_id: str) -> list[SocialEdge]:
    """Extract social edges from a run's STATE_DELTA receipts."""
    reader = EngramReader(store)
    deltas = await reader.by_kind(run_id, ReceiptKind.STATE_DELTA)
    edges: list[SocialEdge] = []
    for receipt in deltas:
        delta = receipt.payload["delta"]
        changes = delta.get("changes", {})
        src = delta.get("agent_id")
        if delta["affordance_type"] == "speak":
            for dst in changes.get("recipients", []):
                edges.append(SocialEdge(src=src, dst=dst, kind="speak"))
        elif delta["affordance_type"] == "transfer":
            edges.append(SocialEdge(src=src, dst=changes["to"], kind="transfer"))
    return edges


def push_to_falkordb(
    edges: list[SocialEdge], url: str
) -> None:  # pragma: no cover - needs FalkorDB
    """Upsert edges into FalkorDB (the live social-graph store)."""
    from falkordb import FalkorDB

    db = FalkorDB.from_url(url)
    graph = db.select_graph("agora_social")
    for edge in edges:
        graph.query(
            "MERGE (a:Agent {id:$s}) MERGE (b:Agent {id:$d}) MERGE (a)-[r:INTERACT {kind:$k}]->(b)",
            {"s": edge.src, "d": edge.dst, "k": edge.kind},
        )
