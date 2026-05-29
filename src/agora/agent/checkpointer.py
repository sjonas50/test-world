"""LangGraph checkpointing for agent cognition.

For M0-1 the simulation runs in a single process and durable cross-tick state
lives in the orchestrator's TickState plus the Engram log (an agent's memory is
recoverable from receipts), so the cognition graph runs without a persistent
checkpointer. Durable, crash-resumable cognition is an M2 concern that arrives
with the Temporal wrap; at that point this module provides an Engram-backed
``BaseCheckpointSaver`` so a wedged agent VM resumes mid-graph.

This is intentionally a deferred stub — :func:`build_checkpointer` returns
``None`` (no persistence) for M0-1 and documents the M2 plan.
"""

from __future__ import annotations

from agora.engram.store import EngramStore


def build_checkpointer(engram: EngramStore | None = None):
    """Return the cognition checkpointer.

    M0-1: returns ``None`` (LangGraph runs without persistence; agent state is
    reconstructable from Engram). M2: will return an ``EngramCheckpointer``
    implementing LangGraph's ``BaseCheckpointSaver`` over the append-only log.
    """
    return None
