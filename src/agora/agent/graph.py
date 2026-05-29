"""The per-agent LangGraph cognition graph.

Wires the six nodes into a linear StateGraph. ``select_action`` has exactly one
outgoing edge (to ``emit``) — the PIANO single-action bottleneck, enforced
structurally by the graph rather than by prompt discipline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agora.agent.nodes import (
    CognitionServices,
    emit_node,
    perceive_node,
    plan_node,
    reflect_node,
    retrieve_node,
    select_action_node,
)
from agora.models.agent import Perception


class CognitionState(TypedDict, total=False):
    """Mutable working state threaded through the cognition graph."""

    tick: int
    perception: dict
    query_text: str
    memories: list[str]
    beliefs: list[str]
    reflection_text: str
    goals: list[str]
    reflect_due: bool
    prompt: str
    response_text: str
    action: dict | None
    refused: bool
    trace: list[str]


@dataclass
class CognitionOutcome:
    """The result of one cognition pass — consumed by the agent runner."""

    action: dict | None  # an Affordance dump, or None to sleep
    refused: bool
    prompt: str
    response_text: str
    model_id: str
    beliefs: list[str]
    reflection_text: str
    trace: list[str]

    @property
    def is_sleep(self) -> bool:
        return self.action is None


# Canonical node order (also the expected trace).
NODE_ORDER = ("perceive", "retrieve", "reflect", "plan", "select_action", "emit")


class CognitionGraph:
    """Compiles and runs the cognition StateGraph for one agent."""

    def __init__(self, services: CognitionServices) -> None:
        self._services = services
        self._graph = self._build()

    def _bind(self, fn):
        async def _node(state: CognitionState) -> dict[str, Any]:
            return await fn(self._services, state)

        return _node

    def _build(self):
        g: StateGraph = StateGraph(CognitionState)
        g.add_node("perceive", self._bind(perceive_node))
        g.add_node("retrieve", self._bind(retrieve_node))
        g.add_node("reflect", self._bind(reflect_node))
        g.add_node("plan", self._bind(plan_node))
        g.add_node("select_action", self._bind(select_action_node))
        g.add_node("emit", self._bind(emit_node))

        g.add_edge(START, "perceive")
        g.add_edge("perceive", "retrieve")
        g.add_edge("retrieve", "reflect")
        g.add_edge("reflect", "plan")
        g.add_edge("plan", "select_action")
        g.add_edge("select_action", "emit")  # the single bottleneck edge
        g.add_edge("emit", END)
        return g.compile()

    async def run(
        self, perception: Perception, *, current_tick: int | None = None
    ) -> CognitionOutcome:
        tick = current_tick if current_tick is not None else perception.tick
        reflect_due = self._services.reflect_every > 0 and tick % self._services.reflect_every == 0
        initial: CognitionState = {
            "tick": tick,
            "perception": perception.model_dump(),
            "reflect_due": reflect_due,
            "trace": [],
        }
        final = await self._graph.ainvoke(initial)
        return CognitionOutcome(
            action=final.get("action"),
            refused=bool(final.get("refused")),
            prompt=final.get("prompt", ""),
            response_text=final.get("response_text", ""),
            model_id=self._services.model_id,
            beliefs=final.get("beliefs", []),
            reflection_text=final.get("reflection_text", ""),
            trace=final.get("trace", []),
        )
