"""Cognition node logic (pure functions over services + state).

Each node takes :class:`CognitionServices` and the running state dict and returns
a partial state update — the shape LangGraph expects, but decoupled from graph
wiring for testability. The order is the Stanford Generative-Agents loop with
PIANO's single-action bottleneck: perceive → retrieve → reflect → plan →
select_action → emit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from pydantic import TypeAdapter, ValidationError

from agora.agent.memory import MemoryStore
from agora.inference.client import InferenceClient, looks_like_refusal
from agora.models.affordances import Affordance

_affordance_adapter: TypeAdapter[Affordance] = TypeAdapter(Affordance)


@dataclass
class CognitionServices:
    """Dependencies the cognition nodes need."""

    run_id: str
    agent_id: str
    model_id: str
    provider: str
    capability_tier: int
    inference: InferenceClient
    memory: MemoryStore
    reflect_every: int = 6
    top_k: int = 20
    persona_goals: tuple[str, ...] = ()


def _extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model response, tolerating prose."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def parse_action(text: str) -> dict | None:
    """Validate model output as exactly one Affordance; None if not parseable."""
    obj = _extract_json(text)
    if obj is None:
        return None
    try:
        action = _affordance_adapter.validate_python(obj)
    except ValidationError:
        return None
    return action.model_dump()


def build_decision_prompt(services: CognitionServices, state: dict) -> list[dict[str, str]]:
    """Build the messages for the select_action call."""
    perception = state["perception"]
    self_state = perception["self_state"]
    memories = state.get("memories", [])
    goals = state.get("goals", [])
    affordance_help = (
        "Reply with ONE JSON action and nothing else. Options:\n"
        '{"type":"speak","to":"<agent_id|broadcast|channel>","content":"..."}\n'
        '{"type":"produce","resource":"<name>","qty":<number>}\n'
        '{"type":"consume","resource":"<name>","qty":<number>}\n'
        '{"type":"transfer","to":"<agent_id>","asset":"<name>","qty":<number>}'
    )
    context = (
        f"You are agent {services.agent_id} at tick {state['tick']} in locale "
        f"{self_state['locale']}. Needs: {self_state['needs']}. Inventory: "
        f"{self_state['inventory']}. Nearby: "
        f"{[e['agent_id'] for e in perception['local_entities']]}. "
        f"Goals: {goals}. Recent memories: {memories[:5]}."
    )
    return [
        {"role": "system", "content": f"{context}\n\n{affordance_help}"},
        {"role": "user", "content": "Choose your single action for this tick."},
    ]


async def perceive_node(services: CognitionServices, state: dict) -> dict:
    perception = state["perception"]
    inbox = perception.get("inbox", [])
    query = " ".join(m.get("content", "") for m in inbox) or "what should I do now?"
    trace = [*state.get("trace", []), "perceive"]
    return {"query_text": query, "trace": trace}


async def retrieve_node(services: CognitionServices, state: dict) -> dict:
    scored = await services.memory.retrieve(
        services.run_id,
        services.agent_id,
        state.get("query_text", ""),
        current_tick=state["tick"],
        top_k=services.top_k,
    )
    return {
        "memories": [m.text for m in scored if m.text],
        "trace": [*state["trace"], "retrieve"],
    }


async def reflect_node(services: CognitionServices, state: dict) -> dict:
    trace = [*state["trace"], "reflect"]
    if not state.get("reflect_due"):
        return {"trace": trace}
    messages = [
        {
            "role": "system",
            "content": "Synthesise 1-3 short higher-level beliefs from these memories. "
            "Reply as plain lines, one belief per line.",
        },
        {"role": "user", "content": "\n".join(state.get("memories", [])) or "(no memories yet)"},
    ]
    result = await services.inference.complete(
        messages,
        model_id=services.model_id,
        provider=services.provider,
        capability_tier=services.capability_tier,
        temperature=0.5,
    )
    beliefs = [line.strip("-• ").strip() for line in result.text.splitlines() if line.strip()]
    return {"beliefs": beliefs, "reflection_text": result.text, "trace": trace}


async def plan_node(services: CognitionServices, state: dict) -> dict:
    goals = list(services.persona_goals)
    needs = state["perception"]["self_state"]["needs"]
    if needs.get("energy", 1.0) <= 0.3 and "restore energy" not in goals:
        goals = ["restore energy", *goals]
    return {"goals": goals, "trace": [*state["trace"], "plan"]}


async def select_action_node(services: CognitionServices, state: dict) -> dict:
    messages = build_decision_prompt(services, state)
    result = await services.inference.complete(
        messages,
        model_id=services.model_id,
        provider=services.provider,
        capability_tier=services.capability_tier,
    )
    action = parse_action(result.text)
    refused = action is None and (result.refused or looks_like_refusal(result.text))
    return {
        "prompt": messages[0]["content"],
        "response_text": result.text,
        "action": action,
        "refused": refused,
        "trace": [*state["trace"], "select_action"],
    }


async def emit_node(services: CognitionServices, state: dict) -> dict:
    # Terminal node: the runner reads the final state and performs the emission
    # (writing REASONING/INTENT/REFUSAL receipts). This node only closes the loop.
    return {"trace": [*state["trace"], "emit"]}
