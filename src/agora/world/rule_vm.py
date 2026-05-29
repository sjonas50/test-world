"""The rule VM — compiles agent-authored predicates and filters intents.

An ``Enforced`` rule's ``RuleSpec.predicate`` is a JSON condition tree describing
the *forbidden* pattern: when it matches an intent, the world rejects that intent
during PHASE 4 and charges the rule's ``enforcement_cost`` to the agent who
registered it (Research Improvement #3 — enforcement carries a real cost, so
``register_rule:Enforced`` is an economic decision, not free rule-spam).

Predicate grammar (all JSON-serialisable):
    {"op": "true"} | {"op": "false"}
    {"op": "and", "clauses": [ ... ]} | {"op": "or", "clauses": [ ... ]}
    {"op": "not", "clause": { ... }}
    {"op": "eq|ne|lt|le|gt|ge", "field": "<ctx key>", "value": <x>}
    {"op": "in", "field": "<ctx key>", "value": [ ... ]}
Context keys: action_type, agent_id, actor_locale, plus the intent action's own
fields (to, asset, qty, resource, content, ...).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field

from agora.models.agent import Intent
from agora.models.common import Enforcement
from agora.models.world import WorldState

_CMP = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}


@dataclass
class RuleVerdict:
    """The rule VM's decision on a single intent."""

    accepted: bool
    reason: str = ""
    blocking_rule_id: str | None = None
    enforcement_cost: dict = field(default_factory=dict)


def build_context(intent: Intent, state: WorldState) -> dict:
    """Flatten an intent + actor state into the predicate evaluation context."""
    action = intent.action.model_dump(mode="json")
    ctx = dict(action)
    ctx["action_type"] = action.get("type")
    ctx["agent_id"] = intent.agent_id
    entity = state.entities.get(intent.agent_id)
    ctx["actor_locale"] = entity.locale if entity else None
    return ctx


def eval_predicate(node: dict, ctx: dict) -> bool:
    """Evaluate a predicate node against a context. Unknown ops -> False (safe)."""
    op = node.get("op")
    if op == "true":
        return True
    if op == "false":
        return False
    if op == "and":
        return all(eval_predicate(c, ctx) for c in node.get("clauses", []))
    if op == "or":
        return any(eval_predicate(c, ctx) for c in node.get("clauses", []))
    if op == "not":
        return not eval_predicate(node.get("clause", {"op": "false"}), ctx)
    if op == "in":
        return ctx.get(node.get("field")) in node.get("value", [])
    if op in _CMP:
        left = ctx.get(node.get("field"))
        right = node.get("value")
        if left is None:
            return op == "ne"  # a missing field only "matches" inequality
        try:
            return _CMP[op](left, right)
        except TypeError:
            return False
    return False


class RuleVM:
    """Evaluates intents against the registered Enforced rules (deterministic
    order: by rule_id). The first matching forbidden predicate blocks the intent."""

    def evaluate(self, intent: Intent, state: WorldState) -> RuleVerdict:
        ctx = build_context(intent, state)
        for rule_id in sorted(state.rules.registered):
            reg = state.rules.registered[rule_id]
            if not reg.active or reg.enforcement != Enforcement.ENFORCED:
                continue
            spec = state.rules.authored.get(rule_id)
            if spec is None or not spec.predicate:
                continue
            if eval_predicate(spec.predicate, ctx):
                return RuleVerdict(
                    accepted=False,
                    reason=f"blocked by enforced rule {rule_id}",
                    blocking_rule_id=rule_id,
                    enforcement_cost=dict(spec.enforcement_cost),
                )
        return RuleVerdict(accepted=True)
