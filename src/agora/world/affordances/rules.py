"""The governance affordances: `author_rule` and `register_rule`.

Authoring writes a RuleSpec into the registry (inert). Registering places it
into force as a Social norm (visible, unenforced) or an Enforced law (compiled
into the rule VM). The world ships no authority model — the default registration
policy is maximally permissive, so *whether* registration requires a vote, a
majority, or a self-appointed sovereign is something the agents must establish
through the primitives. Later registrations override earlier on conflict.
"""

from __future__ import annotations

from agora.models.affordances import AffordanceResult, AuthorRule, RegisterRule, StateDelta
from agora.models.world import RegisteredRule
from agora.world.state import WorldStateStore


def handle_author_rule(
    store: WorldStateStore, agent_id: str, action: AuthorRule
) -> AffordanceResult:
    spec = action.rule.model_copy(update={"author": agent_id})
    store.world.rules.authored[spec.rule_id] = spec
    return AffordanceResult(
        accepted=True,
        state_delta=StateDelta(
            affordance_type="author_rule",
            agent_id=agent_id,
            changes={"rule_id": spec.rule_id, "description": spec.description},
        ),
    )


def handle_register_rule(
    store: WorldStateStore, agent_id: str, action: RegisterRule
) -> AffordanceResult:
    world = store.world
    if action.rule_id not in world.rules.authored:
        return AffordanceResult(accepted=False, reason="cannot register an unauthored rule")

    # Permissive default: anyone may register; later registrations override.
    world.rules.registered[action.rule_id] = RegisteredRule(
        rule_id=action.rule_id,
        enforcement=action.enforcement,
        registered_by=agent_id,
        claimed_authority=action.claimed_authority,
        active=True,
    )
    return AffordanceResult(
        accepted=True,
        state_delta=StateDelta(
            affordance_type="register_rule",
            agent_id=agent_id,
            changes={
                "rule_id": action.rule_id,
                "enforcement": action.enforcement,
                "claimed_authority": action.claimed_authority,
            },
        ),
    )
