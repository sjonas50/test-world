"""Phase 6 — the M1 GOVERNANCE gate.

A rule registered Enforced causes the world to reject a violating intent AND
charges the enforcement cost to the registering agent (Research Improvement #3).
Social rules are visible but unenforced. Predicate evaluation is covered too.
"""

from __future__ import annotations

import pytest

from agora.engram import InMemoryEngramStore
from agora.models.affordances import AuthorRule, RegisterRule, Transfer
from agora.models.agent import Intent
from agora.models.common import Enforcement
from agora.models.world import (
    Entity,
    Locale,
    RegisteredRule,
    RuleSpec,
    WorldState,
)
from agora.world.physics import FixedSchedule
from agora.world.rule_vm import RuleVM, build_context, eval_predicate
from agora.world.server import WorldServer
from agora.world.state import WorldStateStore

RUN = "00000000-0000-0000-0000-0000000000aa"

# "Forbid transfers of more than 10 units."
BIG_TRANSFER_RULE = {
    "op": "and",
    "clauses": [
        {"op": "eq", "field": "action_type", "value": "transfer"},
        {"op": "gt", "field": "qty", "value": 10},
    ],
}


def _intent(agent_id, action, *, seq=0, tick=1) -> Intent:
    return Intent(agent_id=agent_id, tick=tick, intent_seq=seq, action=action)


# --- predicate engine ---


def test_eval_predicate_logic() -> None:
    ctx = {"action_type": "transfer", "qty": 20}
    assert eval_predicate(BIG_TRANSFER_RULE, ctx) is True
    assert eval_predicate(BIG_TRANSFER_RULE, {"action_type": "transfer", "qty": 5}) is False
    assert eval_predicate({"op": "true"}, {}) is True
    assert eval_predicate({"op": "not", "clause": {"op": "true"}}, {}) is False
    assert eval_predicate({"op": "in", "field": "x", "value": [1, 2]}, {"x": 2}) is True
    assert eval_predicate({"op": "unknown"}, {}) is False  # unknown op is safe


def test_build_context_flattens_intent_and_locale() -> None:
    world = WorldState(run_id=RUN, entities={"a1": Entity(agent_id="a1", locale="loc")})
    ctx = build_context(_intent("a1", Transfer(to="a2", asset="grain", qty=12.0)), world)
    assert ctx["action_type"] == "transfer"
    assert ctx["qty"] == 12.0
    assert ctx["actor_locale"] == "loc"
    assert ctx["agent_id"] == "a1"


# --- RuleVM enforcement ---


def _world_with_enforced_rule(registrant="a2", cost=None) -> WorldState:
    world = WorldState(
        run_id=RUN,
        entities={
            "a1": Entity(agent_id="a1", locale="loc", inventory={"grain": 100.0}),
            "a2": Entity(agent_id="a2", locale="loc", inventory={"credit": 5.0}),
            "a3": Entity(agent_id="a3", locale="loc"),
        },
        locales={"loc": Locale(locale_id="loc")},
    )
    world.rules.authored["r1"] = RuleSpec(
        rule_id="r1",
        author=registrant,
        predicate=BIG_TRANSFER_RULE,
        enforcement_cost=cost or {},
    )
    world.rules.registered["r1"] = RegisteredRule(
        rule_id="r1", enforcement=Enforcement.ENFORCED, registered_by=registrant
    )
    return world


def test_rulevm_blocks_violation_and_passes_compliant() -> None:
    vm = RuleVM()
    world = _world_with_enforced_rule()
    blocked = vm.evaluate(_intent("a1", Transfer(to="a3", asset="grain", qty=20.0)), world)
    assert not blocked.accepted and blocked.blocking_rule_id == "r1"
    ok = vm.evaluate(_intent("a1", Transfer(to="a3", asset="grain", qty=5.0)), world)
    assert ok.accepted


def test_social_rule_is_not_enforced() -> None:
    vm = RuleVM()
    world = _world_with_enforced_rule()
    world.rules.registered["r1"].enforcement = Enforcement.SOCIAL
    verdict = vm.evaluate(_intent("a1", Transfer(to="a3", asset="grain", qty=20.0)), world)
    assert verdict.accepted  # a norm is visible but not enforced by the world


async def test_world_server_rejects_violation_and_charges_enforcement_cost() -> None:
    # Registrant a2 pays 1 credit each time its enforced rule blocks an intent.
    world = _world_with_enforced_rule(registrant="a2", cost={"asset": "credit", "qty": 1.0})
    store = WorldStateStore(world)
    engram = InMemoryEngramStore()
    server = WorldServer(RUN, store, FixedSchedule(1.0), engram)

    resolution = await server.resolve_intent(
        _intent("a1", Transfer(to="a3", asset="grain", qty=50.0))
    )
    assert resolution.accepted is False
    assert resolution.blocking_rule_id == "r1"
    assert resolution.enforcement_cost_paid["asset"] == "credit"
    assert resolution.enforcement_cost_paid["qty"] == pytest.approx(1.0)
    # Registrant actually paid.
    assert world.entities["a2"].inventory["credit"] == pytest.approx(4.0)
    # The blocked transfer did NOT move grain.
    assert world.entities["a1"].inventory["grain"] == pytest.approx(100.0)
    assert "grain" not in world.entities["a3"].inventory


async def test_register_rule_flow_then_enforcement_end_to_end() -> None:
    # Author + register an Enforced rule through the affordance path, then verify
    # a subsequent violating transfer is blocked and governance receipts exist.
    world = WorldState(
        run_id=RUN,
        entities={
            "gov": Entity(agent_id="gov", locale="loc", inventory={"credit": 10.0}),
            "a1": Entity(agent_id="a1", locale="loc", inventory={"grain": 100.0}),
            "a2": Entity(agent_id="a2", locale="loc"),
        },
        locales={"loc": Locale(locale_id="loc")},
    )
    store = WorldStateStore(world)
    engram = InMemoryEngramStore()
    server = WorldServer(RUN, store, FixedSchedule(1.0), engram)

    spec = RuleSpec(
        rule_id="tariff",
        author="gov",
        predicate=BIG_TRANSFER_RULE,
        enforcement_cost={"asset": "credit", "qty": 1.0},
    )
    await server.resolve_intent(_intent("gov", AuthorRule(rule=spec), seq=1))
    await server.resolve_intent(
        _intent("gov", RegisterRule(rule_id="tariff", enforcement=Enforcement.ENFORCED), seq=2)
    )
    # Now a big transfer must be rejected by the enforced rule.
    resolution = await server.resolve_intent(
        _intent("a1", Transfer(to="a2", asset="grain", qty=50.0), seq=3)
    )
    assert resolution.accepted is False
    assert resolution.blocking_rule_id == "tariff"

    from agora.models.receipts import ReceiptKind

    authored = await engram.query(RUN, kinds=frozenset({ReceiptKind.RULE_AUTHORED}))
    registered = await engram.query(RUN, kinds=frozenset({ReceiptKind.RULE_REGISTERED}))
    assert len(authored) == 1 and len(registered) == 1
