"""Phase 1 gate: round-trip every model, enforce the Intent bottleneck and the
Perception field allowlist (the 'no exogenous info' guarantee)."""

from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from agora.models import (
    PERCEPTION_ALLOWED_FIELDS,
    Affordance,
    AffordanceResult,
    AuthorRule,
    Consume,
    Enforcement,
    GenesisConfig,
    Intent,
    Perception,
    Produce,
    ReceiptIn,
    ReceiptKind,
    RegisterRule,
    RuleSpec,
    SelfState,
    Sleep,
    Speak,
    StateDelta,
    TickState,
    Transfer,
    WakeSet,
    WorldState,
)
from agora.models.affordances import M0_AFFORDANCE_TYPES
from agora.models.agent import Message
from agora.models.common import Phase
from agora.models.run import RunMetadata
from agora.models.world import AgentSpec, Locale

_affordance_adapter: TypeAdapter[Affordance] = TypeAdapter(Affordance)


def _roundtrip(model):
    """Serialise to JSON and parse back; assert equality."""
    cls = type(model)
    restored = cls.model_validate_json(model.model_dump_json())
    assert restored == model
    return restored


# --- Affordance union round-trips and discrimination ---

ALL_AFFORDANCES = [
    Speak(to="agent_2", content="hello"),
    Produce(resource="grain", qty=3.0),
    Consume(resource="grain", qty=1.0),
    Transfer(to="agent_3", asset="credit", qty=2.0),
    AuthorRule(rule=RuleSpec(rule_id="r1", author="agent_1", predicate={"op": "true"})),
    RegisterRule(rule_id="r1", enforcement=Enforcement.ENFORCED, claimed_authority="self"),
]


@pytest.mark.parametrize("action", ALL_AFFORDANCES, ids=lambda a: a.type)
def test_affordance_roundtrip_and_discriminator(action: Affordance) -> None:
    dumped = _affordance_adapter.dump_python(action)
    restored = _affordance_adapter.validate_python(dumped)
    assert restored == action
    assert restored.type == action.type


def test_affordance_discriminator_rejects_unknown_type() -> None:
    with pytest.raises(ValidationError):
        _affordance_adapter.validate_python({"type": "teleport", "to": "x"})


def test_m0_affordance_set_is_the_four_primitives() -> None:
    assert {"speak", "produce", "consume", "transfer"} == M0_AFFORDANCE_TYPES


# --- Intent: exactly one action (the PIANO bottleneck) ---


def test_intent_carries_exactly_one_action() -> None:
    intent = Intent(
        agent_id="agent_1",
        tick=5,
        intent_seq=0,
        action=Transfer(to="agent_2", asset="credit", qty=1.0),
    )
    restored = _roundtrip(intent)
    assert restored.action.type == "transfer"


def test_intent_rejects_negative_seq() -> None:
    with pytest.raises(ValidationError):
        Intent(
            agent_id="a",
            tick=1,
            intent_seq=-1,
            action=Speak(to="b", content="x"),
        )


def test_intent_action_must_be_a_known_affordance() -> None:
    with pytest.raises(ValidationError):
        Intent.model_validate(
            {"agent_id": "a", "tick": 1, "intent_seq": 0, "action": {"type": "nope"}}
        )


# --- Perception: the no-exogenous-info allowlist ---


def test_perception_fields_match_allowlist() -> None:
    assert set(Perception.model_fields) == set(PERCEPTION_ALLOWED_FIELDS)


def test_perception_roundtrip() -> None:
    p = Perception(
        tick=1,
        self_state=SelfState(agent_id="agent_1", locale="loc_a", needs={"energy": 0.5}),
        inbox=[Message(sender="agent_2", to="agent_1", content="hi", tick=1)],
    )
    _roundtrip(p)


def test_sleep_roundtrip() -> None:
    _roundtrip(Sleep(agent_id="agent_1", tick=2, wake_at=8))


# --- Quantity constraint (non-negative) ---


def test_quantity_rejects_negative() -> None:
    with pytest.raises(ValidationError):
        Produce(resource="grain", qty=-1.0)


# --- World / run models ---


def test_world_state_roundtrip() -> None:
    ws = WorldState(
        run_id="run_x",
        tick=0,
        locales={"loc_a": Locale(locale_id="loc_a")},
    )
    _roundtrip(ws)


def test_genesis_and_run_metadata_roundtrip() -> None:
    genesis = GenesisConfig(
        run_id="run_x",
        agents=[
            AgentSpec(
                agent_id="agent_1",
                model_id="gemma-4-31b",
                provider="local-vllm",
                start_locale="loc_a",
            )
        ],
        locales=[Locale(locale_id="loc_a")],
    )
    _roundtrip(genesis)
    _roundtrip(RunMetadata(run_id="run_x", genesis=genesis))


def test_tickstate_and_wakeset_roundtrip_and_contains() -> None:
    wake = WakeSet(tick=1, agent_ids=["agent_1", "agent_2"])
    assert "agent_1" in wake
    assert "ghost" not in wake
    ts = TickState(run_id="run_x", tick=1, max_tick=72, wake_set=wake)
    _roundtrip(ts)


# --- Receipts: hashing + round-trip ---


def test_receipt_in_roundtrip_and_hash_is_deterministic() -> None:
    r = ReceiptIn(
        run_id="run_x",
        tick=3,
        kind=ReceiptKind.INTENT,
        phase=Phase.ACT,
        agent_id="agent_1",
        payload={"b": 2, "a": 1},
    )
    _roundtrip(r)
    # Hash is order-independent over payload keys.
    same = ReceiptIn(
        run_id="run_x",
        tick=3,
        kind=ReceiptKind.INTENT,
        phase=Phase.ACT,
        agent_id="agent_1",
        payload={"a": 1, "b": 2},
    )
    assert r.compute_hash() == same.compute_hash()


def test_receipt_parents_affect_hash() -> None:
    base = ReceiptIn(
        run_id="r", tick=1, kind=ReceiptKind.PHYSICS, phase=Phase.PHYSICS, payload={"x": 1}
    )
    with_parent = base.model_copy(update={"parents": [uuid4()]})
    assert base.compute_hash() != with_parent.compute_hash()


def test_all_receipt_kinds_present() -> None:
    expected = {
        "PHYSICS",
        "PERCEPTION",
        "REASONING",
        "INTENT",
        "RESOLUTION",
        "STATE_DELTA",
        "RULE_AUTHORED",
        "RULE_REGISTERED",
        "REFLECTION",
        "REFUSAL",
    }
    assert {k.value for k in ReceiptKind} == expected


# --- AffordanceResult / StateDelta ---


def test_affordance_result_roundtrip() -> None:
    delta = StateDelta(affordance_type="transfer", agent_id="agent_1", changes={"credit": -1})
    _roundtrip(AffordanceResult(accepted=True, state_delta=delta))
