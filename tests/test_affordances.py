"""Phase 3 gate: M0 affordance handlers (happy path + rejection) and the
WorldServer resolution path that logs receipts."""

from __future__ import annotations

import pytest

from agora.engram import InMemoryEngramStore
from agora.models.affordances import Consume, Produce, Speak, Transfer
from agora.models.agent import Intent
from agora.models.common import BROADCAST
from agora.models.receipts import ReceiptKind
from agora.models.world import Entity, Locale, Resource, WorldState
from agora.world.affordances import dispatch
from agora.world.physics import FixedSchedule
from agora.world.server import WorldServer
from agora.world.state import WorldStateStore


def make_store() -> WorldStateStore:
    world = WorldState(
        run_id="00000000-0000-0000-0000-000000000001",
        tick=5,
        entities={
            "a1": Entity(
                agent_id="a1", locale="loc", needs={"energy": 0.5}, inventory={"grain": 4.0}
            ),
            "a2": Entity(agent_id="a2", locale="loc", needs={"energy": 0.5}, inventory={}),
            "a3": Entity(agent_id="a3", locale="far", needs={"energy": 0.5}, inventory={}),
        },
        locales={
            "loc": Locale(
                locale_id="loc",
                resources={"grain": Resource(name="grain", quantity=10.0, regen_rate=1.0)},
            ),
            "far": Locale(locale_id="far"),
        },
    )
    return WorldStateStore(world)


# --- speak ---


def test_speak_broadcast_reaches_only_colocated() -> None:
    store = make_store()
    result = dispatch(store, _intent("a1", Speak(to=BROADCAST, content="hi")))
    assert result.accepted
    assert store.drain_messages("a2")  # co-located -> received
    assert not store.drain_messages("a3")  # different locale -> nothing


def test_speak_directed_to_unknown_agent_accepted_but_unheard() -> None:
    store = make_store()
    result = dispatch(store, _intent("a1", Speak(to="ghost", content="?")))
    assert result.accepted
    assert result.state_delta.changes["recipients"] == []


# --- produce / consume ---


def test_produce_harvests_and_costs_energy() -> None:
    store = make_store()
    before_energy = store.world.entities["a2"].needs["energy"]
    result = dispatch(store, _intent("a2", Produce(resource="grain", qty=3.0)))
    assert result.accepted
    assert store.world.entities["a2"].inventory["grain"] == pytest.approx(3.0)
    assert store.world.locales["loc"].resources["grain"].quantity == pytest.approx(7.0)
    assert store.world.entities["a2"].needs["energy"] < before_energy


def test_produce_is_capped_by_available_resource() -> None:
    store = make_store()
    store.world.locales["loc"].resources["grain"].quantity = 2.0
    result = dispatch(store, _intent("a2", Produce(resource="grain", qty=5.0)))
    assert result.accepted
    assert store.world.entities["a2"].inventory["grain"] == pytest.approx(2.0)


def test_produce_rejected_when_resource_absent() -> None:
    store = make_store()
    result = dispatch(store, _intent("a3", Produce(resource="grain", qty=1.0)))
    assert not result.accepted
    assert "not available" in result.reason


def test_consume_restores_energy() -> None:
    store = make_store()
    result = dispatch(store, _intent("a1", Consume(resource="grain", qty=2.0)))
    assert result.accepted
    assert store.world.entities["a1"].inventory["grain"] == pytest.approx(2.0)
    assert store.world.entities["a1"].needs["energy"] > 0.5


def test_consume_rejected_without_inventory() -> None:
    store = make_store()
    result = dispatch(store, _intent("a2", Consume(resource="grain", qty=1.0)))
    assert not result.accepted


# --- transfer ---


def test_transfer_moves_asset() -> None:
    store = make_store()
    result = dispatch(store, _intent("a1", Transfer(to="a2", asset="grain", qty=2.0)))
    assert result.accepted
    assert store.world.entities["a1"].inventory["grain"] == pytest.approx(2.0)
    assert store.world.entities["a2"].inventory["grain"] == pytest.approx(2.0)


def test_transfer_rejected_on_insufficient_balance() -> None:
    store = make_store()
    result = dispatch(store, _intent("a1", Transfer(to="a2", asset="grain", qty=99.0)))
    assert not result.accepted
    assert "insufficient" in result.reason


def test_transfer_to_self_rejected() -> None:
    store = make_store()
    result = dispatch(store, _intent("a1", Transfer(to="a1", asset="grain", qty=1.0)))
    assert not result.accepted


def test_unknown_affordance_is_rejected_not_crashed() -> None:
    store = make_store()
    # Build an intent whose action type isn't in the M0 dispatch table.
    intent = _intent("a1", Speak(to="a2", content="x"))
    object.__setattr__(intent.action, "type", "mint")  # simulate out-of-milestone type
    result = dispatch(store, intent)
    assert not result.accepted
    assert "not available" in result.reason


# --- WorldServer resolution logs receipts ---


async def test_world_server_resolution_logs_resolution_and_state_delta() -> None:
    store = make_store()
    engram = InMemoryEngramStore()
    server = WorldServer(store.world.run_id, store, FixedSchedule(1.0), engram)

    await server.resolve_intent(_intent("a1", Transfer(to="a2", asset="grain", qty=1.0)))

    resolutions = await engram.query(store.world.run_id, kinds=frozenset({ReceiptKind.RESOLUTION}))
    deltas = await engram.query(store.world.run_id, kinds=frozenset({ReceiptKind.STATE_DELTA}))
    assert len(resolutions) == 1 and resolutions[0].payload["accepted"] is True
    assert len(deltas) == 1 and deltas[0].payload["delta"]["affordance_type"] == "transfer"


async def test_world_server_rejection_logs_no_state_delta() -> None:
    store = make_store()
    engram = InMemoryEngramStore()
    server = WorldServer(store.world.run_id, store, FixedSchedule(1.0), engram)

    await server.resolve_intent(_intent("a1", Transfer(to="a2", asset="grain", qty=99.0)))

    deltas = await engram.query(store.world.run_id, kinds=frozenset({ReceiptKind.STATE_DELTA}))
    resolutions = await engram.query(store.world.run_id, kinds=frozenset({ReceiptKind.RESOLUTION}))
    assert deltas == []
    assert resolutions[0].payload["accepted"] is False


async def test_world_server_physics_and_perception_receipts() -> None:
    store = make_store()
    engram = InMemoryEngramStore()
    server = WorldServer(store.world.run_id, store, FixedSchedule(1.0), engram)

    await server.apply_physics(tick=6)
    await server.emit_perception("a1", tick=6)

    physics = await engram.query(store.world.run_id, kinds=frozenset({ReceiptKind.PHYSICS}))
    perceptions = await engram.query(store.world.run_id, kinds=frozenset({ReceiptKind.PERCEPTION}))
    assert len(physics) == 1
    assert len(perceptions) == 1
    assert perceptions[0].payload["perception"]["self_state"]["agent_id"] == "a1"


def _intent(agent_id: str, action) -> Intent:
    return Intent(agent_id=agent_id, tick=5, intent_seq=0, action=action)
