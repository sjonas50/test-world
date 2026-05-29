"""Phase 3 gate: scarcity engine determinism and dynamic-schedule behaviour."""

from __future__ import annotations

import copy

import pytest

from agora.models.world import Entity, Locale, Resource, ScarcityScheduleConfig, WorldState
from agora.world.physics import (
    CyclicSchedule,
    FixedSchedule,
    ScarcityEngine,
    StochasticSchedule,
    build_schedule,
)


def make_world() -> WorldState:
    return WorldState(
        run_id="run_x",
        tick=0,
        entities={
            "a1": Entity(agent_id="a1", locale="loc", needs={"energy": 1.0}),
        },
        locales={
            "loc": Locale(
                locale_id="loc",
                resources={
                    "grain": Resource(
                        name="grain", quantity=0.0, regen_rate=2.0, max_quantity=100.0
                    )
                },
            )
        },
    )


def test_fixed_schedule_regen_and_need_decay() -> None:
    engine = ScarcityEngine(need_decay=0.05)
    world = make_world()
    payload = engine.advance(world, tick=1, schedule=FixedSchedule(1.0))

    assert world.locales["loc"].resources["grain"].quantity == pytest.approx(2.0)
    assert world.entities["a1"].needs["energy"] == pytest.approx(0.95)
    assert payload.scarcity_factor == 1.0
    assert payload.resource_deltas["loc:grain"] == pytest.approx(2.0)
    assert payload.need_updates["a1"]["energy"] == pytest.approx(0.95)


def test_resource_respects_max_quantity() -> None:
    engine = ScarcityEngine()
    world = make_world()
    world.locales["loc"].resources["grain"].quantity = 99.5
    engine.advance(world, tick=1, schedule=FixedSchedule(1.0))
    assert world.locales["loc"].resources["grain"].quantity == pytest.approx(100.0)


def test_cyclic_schedule_varies_with_tick() -> None:
    sched = CyclicSchedule(period=4, amplitude=0.5)
    factors = [sched.at(t).factor for t in range(4)]
    # tick 0 -> 1.0, tick 1 -> 1.5 (sin peak), tick 3 -> 0.5 (trough)
    assert factors[0] == pytest.approx(1.0)
    assert factors[1] == pytest.approx(1.5)
    assert factors[3] == pytest.approx(0.5)
    # Not a constant — this is the whole point of dynamic scarcity.
    assert len(set(round(f, 6) for f in factors)) > 1


def test_stochastic_schedule_is_deterministic_per_seed() -> None:
    s1 = StochasticSchedule(seed=7, shock_rate=0.5, shock_magnitude=0.5)
    s2 = StochasticSchedule(seed=7, shock_rate=0.5, shock_magnitude=0.5)
    assert [s1.at(t).factor for t in range(50)] == [s2.at(t).factor for t in range(50)]
    # A different seed produces a different shock sequence.
    s3 = StochasticSchedule(seed=8, shock_rate=0.5, shock_magnitude=0.5)
    assert [s1.at(t).factor for t in range(50)] != [s3.at(t).factor for t in range(50)]


def test_stochastic_shock_records_event() -> None:
    sched = StochasticSchedule(seed=7, shock_rate=1.0, shock_magnitude=0.5)  # always shock
    tick = sched.at(3)
    assert tick.shock is not None
    assert tick.factor == pytest.approx(0.5)


def test_engine_advance_is_bit_identical_on_replay() -> None:
    """Same starting state + same schedule + same ticks -> identical payloads.
    This underpins world-state-deterministic replay (Research Improvement #2)."""
    engine = ScarcityEngine()
    sched = build_schedule(
        ScarcityScheduleConfig(kind="stochastic", seed=99, shock_rate=0.3, shock_magnitude=0.4)
    )

    world_a = make_world()
    world_b = copy.deepcopy(world_a)

    run_a = [engine.advance(world_a, t, sched).model_dump() for t in range(1, 20)]
    run_b = [engine.advance(world_b, t, sched).model_dump() for t in range(1, 20)]

    assert run_a == run_b
    assert world_a.model_dump() == world_b.model_dump()


def test_build_schedule_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown scarcity schedule"):
        build_schedule(ScarcityScheduleConfig(kind="chaos"))
