"""PHASE 1 — the deterministic scarcity/physics engine.

Research Improvement #1: scarcity is **dynamic**, not a fixed level. A constant
regen rate stalls the world into a single equilibrium; cyclic and stochastic
schedules keep it in the Yerkes-Dodson medium-pressure band over a long run.
Everything here is deterministic given the schedule seed, so world-state replay
is bit-identical.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from agora.models.receipts import PhysicsPayload
from agora.models.world import ScarcityScheduleConfig, WorldState

# Default per-tick rates (overridable later via genesis).
DEFAULT_NEED_DECAY = 0.05  # how fast a need depletes each tick


@dataclass(frozen=True)
class ScarcityTick:
    """The scarcity outcome for a single tick."""

    factor: float  # multiplier applied to every resource's base regen rate
    shock: dict | None = None  # optional shock event recorded in the receipt


@runtime_checkable
class ScarcitySchedule(Protocol):
    """Maps a tick to its scarcity outcome. Implementations must be pure."""

    def at(self, tick: int) -> ScarcityTick: ...


@dataclass(frozen=True)
class FixedSchedule:
    """Constant regen — the baseline (expected to stall; use for controls)."""

    factor: float = 1.0

    def at(self, tick: int) -> ScarcityTick:
        return ScarcityTick(factor=self.factor)


@dataclass(frozen=True)
class CyclicSchedule:
    """Sinusoidal seasons around a base of 1.0."""

    period: int = 48
    amplitude: float = 0.5

    def at(self, tick: int) -> ScarcityTick:
        phase = 2.0 * math.pi * (tick % self.period) / self.period
        factor = max(0.0, 1.0 + self.amplitude * math.sin(phase))
        return ScarcityTick(factor=factor)


@dataclass(frozen=True)
class StochasticSchedule:
    """Poisson shock events that crater regen, deterministic per tick via a
    seed-derived PRNG (no reliance on Python's salted hash)."""

    seed: int = 42
    shock_rate: float = 0.05
    shock_magnitude: float = 0.5
    _rng_cache: dict = field(default_factory=dict, compare=False, repr=False)

    def _draw(self, tick: int) -> float:
        import random

        # Deterministic per (seed, tick); independent of call order.
        return random.Random(self.seed * 1_000_003 + tick).random()

    def at(self, tick: int) -> ScarcityTick:
        if self._draw(tick) < self.shock_rate:
            factor = max(0.0, 1.0 - self.shock_magnitude)
            return ScarcityTick(
                factor=factor,
                shock={"type": "scarcity_shock", "magnitude": self.shock_magnitude},
            )
        return ScarcityTick(factor=1.0)


def build_schedule(config: ScarcityScheduleConfig) -> ScarcitySchedule:
    """Construct the schedule selected by genesis configuration."""
    if config.kind == "fixed":
        return FixedSchedule()
    if config.kind == "cyclic":
        return CyclicSchedule(period=config.cycle_period, amplitude=config.amplitude)
    if config.kind == "stochastic":
        return StochasticSchedule(
            seed=config.seed,
            shock_rate=config.shock_rate,
            shock_magnitude=config.shock_magnitude,
        )
    raise ValueError(f"unknown scarcity schedule kind: {config.kind!r}")


class ScarcityEngine:
    """Applies PHASE-1 physics to world state. Stateless; all state lives in
    :class:`~agora.models.world.WorldState`."""

    def __init__(self, need_decay: float = DEFAULT_NEED_DECAY) -> None:
        self._need_decay = need_decay

    def advance(self, state: WorldState, tick: int, schedule: ScarcitySchedule) -> PhysicsPayload:
        """Apply resource regen (scaled by the schedule) and need decay. Mutates
        ``state`` and returns the PHYSICS receipt payload."""
        st = schedule.at(tick)
        resource_deltas: dict[str, float] = {}

        for locale in state.locales.values():
            for res in locale.resources.values():
                regen = res.regen_rate * st.factor
                before = res.quantity
                after = before + regen
                if res.max_quantity is not None:
                    after = min(after, res.max_quantity)
                res.quantity = after
                if after != before:
                    resource_deltas[f"{locale.locale_id}:{res.name}"] = after - before

        need_updates: dict[str, dict[str, float]] = {}
        for entity in state.entities.values():
            if not entity.alive:
                continue
            updated: dict[str, float] = {}
            for need, value in entity.needs.items():
                new_value = max(0.0, value - self._need_decay)
                if new_value != value:
                    entity.needs[need] = new_value
                    updated[need] = new_value
            if updated:
                need_updates[entity.agent_id] = updated

        return PhysicsPayload(
            resource_deltas=resource_deltas,
            need_updates=need_updates,
            shock_event=st.shock,
            scarcity_factor=st.factor,
        )
