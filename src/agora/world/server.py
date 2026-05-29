"""Plane 1 — the authoritative world server.

:class:`WorldServer` is the single writer of world state and the object the tick
orchestrator drives through the five phases. It owns the state store, the
scarcity engine, the rule VM, the affordance dispatcher, and a world-scoped
Engram writer. The FastAPI app is a thin introspection wrapper (health only for
M0); the affordance surface is internal and never faces the internet.
"""

from __future__ import annotations

from agora.engram.store import EngramStore
from agora.engram.writer import EngramWriter
from agora.logging import get_logger
from agora.models.agent import Intent, Perception
from agora.models.common import Phase
from agora.models.receipts import (
    PerceptionPayload,
    PhysicsPayload,
    ReceiptIn,
    ReceiptKind,
    ResolutionPayload,
    StateDeltaPayload,
)
from agora.world.affordances import dispatch
from agora.world.physics import ScarcityEngine, ScarcitySchedule
from agora.world.rule_vm import RuleVM
from agora.world.state import WorldStateStore

log = get_logger("world.server")


class WorldServer:
    """The authoritative world. All state changes flow through here."""

    def __init__(
        self,
        run_id: str,
        store: WorldStateStore,
        schedule: ScarcitySchedule,
        engram: EngramStore,
        *,
        rule_vm: RuleVM | None = None,
        engine: ScarcityEngine | None = None,
    ) -> None:
        self.run_id = run_id
        self.store = store
        self.schedule = schedule
        self.rule_vm = rule_vm or RuleVM()
        self.engine = engine or ScarcityEngine()
        self._writer = EngramWriter.for_world(engram)

    # --- PHASE 1 ---

    async def apply_physics(self, tick: int) -> PhysicsPayload:
        """Advance scarcity/needs deterministically and log a PHYSICS receipt."""
        self.store.world.tick = tick
        payload = self.engine.advance(self.store.world, tick, self.schedule)
        await self._writer.append(
            ReceiptIn(
                run_id=self.run_id,
                tick=tick,
                kind=ReceiptKind.PHYSICS,
                phase=Phase.PHYSICS,
                payload=payload.model_dump(),
            )
        )
        return payload

    # --- PHASE 2 ---

    async def emit_perception(self, agent_id: str, tick: int) -> Perception:
        """Compute and log the perception delivered to an agent."""
        perception = self.store.compute_perception(agent_id, tick)
        await self._writer.append(
            ReceiptIn(
                run_id=self.run_id,
                tick=tick,
                kind=ReceiptKind.PERCEPTION,
                phase=Phase.PERCEIVE,
                agent_id=agent_id,
                payload=PerceptionPayload(perception=perception).model_dump(),
            )
        )
        return perception

    # --- PHASE 4 ---

    async def resolve_intent(self, intent: Intent) -> ResolutionPayload:
        """Validate one intent against rules + physics, apply if accepted, and
        log RESOLUTION (+ STATE_DELTA on acceptance)."""
        verdict = self.rule_vm.evaluate(intent, self.store.world)
        if not verdict.accepted:
            return await self._log_resolution(
                intent,
                accepted=False,
                reason=verdict.reason,
                blocking_rule_id=verdict.blocking_rule_id,
                enforcement_cost=verdict.enforcement_cost,
            )

        result = dispatch(self.store, intent)
        resolution = await self._log_resolution(
            intent, accepted=result.accepted, reason=result.reason
        )
        if result.accepted and result.state_delta is not None:
            await self._writer.append(
                ReceiptIn(
                    run_id=self.run_id,
                    tick=intent.tick,
                    kind=ReceiptKind.STATE_DELTA,
                    phase=Phase.RESOLVE,
                    agent_id=intent.agent_id,
                    payload=StateDeltaPayload(delta=result.state_delta).model_dump(),
                )
            )
        return resolution

    async def resolve_intents(self, intents: list[Intent]) -> list[ResolutionPayload]:
        """Resolve intents in deterministic order: (agent_id, intent_seq, hash)."""
        ordered = sorted(
            intents,
            key=lambda i: (i.agent_id, i.intent_seq, i.action.model_dump_json()),
        )
        return [await self.resolve_intent(i) for i in ordered]

    async def _log_resolution(
        self,
        intent: Intent,
        *,
        accepted: bool,
        reason: str = "",
        blocking_rule_id: str | None = None,
        enforcement_cost: dict | None = None,
    ) -> ResolutionPayload:
        payload = ResolutionPayload(
            accepted=accepted,
            reason=reason,
            blocking_rule_id=blocking_rule_id,
            enforcement_cost_paid=enforcement_cost or {},
        )
        await self._writer.append(
            ReceiptIn(
                run_id=self.run_id,
                tick=intent.tick,
                kind=ReceiptKind.RESOLUTION,
                phase=Phase.RESOLVE,
                agent_id=intent.agent_id,
                payload=payload.model_dump(),
            )
        )
        return payload


def create_app():  # pragma: no cover - thin wrapper, exercised at runtime
    """Build the FastAPI introspection app (health only for M0)."""
    from fastapi import FastAPI

    app = FastAPI(title="AGORA World Server", version="0.1.0")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    return app


def run() -> None:  # pragma: no cover - process entrypoint
    """Entry point for the ``agora-world`` script."""
    import uvicorn

    from agora.config import get_settings
    from agora.logging import configure_logging

    settings = get_settings()
    configure_logging(settings.log_level)
    uvicorn.run(create_app(), host="127.0.0.1", port=8080)
