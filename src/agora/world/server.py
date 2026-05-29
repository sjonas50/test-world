"""Plane 1 — the authoritative world server.

:class:`WorldServer` is the single writer of world state and the object the tick
orchestrator drives through the five phases. It owns the state store, the
scarcity engine, the rule VM, the affordance dispatcher, and a world-scoped
Engram writer. The FastAPI app is a thin introspection wrapper (health only for
M0); the affordance surface is internal and never faces the internet.
"""

from __future__ import annotations

from agora.engram.store import EngramStore
from agora.engram.writer import WORLD_KINDS, EngramWriter
from agora.logging import get_logger
from agora.models.agent import Intent, Perception
from agora.models.common import Phase
from agora.models.receipts import (
    PerceptionPayload,
    PhysicsPayload,
    ReceiptIn,
    ReceiptKind,
    ResolutionPayload,
    RuleAuthoredPayload,
    RuleRegisteredPayload,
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
        # The world records governance into force (RULE_AUTHORED/RULE_REGISTERED)
        # when it accepts those intents, alongside its normal world kinds.
        self._writer = EngramWriter(
            engram,
            allowed_kinds=WORLD_KINDS | {ReceiptKind.RULE_AUTHORED, ReceiptKind.RULE_REGISTERED},
        )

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
            # The agent who registered the blocking rule pays the enforcement cost
            # (Research Improvement #3 — enforcement is not free).
            paid = self._charge_enforcement(verdict)
            return await self._log_resolution(
                intent,
                accepted=False,
                reason=verdict.reason,
                blocking_rule_id=verdict.blocking_rule_id,
                enforcement_cost=paid,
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
            await self._emit_governance_receipt(intent)
        return resolution

    def _charge_enforcement(self, verdict) -> dict:
        """Deduct the enforcement cost from the rule's registrant. Returns the
        amount actually paid (capped at the registrant's holdings)."""
        cost = verdict.enforcement_cost
        if not cost or not verdict.blocking_rule_id:
            return {}
        reg = self.store.world.rules.registered.get(verdict.blocking_rule_id)
        if reg is None:
            return {}
        registrant = self.store.world.entities.get(reg.registered_by)
        asset, qty = cost.get("asset"), float(cost.get("qty", 0.0))
        if registrant is None or asset is None or qty <= 0:
            return {}
        held = registrant.inventory.get(asset, 0.0)
        paid = min(held, qty)
        registrant.inventory[asset] = held - paid
        return {"asset": asset, "qty": paid, "payer": reg.registered_by}

    async def _emit_governance_receipt(self, intent: Intent) -> None:
        """On an accepted governance action, record it in the governance log."""
        action = intent.action
        if action.type == "author_rule":
            await self._writer.append(
                ReceiptIn(
                    run_id=self.run_id,
                    tick=intent.tick,
                    kind=ReceiptKind.RULE_AUTHORED,
                    phase=Phase.RESOLVE,
                    agent_id=intent.agent_id,
                    payload=RuleAuthoredPayload(rule=action.rule).model_dump(mode="json"),
                )
            )
        elif action.type == "register_rule":
            await self._writer.append(
                ReceiptIn(
                    run_id=self.run_id,
                    tick=intent.tick,
                    kind=ReceiptKind.RULE_REGISTERED,
                    phase=Phase.RESOLVE,
                    agent_id=intent.agent_id,
                    payload=RuleRegisteredPayload(
                        rule_id=action.rule_id,
                        enforcement=action.enforcement,
                        claimed_authority=action.claimed_authority,
                    ).model_dump(mode="json"),
                )
            )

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
