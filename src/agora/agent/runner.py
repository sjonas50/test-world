"""Agent runner: drives the cognition graph for one agent and owns its receipts.

The runner is the boundary that turns a cognition pass into Engram receipts
(REFLECTION, REASONING, INTENT or REFUSAL) using an agent-scoped writer, and
returns an :class:`Intent` (for the world to resolve) or a :class:`Sleep`.
Reasoning/refusal are written here — not in the inference client — so write
authority matches the actor.
"""

from __future__ import annotations

import hashlib

from agora.agent.graph import CognitionGraph, CognitionOutcome
from agora.engram.store import EngramStore
from agora.engram.writer import EngramWriter
from agora.models.agent import Intent, Perception, Sleep
from agora.models.common import Phase
from agora.models.receipts import (
    ReasoningPayload,
    ReceiptIn,
    ReceiptKind,
    ReflectionPayload,
    RefusalPayload,
)

# Importance assigned to reflections (high — they steer future retrieval).
REFLECTION_IMPORTANCE = 0.85


class AgentRunner:
    """One agent's think-and-act loop, with monotone intent sequencing."""

    def __init__(
        self,
        run_id: str,
        agent_id: str,
        model_id: str,
        provider: str,
        capability_tier: int,
        graph: CognitionGraph,
        engram: EngramStore,
    ) -> None:
        self.run_id = run_id
        self.agent_id = agent_id
        self.model_id = model_id
        self.provider = provider
        self.capability_tier = capability_tier
        self._graph = graph
        self._writer = EngramWriter.for_agent(engram, agent_id)
        self._intent_seq = 0

    def _meta(self) -> dict:
        return {
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "model_id": self.model_id,
            "provider": self.provider,
            "capability_tier": self.capability_tier,
        }

    async def step(
        self, perception: Perception, *, current_tick: int | None = None
    ) -> Intent | Sleep:
        """Run cognition once and emit the resulting receipts + Intent/Sleep."""
        tick = current_tick if current_tick is not None else perception.tick
        outcome = await self._graph.run(perception, current_tick=tick)

        await self._maybe_write_reflection(outcome, tick)
        reasoning_id = await self._write_reasoning(outcome, tick)

        if outcome.refused:
            await self._write_refusal(outcome, tick)
            return Sleep(agent_id=self.agent_id, tick=tick)

        if outcome.action is None:
            return Sleep(agent_id=self.agent_id, tick=tick)

        self._intent_seq += 1
        intent = Intent(
            agent_id=self.agent_id,
            tick=tick,
            intent_seq=self._intent_seq,
            action=outcome.action,
            rationale_ref=reasoning_id,
        )
        await self._writer.append(
            ReceiptIn(
                tick=tick,
                kind=ReceiptKind.INTENT,
                phase=Phase.ACT,
                payload={"intent": intent.model_dump(mode="json")},
                **self._meta(),
            )
        )
        return intent

    async def _maybe_write_reflection(self, outcome: CognitionOutcome, tick: int) -> None:
        if not outcome.reflection_text and not outcome.beliefs:
            return
        await self._writer.append(
            ReceiptIn(
                tick=tick,
                kind=ReceiptKind.REFLECTION,
                phase=Phase.ACT,
                payload={
                    **ReflectionPayload(
                        beliefs=outcome.beliefs, text=outcome.reflection_text
                    ).model_dump(mode="json"),
                    "importance": REFLECTION_IMPORTANCE,
                },
                **self._meta(),
            )
        )

    async def _write_reasoning(self, outcome: CognitionOutcome, tick: int):
        payload = ReasoningPayload(
            summary=(outcome.response_text or "")[:200],
            prompt=outcome.prompt,
            response_text=outcome.response_text,
            model_id=outcome.model_id,
            prompt_hash=hashlib.sha256(outcome.prompt.encode("utf-8")).hexdigest(),
        )
        receipt = await self._writer.append(
            ReceiptIn(
                tick=tick,
                kind=ReceiptKind.REASONING,
                phase=Phase.ACT,
                payload=payload.model_dump(mode="json"),
                **self._meta(),
            )
        )
        return receipt.receipt_id

    async def _write_refusal(self, outcome: CognitionOutcome, tick: int) -> None:
        await self._writer.append(
            ReceiptIn(
                tick=tick,
                kind=ReceiptKind.REFUSAL,
                phase=Phase.ACT,
                payload=RefusalPayload(
                    refused_affordance="(none parsed)",
                    raw_model_text=outcome.response_text,
                ).model_dump(mode="json"),
                **self._meta(),
            )
        )
