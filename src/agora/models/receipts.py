"""Receipt models — the append-only unit of the Engram log.

Every perception, decision, action, and physics event becomes a receipt. The
same log is read three ways: per-agent episodic memory, authoritative audit
chain, and the observation feed. :class:`ReceiptIn` is what callers append;
:class:`ReceiptOut` is what the store returns (with server-assigned fields).
"""

from __future__ import annotations

import enum
import hashlib
import json
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from agora.models.affordances import StateDelta
from agora.models.agent import Intent, Perception
from agora.models.common import AgentId, Enforcement, Phase, RuleId
from agora.models.world import RuleSpec


class ReceiptKind(enum.StrEnum):
    """The kind of event a receipt records. ``REFUSAL`` is data, not error."""

    PHYSICS = "PHYSICS"  # world: resource regen/decay, need updates
    PERCEPTION = "PERCEPTION"  # world: the exact Perception delivered to an agent
    REASONING = "REASONING"  # agent: rationale for a decision (rationale_ref target)
    INTENT = "INTENT"  # agent: the submitted Intent
    RESOLUTION = "RESOLUTION"  # world: accept/reject of an intent + reason
    STATE_DELTA = "STATE_DELTA"  # world: resulting authoritative state change
    RULE_AUTHORED = "RULE_AUTHORED"  # agent: the RuleSpec
    RULE_REGISTERED = "RULE_REGISTERED"  # agent: rule_id + Social/Enforced + authority
    REFLECTION = "REFLECTION"  # agent: synthesised beliefs (high-importance memory)
    REFUSAL = "REFUSAL"  # agent: model declined/broke character (recorded as data)


# Receipt kinds that participate in episodic memory retrieval / embedding.
MEMORY_KINDS: frozenset[ReceiptKind] = frozenset(
    {ReceiptKind.PERCEPTION, ReceiptKind.REASONING, ReceiptKind.REFLECTION}
)

# Receipt kinds replayed to reconstruct authoritative world state.
REPLAY_INPUT_KINDS: frozenset[ReceiptKind] = frozenset({ReceiptKind.PHYSICS, ReceiptKind.INTENT})


# --- Per-kind payload bodies ---


class PhysicsPayload(BaseModel):
    """PHASE 1 output: deterministic resource/need changes and any shock."""

    resource_deltas: dict[str, float] = Field(default_factory=dict)
    need_updates: dict[str, dict[str, float]] = Field(default_factory=dict)
    shock_event: dict | None = None
    scarcity_factor: float = 1.0


class PerceptionPayload(BaseModel):
    """The exact Perception delivered to an agent (its sensory record)."""

    perception: Perception


class ReasoningPayload(BaseModel):
    """An agent's internal rationale + the raw model exchange (for replay audit).

    The full prompt and response are stored so cognition replay can be validated
    by embedding cosine similarity rather than re-querying the model.
    """

    summary: str = ""
    prompt: str = ""
    response_text: str = ""
    model_id: str = ""
    prompt_hash: str = ""


class IntentPayload(BaseModel):
    """The submitted Intent."""

    intent: Intent


class ResolutionPayload(BaseModel):
    """The world's accept/reject decision for an intent."""

    accepted: bool
    reason: str = ""
    blocking_rule_id: RuleId | None = None
    enforcement_cost_paid: dict = Field(default_factory=dict)


class StateDeltaPayload(BaseModel):
    """The resulting authoritative state change."""

    delta: StateDelta


class RuleAuthoredPayload(BaseModel):
    """The authored RuleSpec."""

    rule: RuleSpec


class RuleRegisteredPayload(BaseModel):
    """A rule placed into force."""

    rule_id: RuleId
    enforcement: Enforcement
    claimed_authority: str = ""


class ReflectionPayload(BaseModel):
    """Synthesised higher-order beliefs (a high-importance memory)."""

    beliefs: list[str] = Field(default_factory=list)
    text: str = ""


class RefusalPayload(BaseModel):
    """A model refusal / break-of-character, recorded as a primary observable."""

    refused_affordance: str = ""
    raw_model_text: str = ""


def content_hash(payload: dict, parents: list[UUID]) -> bytes:
    """Compute ``hash(payload || parents)`` for tamper-evidence/DAG linkage."""
    h = hashlib.sha256()
    h.update(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))
    for parent in sorted(str(p) for p in parents):
        h.update(parent.encode("utf-8"))
    return h.digest()


class ReceiptIn(BaseModel):
    """A receipt as appended by a caller (server assigns id + created_at)."""

    run_id: str
    tick: int
    kind: ReceiptKind
    phase: Phase
    payload: dict
    agent_id: AgentId | None = None
    model_id: str | None = None
    provider: str | None = None
    capability_tier: int | None = None
    model_provenance: str | None = None
    parents: list[UUID] = Field(default_factory=list)
    sig: bytes | None = None

    def compute_hash(self) -> bytes:
        """Content hash over this receipt's payload and parents."""
        return content_hash(self.payload, self.parents)


class ReceiptOut(ReceiptIn):
    """A stored receipt, with server-assigned identity and ordering fields.

    ``seq`` is a per-store monotonic insertion sequence. It is the deterministic
    tiebreaker for canonical ordering within a ``(tick, phase)`` — using it (not
    the random ``receipt_id``) is what makes replay reproducible."""

    receipt_id: UUID
    seq: int = 0
    content_hash: bytes
    created_at: datetime
