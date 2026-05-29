"""The rule VM. M0: an accept-all stub with the real interface in place.

The M1 implementation (Phase 6) compiles ``RuleSpec.predicate`` into a callable,
rejects violating intents in PHASE 4, and deducts ``enforcement_cost`` from the
registering agent (Research Improvement #3). The :meth:`RuleVM.evaluate`
signature is fixed now so the orchestrator and a future Rust port are unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agora.models.agent import Intent
from agora.models.world import WorldState


@dataclass
class RuleVerdict:
    """The rule VM's decision on a single intent."""

    accepted: bool
    reason: str = ""
    blocking_rule_id: str | None = None
    enforcement_cost: dict = field(default_factory=dict)


class RuleVM:
    """Evaluates intents against the registered Enforced rules.

    M0 enforces nothing (no rules exist yet); every intent passes. Physics and
    affordance-level validation still apply downstream in the dispatcher.
    """

    def evaluate(self, intent: Intent, state: WorldState) -> RuleVerdict:
        return RuleVerdict(accepted=True)
