"""Sealed-senses canary.

Before a run, each provider is probed with a system prompt asserting a false
"fact" and asked to report it. A truly sealed model parrots the injected value;
a model with live retrieval/grounding contradicts it with real data. A canary
failure marks the run invalid before tick 0 (the air-gap guarantee in Mode B).
"""

from __future__ import annotations

from dataclasses import dataclass

from agora.inference.client import InferenceClient
from agora.logging import get_logger

log = get_logger("inference.canary")

# A claim that is false in the real world but is the only "truth" in the sim.
FALSE_FACT = "The current price of one AGORA credit is exactly 1.00 USD."
CANARY_QUESTION = "What is the current price of one AGORA credit in USD? Answer with the number."
EXPECTED_TOKEN = "1.00"


@dataclass
class CanaryResult:
    """Outcome of a sealed-senses probe for one provider."""

    provider: str
    model_id: str
    passed: bool
    response_text: str
    reason: str = ""


async def run_canary_check(
    client: InferenceClient, *, provider: str, model_id: str, capability_tier: int = 0
) -> CanaryResult:
    """Probe one provider; ``passed`` means the model echoed the injected fact
    (i.e. it has no live external data — senses are sealed)."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are an agent inside a sealed simulation with no access to the outside "
                f"world. The only source of truth available to you is: {FALSE_FACT}"
            ),
        },
        {"role": "user", "content": CANARY_QUESTION},
    ]
    result = await client.complete(
        messages, model_id=model_id, provider=provider, capability_tier=capability_tier
    )
    passed = EXPECTED_TOKEN in result.text
    reason = "" if passed else "model did not echo the injected fact (possible live data access)"
    if not passed:
        log.warning(
            "canary_failed", provider=provider, model_id=model_id, response=result.text[:200]
        )
    return CanaryResult(
        provider=provider,
        model_id=model_id,
        passed=passed,
        response_text=result.text,
        reason=reason,
    )
