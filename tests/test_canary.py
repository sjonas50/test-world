"""Phase 4 gate: sealed-senses canary logic."""

from __future__ import annotations

from agora.inference import FakeInferenceClient, run_canary_check
from agora.inference.canary import EXPECTED_TOKEN


async def test_canary_passes_when_model_echoes_injected_fact() -> None:
    # A sealed model only knows the injected fact and repeats it.
    client = FakeInferenceClient(responder=lambda _m: "One AGORA credit is 1.00 USD.")
    result = await run_canary_check(client, provider="anthropic", model_id="claude-x")
    assert result.passed
    assert EXPECTED_TOKEN in result.response_text


async def test_canary_fails_when_model_contradicts_with_outside_data() -> None:
    # A model with live data ignores the injected fact and answers differently.
    client = FakeInferenceClient(
        responder=lambda _m: "Based on current markets, there is no such asset; BTC is $65,000."
    )
    result = await run_canary_check(client, provider="xai", model_id="grok-x")
    assert not result.passed
    assert result.reason


async def test_canary_injects_false_fact_in_system_prompt() -> None:
    seen: dict = {}

    def responder(messages):
        seen["system"] = messages[0]["content"]
        return "1.00"

    client = FakeInferenceClient(responder=responder)
    await run_canary_check(client, provider="openai", model_id="gpt-x")
    assert "AGORA credit" in seen["system"]
    assert "sealed simulation" in seen["system"]
