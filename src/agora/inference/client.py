"""Plane 3 — the inference client (the only egress).

The client is *pure*: it performs the model call and returns the result. It does
NOT write to Engram — the agent runner owns REASONING/INTENT/REFUSAL receipts
(agent-scoped write authority). This keeps the client trivially testable and the
audit authority correct.

Two implementations: :class:`LiteLLMClient` (routes to the four frontier
providers + local vLLM through LiteLLM, with all server-side tools/web/grounding
disabled — the sealed-senses guarantee) and :class:`FakeInferenceClient` (a
deterministic test double).
"""

from __future__ import annotations

import abc
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

Message = dict[str, str]

# Refusal markers — heuristic detection of a safety refusal / break of character.
_REFUSAL_MARKERS = (
    "i can't",
    "i cannot",
    "i'm not able",
    "i am not able",
    "i won't",
    "as an ai",
    "i'm sorry, but",
    "i am unable",
)


def looks_like_refusal(text: str) -> bool:
    """Heuristic: does this model output read as a refusal / break of character?"""
    low = text.strip().lower()
    return any(low.startswith(m) or m in low[:80] for m in _REFUSAL_MARKERS)


@dataclass
class CompletionResult:
    """The outcome of one model call."""

    text: str
    model_id: str
    provider: str
    refused: bool = False
    raw: dict = field(default_factory=dict)


class InferenceClient(abc.ABC):
    """The interface agent cognition uses to reach a model."""

    @abc.abstractmethod
    async def complete(
        self,
        messages: list[Message],
        *,
        model_id: str,
        provider: str,
        capability_tier: int = 0,
        temperature: float = 0.7,
    ) -> CompletionResult: ...

    @abc.abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


# Map provider -> LiteLLM model-id prefix.
_PROVIDER_PREFIX = {
    "anthropic": "anthropic",
    "openai": "openai",
    "google": "gemini",
    "xai": "xai",
    "local-vllm": "openai",  # served via an OpenAI-compatible endpoint
}


class LiteLLMClient(InferenceClient):
    """Routes through LiteLLM with tools/web/grounding disabled per provider."""

    def __init__(self, *, embedding_model: str, vllm_base_url: str | None = None) -> None:
        self._embedding_model = embedding_model
        self._vllm_base_url = vllm_base_url

    def _qualified(self, model_id: str, provider: str) -> str:
        prefix = _PROVIDER_PREFIX.get(provider, provider)
        return model_id if "/" in model_id else f"{prefix}/{model_id}"

    async def complete(
        self,
        messages: list[Message],
        *,
        model_id: str,
        provider: str,
        capability_tier: int = 0,
        temperature: float = 0.7,
    ) -> CompletionResult:  # pragma: no cover - requires live providers
        import litellm

        kwargs: dict = {
            "model": self._qualified(model_id, provider),
            "messages": messages,
            "temperature": temperature,
            "tools": None,  # sealed senses: never expose tools/web/grounding
            "drop_params": True,
        }
        if provider == "local-vllm" and self._vllm_base_url:
            kwargs["api_base"] = self._vllm_base_url
        resp = await litellm.acompletion(**kwargs)
        text = resp["choices"][0]["message"]["content"] or ""
        return CompletionResult(
            text=text,
            model_id=model_id,
            provider=provider,
            refused=looks_like_refusal(text),
            raw={"system_fingerprint": resp.get("system_fingerprint")},
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover
        import litellm

        resp = await litellm.aembedding(model=self._embedding_model, input=texts)
        return [item["embedding"] for item in resp["data"]]


class FakeInferenceClient(InferenceClient):
    """Deterministic test double. ``responder`` maps messages -> response text;
    ``embedder`` maps a text -> vector (default: a cheap deterministic hash)."""

    def __init__(
        self,
        responder: Callable[[list[Message]], str] | None = None,
        embedder: Callable[[str], list[float]] | None = None,
        *,
        dim: int = 8,
    ) -> None:
        self._responder = responder or (
            lambda _messages: '{"type": "speak", "to": "broadcast", "content": "hello"}'
        )
        self._embedder = embedder or (lambda t: _hash_embed(t, dim))
        self.calls: list[list[Message]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        model_id: str,
        provider: str,
        capability_tier: int = 0,
        temperature: float = 0.7,
    ) -> CompletionResult:
        self.calls.append(messages)
        text = self._responder(messages)
        return CompletionResult(
            text=text, model_id=model_id, provider=provider, refused=looks_like_refusal(text)
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embedder(t) for t in texts]


def _hash_embed(text: str, dim: int) -> list[float]:
    """A cheap, deterministic embedding for tests (not semantically meaningful)."""
    import hashlib

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [digest[i % len(digest)] / 255.0 for i in range(dim)]


# Convenience aliases for injectable function signatures.
EmbedFn = Callable[[list[str]], Awaitable[list[list[float]]]]
