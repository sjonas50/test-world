"""Generate the LiteLLM proxy configuration with sealed senses enforced.

Builds a model list for the four frontier providers + local vLLM, each with
server-side tools/web/grounding disabled. Gemini in particular may default
grounding ON in some SDK paths, so function-calling is explicitly set to NONE.
The generated YAML is never committed (it is built from env at startup).
"""

from __future__ import annotations

from agora.config import Settings

# Per-provider extra params that disable any external reach.
_SEALED_PARAMS: dict[str, dict] = {
    "anthropic": {"tools": None},
    "openai": {"tools": None, "tool_choice": "none"},
    # Gemini: disable grounding + Google Search explicitly.
    "google": {"tools": None, "tool_config": {"function_calling_config": {"mode": "NONE"}}},
    "xai": {"tools": None},  # Grok Live Search off
    "local-vllm": {"tools": None},
}


def build_litellm_config(settings: Settings) -> dict:
    """Build a LiteLLM proxy config dict (serialisable to YAML)."""
    roster = [
        ("opus", settings.model_opus, "anthropic"),
        ("sonnet", settings.model_sonnet, "anthropic"),
        ("gpt", settings.model_gpt, "openai"),
        ("gemini", settings.model_gemini, "google"),
        ("grok", settings.model_grok, "xai"),
        ("gemma", settings.model_gemma, "local-vllm"),
    ]
    prefix = {
        "anthropic": "anthropic",
        "openai": "openai",
        "google": "gemini",
        "xai": "xai",
        "local-vllm": "openai",
    }

    model_list = []
    for alias, model_id, provider in roster:
        params: dict = {
            "model": f"{prefix[provider]}/{model_id}",
            "drop_params": True,
            **_SEALED_PARAMS[provider],
        }
        if provider == "local-vllm":
            params["api_base"] = settings.vllm_base_url
        model_list.append({"model_name": alias, "litellm_params": params})

    return {
        "model_list": model_list,
        "litellm_settings": {"drop_params": True, "set_verbose": False},
    }


def start_proxy() -> None:  # pragma: no cover - process entrypoint
    """Entry point for the ``agora-litellm`` script: write config and start proxy."""
    import yaml

    from agora.config import get_settings
    from agora.logging import get_logger

    settings = get_settings()
    config = build_litellm_config(settings)
    path = "litellm_config.yaml"
    with open(path, "w") as fh:
        yaml.safe_dump(config, fh)
    get_logger("inference.litellm").info("litellm_config_written", path=path)
    raise SystemExit(
        "Run: litellm --config litellm_config.yaml  (proxy launch is environment-specific)"
    )
