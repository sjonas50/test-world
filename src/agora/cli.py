"""AGORA command-line interface.

Subcommands: ``genesis`` (write a genesis config), ``run`` (drive a simulation),
``status`` (summarise a run's receipts), ``canary`` (verify sealed senses).

For M0 these operate against an in-memory Engram store within a single process;
durable Postgres-backed runs arrive with the M2 Temporal wrap.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer

from agora.logging import configure_logging, get_logger

app = typer.Typer(help="AGORA — air-gapped multi-model emergent-society simulation.")
log = get_logger("cli")


@app.command()
def genesis(
    out: Path = typer.Option(Path("genesis.json"), help="Where to write the genesis config."),
    agents: int = typer.Option(6, help="Number of agents."),
    sim_days: int = typer.Option(3, help="Simulation days to run."),
    ticks_per_day: int = typer.Option(4, help="Ticks per sim-day."),
) -> None:
    """Generate a starter genesis config (2 model families, one shared locale)."""
    from uuid import uuid4

    from agora.models.world import (
        AgentSpec,
        GenesisConfig,
        Locale,
        PersonaCard,
        Resource,
        ScarcityScheduleConfig,
    )

    run_id = str(uuid4())
    families = [
        ("local-vllm", "gemma-4-31b", 0),
        ("anthropic", "claude-sonnet-4-6", 1),
    ]
    specs = []
    for i in range(agents):
        provider, model_id, tier = families[i % len(families)]
        specs.append(
            AgentSpec(
                agent_id=f"a{i}",
                model_id=model_id,
                provider=provider,
                capability_tier=tier,
                persona=PersonaCard(disposition="neutral", initial_goals=["survive", "trade"]),
                start_locale="town",
                endowment_inventory={"grain": 5.0} if i == 0 else {},
                initial_needs={"energy": 1.0},
            )
        )
    cfg = GenesisConfig(
        run_id=run_id,
        max_sim_days=sim_days,
        ticks_per_day=ticks_per_day,
        agents=specs,
        locales=[
            Locale(
                locale_id="town",
                resources={"grain": Resource(name="grain", quantity=20.0, regen_rate=1.0)},
            )
        ],
        scarcity=ScarcityScheduleConfig(kind="cyclic"),
    )
    out.write_text(cfg.model_dump_json(indent=2))
    typer.echo(f"wrote genesis for run {run_id} -> {out}")


@app.command()
def run(genesis_path: Path = typer.Argument(..., help="Path to a genesis JSON config.")) -> None:
    """Run a simulation to completion (in-memory Engram; needs provider keys)."""
    from agora.config import get_settings
    from agora.engram import InMemoryEngramStore
    from agora.models.world import GenesisConfig
    from agora.orchestrator.tick_loop import build_simulation, default_client_factory

    settings = get_settings()
    configure_logging(settings.log_level)
    cfg = GenesisConfig.model_validate_json(genesis_path.read_text())
    engram = InMemoryEngramStore()
    sim, state = build_simulation(cfg, engram, default_client_factory(settings))

    final = asyncio.run(sim.run(state))
    typer.echo(f"run {cfg.run_id} finished at tick {final.tick}")


@app.command()
def canary() -> None:
    """Probe each provider to verify senses are sealed (no live data access)."""
    from agora.config import get_settings
    from agora.inference import LiteLLMClient, run_canary_check

    settings = get_settings()
    configure_logging(settings.log_level)
    client = LiteLLMClient(embedding_model=settings.embedding_model)
    roster = [
        ("anthropic", settings.model_sonnet),
        ("openai", settings.model_gpt),
        ("google", settings.model_gemini),
        ("xai", settings.model_grok),
    ]

    async def _run() -> None:
        for provider, model_id in roster:
            result = await run_canary_check(client, provider=provider, model_id=model_id)
            status = "PASS" if result.passed else "FAIL"
            typer.echo(f"[{status}] {provider}:{model_id} — {result.reason or 'sealed'}")

    asyncio.run(_run())


@app.command()
def status(genesis_path: Path = typer.Argument(..., help="Path to a genesis JSON config.")) -> None:
    """Print a short summary of a genesis config (full run status needs PG; M2)."""
    cfg = json.loads(genesis_path.read_text())
    typer.echo(
        f"run {cfg['run_id']}: {len(cfg['agents'])} agents, "
        f"{cfg['max_sim_days']}d x {cfg['ticks_per_day']} ticks"
    )


if __name__ == "__main__":  # pragma: no cover
    app()
