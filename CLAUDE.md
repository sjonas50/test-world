# AGORA — Project Instructions

**An air-gapped, multi-model emergent-society simulation.** A heterogeneous population of LLM agents (Claude, GPT, Gemini, Grok + local Gemma) is left alone in a sealed world with only generic affordances (speak, transfer, produce, author_rule, …). We observe whether society, economy, and law emerge. No human intervention after genesis; no exogenous information.

Design docs: `AGORA-build-doc.md` (full vision) · `docs/research.md` · `docs/architecture.md` · `docs/build-plan.md`.

## Scope of current work

Python-first build of **Milestone 0 → 1** (Spike → Governance primitives). Temporal (M2), Firecracker (M3), Streamlit dashboard (M5), and the Rust physics/rule_vm port are **deferred** — design interfaces for them but do not build them now.

## Commands

```bash
uv sync                                   # install deps
docker compose up -d                      # Postgres+pgvector, FalkorDB
uv run agora genesis --config genesis.yaml  # write GenesisConfig receipt
uv run agora run --run-id <uuid>          # run the simulation
uv run agora canary                       # verify sealed-senses before a run
uv run pytest -q                          # full test suite
uv run pytest tests/test_e2e_spike.py -q  # M0 success gate
uv run ruff check src tests               # lint
uv run ruff format src tests              # format
```

## Architecture decisions (don't relitigate)

- **Single authoritative writer.** Only `agora.world` mutates state. Agents emit `Intent`s; the world validates against physics + registered rules and may reject. A hallucinated plan is not a real change until it lands as a `STATE_DELTA` receipt.
- **One append-only log (Engram) serves three roles:** world event log, per-agent episodic memory, audit/observation. `agora_receipt` table is never UPDATEd or DELETEd. Schema is fixed (architecture.md / build-doc §7) — extend via new receipt kinds, not column changes.
- **Event-driven ticks, idle = zero cost.** Inference happens only for awake agents. `select_action` is the PIANO single-action bottleneck: exactly one affordance per intent.
- **LiteLLM is the only egress.** No agent code calls a provider SDK directly. The gateway strips tools/web/grounding and logs every request/response. This doubles as the sealed-senses boundary.
- **Three research-driven mechanics are load-bearing — keep them:**
  1. **Dynamic scarcity** (`ScarcitySchedule`: fixed/cyclic/stochastic), not a fixed level — a constant pressure stalls into one equilibrium.
  2. **Replay = world-state-deterministic + cognition-semantic.** Re-running physics+rule_vm over recorded PHYSICS+INTENT receipts must reproduce STATE_DELTAs exactly. Cognition is validated by embedding cosine (≥0.92), NOT string equality — never claim bit-identical LLM replay.
  3. **`register_rule:Enforced` carries a real `enforcement_cost`.** Reasoning-model free-riding is a measured observable (`REFUSAL` receipts, `capability_tier` index), not a bug to suppress.

## File structure

`src/agora/` — `models/` (Pydantic) · `world/` (physics, rule_vm, state, affordances) · `orchestrator/` (tick loop) · `agent/` (LangGraph cognition, memory) · `inference/` (LiteLLM gateway, canary) · `engram/` (log writer/reader/embedder) · `observation/` (Leiden, metrics) · `replay/` · `cli.py`. Tests mirror modules in `tests/`. See architecture.md "Module Layout" for the full tree.

## Conventions

- Python 3.11+, `uv` for deps, src layout, single `pyproject.toml`. Type hints on all signatures; Google-style docstrings.
- Pydantic v2 for ALL data schemas and wire types. Structured outputs over string parsing.
- Async-first (asyncpg, httpx, asyncio). `structlog` for logging — **never bare `print`**.
- ruff for format + lint. pytest with fixtures + parametrize. Pin dependency versions.
- Conventional commits (`feat:`, `fix:`, `test:`, …). Small, focused commits. Feature branches off main.

## Stack-specific pitfalls (from research — heed these)

- **Pin LangGraph `>=1.2,<2`** — 1.x broke 0.x APIs. Back the checkpointer with Engram, not the default in-memory saver.
- **FalkorDB has CDLP (label propagation), NOT Leiden.** Run real Leiden in-process via igraph+leidenalg on a graph snapshot. FalkorDB is the live-graph store only.
- **Gemini grounding/Search can default ON** in the SDK — must pass empty tools + `function_calling_config mode=NONE`. Run the canary before every run; a leak invalidates the run.
- **Pin dated model snapshots, not rolling aliases.** Log `system_fingerprint`; a detected mid-run model swap is a run-invalidating event.
- **Serve local Gemma in BF16, not FP8** — FP8 on H100 silently destroys long-context accuracy.
- **Synchronized PHASE-3 fan-out trips rate limits in <1s.** Per-provider token buckets + jitter are mandatory, not optional. Prompt caching (stable persona/world prompts) is mandatory for cost.
- **Temperature=0 + seed ≠ determinism** with MoE frontier models. This is why cognition replay is semantic, not bit-identical.
- **TGI is dead** (maintenance mode Dec 2025) — use vLLM/SGLang only.

## Working agreements

- BLUF in responses. Be direct. Rank options.
- Don't advance past a phase until its build-plan.md gate command exits 0, and `ruff check`/`format --check` pass.
- Receipts are the source of truth. When in doubt about "what happened," query Engram, don't infer.
