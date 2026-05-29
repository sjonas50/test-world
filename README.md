# AGORA

**An air-gapped, multi-model emergent-society simulation.**

A heterogeneous population of LLM agents (Claude, GPT, Gemini, Grok + local Gemma) is left alone in a sealed virtual world for a fixed budget of sim-days, equipped only with generic affordances (speak, transfer, produce, claim, mint, author_rule, register_rule …). We observe whether society, economy, and law emerge. No human intervention after genesis; no exogenous information.

## Documents

| Doc | What it is |
|---|---|
| [`AGORA-build-doc.md`](AGORA-build-doc.md) | Full design vision (v0.3) — six planes, affordance API, rule mechanic, model roster |
| [`docs/research.md`](docs/research.md) | Validated stack + the 3 key improvements over the design draft |
| [`docs/architecture.md`](docs/architecture.md) | Engineering spec, Milestone 0→2, module layout |
| [`docs/build-plan.md`](docs/build-plan.md) | 7-phase gated build plan |
| [`CLAUDE.md`](CLAUDE.md) | Project instructions, commands, decisions, pitfalls |

## Status

Planning complete. Build targets a **Python-first Milestone 0→1** (Spike → Governance primitives). Temporal (M2), Firecracker isolation (M3), dashboard (M5), and a Rust physics/rule-VM port are deferred behind pre-shaped interfaces.

## Stack

Python 3.11+ · uv · Pydantic v2 · FastAPI · LangGraph · LiteLLM · PostgreSQL + pgvector · FalkorDB · igraph/leidenalg · ruff · pytest.

## Quickstart (once Phase 0 lands)

```bash
uv sync
docker compose up -d            # Postgres+pgvector, FalkorDB
uv run agora canary             # verify sealed-senses
uv run agora genesis --config genesis.yaml
uv run agora run --run-id <uuid>
uv run pytest -q
```
