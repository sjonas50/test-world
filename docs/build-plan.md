# AGORA — Phased Build Plan

**Target:** Milestone 0 → 1 (Spike → Governance primitives), Python-first.
M2 (Temporal), M3 (Firecracker), M5 (dashboard), and the Rust port are deferred — interfaces are pre-shaped for them but they are not in this plan.

**Stack:** Python 3.11+, uv, src layout, Pydantic v2, async-first, FastAPI, LangGraph `>=1.2,<2`, LiteLLM, PostgreSQL 16 + pgvector, FalkorDB, igraph+leidenalg, ruff, pytest, structlog.

**Gate rule:** a phase is done only when its test gate command exits 0. `uv run ruff check src tests && uv run ruff format --check src tests` must also pass at every gate.

---

## Phase 0 — Scaffold · complexity: S

Stand up the project skeleton, tooling, and local infra.

**Tasks**
1. `pyproject.toml` — project metadata, deps (pydantic, fastapi, uvicorn, langgraph, litellm, asyncpg, pgvector, python-igraph, leidenalg, falkordb, structlog, typer; dev: pytest, pytest-asyncio, ruff, anyio). Pin versions. `[project.scripts]`: `agora`, `agora-world`, `agora-litellm`. Ruff config (format + lint), pytest config (asyncio_mode=auto).
2. `src/agora/__init__.py` + the empty package tree from architecture.md Module Layout (all dirs with `__init__.py`).
3. `docker-compose.yml` — Postgres 16 + pgvector image, FalkorDB. `.env.example` with every var from architecture.md.
4. `src/agora/config.py` — Pydantic `Settings` (pydantic-settings) loading all env vars; typed.
5. `src/agora/logging.py` — structlog setup (JSON in prod, console in dev). No bare print anywhere.
6. `tests/conftest.py` — skeleton fixtures: `settings`, `anyio_backend`.

**Gate:** `uv sync && uv run python -c "import agora; import agora.config" && uv run ruff check src tests`

---

## Phase 1 — Core Models · complexity: M

All Pydantic v2 wire/domain types. No business logic — pure schemas + validators. These are the contract every other phase depends on.

**Tasks**
1. `models/receipts.py` — `ReceiptKind` enum (10 kinds incl. `REFUSAL`), `ReceiptIn`/`ReceiptOut`, per-kind payload models (`PhysicsPayload`, `PerceptionPayload`, `ReasoningPayload`, `IntentPayload`, `ResolutionPayload`, `StateDeltaPayload`, `RuleAuthoredPayload`, `RuleRegisteredPayload`, `ReflectionPayload`, `RefusalPayload`).
2. `models/agent.py` — `Perception`, `Intent`, `SelfState`, `EntityView`, `Message`, `ChannelDelta`, `RuleView`, `Signal`, `Sleep`, `AgentContract` Protocol. Assert `Perception` contains nothing exogenous (test enforces field allowlist).
3. `models/affordances.py` — `Affordance` discriminated union (M0: speak/produce/consume/transfer; M1 stubs present), `AffordanceResult`, `StateDelta`.
4. `models/world.py` — `WorldState`, `Entity`, `Resource`, `Channel`, `Ledger`, `Locale`, `RuleRegistry`, `RuleSpec` (incl. `predicate: dict`, `enforcement_cost: dict`), `GenesisConfig`.
5. `models/run.py` — `RunMetadata`, `TickState`, `WakeSet`, `ScarcityScheduleConfig`.

**Gate:** `uv run pytest tests/test_models.py -q` (round-trip JSON serialize/deserialize for every model; `Intent` enforces exactly one action; `Perception` field-allowlist test).

---

## Phase 2 — Engram (append-only log) · complexity: M

The substrate everything reads/writes. Build before world/agent so they have somewhere to append.

**Tasks**
1. `engram/migrations/0001_initial.sql` — `agora_receipt` table verbatim from architecture.md (incl. `payload_embedding vector(1536)`, all 6 indexes incl. HNSW + GIN).
2. `engram/writer.py` — `EngramWriter.append(receipt) -> UUID` (asyncpg, batched INSERT, computes `content_hash`); never UPDATE/DELETE.
3. `engram/reader.py` — `EngramReader` typed helpers: `by_agent`, `by_kind`, `by_tick`, `memory_candidates(agent_id)`.
4. `engram/embedder.py` — `EmbeddingWorker` async loop populating `payload_embedding` for memory-eligible kinds (PERCEPTION/REASONING/REFLECTION) via LiteLLM embedding call (mockable).
5. `tests/test_engram.py` — append + read round trip against a test PG (or testcontainers/pg fixture); assert append-only (UPDATE raises); index-hit smoke.

**Gate:** `uv run pytest tests/test_engram.py -q`

---

## Phase 3 — World Server: Physics + State + M0 Affordances · complexity: L

The authoritative single writer and the M0 affordance set. Includes Research Improvement #1 (dynamic scarcity).

**Tasks**
1. `world/physics.py` — `ScarcitySchedule` Protocol + `FixedSchedule`, `CyclicSchedule`, `StochasticSchedule` (seeded PRNG). `ScarcityEngine.advance(state, tick, schedule) -> PhysicsResult`. Deterministic given seed. Emits PHYSICS payload.
2. `world/state.py` — `WorldStateStore`: in-memory `WorldState`, `compute_perception(agent_id, state, tick) -> Perception` (locality-gated), PG checkpoint/restore.
3. `world/affordances/` — `speak`, `produce_consume`, `transfer` + `dispatch(intent) -> AffordanceResult`. Each returns `StateDelta`.
4. `world/rule_vm.py` — minimal stub for M0 (accept-all, interface in place); real predicate engine lands in Phase 6.
5. `world/server.py` — FastAPI app exposing Affordance API + tick-phase methods (localhost only); appends RESOLUTION/STATE_DELTA receipts.
6. `tests/test_physics.py`, `tests/test_affordances.py` — scarcity determinism (same seed → same deltas across two runs); each affordance happy-path + rejection; cyclic schedule holds target pressure band.

**Gate:** `uv run pytest tests/test_physics.py tests/test_affordances.py -q`

---

## Phase 4 — Inference Gateway + Agent Cognition · complexity: L

The LangGraph cognition loop and the sealed-senses inference gateway. LLM calls are mocked in tests.

**Tasks**
1. `inference/rate_governor.py` — per-provider token bucket + 0–2s jitter.
2. `inference/canary.py` — `run_canary_check(provider)`: inject false fact, assert model echoes (sealed-senses gate).
3. `inference/client.py` — `get_completion(agent_id, model_id, messages) -> str` over LiteLLM; logs REASONING receipt; emits REFUSAL receipt on refusal/break-character (treated as data).
4. `inference/litellm_config.py` — generate `litellm_config.yaml` from env (tools/web/grounding disabled per provider).
5. `agent/memory.py` — `MemoryStore.retrieve()` (α·recency + β·importance + γ·cosine via pgvector), `write_importance()`.
6. `agent/nodes.py` + `agent/graph.py` — 6-node `CognitionGraph` (perceive→retrieve→reflect→plan→select_action→emit); `select_action` terminal single-edge bottleneck. `agent/checkpointer.py` `EngramCheckpointer`. `agent/runner.py` handles Sleep + deadline.
7. `tests/test_memory.py`, `tests/test_agent_graph.py`, `tests/test_canary.py` — scoring formula correctness; node sequence with mock LiteLLM; exactly-one-intent invariant; canary echo logic.

**Gate:** `uv run pytest tests/test_memory.py tests/test_agent_graph.py tests/test_canary.py -q`

---

## Phase 5 — Orchestrator + M0 Spike Gate · complexity: M

Wire it all into the 5-phase tick loop and run the Milestone 0 success test end-to-end with mocked (or local-vLLM) inference.

**Tasks**
1. `orchestrator/wake_set.py` — `compute_wake_set(state, tick) -> WakeSet` (subscribers + scheduled + pending-perception + need-crossings).
2. `orchestrator/tick_loop.py` — `run_single_tick()` (deterministic PHASE 1→5, intent sort `(agent_id, intent_seq, content_hash)`) and `run_tick_loop()`; resumes from Engram.
3. `cli.py` — Typer: `genesis`, `run`, `status`, `canary`. `genesis` writes a `GenesisConfig` receipt (incl. scarcity seed + schedule).
4. `tests/test_tick_loop.py` — 5-phase order; receipt ordering invariant; idle agent emits zero inference calls.
5. `tests/test_e2e_spike.py` — **M0 success gate:** 6 agents, 2 model families (mock or local), 3 sim-days; assert (a) ≥1 spontaneous `transfer` between agents and (b) ≥1 `write_store`-equivalent shared artifact appears unprompted. (write_store is M1; for M0 assert spontaneous trade + a non-trivial speak/economy interaction.)

**Gate:** `uv run pytest tests/test_tick_loop.py tests/test_e2e_spike.py -q`

---

## Phase 6 — M1 Governance: Rule VM + Full Affordances + Observation + Replay · complexity: L

The governance centerpiece (Research Improvement #3 — enforcement cost) plus observation and the determinism verifier (Research Improvement #2).

**Tasks**
1. `world/rule_vm.py` — real predicate compiler (JSON condition tree → callable); PHASE-4 intent filter; `enforcement_cost` deducted from registering agent on each blocked intent; emits RESOLUTION with `blocking_rule_id` + `enforcement_cost_paid`.
2. `world/affordances/` — add `move`, `channels` (open_channel/write_store/read_store), `claim`, `mint`, `rules` (author_rule/register_rule Social|Enforced).
3. `observation/graph_sync.py` + `observation/leiden.py` — stream speak/transfer edges Engram→FalkorDB; per-N-tick igraph+leidenalg snapshot Leiden. `observation/metrics.py` FastAPI `/metrics` (economy, Gini, governance timeline) — read-only PG role.
4. `replay/engine.py` — `ReplayEngine`: re-run world over recorded PHYSICS+INTENT → assert STATE_DELTAs match exactly; cosine-validate REASONING (≥ `REPLAY_COSINE_THRESHOLD`).
5. `tests/test_rule_vm.py`, `tests/test_replay.py` — **M1 success gate:** a rule registered `Enforced` causes the world to reject a violating intent and deduct enforcement cost; replay reproduces STATE_DELTAs bit-identically.

**Gate:** `uv run pytest -q` (full suite green)

---

## Phase summary

| Phase | Focus | Complexity | Gate |
|---|---|---|---|
| 0 | Scaffold | S | import + ruff |
| 1 | Core Pydantic models | M | test_models |
| 2 | Engram append-only log | M | test_engram |
| 3 | World: physics + state + M0 affordances | L | test_physics + test_affordances |
| 4 | Inference gateway + agent cognition | L | test_memory + test_agent_graph + test_canary |
| 5 | Orchestrator + **M0 spike gate** | M | test_tick_loop + test_e2e_spike |
| 6 | **M1 governance** + observation + replay | L | full suite |

**Deferred (post-plan):** M2 Temporal wrap · M3 Firecracker + SPIFFE · M4 30-day/30-agent scale · M5 Streamlit dashboard · Rust physics/rule_vm port. All have interfaces pre-shaped in the architecture.
