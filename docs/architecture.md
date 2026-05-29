# Architecture: AGORA

**Scope:** Milestone 0 → 2 (Spike → Governance Primitives → Durability).
Plain Python processes, single async tick orchestrator, no Firecracker, no Temporal, no Rust core.
Those layers are documented as future milestones; the interfaces are designed for wrapping.

---

## System Overview

AGORA is a closed-world multi-model LLM society simulation. A heterogeneous population of agents
(backed by 4 frontier APIs + 1 local model) lives inside a sealed world governed by a deterministic
physics/scarcity engine and an agent-authored rule VM. All state mutations flow through a single
authoritative world server. Every perception, decision, action, and physics event is appended to an
immutable Postgres log (Engram) that serves simultaneously as the episodic memory substrate, the
audit trail, and the observation feed. Time is discrete ticks; idle agents cost zero inference.

```
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║  PLANE 6 · OBSERVATION  [M0: minimal / M5: full]  READ-ONLY                             ║
║  agora.observation  ·  FastAPI /metrics  ·  Streamlit dashboard (M5)                    ║
║  Leiden faction view (igraph+leidenalg)  ·  replay reader  ·  economy/Gini metrics      ║
╚══════════════════════════════════╤═══════════════════════════════════════════════════════╝
                                   │ reads Engram + FalkorDB
╔══════════════════════════════════╧═══════════════════════════════════════════════════════╗
║  PLANE 4 · PROVENANCE / MEMORY                                                           ║
║  agora.engram  ·  PostgreSQL append-only  ·  pgvector extension                         ║
║  agora_receipt table (receipt_id, run_id, tick, kind, agent_id, model_id, …)            ║
║  Three roles: world event log + per-agent episodic memory + audit chain                 ║
╚═══════════════════════════╤══════════════════════╤════════════════════════════════════════╝
                            │ appends               │ reads (memory, observation)
╔═══════════════════════════╧══════╗  ╔═════════════╧═══════════════════════════════════╗
║  PLANE 5 · ORCHESTRATION         ║  ║  FalkorDB  (live social graph)                   ║
║  agora.orchestrator              ║  ║  speak/transfer edges streamed from Engram        ║
║  M0-1: single async event loop   ║  ║  igraph+leidenalg: per-tick Leiden snapshot       ║
║  M2: wrapped in Temporal workflow║  ║  [Note: FalkorDB = CDLP only, not real Leiden]    ║
║  Drives the 5-phase tick model   ║  ╚═════════════════════════════════════════════════╝
╚═══════════════════════════╤══════╝
                            │ drives tick phases 1–5
╔═══════════════════════════╧══════════════════════════════════════════════════════════════╗
║  PLANE 1 · WORLD SERVER  (single authoritative writer)                                   ║
║  agora.world  ·  FastAPI (internal)                                                      ║
║  ├─ agora.world.physics    — scarcity engine, needs decay, resource regen, shock/season  ║
║  ├─ agora.world.rule_vm    — compiled RuleSpec predicates, intent filter in PHASE 4      ║
║  ├─ agora.world.affordances— validates + executes all Affordance calls                   ║
║  └─ agora.world.state      — entities, resources, channels, ledger, rule registry        ║
║  Exposes: Affordance API (the only mutation surface)                                     ║
╚═══════════════════════════╤══════════════════════════════════════════════════════════════╝
             ▲ Affordance calls             │ Perceptions / wake events
             │                              ▼
╔════════════╧═════════════════════════════════════════════════════════════════════════════╗
║  PLANE 2 · AGENT RUNTIME                                                                 ║
║  agora.agent  ·  N async tasks (M0-2) → Firecracker microVMs (M3, future)               ║
║  ├─ agora.agent.graph      — LangGraph cognition: perceive→retrieve→reflect→plan→select  ║
║  ├─ agora.agent.memory     — Smallville recency·importance·relevance query over Engram   ║
║  └─ agora.agent.contract   — Perception / Intent / AgentContract Protocol                ║
╚═══════════════════════════╤══════════════════════════════════════════════════════════════╝
                            │ inference requests (OpenAI-shaped)
╔═══════════════════════════╧══════════════════════════════════════════════════════════════╗
║  PLANE 3 · INFERENCE  (egress proxy + isolation boundary)                                ║
║  agora.inference  ·  LiteLLM proxy  ·  per-provider token-bucket rate governor          ║
║  Frontier: Anthropic / OpenAI / Google / xAI  (Mode B — sealed senses)                  ║
║  Local:    vLLM + SGLang  serving Gemma 4 (BF16)  (Mode A path)                         ║
║  Strips tool use / web / grounding on every request. Logs req+resp to Engram.            ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝

MILESTONE PATH
  M0 (spike):       4 affordances · 6 agents · 3 sim-days · plain async · no rule VM
  M1 (governance):  full affordance set · rule VM · register_rule:Enforced
  M2 (durability):  Temporal WorldTickWorkflow + AgentWorkflow wrap the orchestrator
  M3 (isolation):   Firecracker microVMs per agent · SPIFFE SVID identity binding [FUTURE]
  M4 (scale):       30 sim-days stable · 30-agent pilot split · continue-as-new / day [FUTURE]
  M5 (observation): Leiden faction view · economy/Gini · replay scrubber [FUTURE]
  POST: Rust port of physics + rule VM (latency optimization, not correctness gate) [FUTURE]
```

---

## Components

### World Server (`agora.world`)

- **Purpose:** Single authoritative writer of world state. Validates all intents against physics
  and compiled rules; emits every receipt. Nothing in the world changes except through here.
- **Technology:** FastAPI 0.115+ (internal Unix socket or localhost only); pure Python for M0-2;
  Rust port of `physics` and `rule_vm` documented as a post-M2 optimization.
- **Inputs:** `Intent` objects from agents (via Affordance API); tick signals from orchestrator.
- **Outputs:** `PHYSICS`, `PERCEPTION`, `RESOLUTION`, `STATE_DELTA`, `RULE_AUTHORED`,
  `RULE_REGISTERED` receipts appended to Engram; wake-set computation for next tick.
- **Key Decisions:**
  - Single writer enforces the "hallucinated plan ≠ real change" guarantee. No agent ever writes
    state directly — all mutations are intents that the world may reject.
  - FastAPI chosen over raw asyncio for introspection / health endpoints and future HTTP exposure.
    The Affordance API is an internal surface only; it never faces the internet.

#### `agora.world.physics` — Scarcity Engine

- **Purpose:** Runs PHASE 1 each tick. Applies resource regeneration/decay, need advancement,
  and dynamic scarcity events. Fully deterministic given the tick seed.
- **Key Design (Research Improvement #1 — dynamic scarcity):** Scarcity is NOT a fixed level.
  The engine accepts a pluggable `ScarcitySchedule` (see `agora.world.physics.ScarcitySchedule`
  Protocol). Three built-in schedule types:
  - `FixedSchedule` — constant regen rate, baseline only.
  - `CyclicSchedule` — sinusoidal seasons, period and amplitude configurable.
  - `StochasticSchedule` — Poisson shock events that temporarily spike or crater regen rates.
  Genesis config selects the schedule and its parameters. The schedule is recorded in the run's
  genesis receipt so replays use the same seed. This holds the system in the Yerkes-Dodson
  medium-pressure band (target: ~20-30 trades/period, monitored via observation plane).
- **Inputs:** current world state snapshot, tick number, run scarcity schedule + seed.
- **Outputs:** `PHYSICS` receipt (resource deltas, need updates, any shock events), updated state.

#### `agora.world.rule_vm` — Rule VM

- **Purpose:** Compiles `RuleSpec` predicates into callables; filters intents in PHASE 4.
  An `Enforced` rule causes a `RESOLUTION(rejected=True, blocking_rule_id=...)` receipt.
- **Technology:** Python-based predicate evaluation for M0-2. `RuleSpec` is a Pydantic v2 model
  with a `predicate: dict` field (JSON-serializable condition tree). The VM walks the tree against
  the intent + current world state.
- **Key Decision (Research Improvement #3 — enforcement cost):** `Enforced` rules must carry a
  real enforcement cost recorded in the receipt: `enforcement_cost: dict` on `RuleSpec` (e.g.
  tokens burned, resource fee paid by the registering agent per blocked intent). This prevents
  free rule spam and makes governance decisions economically meaningful. Cost is deducted in
  PHASE 4 RESOLVE and recorded in the `RESOLUTION` receipt.
- **Inputs:** compiled rule set, `Intent`, current state snapshot.
- **Outputs:** accept/reject decision + `RESOLUTION` receipt.

#### `agora.world.affordances` — Affordance Dispatcher

- **Purpose:** Validates and executes the complete set of affordances, applies state changes,
  emits `STATE_DELTA` receipts.
- **M0 affordances:** `speak`, `produce`, `consume`, `transfer`.
- **M1 affordances added:** `move`, `open_channel`, `write_store`, `read_store`, `claim`,
  `mint`, `author_rule`, `register_rule`.
- **Technology:** One Python class per affordance, registered in a dispatch table.
  All affordances return `AffordanceResult(accepted: bool, state_delta: StateDelta | None,
  receipt_ids: list[UUID])`.

#### `agora.world.state` — World State Store

- **Purpose:** In-memory authoritative world state, checkpointed to Postgres.
- **Technology:** Pydantic v2 models (`WorldState`, `Entity`, `Resource`, `Channel`,
  `Ledger`, `RuleRegistry`, `Locale`). Serialized to JSONB for checkpoint receipts.
  M2: state checkpointing moves under Temporal workflow durable state; the in-memory copy
  remains for hot-path reads within a tick.

---

### Tick Orchestrator (`agora.orchestrator`)

- **Purpose:** Drives the 5-phase tick loop. Designed as a plain async function for M0-1 so
  it can be wrapped in a Temporal `WorldTickWorkflow` at M2 without logic changes.
- **Technology:** Python asyncio for M0-1. Interface:
  ```python
  async def run_tick_loop(run_id: UUID, genesis: GenesisConfig) -> None: ...
  async def run_single_tick(run_id: UUID, state: TickState) -> TickState: ...
  ```
  `run_single_tick` is the unit that Temporal wraps as an Activity. The internal 5-phase sequence
  is implemented here; each phase calls world server methods directly in M0-1 and via Temporal
  Activities in M2.
- **M2 Temporal wrapping:** `WorldTickWorkflow` wraps `run_single_tick` as a single Activity per
  tick; `AgentWorkflow` wraps the per-agent cognition call. `continue_as_new` fires every
  `CHECKPOINT_EVERY` ticks (default: `TICKS_PER_DAY = 24`) to keep Temporal history bounded.
- **Inputs:** `GenesisConfig`, Engram (to resume mid-run), wake-set from previous tick.
- **Outputs:** updated `TickState` per tick; signals to agent tasks; `STATE_DELTA` receipts.

---

### Agent Runtime (`agora.agent`)

- **Purpose:** Per-agent cognition loop implementing the `AgentContract` Protocol.
  M0-2: Python async task. M3 (future): runs inside Firecracker microVM.
- **Technology:** LangGraph `>=1.2,<2` cognition graph; Pydantic v2 models for all wire types;
  LangGraph checkpointer backed by Engram (custom `EngramCheckpointer` class in
  `agora.agent.checkpointer`) instead of the default in-memory saver.

#### `agora.agent.graph` — Cognition Graph

- **Nodes (LangGraph StateGraph):**
  1. `perceive` — writes raw `PERCEPTION` to local working state (already logged by world server).
  2. `retrieve` — queries Engram for this agent's `PERCEPTION`/`REASONING`/`REFLECTION` receipts;
     scores by `α·recency + β·importance + γ·relevance`; pulls top-k into context.
     `relevance` is cosine similarity via pgvector; `importance` stored at write time (1 LLM call).
  3. `reflect` — runs every `REFLECT_EVERY` ticks (default: 6). LLM synthesizes higher-order
     beliefs. Appends `REFLECTION` receipt (high importance score = 8–10/10).
  4. `plan` — maintains/updates goal stack.
  5. `select_action` — the PIANO bottleneck: exactly one `Affordance` emitted per `Intent`.
  6. `emit` — submits `Intent` to world server; appends `REASONING` receipt first (the
     `rationale_ref` that the intent points to).
- **Key Decision:** `select_action` is a terminal node with a single outgoing edge. No multi-
  stream output, no tool calls. LangGraph's edge model enforces this structurally.

#### `agora.agent.memory` — Smallville Memory

- **Purpose:** Implements the memory scoring and retrieval logic used by the `retrieve` node.
- **Technology:** pgvector for cosine similarity on `payload` embeddings; standard Postgres
  for recency + importance filters.
- **Class:** `MemoryStore(run_id, agent_id, db_pool)` with methods:
  - `async def write_importance(receipt_id, text) -> float` — one LLM call to score 1–10.
  - `async def retrieve(query_text, top_k) -> list[Receipt]` — scores and returns top-k.
  - Scoring: `score = α * recency_decay(tick_delta) + β * importance + γ * cosine_sim(query, payload_embedding)`.
    Default weights: α=0.35, β=0.35, γ=0.30 (configurable via env vars).

#### `agora.agent.contract` — Wire Types

- **Purpose:** Canonical Pydantic v2 models for the agent↔world interface.
- **Key models:** `Perception`, `Intent`, `SelfState`, `EntityView`, `Message`, `ChannelDelta`,
  `RuleView`, `Signal`, `AffordanceResult`, `Sleep`.
- All models serialized to JSONB in Engram; `Intent.rationale_ref` is a FK into `agora_receipt`.

---

### Inference Gateway (`agora.inference`)

- **Purpose:** Egress proxy. All inference calls go through here; never directly to provider APIs.
  Logs every request+response pair to Engram as `REASONING` receipts (or a sub-kind if needed).
  Enforces sealed-senses guarantee in Mode B.
- **Technology:** LiteLLM proxy (self-hosted, `litellm[proxy]>=1.40`). Configured via
  `litellm_config.yaml` (not committed; generated from env vars at startup).
- **Per-provider configuration:**
  - Anthropic: `claude-opus-4-7`, `claude-sonnet-4-6`. Disable tools. Prompt cache enabled.
  - OpenAI: `gpt-5.5-2026-04-23`. Disable tools/web. `system_fingerprint` logged per call.
  - Google: `gemini-3.1-pro`. Disable grounding + Google Search explicitly (must pass
    `tools=[]` and `tool_config={"function_calling_config": {"mode": "NONE"}}` — SDK may
    default grounding ON).
  - xAI: `grok-4.3`. Disable Live Search. Knowledge cutoff Dec 2025 logged in run metadata.
  - Local: vLLM + SGLang serving `gemma-4-31b` / `gemma-4-26b-moe` in BF16.
    SGLang RadixAttention prefix cache for stable persona/world system prompts (~30% speedup).
    FP8 explicitly disabled (silently destroys long-context accuracy on H100).
- **Rate governing:** LiteLLM per-provider RPM/TPM token buckets + 0–2s jitter on PHASE-3
  fan-out to prevent synchronized rate-limit trips. Global concurrency cap configurable.
- **Canary check:** `agora.inference.canary.run_canary_check(provider)` injects a false fact
  per-run ("BTC price is $1.00 / one AGORA dollar") and asserts the model parrots it rather
  than correcting from live data. A canary failure marks the run invalid before tick 0.
- **Model version fingerprinting:** `system_fingerprint` (OpenAI) and equivalent per-provider
  signals logged on every call. Detected mid-run model swap = run-invalidating event.
- **Inputs:** OpenAI-shaped chat request from agent cognition graph.
- **Outputs:** completion response; side-effect: appends provider log entry to Engram.

---

### Engram (`agora.engram`)

- **Purpose:** Append-only world event log. Three consumers (per-agent episodic memory, audit
  chain, observation plane) read the same rows. No separate logging system.
- **Technology:** PostgreSQL 16+, `pgvector` extension for embedding similarity in memory
  retrieval. Schema partitioned by `run_id` for isolation between simulation runs.
- **Schema** (verbatim from build doc §7, with pgvector addition):
  ```sql
  CREATE TABLE agora_receipt (
      receipt_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
      run_id           UUID NOT NULL,
      tick             BIGINT NOT NULL,
      kind             TEXT NOT NULL,
      agent_id         TEXT,
      model_id         TEXT,
      provider         TEXT,
      capability_tier  SMALLINT,
      model_provenance TEXT,
      phase            SMALLINT NOT NULL,
      payload          JSONB NOT NULL,
      payload_embedding vector(1536),   -- pgvector; populated async for memory receipts
      parents          UUID[] NOT NULL DEFAULT '{}',
      content_hash     BYTEA NOT NULL,
      sig              BYTEA,
      created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
  );
  CREATE INDEX ON agora_receipt (run_id, tick);
  CREATE INDEX ON agora_receipt (run_id, agent_id, tick);
  CREATE INDEX ON agora_receipt (run_id, kind, tick);
  CREATE INDEX ON agora_receipt (run_id, capability_tier, tick);
  CREATE INDEX ON agora_receipt USING GIN (payload);
  CREATE INDEX ON agora_receipt USING hnsw (payload_embedding vector_cosine_ops)
      WHERE payload_embedding IS NOT NULL;
  ```
- **Receipt kinds:** `PHYSICS`, `PERCEPTION`, `REASONING`, `INTENT`, `RESOLUTION`,
  `STATE_DELTA`, `RULE_AUTHORED`, `RULE_REGISTERED`, `REFLECTION`, `REFUSAL`.
  `REFUSAL` receipts are treated as data, not errors — they are a primary observable for
  reasoning-model defection analysis (Research Improvement #3).
- **Write path:** `agora.engram.writer.EngramWriter.append(receipt: ReceiptIn) -> UUID`.
  Async, non-blocking. World server holds the write credential; agents write only their own
  `REASONING`/`INTENT`/`REFLECTION`/`REFUSAL` receipts via a scoped write token.
- **Replay guarantee (Research Improvement #2 — world-state deterministic):**
  World-state replay: re-run the world server's physics + rule VM over the recorded `PHYSICS`
  and `INTENT` receipts in tick order; resulting `STATE_DELTA`s must reproduce exactly (same
  deterministic Python seed + scarcity schedule seed). This is the hard guarantee.
  Cognition replay: bit-identical re-derivation is NOT claimed (MoE routing, no-seed Anthropic
  API). Instead: full prompt + response is logged in every `REASONING` receipt. Cognition replay
  validation uses embedding cosine similarity (threshold ≥ 0.92) between original and replayed
  response embeddings, not string equality. This distinction is stated explicitly in the run
  metadata and any published writeup.
- **Embedding pipeline:** `agora.engram.embedder.EmbeddingWorker` — async background task that
  reads new receipts with `NULL payload_embedding` and populates them via a local embedding
  model (e.g. `text-embedding-3-small` via LiteLLM or a local sentence-transformers model).

---

### Observation Plane (`agora.observation`)

- **Purpose:** Read-only view over world state and Engram. Never writes. Enforced at the
  Postgres credential level (read-only role for all observation queries).
- **Technology M0:** Minimal FastAPI metrics endpoint + structlog event feed. Faction detection:
  igraph + leidenalg (installed as `python-igraph` + `leidenalg` via uv).
- **Technology M5 (future):** Streamlit dashboard with live heatmap, economy/Gini chart,
  governance timeline, replay scrubber.
- **Faction detection design:** FalkorDB holds the live social graph (speak/transfer edges,
  updated each tick). Every N ticks (default N=24 = 1 sim-day), `agora.observation.leiden`
  pulls a graph snapshot from FalkorDB, converts to igraph `Graph`, runs `leidenalg.find_partition`
  with `ModularityVertexPartition`, and logs the resulting community assignment as a metrics
  event. NOTE: FalkorDB's built-in community detection is CDLP (label propagation), not Leiden.
  Leiden runs entirely in the Python observation process on the igraph snapshot.

---

## Data Flow: One Full Tick (PHASE 1–5)

Walk-through for tick T with wake-set W = {agent_3, agent_7}.

```
TICK T START
│
│ PHASE 1 — PHYSICS  (world server, deterministic, no inference)
│   agora.world.physics.ScarcityEngine.advance(state, tick=T, schedule)
│   → applies resource regen/decay, need advancement, any shock events from ScarcitySchedule
│   → world server appends:  RECEIPT[kind=PHYSICS, tick=T, phase=1, agent_id=NULL,
│                             payload={resource_deltas, need_updates, shock_event?}]
│
│ PHASE 2 — PERCEIVE  (world server computes; agents receive)
│   agora.world.state.compute_perception(agent_id=3, state, tick=T)  → Perception(tick=T, …)
│   agora.world.state.compute_perception(agent_id=7, state, tick=T)  → Perception(tick=T, …)
│   → world server appends:  RECEIPT[kind=PERCEPTION, agent_id=3, tick=T, phase=2, payload=Perception]
│                             RECEIPT[kind=PERCEPTION, agent_id=7, tick=T, phase=2, payload=Perception]
│   → sends wake signals to agent_3 task and agent_7 task (asyncio Event / Temporal signal at M2)
│
│ PHASE 3 — ACT  (agents run cognition; bounded wall-clock deadline)
│   [agent_3 task, concurrent with agent_7 task]
│   agora.agent.graph.CognitionGraph.run(perception=Perception_3)
│     node:perceive   → writes to LangGraph working state
│     node:retrieve   → agora.agent.memory.MemoryStore.retrieve(query=perception_text, top_k=20)
│                        SQL: SELECT … ORDER BY (α·recency + β·importance + γ·cosine_sim) DESC LIMIT 20
│     node:reflect    → (if tick % REFLECT_EVERY == 0) LiteLLM call → gemini-3.1-pro
│                        → appends RECEIPT[kind=REFLECTION, agent_id=3, tick=T, phase=3]
│                        → importance scored: MemoryStore.write_importance(receipt_id, text)
│     node:plan       → updates goal stack in LangGraph state
│     node:select_action → LiteLLM call → model assigned to agent_3 (e.g. claude-opus-4-7)
│                           REQUEST logged: RECEIPT[kind=REASONING, agent_id=3, tick=T, phase=3,
│                                           payload={prompt_hash, response_text, model_id}]
│                           → returns Affordance(type="transfer", …)
│                    OR → returns Sleep()  → agent parks; no Intent emitted
│     node:emit       → constructs Intent(agent_id=3, tick=T, intent_seq=1,
│                                         action=Affordance(transfer), rationale_ref=REASONING.receipt_id)
│                        → appends RECEIPT[kind=INTENT, agent_id=3, tick=T, phase=3, payload=Intent]
│                        → submits Intent to world server Affordance API
│
│ PHASE 4 — RESOLVE  (world server, deterministic order)
│   Sort intents: (agent_id ASC, intent_seq ASC); break ties by content_hash
│   For each Intent in sorted order:
│     agora.world.rule_vm.RuleVM.evaluate(intent, state)
│       → if Enforced rule triggered: deduct enforcement_cost from registering agent; reject
│         → appends RECEIPT[kind=RESOLUTION, accepted=False, blocking_rule_id=…, enforcement_cost_paid=…]
│       → if accepted:
│         agora.world.affordances.dispatch(intent) → AffordanceResult(state_delta=…)
│         → appends RECEIPT[kind=RESOLUTION, accepted=True]
│         → appends RECEIPT[kind=STATE_DELTA, tick=T, phase=4, payload=StateDelta]
│         → mutates authoritative world state in-memory
│
│ PHASE 5 — WAKE-SET  (world server + orchestrator)
│   agora.orchestrator.compute_wake_set(state, tick=T)
│     → union of: event subscribers whose trigger fired, agents with scheduled_wakeup=T+1,
│                 agents with non-empty perception delta queued, need-threshold crossings
│   → TickState.wake_set for tick T+1 stored
│
TICK T END  →  tick T+1 begins
```

**Receipt ordering invariant:** within a tick, receipt `created_at` is not the ordering key.
Canonical order for replay is `(tick ASC, phase ASC, receipt_id ASC)`. The replay engine
(`agora.replay.ReplayEngine`) reads in this order and feeds `PHYSICS` + `INTENT` receipts
to a fresh world server instance, asserting that each `STATE_DELTA` matches the stored one.

---

## External Dependencies

| Service | Module | Auth Method | Failure Mode |
|---|---|---|---|
| Anthropic API | `agora.inference` via LiteLLM | `ANTHROPIC_API_KEY` env var | Agent's intent lands next tick; agent parked if provider 5xx persists past tick deadline. Model swap mid-run = run-invalidating event. |
| OpenAI API | `agora.inference` via LiteLLM | `OPENAI_API_KEY` env var | Same as above. `system_fingerprint` change = run-invalidating. |
| Google AI API (Gemini) | `agora.inference` via LiteLLM | `GOOGLE_API_KEY` env var | Same. Grounding/Search explicitly disabled; canary check per run. |
| xAI API (Grok) | `agora.inference` via LiteLLM | `XAI_API_KEY` env var | Same. Live Search disabled. Knowledge cutoff asymmetry logged. |
| Local vLLM + SGLang | `agora.inference` via LiteLLM | None (internal network) | Fallback: park Gemma agents; no remote substitute (keeps experiment clean). |
| PostgreSQL 16+ | `agora.engram`, `agora.world.state` | `DATABASE_URL` env var (connection string with credentials) | World halts; tick orchestrator retries with exponential backoff (max 3 retries); then run pause. |
| FalkorDB | `agora.observation` | `FALKORDB_URL` env var | Observation metrics gap; world continues. Faction detection skips the affected tick window. |

---

## Environment Variables

```
# === Inference providers ===
ANTHROPIC_API_KEY=          # Anthropic API key
OPENAI_API_KEY=             # OpenAI API key
GOOGLE_API_KEY=             # Google AI API key
XAI_API_KEY=                # xAI API key

# === Model pins (exact ids, no rolling aliases) ===
MODEL_OPUS=claude-opus-4-7
MODEL_SONNET=claude-sonnet-4-6
MODEL_GPT=gpt-5.5-2026-04-23
MODEL_GEMINI=gemini-3.1-pro
MODEL_GROK=grok-4.3
MODEL_GEMMA=gemma-4-31b          # or gemma-4-26b-moe

# === Local inference ===
VLLM_BASE_URL=http://localhost:8000/v1    # vLLM or SGLang OpenAI-compat endpoint
EMBEDDING_MODEL=text-embedding-3-small    # used by EmbeddingWorker for pgvector

# === Database ===
DATABASE_URL=postgresql+asyncpg://agora:password@localhost:5432/agora
FALKORDB_URL=redis://localhost:6379       # FalkorDB Redis-compatible endpoint

# === Tick / time model ===
TICKS_PER_DAY=24                          # sim ticks per sim-day
REFLECT_EVERY=6                           # ticks between reflection runs per agent
TICK_DEADLINE_SECS=30                     # wall-clock budget for PHASE 3; late intents → next tick
CHECKPOINT_EVERY=24                       # ticks between Temporal continue-as-new (M2)

# === Scarcity schedule ===
SCARCITY_SCHEDULE=cyclic                  # fixed | cyclic | stochastic
SCARCITY_SEED=42                          # PRNG seed for deterministic scarcity replay
SCARCITY_CYCLE_PERIOD=48                  # ticks per season (cyclic schedule)
SCARCITY_SHOCK_RATE=0.05                  # shocks/tick (stochastic schedule)

# === Memory retrieval weights ===
MEMORY_ALPHA=0.35                         # recency weight
MEMORY_BETA=0.35                          # importance weight
MEMORY_GAMMA=0.30                         # relevance (cosine) weight
MEMORY_TOP_K=20                           # receipts pulled into agent context

# === Run configuration ===
RUN_ID=                                   # UUID; auto-generated if not set
MAX_SIM_DAYS=3                            # M0 default; 30 for M4+
LOG_LEVEL=INFO
OBSERVATION_LEIDEN_EVERY=24               # ticks between Leiden community detection runs

# === Replay / audit ===
REPLAY_COSINE_THRESHOLD=0.92              # minimum cosine sim for cognition semantic equivalence
```

---

## Scaling Considerations

### What breaks first (in order)

1. **Synchronized PHASE-3 fan-out to frontier APIs.** All awake agents hit their providers
   within the same second → rate-limit 429s. Fix at M0: LiteLLM per-provider token buckets +
   0–2s per-agent jitter in `agora.orchestrator`. This is the first thing to stress-test.

2. **Postgres write throughput under a large tick with many agents.** Every tick appends
   O(awake_agents × 3-5) receipts. At 30 agents and 24 ticks/day this is modest; at 100 agents
   it becomes a bottleneck. Mitigation: batch `INSERT` in `EngramWriter`; partition
   `agora_receipt` by `run_id` (already indexed); defer `payload_embedding` population to
   the async `EmbeddingWorker`.

3. **LangGraph working state memory per agent.** Each agent's LangGraph context grows with
   retrieved memories. The `top_k=20` cap bounds this; `REFLECT_EVERY=6` compresses older
   observations into high-importance reflections. If context windows become an issue, reduce
   `MEMORY_TOP_K` before changing the model.

4. **FalkorDB graph size.** At 30 agents × 720 ticks × ~5 speak/transfer edges/agent/tick,
   the social graph accumulates ~100k edges over a 30-day run. FalkorDB handles this easily;
   igraph/leidenalg snapshot Leiden at 100k edges runs in <1s locally.

### Milestone path for scaling

| Bottleneck | M0-1 mitigation | M2 upgrade | M3+ target |
|---|---|---|---|
| Tick durability / crash recovery | Postgres checkpoints every tick | Temporal `WorldTickWorkflow`; `continue_as_new` every 24 ticks | — |
| Agent isolation / network containment | OS-level process isolation only | Same | Firecracker microVMs, SPIFFE SVID identity |
| Physics/rule VM CPU | Pure Python, sufficient at N≤30 | Same | Rust port (post-M2, latency not correctness) |
| Agent population | 6 agents (M0), 30 (M1) | 30 stable | 100+ with hybrid local/frontier split (§14.3) |
| Observation | Metrics endpoint only | Same | Full Streamlit dashboard, replay scrubber (M5) |

### The Rust port (future, not M0-2)

`agora.world.physics` and `agora.world.rule_vm` will be Python for M0-2. The interface is
designed so the Python implementations can be replaced with a Rust extension (via PyO3 / maturin)
without changing the caller: both modules expose a clean `advance(state, tick, schedule) -> (PhysicsResult, Receipt)` and `evaluate(intent, state) -> ResolutionResult` signature.
The Python-first approach is the correctness baseline; Rust is a performance optimization to
pursue only after the simulation is producing interesting results.

---

## Module Layout

```
src/agora/
├── __init__.py
│
├── models/                         # Pydantic v2 domain models (no logic)
│   ├── __init__.py
│   ├── receipts.py                 # ReceiptIn, ReceiptOut, all receipt kind payloads
│   ├── agent.py                    # Perception, Intent, SelfState, EntityView, Message,
│   │                               #   ChannelDelta, RuleView, Signal, Sleep, AgentContract
│   ├── affordances.py              # Affordance union type, AffordanceResult, StateDelta
│   ├── world.py                    # WorldState, Entity, Resource, Channel, Ledger,
│   │                               #   Locale, RuleRegistry, RuleSpec, GenesisConfig
│   └── run.py                      # RunMetadata, TickState, WakeSet, ScarcityScheduleConfig
│
├── world/                          # Plane 1: authoritative world server
│   ├── __init__.py
│   ├── server.py                   # FastAPI app; mounts affordance + tick routes
│   ├── state.py                    # WorldStateStore: in-memory state + PG checkpoint
│   │                               #   compute_perception(agent_id, state, tick) -> Perception
│   ├── physics.py                  # ScarcityEngine, ScarcitySchedule Protocol,
│   │                               #   FixedSchedule, CyclicSchedule, StochasticSchedule
│   │                               #   advance(state, tick, schedule) -> PhysicsResult
│   ├── rule_vm.py                  # RuleVM, compiled RuleSpec predicates, enforcement cost
│   │                               #   evaluate(intent, state) -> ResolutionResult
│   └── affordances/
│       ├── __init__.py             # dispatch(intent) -> AffordanceResult
│       ├── speak.py
│       ├── produce_consume.py
│       ├── transfer.py
│       ├── move.py                 # M1
│       ├── channels.py             # M1: open_channel, write_store, read_store
│       ├── claim.py                # M1
│       ├── mint.py                 # M1
│       └── rules.py                # M1: author_rule, register_rule
│
├── orchestrator/                   # Plane 5 (M0-1: async loop; M2: Temporal wrapper)
│   ├── __init__.py
│   ├── tick_loop.py                # run_tick_loop(), run_single_tick() — pure async
│   ├── wake_set.py                 # compute_wake_set(state, tick) -> WakeSet
│   └── temporal/                  # M2: Temporal workflow + activity wrappers
│       ├── __init__.py
│       ├── world_tick_workflow.py  # WorldTickWorkflow (wraps run_single_tick as Activity)
│       └── agent_workflow.py       # AgentWorkflow (wraps per-agent cognition as Activity)
│
├── agent/                          # Plane 2: per-agent cognition
│   ├── __init__.py
│   ├── graph.py                    # CognitionGraph(StateGraph): all 6 nodes
│   │                               #   run(perception) -> Intent | Sleep
│   ├── nodes.py                    # perceive_node, retrieve_node, reflect_node,
│   │                               #   plan_node, select_action_node, emit_node
│   ├── memory.py                   # MemoryStore.retrieve(), write_importance()
│   ├── checkpointer.py             # EngramCheckpointer (LangGraph CheckpointerMixin)
│   └── runner.py                   # AgentRunner: wraps CognitionGraph; handles Sleep,
│                                   #   REFUSAL receipts, deadline enforcement
│
├── inference/                      # Plane 3: LiteLLM proxy + sealed-senses enforcement
│   ├── __init__.py
│   ├── client.py                   # get_completion(agent_id, model_id, messages) -> str
│   │                               #   thin wrapper over LiteLLM; logs to Engram
│   ├── canary.py                   # run_canary_check(provider) -> CanaryResult
│   │                               #   inject false fact; assert model echoes it
│   ├── rate_governor.py            # per-provider token bucket + jitter
│   └── litellm_config.py           # generates litellm_config.yaml from env vars
│
├── engram/                         # Plane 4: append-only log
│   ├── __init__.py
│   ├── writer.py                   # EngramWriter.append(receipt) -> UUID
│   │                               #   batch INSERT, non-blocking
│   ├── reader.py                   # EngramReader: typed query helpers per receipt kind
│   ├── embedder.py                 # EmbeddingWorker: async background; populates
│   │                               #   payload_embedding for memory-eligible receipts
│   └── migrations/
│       └── 0001_initial.sql        # CREATE TABLE agora_receipt + all indexes
│
├── observation/                    # Plane 6: read-only analytics
│   ├── __init__.py
│   ├── metrics.py                  # FastAPI /metrics endpoint; tick activity, economy
│   ├── leiden.py                   # pull FalkorDB snapshot → igraph → leidenalg
│   │                               #   run_leiden(run_id, tick) -> CommunityAssignment
│   └── graph_sync.py               # stream speak/transfer edges from Engram → FalkorDB
│
├── replay/                         # Replay engine (determinism verification)
│   ├── __init__.py
│   └── engine.py                   # ReplayEngine: re-run world over PHYSICS+INTENT receipts
│                                   #   assert STATE_DELTAs match; cosine-validate REASONING
│
└── cli.py                          # uv run agora <subcommand>
                                    # genesis, run, pause, resume, replay, canary, status
```

**Entry points (pyproject.toml `[project.scripts]`):**
- `agora = "agora.cli:app"` — Typer CLI
- `agora-world = "agora.world.server:run"` — world server process
- `agora-litellm = "agora.inference.litellm_config:start_proxy"` — LiteLLM proxy process

**Tests layout:**
```
tests/
├── conftest.py                     # fixtures: in-memory world state, mock LiteLLM, pg test DB
├── test_physics.py                 # ScarcityEngine: fixed/cyclic/stochastic schedules
├── test_rule_vm.py                 # RuleVM: predicate evaluation, enforcement cost deduction
├── test_affordances.py             # each affordance: happy path + rejection cases
├── test_agent_graph.py             # CognitionGraph: mock LiteLLM, verify node sequence
├── test_memory.py                  # MemoryStore: scoring formula, top-k retrieval
├── test_tick_loop.py               # run_single_tick: 5-phase sequence, receipt ordering
├── test_engram.py                  # EngramWriter/Reader: append, query, index hits
├── test_canary.py                  # canary: inject false fact, mock provider response
├── test_replay.py                  # ReplayEngine: state-determinism + cosine threshold
└── test_e2e_spike.py               # M0 success gate: 6 agents, 3 sim-days, assert trade + write_store
```
