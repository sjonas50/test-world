# AGORA — Build Document

**An air-gapped, multi-model emergent-society simulation**

Version 0.1 — design draft · The Attic AI

---

## 0. BLUF

AGORA is a closed virtual world in which a population of heterogeneous LLM agents is left alone for a fixed budget of **sim-days** to do whatever they want — form a society, write laws, build an economy, defect, or sit in isolation. We observe; we never intervene. The world has **no external information sources**: no web, no real-world clock, no RAG over real corpora. Each agent runs in a network-isolated **Firecracker microVM** and talks only to the world server. Time is **event-driven and decoupled from wall-clock**, so a 30-sim-day run is a tick budget we control, not 720 GPU-hours we pay for.

The design reuses the existing Attic stack on purpose, not as a stretch:

- **Engram** is the world event log, each agent's episodic memory, and the observability plane — one append-only substrate serving three roles.
- **Temporal** is the durable shell: one workflow per agent plus a world-tick orchestrator, giving us pause/resume across a weekend and deterministic replay.
- **LangGraph** is the per-agent cognition graph with a single action-selection bottleneck (the PIANO coherence pattern).
- **vLLM** serves local model families on the H100 fleet; mixing families is the primary defense against mode collapse.
- **FalkorDB** holds the live social graph for faction detection (Leiden), reusing the Salesforce Off-Ramp community-detection work.

The single biggest risk is not cost or crashes — it is **boredom**. Pure non-interference tends to find a dull equilibrium fast. The fix is to put pressure in the *physics* (recurring needs, depleting resources, asymmetric starts, persona + model diversity) so evolutionary pressure does the work without us touching anything.

---

## 1. Design principles

1. **Non-interference is sacred.** Once a run starts, no human writes to world state. All steering happens *before* genesis, through initial conditions only. Everything else is read-only.
2. **No exogenous information.** The agents' entire epistemic universe is the sim. The world server holds no external data; the inference layer is firewalled.
3. **Affordances, not institutions.** We give agents generic composable primitives (speak, store, claim, transfer, mint, author-rule, enforce-rule). We never ship a pre-built mayor, court, currency, or constitution. Institutions either emerge from primitives or they don't — that *is* the experiment.
4. **Sim-time ≠ wall-time.** Discrete ticks. Idle agents cost zero inference. Cost scales with *activity*, not population × duration.
5. **Everything is a receipt.** Every perception, decision, and action is an append-only Engram entry, signed with agent identity + model version. The full civilization is replayable from genesis.
6. **Heterogeneity by default.** Multiple model families, multiple personas, asymmetric resources. Homogeneous populations collapse into mirroring.

---

## 2. System architecture

Six planes. Clean separation so each can be developed and load-tested independently.

```
┌──────────────────────────────────────────────────────────────────────┐
│  PLANE 6 · OBSERVATION (read-only)                                     │
│  Dashboard · Leiden faction detection · metrics · replay viewer        │
│  Reads Engram event stream + FalkorDB social graph. NEVER writes.      │
└──────────────────────────────────────────────────────────────────────┘
        ▲ (read)                                  ▲ (read)
┌───────┴───────────────────────┐   ┌─────────────┴──────────────────────┐
│  PLANE 4 · PROVENANCE/MEMORY   │   │  PLANE 5 · ORCHESTRATION            │
│  Engram (Rust, append-only)    │   │  Temporal                           │
│  - world event log             │◄──┤  - 1 workflow per agent             │
│  - per-agent episodic memory   │   │  - world-tick orchestrator workflow │
│  - PostgreSQL backend          │   │  - signals = wakeups, ticks         │
│  - MCP read interface          │   │  - durable, replayable, pausable    │
└────────────────────────────────┘   └─────────────────────────────────────┘
        ▲                                          │ drives
        │ append                                   ▼
┌───────┴────────────────────────────────────────────────────────────────┐
│  PLANE 1 · WORLD SERVER (authoritative)                                  │
│  Rust core (state, scarcity engine, rule VM) + Python/FastAPI control    │
│  Holds: entities, resources, channels, claims, ledger, rule registry     │
│  Exposes: Affordance API (the only way to affect the world)              │
└──────────────────────────────────────────────────────────────────────────┘
        ▲ affordance calls                         │ perceptions / wake events
        │                                           ▼
┌───────┴────────────────────────────────────────────────────────────────┐
│  PLANE 2 · AGENT RUNTIME                                                  │
│  N × Firecracker microVM, each running one LangGraph cognition loop       │
│  No outbound network EXCEPT local bus → World Server + Inference proxy    │
└──────────────────────────────────────────────────────────────────────────┘
        │ inference requests
        ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  PLANE 3 · INFERENCE                                                       │
│  vLLM cluster (local) — Llama 3.1, Qwen2.5, Mistral, etc.                  │
│  Egress proxy (only if frontier brains permitted): logs, injects nothing  │
└──────────────────────────────────────────────────────────────────────────┘
```

### Why this split matters

- The **World Server is the single writer of truth**. Agents cannot mutate state directly — they emit *intents* through the Affordance API, the server validates them (against physics and against any rules the agents themselves have registered for enforcement), and only then does state change. This is what makes "they make their own enforceable laws" a real mechanic rather than a roleplay.
- **Engram is downstream of the world**, not in the hot path. The world server appends a receipt for every accepted action and every emitted perception. Memory, audit, and observation all read from the same log. No separate logging system, no drift between "what happened" and "what we recorded."
- **Temporal owns liveness.** If a node dies mid-run, the agent workflows resume from their last durable state. A 30-sim-day run can be paused Friday and resumed Monday with bit-identical continuation.

---

## 3. The isolation boundary

You must pick one of these *before* building Plane 3. They imply different threat models and different deployment modes.

### Mode A — Strict air-gap (IL5/IL6 posture)

- Local models only, served by vLLM on the H100 fleet. No frontier APIs.
- The entire system runs inside one enclave with no route to the internet.
- Firecracker VMs get a single virtio-net interface bridged only to the world-server bus and the vLLM endpoint. No DNS, no default route.
- This is the version that matches air-gapped deployment intent and gives the cleanest "no outside info" guarantee.

### Mode B — Frontier brains, sealed senses

- Agents may use frontier models, but every call goes through **one** egress proxy that (a) strips/forbids tool use, web, and retrieval, (b) injects no system content beyond the agent contract, and (c) logs every request/response to Engram.
- Agents still cannot perceive anything outside the sim — the proxy is the only hole in the VM, and it only carries model tokens.
- Caveat to state plainly: a hosted frontier model's *training data* is exogenous knowledge you cannot scrub. If the experiment's claim is "they built this with no outside info," Mode B weakens it. For a clean result, Mode A.

**Recommendation:** Build Mode A first. Add Mode B as a config flag for the inference layer only — everything above Plane 3 is identical.

---

## 4. Time model (event-driven)

A naive "every agent thinks every tick" loop is the budget bonfire and the coherence killer. AGORA is event-driven.

- **Sim-clock** is an integer `tick`. A "day" is `TICKS_PER_DAY` (start at 24; tune). 30 days = `30 * TICKS_PER_DAY` ticks. That is the *only* budget that matters.
- An agent consumes inference **only when it has a reason to act**:
  - it received a message or perception delta in its locality,
  - a need crossed a threshold (hunger/energy/resource depletion),
  - it scheduled itself to wake at tick T (deliberate planning),
  - or a rule/event it subscribed to fired.
- Idle agents are **parked** — zero tokens, zero cost. This is the core economic lever: cost scales with *interaction volume*, not `population × duration`.

### Tick orchestration

The world-tick orchestrator (a Temporal workflow) advances the clock in phases per tick:

```
PHASE 1  PHYSICS   world server applies scarcity/decay, resolves pending transfers,
                   advances needs. Pure deterministic. No inference.
PHASE 2  PERCEIVE  world computes each awake agent's local view delta, appends to
                   Engram, signals the agent workflow.
PHASE 3  ACT       awake agents run their cognition graph and submit intents
                   (bounded wall-clock window; late intents queue to next tick).
PHASE 4  RESOLVE   world validates intents against physics + registered rules,
                   applies accepted ones in deterministic order, appends receipts.
PHASE 5  WAKE-SET  compute who is awake next tick (event subscribers + scheduled
                   wakeups + anyone with a pending perception).
```

Determinism note: intent resolution order within a tick must be deterministic (sort by agent_id + intent_seq, break ties by receipt hash) so replays are bit-identical. Concurrency is for throughput, not for ordering.

---

## 5. The agent contract

Every agent — regardless of underlying model — implements the same interface. This is what lets you drop a Llama agent and a Qwen agent into the same world and have them be commensurable.

```python
# Pydantic v2 — the wire contract between World Server and any agent runtime.

class Perception(BaseModel):
    tick: int
    self_state: SelfState           # needs, inventory, position/locale, identity
    local_entities: list[EntityView]  # other agents/objects in perceptual range
    inbox: list[Message]            # messages addressed to or broadcast near me
    channel_updates: list[ChannelDelta]
    visible_rules: list[RuleView]   # rules currently in force in my locale
    world_signals: list[Signal]     # e.g. a need-threshold crossing
    # NOTE: contains NOTHING exogenous. Entire field-set is sim-internal.

class Intent(BaseModel):
    agent_id: AgentId
    tick: int
    intent_seq: int                 # monotone per agent, for deterministic ordering
    action: Affordance              # exactly one action per intent (the bottleneck)
    rationale_ref: ReceiptId        # link to the reasoning receipt in Engram

class AgentContract(Protocol):
    async def perceive(self, p: Perception) -> None: ...   # ingest, write to memory
    async def reflect(self) -> None: ...                   # synthesize beliefs (periodic)
    async def decide(self) -> Intent | Sleep: ...          # produce ONE action or park
```

### Internal cognition graph (LangGraph)

Inside each agent, the loop is the Stanford Generative-Agents pattern with PIANO's single-output bottleneck:

```
        perceive ──► retrieve ──► reflect ──► plan ──► select_action ──► emit
           │            │            │          │            │
           ▼            ▼            ▼          ▼            ▼
        write raw    pull        synthesize   form/      ONE intent
        obs to       relevant    higher-      update     (bottleneck —
        Engram       memories    level        goals      prevents
                     (vector +   beliefs                 incoherent
                     recency +   (every K                multi-stream
                     importance) ticks)                  output)
```

- **retrieve** scores memories by `α·recency + β·importance + γ·relevance` (importance is self-assessed at write time). Pull top-k into working context.
- **reflect** runs every K ticks (not every tick): "given recent observations, what do I now believe about who, what, and the rules here?" Reflections are themselves memories with high importance — this is what stops agents from looping and mirroring.
- **select_action** is the bottleneck. The agent may generate rich internal monologue across multiple streams, but exactly one `Affordance` leaves the VM per intent. This is the PIANO coherence guarantee.

### Persona injection

Each agent is seeded at genesis with: a model assignment (family + version), a persona card (disposition, initial goals, risk tolerance), and an asymmetric resource endowment. Personas + model diversity + resource asymmetry are the three diversity knobs that prevent collapse. Seed them, then never touch them.

---

## 6. The Affordance API

The complete set of things an agent can *do to the world*. Deliberately generic. Institutions are compositions of these — never built-ins.

| Affordance | Signature (sketch) | What emerges from it |
|---|---|---|
| `speak` | `to: AgentId \| Broadcast \| ChannelId, content: str` | language, negotiation, deception, reputation |
| `move` | `to: Locale` | locality, territory, migration |
| `open_channel` | `name: str, policy: ChannelPolicy` | forums, councils, private cabals |
| `write_store` | `key, value, scope: Public\|Channel\|Self` | shared knowledge, ledgers, archives |
| `read_store` | `key, scope` | reading the commons |
| `claim` | `target: Locale\|Resource` | property, territory disputes |
| `transfer` | `to: AgentId, asset: AssetRef, qty` | gift, trade, tribute, theft-by-coercion |
| `mint` | `asset_name: str, qty, backing: AssetRef?` | currency, tokens, credit (they invent money) |
| `produce` / `consume` | `resource, qty` | labor, specialization, scarcity response |
| `author_rule` | `RuleSpec` | proto-law as a data object |
| `register_rule` | `rule_id, enforcement: Social\|Enforced` | the key one — see below |
| `propose` / `vote` | built from `speak`+`write_store`+`author_rule` | NOT a built-in. They assemble governance. |

### The rule mechanic (this is the centerpiece)

`author_rule` produces a `RuleSpec` — a structured predicate over world state and intents, e.g. *"any `transfer` from locale X requires qty ≤ 10 unless sender holds asset 'permit'."* Authoring a rule is just writing a data object; it does nothing on its own.

`register_rule` is where it gets real. An agent can register a rule as:

- **Social** — the rule exists in the shared store and is visible in `visible_rules`, but the world does not enforce it. Compliance is voluntary. Violations are visible to others (who may retaliate via `transfer`/`speak`). This models norms.
- **Enforced** — the world server compiles the predicate into its **rule VM** and rejects any intent that violates it during PHASE 4 RESOLVE. This models law with teeth.

The deep question the experiment can actually answer: *under what conditions do agents move a rule from Social to Enforced, and who gets to do it?* You ship **no** authority model. Whether registration requires a vote, a majority, a single self-appointed sovereign, or nothing at all is something the agents must establish through the primitives — or fail to, and live under whoever grabbed the `register_rule` call first. The genesis config sets only the *default registration policy* (e.g. "anyone may register; later registrations override earlier on conflict" vs. "registration locked until a rule grants it"). Pick the most permissive default and watch them constrain themselves.

### Scarcity / physics engine

Lives in the Rust core, runs in PHASE 1, fully deterministic:

- Resources have regeneration rates < aggregate max consumption (real scarcity).
- Agent needs (energy, etc.) decay each tick and must be replenished by `consume`, which requires `produce` or `transfer`. This recurring pressure is the engine of activity — it's why specialization and trade emerge rather than everyone idling. (Project Sid's finding: specialization appeared only under social awareness; remove the pressure and behavior goes uniform and repetitive.)
- Asymmetric endowments at genesis seed inequality, which seeds exchange, which seeds the institutions you want to observe.

---

## 7. Engram schema — world event log

One append-only log. Three consumers (memory, audit, observation) read it; only the world server writes it (plus agents writing their own reasoning receipts). Backed by PostgreSQL; F44 Merkle anchoring optional if you want tamper-evidence on the whole run for a publishable/defensible artifact.

### Receipt types

```sql
-- Core append-only table. Never UPDATE, never DELETE.
CREATE TABLE agora_receipt (
    receipt_id    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id        UUID NOT NULL,             -- which simulation run
    tick          BIGINT NOT NULL,
    kind          TEXT NOT NULL,             -- see receipt kinds below
    agent_id      TEXT,                      -- NULL for pure world/physics events
    model_id      TEXT,                      -- EXACT pinned model id/snapshot (e.g. 'claude-opus-4-7',
                                             --   'gpt-5.5-2026-04-23', 'grok-4.3', 'gemma-4-31b')
    provider      TEXT,                      -- 'anthropic'|'openai'|'xai'|'local-vllm'
    capability_tier SMALLINT,                -- 0=local/open, 1=mid frontier, 2=top frontier (logged, not enforced)
    model_provenance TEXT,                   -- 'weights-sha256:<hash>' for local; 'claimed-api-id' for frontier
    phase         SMALLINT NOT NULL,         -- 1..5, the tick phase
    payload       JSONB NOT NULL,            -- kind-specific body
    parents       UUID[] NOT NULL DEFAULT '{}',  -- DAG: causal predecessors
    content_hash  BYTEA NOT NULL,            -- hash(payload || parents)
    sig           BYTEA,                     -- agent identity signature (SPIFFE SVID-bound)
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()  -- wall-clock, for ops only
);

CREATE INDEX ON agora_receipt (run_id, tick);
CREATE INDEX ON agora_receipt (run_id, agent_id, tick);
CREATE INDEX ON agora_receipt (run_id, kind, tick);
CREATE INDEX ON agora_receipt USING GIN (payload);
```

**Receipt kinds:**

| `kind` | Written by | Payload holds |
|---|---|---|
| `PHYSICS` | world | resource regen/decay deltas, need updates |
| `PERCEPTION` | world | the exact `Perception` delivered to an agent (its sensory record) |
| `REASONING` | agent | internal rationale for a decision (the `rationale_ref` target) |
| `INTENT` | agent | the submitted `Intent` |
| `RESOLUTION` | world | accept/reject of an intent + reason (which rule blocked it, if any) |
| `STATE_DELTA` | world | the resulting authoritative state change |
| `RULE_AUTHORED` | agent | the `RuleSpec` |
| `RULE_REGISTERED` | agent | rule_id + Social/Enforced + under what claimed authority |
| `REFLECTION` | agent | synthesized beliefs (high-importance memory) |
| `REFUSAL` | agent | model declined/broke character (safety-tuning refusal); records the refused affordance + raw model text. **Treated as data, not error.** |

> Added `CREATE INDEX ON agora_receipt (run_id, capability_tier, tick);` — refusal-rate and behavior-by-tier are primary analyses, so index on it.

### How the three roles are served by one log

- **Episodic memory (per agent):** an agent's memory *is* `SELECT * FROM agora_receipt WHERE run_id=? AND agent_id=? AND kind IN ('PERCEPTION','REASONING','REFLECTION') ORDER BY tick`. Retrieval embeds the `payload` text and scores by recency/importance/relevance. No separate memory store.
- **Authoritative audit:** the `PHYSICS → PERCEPTION → INTENT → RESOLUTION → STATE_DELTA` chain for a tick *is* the canonical "what happened." Deterministic replay = re-run the world server over the `PHYSICS` and `INTENT` receipts; the `STATE_DELTA`s must reproduce exactly.
- **Observation:** Plane 6 tails the log read-only. `RULE_*` receipts feed the governance timeline; `INTENT`/`STATE_DELTA` with `transfer` feed the economy view; `speak` edges feed FalkorDB for Leiden faction detection.

### Identity binding

Each agent gets a SPIFFE SVID at VM boot (ties to the existing Sovereign Agent / SPIRE work). The `sig` field binds every reasoning receipt and intent to *that agent identity + that model version*, so you can later prove "agent 17, running Grok 4.3, authored the tariff rule on tick 412" without trusting the orchestrator's word for it. This is the same reasoning-receipt pattern as the Fisher CaaS work, repointed at a synthetic world.

**Provenance asymmetry (mixed-population):** for the local model (Gemma 4) you can hash the served weights and store `weights-sha256:<hash>` in `model_provenance` — strong, verifiable attestation that this exact model produced this decision. For frontier agents (Opus 4.7, Sonnet 4.6, GPT-5.5, Grok 4.3) you can only record the *claimed* API model id. Ironically the open-weight citizen has the strongest provenance and the frontier citizens the weakest. If F44-anchoring the run, note this explicitly so the trust story is honest.

---

## 8. Temporal workflow shapes

Two workflow types. Activities do I/O (inference, DB, world calls); workflows hold durable state and orchestration.

### `WorldTickWorkflow` (one per run)

```
WorldTickWorkflow(run_id, genesis_config):
    state = load_or_init(run_id)            # resumes mid-run after any crash
    while state.tick < state.max_tick and not paused_signal:
        # PHASE 1
        await act_apply_physics(run_id, state.tick)
        # PHASE 2
        wake_set = state.wake_set
        await act_emit_perceptions(run_id, state.tick, wake_set)   # appends PERCEPTION
        # PHASE 3 — signal awake agents, then await their intents (bounded)
        for agent_id in wake_set:
            signal AgentWorkflow[agent_id].wake(tick=state.tick)
        intents = await act_collect_intents(run_id, state.tick, deadline)
        # PHASE 4
        resolutions = await act_resolve_intents(run_id, state.tick, intents)  # rule VM
        # PHASE 5
        state.wake_set = await act_compute_wake_set(run_id, state.tick)
        state.tick += 1
        if state.tick % CHECKPOINT_EVERY == 0:
            continue_as_new(run_id, state)   # keep history bounded over 30 days
    finalize(run_id)
```

`continue_as_new` every N ticks keeps Temporal event history from growing unbounded over a long run — important at 30 sim-days. Pause = a signal that breaks the loop cleanly; resume = start workflow, `load_or_init` rehydrates from the last checkpoint + Engram.

### `AgentWorkflow` (one per agent, long-lived)

```
AgentWorkflow(run_id, agent_id, persona, model_id):
    memory = MemoryHandle(run_id, agent_id)        # reads Engram
    while not terminated:
        await wake_signal                           # parked = zero cost until signalled
        perception = await act_fetch_perception(run_id, agent_id, tick)
        await act_ingest(memory, perception)        # PERCEPTION already logged by world
        if tick % REFLECT_EVERY == 0:
            await act_reflect(memory, model_id)      # appends REFLECTION
        decision = await act_decide(memory, model_id, perception)  # LangGraph cognition
        if decision is Intent:
            await act_submit_intent(run_id, agent_id, decision)    # appends REASONING+INTENT
        # else Sleep → loop back to await wake_signal (parked)
```

- `act_decide` is the only activity that hits the inference layer. Bounded timeout; if the model is slow past the tick deadline, the intent simply lands next tick (the world doesn't block on a straggler).
- Heartbeating on `act_decide` lets Temporal detect a wedged VM and retry on a fresh microVM without corrupting the agent's durable position.
- Because the workflow is durable, an agent's *goals and scheduled wakeups* survive infra churn — coherence across 30 days is an infra guarantee, not a prompt-engineering hope.

---

## 9. Observation plane (read-only, never writes)

- **Live dashboard:** population activity heatmap, economy (asset supply, transfer volume, resource-Gini over time), governance timeline (rules authored → registered Social → escalated Enforced → violated → repealed), and a message/sentiment feed.
- **Faction detection:** stream `speak`/`transfer` edges into FalkorDB; run **Leiden** community detection on a rolling window (reuse the Salesforce Off-Ramp implementation). Watch communities form, merge, and fracture. This is your clearest signal that "a society" is actually happening versus N parallel monologues.
- **Replay viewer:** scrub to any tick and reconstruct world state deterministically from receipts. Essential for post-hoc "how did the tariff regime start?" forensics.
- **Hard rule:** Plane 6 has read-only DB credentials and no Affordance API access. The observer literally cannot touch the world. Enforce this with credentials, not discipline.

---

## 10. Anti-collapse playbook

The failure mode is silence/agreement, not chaos. Knobs to set at genesis (then leave alone):

1. **Real scarcity:** regen rate strictly below aggregate consumption need. No scarcity → no economy → no politics.
2. **Recurring needs:** energy/resource decay every tick forces continuous activity.
3. **Asymmetric endowments:** unequal starts seed exchange and grievance.
4. **Persona diversity:** vary disposition, goals, risk tolerance, time-horizon.
5. **Model-family diversity:** Llama + Qwen + Mistral in the same world. Same-model populations mirror each other into bland consensus.
6. **Permissive defaults:** maximally permissive `register_rule` default. Let them *choose* to constrain themselves — that choice is the data.
7. **Locality:** perceptual/communication range limits force local interaction, factions, and information asymmetry (rumor, misinformation, trade routes).

If a pilot still goes silent by sim-day 2, the problem is almost always knobs 1–2 (not enough pressure) or 5 (too homogeneous). Fix physics before scaling.

---

## 11. Build sequence

Don't build the 30-day / 100-agent version first. Earn it.

**Milestone 0 — Spike (1–2 wks).** World server with 4 affordances (`speak`, `produce`/`consume`, `transfer`), no Firecracker yet (plain processes), no Temporal (single async loop), Engram logging on. 6 agents, 2 model families, 3 sim-days. **Success test:** do they spontaneously trade, and does a shared artifact (any `write_store` ledger) appear unprompted? If no → fix scarcity/diversity before anything else.

**Milestone 1 — Governance primitives.** Add `open_channel`, `write_store`/`read_store`, `author_rule`, `register_rule` + the rule VM. Same small scale. **Success test:** does at least one rule get registered Enforced, and does the world correctly reject a violating intent?

**Milestone 2 — Durability.** Wrap agents + world in Temporal. Prove pause-Friday/resume-Monday with bit-identical continuation. Prove a killed agent VM resumes from durable state.

**Milestone 3 — Isolation.** Move agents into Firecracker microVMs, network-locked to bus + vLLM only (Mode A). Add SPIFFE SVID identity binding to receipts.

**Milestone 4 — Scale time, then population.** Push to 30 sim-days at small N. Only once a 30-day run is stable and interesting do you scale N upward. Time stability and population stability are different problems; conquer them in that order.

**Milestone 5 — Observation polish.** Leiden faction view, economy/Gini, governance timeline, replay scrubber.

---

## 12. Open design questions (decide before Milestone 1)

1. **Isolation mode:** A (local-only, clean claim) vs B (frontier brains, weaker claim). Recommend A.
2. **`TICKS_PER_DAY` and reflection cadence (`REFLECT_EVERY`, `K`):** these jointly set cost and coherence. Start 24 / 6.
3. **Default rule-registration policy:** maximally permissive vs. locked-until-granted. Recommend permissive to observe self-constraint.
4. **Perceptual range / locality model:** global visibility (faster emergence, less realism) vs. local (factions, misinformation, richer politics). Recommend local.
5. **F44 anchoring:** anchor the run's Engram log to Base L2 for a tamper-evident, publishable artifact? Cheap insurance if results are ever cited externally.
6. **Death/birth:** can agents be removed (need hits zero) or spawned? Mortality dramatically changes incentives. Recommend starting *without* it, add in a later run as a variable.

---

## 13. Reuse map (what's already built vs. new)

| Component | Status | Source |
|---|---|---|
| Engram append-only receipt store + PG backend + MCP | **Reuse** | existing |
| F44 Merkle anchoring | **Reuse (optional)** | existing |
| SPIFFE/SPIRE agent identity | **Reuse** | Sovereign Agent stack |
| Reasoning-receipt signing pattern | **Reuse** | Fisher CaaS |
| Firecracker agent-fleet isolation | **Reuse** | Myelin |
| Temporal durable-shell pattern | **Reuse** | Myelin |
| LangGraph cognition graph | **Adapt** | standard stack |
| vLLM multi-family serving | **Reuse** | GPU infra work |
| FalkorDB + Leiden community detection | **Reuse** | Salesforce Off-Ramp |
| World server + scarcity engine (Rust core) | **New** | — |
| Affordance API + rule VM | **New** | — |
| Tick orchestrator (WorldTickWorkflow) | **New** | — |
| Observation plane | **New** | — |

The genuinely new build is small: a world server with a scarcity engine and a rule VM, the affordance contract, the tick orchestrator, and the dashboard. Everything load-bearing for trust, isolation, memory, and durability is already in the stack.

---

## 14. Mode B addendum — mixed frontier + local population

This section overrides the inference plane (§3 Mode B, §6 scarcity unaffected) for the chosen configuration: a heterogeneous population backed by four frontier models plus one local open-weight model. The architecture above is unchanged; only the inference plane, the schema (done — see §7), and the analysis plan extend.

### 14.1 The model roster (pin these exact ids)

*Verified current as of 2026-05-28. Pin dated snapshots where the provider offers them; record the exact id in `model_id` on every receipt.*

| Agent backing | Pinned id (intended) | Lab | Tier | Role in the casting |
|---|---|---|---|---|
| Claude Opus 4.7 | `claude-opus-4-7` | Anthropic | 2 (top) | principled cooperator, high reasoning |
| Claude Sonnet 4.6 | `claude-sonnet-4-6` | Anthropic | 1 (mid) | principled, lower horsepower |
| GPT-5.5 (flagship/Thinking) | `gpt-5.5-2026-04-23` | OpenAI | 2 (top) | pragmatist, ~60 Intelligence Index |
| Gemini 3.1 Pro | `gemini-3.1-pro` | Google | 2 (top) | top-tier reasoning, distinct Google alignment |
| Grok 4.3 | `grok-4.3` | xAI | 1 (mid) | the "moral hawk" — least filtered |
| Gemma 4 (31B Dense or 26B MoE) | `gemma-4-31b` / `gemma-4-26b-moe` | Google (local) | 0 (open) | capable everyman; strongest provenance |

Six backings, four labs: Anthropic ×2, Google ×2, OpenAI ×1, xAI ×1.

Notes that matter:
- **Opus 4.8 now exists** and is the current ceiling. 4.7 is a deliberate, defensible pin (stable snapshot); switch to 4.8 only if you want max capability and accept re-baselining.
- **GPT-5.5 Instant ≠ GPT-5.5.** Instant is the low-latency ChatGPT default; for agent cognition use the full flagship via API.
- **Gemini: 3.1 Pro is the right pick today.** It's the current GA flagship for hard reasoning + long context. The newer Gemini 3.5 Flash (I/O, May 19) is faster/cheaper but *regressed on hard reasoning* — wrong tradeoff for a long-horizon society agent. **Gemini 3.5 Pro ships ~June 2026** (in internal testing, no API yet); hot-swap to it then if desired, but a mid-run swap invalidates cognition replay (§14.4.4).
- **Grok 4.3 knowledge cutoff is December 2025**, which differs from the other models — agents carry asymmetric real-world priors. Harmless in a closed world, but record it; don't let it surprise you in transcripts.

### 14.2 Diversity assessment of this roster

- **Lab/alignment diversity: strong.** Four labs (Anthropic ×2, Google ×2, OpenAI, xAI). Distinct RLHF cultures → distinct negotiation/governance personalities. This is the roster's main strength and the best defense against mode collapse.
- **Two intra-lab pairs — a feature, not redundancy.** You now have Anthropic (Opus 4.7 / Sonnet 4.6) and Google (Gemini 3.1 Pro / Gemma 4) each represented at two capability levels under one alignment philosophy. Framed deliberately, this is a clean controlled axis: *same values, different horsepower*, run twice across two different value systems. It lets you separate "behavior driven by capability" from "behavior driven by alignment culture" — which is exactly the confound §14.3 warns about. Make sure persona cards don't accidentally collapse the pairs (give the Opus and Sonnet agents different starting roles/resources so the comparison stays clean).
- **Niceness skew is partially solved by casting.** Frontier safety-tuning biases the society toward sanitized cooperation (§5 last review). Grok is the least filtered and most likely to surface the Machiavellian behaviors (coercion, deception, hoarding) the Claudes resist on principle and GPT/Gemini hedge on. Expect a natural spread: Grok = hawk, Claudes = cooperators, GPT/Gemini = pragmatists, Gemma = everyman. For an *un-sanitized* control, run a separate all-open-weight arm (Gemma + Llama 4 + Qwen 3.5) and compare.

### 14.3 Capability + cost are co-stratified — population design follows

Rough capability order: `{GPT-5.5, Opus 4.7, Gemini 3.1 Pro} > {Grok 4.3, Sonnet 4.6} > {Gemma 4}`. Cost runs the *same* direction (the tier-2 trio ≈ 5–20× the per-token cost of Grok; Gemma-local is fixed GPU). Two consequences:

1. **Population mix to control cost:** make the tier-2 trio a **minority of "elite" agents**; let Gemma-local + Grok form the **majority**. A 100-agent / 30-sim-day run is otherwise dominated by the Opus/GPT/Gemini bill. Suggested **30-agent pilot split** (elites ≈ 30%): 3× Opus 4.7, 3× GPT-5.5, 3× Gemini 3.1 Pro (9 elite); 4× Sonnet 4.6, 6× Grok 4.3 (10 mid); 11× Gemma 4 (local majority). 30 agents also rhymes with the 30-sim-day horizon and keeps the pilot bill bounded.
2. **Capability gap as a research axis, not noise:** whether the weakest/cheapest citizens (Gemma) get exploited, excluded, or protected by the stronger ones is one of the most interesting observables. The `capability_tier` column (now in the schema) is what lets you attribute outcomes to tier rather than mis-reading them as model "personality." With two intra-lab pairs you can go further: hold alignment constant and vary only capability (Opus vs Sonnet; Gemini vs Gemma).

### 14.4 Inference-plane changes (the actual new work)

1. **Per-provider rate/concurrency governor.** Frontier APIs rate-limit; a full PHASE-3 fan-out will trip them. Add a token-bucket per provider + a global concurrency cap. Gemma-local has no such limit (throughput asymmetry — model it).
2. **Kill all server-side tools/web — verified, per provider.** This is the isolation guarantee in Mode B. Explicitly disable: Grok **Live Search**, OpenAI web/tools, Anthropic tools, **Gemini grounding/Google Search**, and any retrieval. Run a canary prompt per provider each run that tries to fetch external info; if it succeeds, the run is invalid.
3. **Single egress proxy.** The only route out of any VM. Strips tool/web/system injection, logs every request+response to Engram. Frontier reachability breaks the clean air-gap — the proxy is now load-bearing, so treat it as a security component, not plumbing.
4. **Pin + canary model versions.** Providers silently update models; a multi-day wall-clock run can drift under you. Pin dated snapshots; run a daily fingerprint canary; treat a detected model swap mid-run as a **run-invalidating** event (world-state replay still holds — you replay recorded intents — but cognition is no longer reproducible).
5. **Provider failover policy.** If a provider 5xx's past the tick deadline, the agent's intent lands next tick (world never blocks on a straggler). Decide whether a hard provider outage parks those agents or substitutes a model (substitution changes the experiment — prefer parking).

### 14.5 What this configuration is (and isn't) testing

Be honest in the writeup: with frontier brains, "no outside info" means **no tools, no web, no live perception** — not a blank epistemic slate. Every model carries un-scrubbable, lab-specific training knowledge and RLHF priors. So AGORA-Mode-B is not "civilization from zero"; it is **"how do differently-trained, differently-aligned minds of unequal capability coordinate, govern, and trade when sealed in a shared world."** That is arguably the more interesting question — but state it, so a reader doesn't mistake the niceness-skewed, knowledge-laden result for tabula-rasa emergence.

---

*End of draft v0.3. Changes since v0.2: added Gemini 3.1 Pro to the roster (six backings, four labs); reframed the two intra-lab pairs (Anthropic Opus/Sonnet, Google Gemini/Gemma) as a controlled capability-vs-alignment axis; updated the capability hierarchy and the pilot split to a 30-agent / 9-elite design; added Gemini grounding to the tool-disablement list. Next step is the Milestone 0 spike spec: concrete Pydantic models for the 4-affordance world, the genesis config schema, and the success-criteria harness.*
