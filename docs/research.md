# AGORA — Research & Improvement Brief

*Synthesis for build doc v0.3 · 2026-05-28 · sources at end*

## Executive Summary

AGORA's architecture is sound and ahead of the public state of the art — no existing framework (Concordia, AgentSociety, OASIS, Project Sid) combines heterogeneous multi-provider LLMs, a deterministic scarcity engine, zero-cost-idle event ticks, and durable replay. The literature **validates the core bets** (model-family diversity demonstrably prevents mode collapse; scarcity + communication drive emergence) but **refutes one assumption**: the biggest threat to an *interesting* run is not boredom alone, it is the opposite failure modes prior work hit — RLHF sycophancy flattening conflict, reasoning-model free-riding (70% defection in public-goods games), hallucinated coordination compounding across agents, and a fixed scarcity level locking the world into one regime. The single highest-value improvement is making **scarcity dynamic** (shocks/seasons on a Yerkes-Dodson inverted-U), because a constant pressure produces one equilibrium and then stalls. The second is accepting that **bit-identical cognition replay is impossible** with frontier MoE models and redesigning the replay guarantee around world-state determinism + semantic-equivalence cognition. Recommended additions to the stack: **LiteLLM** as the egress/rate-governing gateway, **SGLang** alongside vLLM for prefix-cached local serving, and **igraph+leidenalg** for true Leiden (FalkorDB ships only label-propagation).

## Problem Statement

Leave a heterogeneous LLM population alone in a sealed world with only generic affordances and observe whether society, economy, and law emerge — without human intervention and without exogenous information. The design must stay interesting over 30 sim-days, stay reproducible enough to publish, and stay within a bounded API budget.

## Technology Evaluation (ranked, validated against 2026 releases)

| Layer | AGORA pick | Verdict | Better / add |
|---|---|---|---|
| Cognition graph | LangGraph 1.2 | **Keep** — nodes map cleanly to perceive→reflect→select_action; bottleneck is the terminal node | Pin `>=1.2,<2` (1.x broke 0.x). Back the checkpointer with the Engram log, not the default saver |
| Durability | Temporal | **Keep** for scale/pause-resume | Evaluate **Restate** (Virtual Object per agent_id enforces single-action bottleneck in infra) or **DBOS** (lib-only, Postgres-native = your log) if cluster ops hurt |
| Local serving | vLLM | **Keep**; add **SGLang 0.5** | SGLang ~30% faster + RadixAttention prefix cache (huge for stable persona/world system prompts). **TGI is dead** (maintenance mode Dec 2025) |
| API gateway | *(none specified)* | **Add LiteLLM proxy** | Unifies the 4 providers behind one OpenAI-shaped endpoint; per-provider RPM/TPM token buckets, spend caps, failover — this is your egress proxy |
| Faction detection | FalkorDB + "Leiden" | **Correct, with a catch** | FalkorDB only has **CDLP (label propagation)**, not Leiden. Keep FalkorDB as live social-graph store; pull per-tick snapshots into **igraph+leidenalg** for real Leiden |
| Memory | Engram log = episodic memory | **Keep** — this is exactly the Smallville memory-stream pattern done right | Importance scored at write (1 LLM call); recency·importance·relevance at read; pgvector for the relevance term |
| Reference arch | (new build) | — | **Concordia v2.4** is the closest intellectual ancestor: Game-Master-as-entity ≈ your world server enforcing physics/rules. Read it; don't inherit from it |

## Architecture Patterns Found

- **Game Master / single authoritative writer** (Concordia): a privileged non-agent enforces physics and compiled rules so agents can't mutate state by hallucinating it. AGORA's world-server-as-single-writer is the same pattern — keep it strict.
- **PIANO single-action bottleneck** (Project Sid): rich parallel internal cognition, exactly one action emitted. AGORA already has this. Sid's key empirical result: **specialization only emerged with the social-awareness module active** — ablating it collapsed role entropy to uniform repetition. AGORA's locality mechanic is the equivalent lever; verify local perception is information-rich enough to bootstrap social inference.
- **Memory stream + reflection** (Smallville): append-only obs, periodic LLM reflection synthesizing higher-order beliefs. AGORA matches it.
- **Hybrid LLM + rule-based agents** (OASIS, AgentSociety scale to 10⁴–10⁶): the only way past Project Sid's ~1000-agent compute collapse. If AGORA ever scales N, back the majority with cheap/local or scripted agents and reserve frontier brains for a minority — which §14.3's 9-elite split already does.

## Key APIs and Services

Verified 2026-05-28. Pin **dated snapshots**, not rolling aliases.

| Provider | Pinnable id | In / Out $/Mtok | Cache read | Notes |
|---|---|---|---|---|
| Anthropic | `claude-sonnet-4.6` | 3 / 15 | 0.1× | only *uncached* input counts to ITPM — big win. New tokenizer on Opus 4.7+ ≈ +35% tokens |
| OpenAI | `gpt-5.4` / `gpt-5.5-2026-04-23` | 2.5/15 · 5/30 | 0.25× | `system_fingerprint` signals infra change |
| Google | `gemini-2.5-pro` / `-flash` | 1.25/10 · 0.3/2.5 | 0.25× | **grounding/Search may default ON in SDKs** — must explicitly exclude |
| xAI | `grok-4.3` | 1.25 / 2.5 | 0.5× | cheapest output; retired older slugs May 2026 (drift precedent) |

**Pilot cost (30 agents × 30 sim-days, ~90k calls):** ~$900 all-Sonnet; ~$460 with Batch API; ~$200–300 Grok-heavy. Cost is *not* the dominant risk — operational brittleness is. **Prompt caching is mandatory** (stable persona + world rules are highly cacheable; breaks even after 2 reads/hour).

## Known Pitfalls and Risks

1. **Fixed scarcity → single equilibrium → stall.** The Yerkes-Dodson result (arXiv 2603.07360): cooperative complexity is an inverted-U in scarcity — low pressure ≈ 11 trades, medium ≈ 29, extreme collapses to movement-only in 5–12 turns. *Fix:* make the Rust physics engine drive **dynamic** scarcity — seasons, depletion shocks, regen cycles — to hold the medium-pressure band over 30 days. This is the #1 improvement to AGORA.
2. **Reasoning models free-ride.** o1/o3-class models defect in public-goods games ~70% of the time vs. high cooperation for non-reasoning models (arXiv 2506.23276). With GPT-5.5-Thinking / Opus in the roster, expect systematic defection from shared governance unless `register_rule:Enforced` has real teeth. Treat this as a **research axis**, not a bug — but instrument it.
3. **RLHF sycophancy flattens conflict.** Smallville agents harmonized into benign consensus; this is boredom-vector #1. AGORA's model diversity + asymmetric endowments + Grok-as-hawk casting is the right counter — the all-open-weight control arm (§14.2) matters for an un-sanitized baseline.
4. **Hallucinated coordination compounds.** Agents fabricate joint plans that never execute (~1.3%/interaction in Smallville, compounding across thousands). The single-writer world server is the guard: a plan isn't real until it lands as a `STATE_DELTA`.
5. **Communication is load-bearing, not cosmetic.** GovSim: without a communication channel even strong models collapse the commons. AGORA's locality gating on `speak` must not strand agents below the coordination threshold — set a minimum effective broadcast radius.
6. **Bit-identical cognition replay is impossible.** Temperature=0 + seed do **not** guarantee determinism; MoE expert routing depends on batch composition; Anthropic exposes no seed. *Redesign the guarantee:* world-state replay stays deterministic (re-run the engine over recorded `PHYSICS`+`INTENT` receipts → `STATE_DELTA`s reproduce exactly), but cognition is **logged-and-audited, not re-derived**. Validate cognition replay by embedding cosine-similarity (≥~0.92), not string equality. AGORA's receipt log already supports this — state it honestly in the writeup.
7. **Sealed-senses leaks.** Gemini grounding and provider web tools can be ON by default; a single leak invalidates the "no outside info" claim. *Fix:* per-provider canary each run — inject a false fact ("BTC = $1.00") and confirm the model parrots it rather than correcting from live data.
8. **Synchronized PHASE-3 fan-out trips rate limits** in <1s. *Fix:* per-provider token buckets + 0–2s jitter + provider round-robin + Batch API for non-interactive ticks (LiteLLM does all of this).
9. **Infra:** Temporal 50k-event history cap → mandatory `continue-as-new` per sim-day (AGORA has it). Firecracker CVE-2026-1386 (jailer symlink) — patch. SPIRE default PID attestor can't see Firecracker guests — use x509pop/join-token. FP8 on H100 silently destroys long-context accuracy — serve Gemma in **BF16**.

## Recommended Stack (opinionated)

Keep AGORA's spine; layer in: **LangGraph 1.2** (Engram-backed checkpointer) → **LiteLLM** gateway (rate/spend/failover, doubles as the egress proxy) → **vLLM + SGLang** local (BF16 Gemma, prefix cache) → **Temporal** (continue-as-new/day; consider Restate if ops-heavy) → **Engram/Postgres** append-only + **pgvector** (memory) + range-partition per sim-day → **FalkorDB** live graph + **igraph/leidenalg** per-tick Leiden. **Concordia v2.4** as the reference to mine, not a dependency. Population per §14.3 (9 elite / 21 cheap-or-local). The genuinely new build stays small: Rust physics + rule VM, affordance contract, tick orchestrator, dashboard.

**Top 3 design changes to v0.3:** (1) dynamic scarcity engine (seasons/shocks) to escape single-equilibrium stall; (2) reframe replay as world-deterministic + cognition-semantic; (3) treat reasoning-model defection as a measured variable, ensure `Enforced` rules have enforcement cost.

## Open Questions

1. **Emergence metric.** All prior work uses proxies (role entropy, trade count, rule count). A principled measure — e.g. novelty/Kolmogorov complexity of authored rules or social-graph entropy over time — would be a real contribution. Decide before Milestone 0 so the harness logs it.
2. **Dynamic-scarcity schedule.** Fixed cycles, stochastic shocks, or endogenous (depletion-driven)? Endogenous is most realistic but hardest to keep in the medium band.
3. **Reasoning models in or out?** Include and study their defection, or exclude for a cleaner cooperation baseline? Recommend include + instrument.
4. **Speak topology.** Proximity-gated vs. minimum broadcast radius — directly sets whether the commons is solvable.
5. **Rust↔Python seam.** gRPC vs. shared-memory vs. Redis pub/sub for tick results — the most latency-sensitive interface; benchmark at Milestone 0.
6. **Persona persistence.** Takata et al. show identical agents differentiate via interaction alone; will strong seeded personas persist or be overwritten? No multi-family longitudinal data exists.

## Sources

Project Sid arXiv:2411.00114 · Generative Agents arXiv:2304.03442 · 1000-People arXiv:2411.10109 · Concordia arXiv:2312.03664 + v2.0 (cooperativeai.com) · GovSim arXiv:2404.16698 · OASIS arXiv:2411.11581 · AgentSociety arXiv:2502.08691 · Yerkes-Dodson arXiv:2603.07360 · Reasoning free-riders arXiv:2506.23276 · Representational collapse arXiv:2604.03809 · X-MAS arXiv:2505.16997 · Value diversity arXiv:2512.10665 · Emergent individuality arXiv:2411.03252 · Cicero (ai.meta.com) + arXiv:2406.04643 · LangGraph (github.com/langchain-ai/langgraph) · Temporal/Restate/DBOS (tiarebalbi.com, devstarsj.github.io) · vLLM vs SGLang (turion.ai), TGI maintenance (lmsys.org) · LiteLLM (docs.litellm.ai) · FalkorDB CDLP (docs.falkordb.com), cuGraph Leiden (developer.nvidia.com) · provider pricing/limits: platform.claude.com, developers.openai.com, ai.google.dev, docs.x.ai · Firecracker CVE-2026-1386 (aws.amazon.com) · Temporal continue-as-new (docs.temporal.io) · LLM determinism (zansara.dev, llmwatch.com)
