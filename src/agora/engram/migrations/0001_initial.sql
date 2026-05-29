-- AGORA Engram — initial schema.
-- One append-only log. Never UPDATE (except the derived payload_embedding
-- index column, populated asynchronously), never DELETE.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS agora_receipt (
    receipt_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    seq               BIGINT GENERATED ALWAYS AS IDENTITY,  -- monotonic insertion order
    run_id            UUID NOT NULL,
    tick              BIGINT NOT NULL,
    kind              TEXT NOT NULL,
    agent_id          TEXT,
    model_id          TEXT,
    provider          TEXT,
    capability_tier   SMALLINT,
    model_provenance  TEXT,
    phase             SMALLINT NOT NULL,
    payload           JSONB NOT NULL,
    payload_embedding vector(1536),          -- populated async for memory receipts
    parents           UUID[] NOT NULL DEFAULT '{}',
    content_hash      BYTEA NOT NULL,
    sig               BYTEA,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS agora_receipt_run_tick
    ON agora_receipt (run_id, tick);
CREATE INDEX IF NOT EXISTS agora_receipt_run_agent_tick
    ON agora_receipt (run_id, agent_id, tick);
CREATE INDEX IF NOT EXISTS agora_receipt_run_kind_tick
    ON agora_receipt (run_id, kind, tick);
CREATE INDEX IF NOT EXISTS agora_receipt_run_tier_tick
    ON agora_receipt (run_id, capability_tier, tick);
CREATE INDEX IF NOT EXISTS agora_receipt_payload_gin
    ON agora_receipt USING GIN (payload);
CREATE INDEX IF NOT EXISTS agora_receipt_embedding_hnsw
    ON agora_receipt USING hnsw (payload_embedding vector_cosine_ops)
    WHERE payload_embedding IS NOT NULL;
