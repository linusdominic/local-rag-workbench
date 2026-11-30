-- One row per (document, strategy) each time ingest had work to do, so the evaluation
-- can report how long embedding took without re-running it.

CREATE TABLE ingest_runs (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    finished_at      timestamptz NOT NULL DEFAULT now(),
    document_id      text    NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    strategy         text    NOT NULL,
    pages            integer NOT NULL,
    chunks_inserted  integer NOT NULL,
    chunks_deleted   integer NOT NULL,
    chunks_embedded  integer NOT NULL,
    tokens_embedded  bigint  NOT NULL,
    chunk_seconds    double precision NOT NULL,
    embed_seconds    double precision NOT NULL
);
