-- Documents and chunks. One row per chunk per chunking strategy, so that strategies
-- can be compared on the same corpus.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id          text PRIMARY KEY,
    title       text        NOT NULL,
    file_name   text        NOT NULL,
    sha256      text        NOT NULL,
    pages       integer     NOT NULL,
    chars       integer     NOT NULL,
    sections    integer     NOT NULL,
    ingested_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id  text    NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    strategy     text    NOT NULL,
    ordinal      integer NOT NULL,
    -- "Guide > Chapter > Section". Empty for strategies that ignore the outline.
    section_path text    NOT NULL,
    page_start   integer NOT NULL,
    page_end     integer NOT NULL,
    -- Half-open character span in the document's normalised text.
    char_start   integer NOT NULL,
    char_end     integer NOT NULL,
    -- Embedded and indexed in front of the body. Empty for page_window.
    header       text    NOT NULL,
    body         text    NOT NULL,
    tokens       integer NOT NULL,
    content_hash text    NOT NULL,
    embedding    vector(1024),
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', header || ' ' || body)) STORED,
    CHECK (char_end > char_start),
    CHECK (page_end >= page_start),
    UNIQUE (document_id, strategy, content_hash)
);

CREATE INDEX chunks_strategy_document ON chunks (strategy, document_id);
CREATE INDEX chunks_tsv ON chunks USING gin (tsv);
