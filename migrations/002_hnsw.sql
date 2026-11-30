-- One partial HNSW index per chunking strategy. A query always names one strategy, and
-- an index over all strategies would spend most of its candidate list on rows the
-- WHERE clause then throws away.

CREATE INDEX chunks_hnsw_page_window ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE strategy = 'page_window';

CREATE INDEX chunks_hnsw_section ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE strategy = 'section';
