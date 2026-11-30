# ADR 0002: Keyword search with PostgreSQL full-text search, fused with dense search in one statement

Status: accepted, 2026-12-01

## Context

Dense retrieval is weak where documentation is most literal: API operations, parameter
names, IAM actions, error codes. The usual remedy is a lexical index beside the vector
index and a fusion of the two result lists. The chunks already live in PostgreSQL with
pgvector, so the question was where the lexical side should live and how the two lists
are joined.

Decisions inside that:

- **Which engine.** A separate search engine with BM25, a BM25 extension for PostgreSQL,
  or PostgreSQL's built-in full-text search. Only the last needs nothing installed and
  runs on any managed PostgreSQL.
- **How to turn a question into a query.** `websearch_to_tsquery` and
  `plainto_tsquery` join the words with AND. A natural-language question almost never
  has all of its words in one chunk, so both return nothing for most questions.
- **Where to fuse.** In application code after two round trips, or in the database.

## Decision

Built-in full-text search, an OR query built by the database, `ts_rank_cd` for ranking,
and reciprocal rank fusion in the same SQL statement as the two searches
(`src/ragbench/retrieval.py`).

- `chunks.tsv` is a generated `tsvector` column over the section header and the body,
  with a GIN index. It cannot drift from the text.
- The query is `to_tsvector('english', question)`, unnested into its lexemes and joined
  with `|` after `quote_literal`. PostgreSQL removes stop words and stems, the question
  is a bound parameter, and it is never parsed as tsquery syntax. A question made only of
  stop words yields no query and no keyword rows.
- Ranking is `ts_rank_cd`, cover density. It rewards chunks where several query lexemes
  occur and occur close together. It has no inverse document frequency, so a rare
  identifier and a common word weigh the same. This is why the code and the README say
  keyword search and not BM25.
- Fusion is `1 / (k + rank)` summed over the two lists, computed over a
  `FULL OUTER JOIN` of the dense and the keyword candidates. One statement, one round
  trip, one consistent snapshot of the table. Dense-only and keyword-only are the same
  fragments without the join.
- Every statement takes its values as bound parameters. The statement text is built
  only from fixed fragments in the module.

## Consequences

- No second system to run or keep in step with the first.
- The lexical side is weaker than BM25 on long natural-language questions, where common
  words pull in unrelated chunks. The evaluation measures keyword search alone as well
  as fused, so this shows in the numbers instead of being assumed.
- The 'english' configuration stems identifiers that look like words and splits some
  compound identifiers at punctuation (`bedrock:InvokeModel` becomes two lexemes,
  `max_tokens` becomes `max` and `token`). An exact identifier still matches, because
  the question goes through the same analysis.
- Spanish questions produce Spanish lexemes that do not occur in English text. Keyword
  search contributes almost nothing there and the dense list carries the result.
- One HNSW index per chunking strategy, as partial indexes. A single index over all
  strategies would return neighbours from the wrong strategy and lose them to the WHERE
  clause. With a document filter the iterative scan of pgvector 0.8 keeps reading the
  graph until the limit is filled.
- The evaluation measured what the approximate index costs on this corpus. Through the
  index the full configuration finds the evidence in the top 5 for 65.1% of the test
  questions, with an exact scan for 72.1%, and the exact scan takes about 60 ms. The
  index stays the path the system uses, because that is what was declared before the test
  split was run. The README says that an exact scan is the better choice at this size.
