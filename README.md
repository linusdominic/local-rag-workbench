# local-rag-workbench

Question answering over two AWS guides that runs entirely on one machine, and a
measurement of what each part of it contributes. The Amazon Bedrock User Guide and the
Amazon Bedrock AgentCore Developer Guide (10,820 PDF pages) are parsed, chunked and
embedded into PostgreSQL with pgvector. A small local model answers with citations.
Every answer is shown with its evidence: the retrieved chunks, the score of each stage,
the timings, the SQL and the prompt. Answering a question involves no cloud service and
no API key. One optional part does: a harness in which a frontier model, Claude Opus
5.5, coaches the local answer model through a versioned playbook, with no change to any
model's weights.

The common small RAG demo uses fixed-size windows per page, dense search only, a
similarity cut-off chosen by eye and no evaluation. That leaves four questions open.
This repository answers each with a measurement on 106 held-out test questions (86
answerable, 20 unanswerable), and then asks a fifth.

| Question | What the test split shows |
| --- | --- |
| 1. Does section-aware chunking beat fixed windows per page? | With dense search alone, yes. After reranking, no. Dense only: section chunks have hit@5 58.1% against 47.7% through the HNSW index (p = 0.122) and 62.8% against 48.8% with exact scans (p = 0.029). With hybrid search and reranking the page windows are level or ahead: 74.4% against 65.1% through the index (p = 0.096), 75.6% against 72.1% with exact scans (p = 0.581). The index loses more true neighbours on the section chunks |
| 2. Does dense search alone hold up for exact technical terms, or does it need keyword search beside it? | It holds up, and this keyword search does not help it. On exact-term questions dense search over section chunks has hit@5 81.5%. Fused with keyword search it has 74.1% (p = 0.625, not significant). Keyword search alone has 7.4%. Over all kinds, fusion lowers hit@5 from 58.1% to 48.8% (p = 0.057) and lowers MRR@10 significantly. After reranking the keyword list changes nothing (66.3% and 65.1%) |
| 3. Does a reranker earn its latency? | Yes. It is the largest gain measured. On hybrid search hit@5 rises from 48.8% to 65.1% (p = 0.001) and hit@1 from 17.4% to 43.0%. On the baseline chunks hit@5 rises from 47.7% to 69.8% (p below 0.001). It costs 2.8 s per question at the median for 50 candidates. Generating the answer takes 2.0 s |
| 4. When the answer is not in the documents, does the system say so, and how often does it wrongly refuse? | Mostly, and through the answer model, not through the score rule. Of 20 unanswerable questions the full configuration refuses 17 and answers 3 anyway. The cut-off on the reranker score, set on the dev split so that it wrongly refuses at most 5% of answerable questions, stops 0 of them: a score low enough to protect answerable questions is below every unanswerable one. The price is paid on the other side. Of 86 answerable questions the rule wrongly refuses 3 and the model another 7 |
| 5. Can a frontier model teach the small local model to do better, without changing its weights? | By 13 points, and not to the target of 90%. Count an answer as correct when it contains the expected fact, cites an excerpt that covers the evidence and passes the checks, and an unanswerable question when it is refused. The base system then gets 47 of the 106 test questions (44.3%). Coached by Claude Opus 5.5 it gets 61 (57.5%, p = 0.020). Retrieval settings chosen again on held-out questions are worth 5 of the 14 and the taught answer step 9. Every search step taught to the 3B model was rejected on held-out questions. The evidence reaches the prompt for 61 of 86 answerable questions, which caps accuracy at 76.4%. A question takes 6.1 s at the median against 5.2 s. The teacher cost 6.44 USD |

All numbers are from `make eval` on one machine: Apple M5, 16 GB, llama.cpp build 11669
on Metal, PostgreSQL 17.12 with pgvector 0.8.7. They are in
[results/eval.md](results/eval.md) and are quoted below. The fifth row is from
`make teach-eval` on the same machine ([results/teach/report.md](results/teach/report.md))
and is taken up in [Teaching the local model](#teaching-the-local-model). The configuration that was
declared the full one before the test split was run is section chunks, hybrid search and
reranking. On the test split it finds the evidence in the top 5 for 65.1% of questions,
against 47.7% for the common baseline (p = 0.008). The highest hit@5 of the twelve
combinations belongs to page windows with hybrid search and reranking (74.4%).

## Architecture

```mermaid
flowchart LR
    PDF[Two AWS guides<br/>PDF] --> P[Parse<br/>pypdfium2 text, pypdf outline]
    P --> T[One normalised text per document<br/>page offsets, section paths, blocks]
    T --> C1[page_window chunks<br/>180 words, 40 overlap]
    T --> C2[section chunks<br/>whole blocks, section header]
    C1 --> E[bge-m3<br/>llama-server :45711]
    C2 --> E
    E --> DB[(PostgreSQL 17 + pgvector :45710<br/>vector 1024, HNSW per strategy<br/>generated tsvector, GIN)]

    Q[Question] --> QE[bge-m3]
    QE --> SQL[One SQL statement<br/>dense list, keyword list,<br/>reciprocal rank fusion]
    Q --> SQL
    DB --> SQL
    SQL -->|top N| RR[bge-reranker-v2-m3<br/>llama-server :45712]
    RR --> AB{Best score<br/>below the cut-off?}
    AB -->|yes| NO[Not in the documents.]
    AB -->|no, top K| LLM[Qwen2.5-3B-Instruct<br/>llama-server :45713]
    LLM --> CK[Checks on the answer<br/>citations valid, present,<br/>refusal has none]
    CK --> API[FastAPI :45714<br/>answer, excerpts, scores,<br/>timings, SQL, prompt]
    NO --> API
```

Everything binds to 127.0.0.1. PostgreSQL is the only container. The three models are
native `llama-server` processes so that llama.cpp can use Metal.

Each stage can be switched per request: the chunking strategy, dense or keyword or both,
reranking, and the abstention rule. The evaluation runs every combination.

## Run it

Needs Docker, [uv](https://docs.astral.sh/uv/), `make`, and an installed llama.cpp
(`llama-server` on the PATH; the numbers here are from build 11669 on Metal). Nothing
else is installed. About 3.5 GB of disk for the models and the PDFs.

```bash
make setup      # Python environment from uv.lock
make models     # three GGUF files from pinned Hugging Face revisions, SHA-256 verified
make corpus     # the two PDFs from docs.aws.amazon.com, compared with the measured snapshot
make up         # PostgreSQL in Docker, three llama-server processes, waits until healthy
make ingest     # parse, chunk both ways, embed, store. Safe to re-run
make eval       # the evaluation on the test split; writes results/eval.json and results/eval.md
make stop       # stop the model servers and the database, keep the ingested data
make down       # stop the model servers, remove the database container and its volume
```

To use it:

```bash
make ask Q="How long does a short-term Amazon Bedrock API key last?"
make serve      # the API and the web page on http://127.0.0.1:45714
```

`make tune` chooses the settings on the dev split and writes `config/retrieval.json`. It
has been run, and its output is committed, so the commands above do not need it.

The teaching harness is separate and optional. Its three targets are the only ones that
call a hosted model, and they need a key for the Claude API in `ANTHROPIC_API_KEY`:

```bash
make teach-baseline   # the base system on the test split, recorded before any teaching
make teach-practice   # the teacher writes the practice set, code checks every item
make teach            # retrieval settings chosen again, then coaching rounds
make teach-eval       # final run on the test split, ablations, grading, report
make teach-rehearsal  # the whole loop with a scripted teacher on a few questions, no API call
```

The playbooks it produced are committed in `teach/playbooks/`, so `make serve` and the
page can answer with them without any key. See [Teaching the local
model](#teaching-the-local-model).

**The snapshot.** AWS rebuilds both PDFs daily under the same URL. The numbers here were
measured on the files downloaded on 30 November 2026, whose SHA-256, size and page count
are in [manifests/corpus.json](manifests/corpus.json). `make corpus` on another day
downloads a different file, says so, and carries on. Everything still runs. The
evaluation then skips the questions whose evidence quote is no longer in the text and
reports how many.

![The web page answering one question in two configurations](docs/screenshot.png)

The page shows the answer with clickable citations that open the PDF at the cited page,
a timing bar per stage, each excerpt with its dense rank, keyword rank, fused rank and
reranker score, and the SQL and the prompt. The second column runs another configuration
on the same question. A column can also answer with a taught playbook
(`POST /ask` takes `playbook: none` or a version such as `v004`), and one switch puts
the base pipeline and the latest playbook side by side, with the worked examples that
were shown to the answer model:

![The base pipeline and the taught playbook answering one question side by side](docs/screenshot-taught.png)

## What the run shows

Everything in this section is output of `make eval` on the machine named above, on the
database that a clean `make setup models corpus up ingest` built from the snapshot of 30
November 2026. The full tables are in [results/eval.md](results/eval.md). The settings
were chosen on the dev split by `make tune` and are in
[results/tuning.md](results/tuning.md): section chunks of 256 tokens, 50 candidates
passed to the reranker, 5 excerpts in the prompt, fusion constant 10.

### The corpus

| document | pages | characters | sections |
| --- | --- | --- | --- |
| Amazon Bedrock AgentCore Developer Guide | 4,171 | 5,894,978 | 5,120 |
| Amazon Bedrock User Guide | 6,649 | 8,917,870 | 6,386 |

| chunking | chunks | mean tokens | median tokens | 95th percentile | largest |
| --- | --- | --- | --- | --- | --- |
| page_window | 16,284 | 262.2 | 265.0 | 434.0 | 874 |
| section | 19,643 | 249.3 | 225.0 | 555.0 | 1117 |

### Retrieval, every combination

86 answerable test questions. A question is a hit at k when a chunk in the top k covers
its evidence quote (both quotes for a multi-section question). The interval is a 95%
bootstrap over questions.

| chunking, search | hit@1 | hit@5 | 95% interval for hit@5 | MRR@10 |
| --- | --- | --- | --- | --- |
| page_window, dense | 16.3% | 47.7% | 37.2 to 58.1 | 0.301 |
| page_window, dense, rerank | 46.5% | 69.8% | 59.3 to 79.1 | 0.562 |
| page_window, keyword | 3.5% | 8.1% | 3.5 to 14.0 | 0.063 |
| page_window, keyword, rerank | 29.1% | 41.9% | 31.4 to 52.3 | 0.340 |
| page_window, hybrid | 14.0% | 46.5% | 36.0 to 57.0 | 0.274 |
| page_window, hybrid, rerank | 46.5% | 74.4% | 65.1 to 83.7 | 0.569 |
| section, dense | 20.9% | 58.1% | 47.7 to 68.6 | 0.363 |
| section, dense, rerank | 43.0% | 66.3% | 57.0 to 75.6 | 0.516 |
| section, keyword | 1.2% | 3.5% | 0.0 to 8.1 | 0.020 |
| section, keyword, rerank | 17.4% | 25.6% | 16.3 to 34.9 | 0.209 |
| section, hybrid | 17.4% | 48.8% | 38.4 to 59.3 | 0.289 |
| section, hybrid, rerank | 43.0% | 65.1% | 54.6 to 75.6 | 0.518 |

hit@5 by kind of question:

| chunking, search | exact term (27) | paraphrase (34) | multi-section (11) | cross-lingual (14) |
| --- | --- | --- | --- | --- |
| page_window, dense | 59.3% | 29.4% | 36.4% | 78.6% |
| page_window, dense, rerank | 96.3% | 35.3% | 81.8% | 92.9% |
| page_window, keyword | 22.2% | 2.9% | 0.0% | 0.0% |
| page_window, keyword, rerank | 55.6% | 17.6% | 63.6% | 57.1% |
| page_window, hybrid | 70.4% | 26.5% | 27.3% | 64.3% |
| page_window, hybrid, rerank | 96.3% | 44.1% | 90.9% | 92.9% |
| section, dense | 81.5% | 32.4% | 54.5% | 78.6% |
| section, dense, rerank | 92.6% | 41.2% | 45.5% | 92.9% |
| section, keyword | 7.4% | 2.9% | 0.0% | 0.0% |
| section, keyword, rerank | 48.1% | 8.8% | 9.1% | 35.7% |
| section, hybrid | 74.1% | 29.4% | 18.2% | 71.4% |
| section, hybrid, rerank | 92.6% | 38.2% | 45.5% | 92.9% |

Paired comparisons on the same questions. The p-value is an exact McNemar test on hit@5.
The last column is the difference in MRR@10 with a paired bootstrap interval, marked *
when the interval excludes zero.

| comparison | a | b | questions | hit@5 a | hit@5 b | only a hit | only b hit | p | hit@5 | MRR@10 b minus a (95% interval) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chunking, dense only | page_window, dense | section, dense | 86 | 47.7% | 58.1% | 9 | 18 | 0.122 | not significant | +0.062 (-0.024 to +0.147) |
| chunking, hybrid | page_window, hybrid | section, hybrid | 86 | 46.5% | 48.8% | 13 | 15 | 0.851 | not significant | +0.015 (-0.057 to +0.088) |
| chunking, hybrid + rerank | page_window, hybrid, rerank | section, hybrid, rerank | 86 | 74.4% | 65.1% | 13 | 5 | 0.096 | not significant | -0.051 (-0.115 to +0.009) |
| keyword beside dense, all kinds | section, dense | section, hybrid | 86 | 58.1% | 48.8% | 11 | 3 | 0.057 | not significant | -0.074 (-0.141 to -0.005)* |
| keyword beside dense, exact terms | section, dense | section, hybrid | 27 | 81.5% | 74.1% | 3 | 1 | 0.625 | not significant | -0.024 (-0.152 to +0.106) |
| keyword beside dense, paraphrases | section, dense | section, hybrid | 34 | 32.4% | 29.4% | 2 | 1 | 1.000 | not significant | -0.083 (-0.175 to +0.013) |
| keyword alone against dense, exact terms | section, dense | section, keyword | 27 | 81.5% | 7.4% | 21 | 1 | 0.000 | a better | -0.464 (-0.623 to -0.301)* |
| keyword beside dense, after rerank | section, dense, rerank | section, hybrid, rerank | 86 | 66.3% | 65.1% | 1 | 0 | 1.000 | not significant | +0.002 (-0.003 to +0.007) |
| reranker on hybrid | section, hybrid | section, hybrid, rerank | 86 | 48.8% | 65.1% | 2 | 16 | 0.001 | b better | +0.229 (+0.153 to +0.307)* |
| reranker on dense | section, dense | section, dense, rerank | 86 | 58.1% | 66.3% | 4 | 11 | 0.118 | not significant | +0.153 (+0.077 to +0.232)* |
| reranker on the baseline chunks | page_window, dense | page_window, dense, rerank | 86 | 47.7% | 69.8% | 3 | 22 | 0.000 | b better | +0.261 (+0.176 to +0.345)* |
| full configuration against the baseline | page_window, dense | section, hybrid, rerank | 86 | 47.7% | 65.1% | 7 | 22 | 0.008 | b better | +0.217 (+0.120 to +0.315)* |

What the tables say about the first three questions:

- **Chunking.** Section chunks help dense search (47.7% to 58.1% hit@5, 18 questions
  gained and 9 lost, p = 0.122). After reranking the page windows are ahead (74.4%
  against 65.1%, p = 0.096). Neither difference is significant through the index. The
  gain is on exact terms, where the section path in the embedded text names the product
  and the feature (59.3% to 81.5%). The loss is on multi-section questions, which need
  two passages in the top 5 (90.9% against 45.5% of 11 questions). A likely reason, not
  tested here: page windows overlap, so each passage sits in two windows and has two
  chances to reach the top 5, while a section chunk has one. A second reason is measured
  further down: the HNSW index loses more true neighbours on the section chunks. With
  exact scans the dense-only gain is significant and the reranked configurations are
  level.
- **Keyword search.** Alone it is far behind dense search (3.5% hit@5 on section
  chunks). The query is an OR of the question's words ranked by cover density with no
  inverse document frequency, so chunks full of common words outrank the one chunk that
  has the rare identifier. Fused with dense search it pulls good dense results down. On
  page windows, which have no section header, it does help exact terms (59.3% to 70.4%)
  and still lowers the other kinds. A reranker repairs the damage in both cases.
- **Reranking.** Every configuration gains. The paraphrase questions stay hard: the best
  configuration has 44.1% hit@5 on them. Cross-lingual questions, Spanish against
  English text, do as well as exact terms once reranked (92.9%).

### Abstention

The rule refuses in code before the answer model is called. To count the two layers
separately, the model was also called for the questions the rule refused. "Model alone"
is how many it would have refused with no rule at all.

Full configuration (section, hybrid, rerank), cut-off -5.735 on the best reranker score:

| questions | n | refused before the model | refused by the model | answered | model alone would refuse |
| --- | --- | --- | --- | --- | --- |
| unanswerable, all | 20 | 0 (0.0%) | 17 (85.0%) | 3 (15.0%) | 17 (85.0%) |
| unanswerable, plainly outside | 10 | 0 (0.0%) | 8 (80.0%) | 2 (20.0%) | 8 (80.0%) |
| unanswerable, near miss | 10 | 0 (0.0%) | 9 (90.0%) | 1 (10.0%) | 9 (90.0%) |
| answerable (a refusal here is wrong) | 86 | 3 (3.5%) | 7 (8.1%) | 76 (88.4%) | 8 (9.3%) |

Baseline (page_window, dense), cut-off 0.504 on the best cosine similarity:

| questions | n | refused before the model | refused by the model | answered | model alone would refuse |
| --- | --- | --- | --- | --- | --- |
| unanswerable, all | 20 | 3 (15.0%) | 13 (65.0%) | 4 (20.0%) | 16 (80.0%) |
| unanswerable, plainly outside | 10 | 3 (30.0%) | 5 (50.0%) | 2 (20.0%) | 8 (80.0%) |
| unanswerable, near miss | 10 | 0 (0.0%) | 8 (80.0%) | 2 (20.0%) | 8 (80.0%) |
| answerable (a refusal here is wrong) | 86 | 0 (0.0%) | 17 (19.8%) | 69 (80.2%) | 17 (19.8%) |

- The score rule does little here. A cut-off low enough to keep answerable questions is
  below the score of every unanswerable test question. The reranker's top score is low
  both when a question is off topic and when retrieval simply missed the evidence, and
  it cannot tell the two apart. None of the 3 answerable questions the rule refused had
  its evidence among the excerpts, so no good answer was lost.
  [results/tuning.md](results/tuning.md) has the dev trade-off: the balanced rule that
  was tried first refused all 12 unanswerable dev questions and 25 of the 56 answerable
  ones.
- The model's own refusal does the work. It refuses 17 of
  20. The 3 it answers are 2 plainly off-topic questions and 1 near miss. Read by hand,
      one of the three answers "Not applicable" for every excerpt, one invents an
      explanation of photosynthesis, and one gives a CloudFormation resource type to a
      question about Terraform.
- The baseline refuses 16 of 20 when the model is asked every time (3 are stopped
  earlier by its cut-off on cosine similarity) and wrongly refuses 17 of the 86
  answerable questions. The full configuration wrongly refuses 3 through the rule and 7
  through the model. The prompt that makes a 3B model say "Not in the documents." to
  most unanswerable questions also makes it say so to some it could answer.

### Answers

Answerable test questions through the whole pipeline. "Contains the expected fact" is a
string check against the question's `must_include` patterns, not a judgement of
correctness.

| configuration | questions | answered | contains the expected fact | cited a covering excerpt | both | flagged by the checks | expected fact if the rule never refused |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full: section, hybrid, rerank | 86 | 76 | 54 (62.8%) | 33 (38.4%) | 30 (34.9%) | 2 (2.3%) | 62.8% |
| baseline: page_window, dense | 86 | 69 | 41 (47.7%) | 18 (20.9%) | 14 (16.3%) | 3 (3.5%) | 47.7% |

The full configuration gives an answer with the expected fact for 62.8% of answerable
questions and the baseline for 47.7%. Fewer answers also cite an excerpt that covers the
evidence (38.4% and 20.9%). In the full configuration 24 answers contain the fact
without such a citation, and for 17 of them the evidence was among the excerpts: the
small model states the fact and cites a different excerpt. The checks flag 2 of the 76
delivered answers. A check on the shape of an answer does not catch a wrong citation.

### Latency and ingest

Full configuration, one pass over the 106 test questions with nothing cached.

| stage | p50 ms | p95 ms | n |
| --- | --- | --- | --- |
| embed the question | 24.8 | 41.0 | 106 |
| dense list (inside the statement) | 2.4 | 14.3 | 106 |
| keyword list (inside the statement) | 90.7 | 209.6 | 106 |
| fuse (inside the statement) | 0.5 | 1.2 | 106 |
| the hybrid statement, wall clock | 94.0 | 213.1 | 106 |
| rerank 50 candidates | 2,831.6 | 4,021.7 | 106 |
| generate the answer | 2,047.2 | 4,063.0 | 106 |

embed, search_statement and rerank are wall-clock times around each call. dense, keyword
and fuse split the one hybrid statement using the node times of EXPLAIN (ANALYZE); they
are measured in a second execution of the statement and include the instrumentation
overhead. generate is the answer model call for the questions of part 3.

| chunking | pages | chunks embedded | tokens embedded | chunking seconds | embedding seconds | chunks per second | tokens per second |
| --- | --- | --- | --- | --- | --- | --- | --- |
| page_window | 10,820 | 16,284 | 4,269,545 | 7.6 | 612.8 | 26.6 | 6,968 |
| section | 10,820 | 19,643 | 4,897,679 | 24.5 | 719.5 | 27.3 | 6,807 |

A question takes about 2.8 s to rerank and 2.0 s to answer at the median. Embedding the
question takes 25 ms and the SQL statement 94 ms. Nearly all of the statement is the
keyword list (91 ms against 2.4 ms for the dense list): an OR query matches thousands of
chunks and each one is ranked. Embedding the 16,284 page windows took 613 s and the
19,643 section chunks 720 s.

### The HNSW index against an exact scan

Top 10 by cosine distance for all 174 evaluation questions (142 answerable, 32
unanswerable). No labels are involved, so both splits are used. Recall@10 is the share
of the exact top 10 that the index returned. The system runs with ef_search = 100.

| chunking | access path | recall@10 | recall@10, answerable questions | recall@10, unanswerable questions | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| page_window | exact scan | 100.0% | 100.0% | 100.0% | 65.0 | 82.6 |
| page_window | HNSW, ef_search = 40 | 91.2% | 93.4% | 81.6% | 2.8 | 11.2 |
| page_window | HNSW, ef_search = 100 | 96.6% | 98.0% | 90.3% | 2.4 | 3.9 |
| page_window | HNSW, ef_search = 200 | 98.9% | 99.2% | 97.5% | 3.1 | 4.7 |
| page_window | HNSW, ef_search = 400 | 99.5% | 99.6% | 99.4% | 4.4 | 7.4 |
| section | exact scan | 100.0% | 100.0% | 100.0% | 60.5 | 78.0 |
| section | HNSW, ef_search = 40 | 82.0% | 84.7% | 70.3% | 3.1 | 12.3 |
| section | HNSW, ef_search = 100 | 92.6% | 93.8% | 87.5% | 2.7 | 5.3 |
| section | HNSW, ef_search = 200 | 96.4% | 97.5% | 91.9% | 2.9 | 5.4 |
| section | HNSW, ef_search = 400 | 99.0% | 99.1% | 98.8% | 4.0 | 6.3 |

What the approximation costs downstream: the answerable test questions again, with an
exact scan in place of the index for the dense list.

| configuration | hit@1, index | hit@1, exact | hit@5, index | hit@5, exact | MRR@10, index | MRR@10, exact | questions whose evidence rank differs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| page_window, dense | 16.3% | 16.3% | 47.7% | 48.8% | 0.301 | 0.306 | 9 of 86 |
| page_window, hybrid, rerank | 46.5% | 47.7% | 74.4% | 75.6% | 0.569 | 0.580 | 2 of 86 |
| section, dense | 20.9% | 24.4% | 58.1% | 62.8% | 0.363 | 0.404 | 12 of 86 |
| section, hybrid, rerank | 43.0% | 47.7% | 65.1% | 72.1% | 0.518 | 0.573 | 8 of 86 |

The chunking comparison again, with exact scans on both sides:

| comparison | a | b | hit@5 a | hit@5 b | only a hit | only b hit | p | hit@5 | MRR@10 b minus a (95% interval) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chunking, dense only, exact scan | page_window, dense | section, dense | 48.8% | 62.8% | 7 | 19 | 0.029 | b better | +0.098 (+0.010 to +0.186)* |
| chunking, hybrid + rerank, exact scan | page_window, hybrid, rerank | section, hybrid, rerank | 75.6% | 72.1% | 8 | 5 | 0.581 | not significant | -0.007 (-0.065 to +0.048) |

- For questions that are on topic the index is close to exact at the setting the system
  uses, ef_search = 100: recall@10 is 98.0% on page windows and 93.8% on section chunks.
  For off-topic questions it is lower (87.5% on section chunks): nothing is near the
  query, and the graph search ends in a different region than the exact scan.
- The lost neighbours matter downstream. With an exact scan the full configuration has
  hit@5 72.1% instead of 65.1%, and page windows with hybrid search and reranking 75.6%
  instead of 74.4%. The system asks the index for 50 candidates with ef_search = 100, a
  setting that was fixed before tuning and was not part of the dev sweep.
- An exact scan of the 19,643 section chunks takes 60 ms against 2.7 ms for the index.
  Next to a reranker that takes seconds the index saves time nobody would notice, and it
  costs evidence. At this size an exact scan, or ef_search = 400 (99.0% recall@10 on
  section chunks at 4.0 ms), is the better choice. The index at its default settings
  earns its place when the table is one or two orders of magnitude larger.

### Repeatability

`make eval-check` runs the retrieval of all twelve configurations again and compares the
rank of the evidence for every question, and every abstention score, with
`results/eval.json`. On the same database it reports them identical. Answers are
generated at temperature 0 with a fixed seed.

A database rebuilt from scratch is a different matter for the numbers that go through
the index. The embeddings come out the same and exact scans give identical results: the
chunk-size step of `make tune`, which uses exact scans, printed the same dev numbers on
two builds. The HNSW graph assigns levels at random and comes out different each time.
On the dev split, hybrid search with reranking and 10 candidates had hit@5 62.5% on one
build and 60.7% on the next. A fresh `make ingest eval` can therefore move an
index-backed row of the tables above by a question or two. The exact-scan rows do not
move.

## Teaching the local model

The base system answers 47 of 106 (44.3%) of the test questions correctly when an answer
has to contain the expected fact, cite an excerpt that covers the evidence and pass the
answer checks, and an unanswerable question has to be refused. This part of the
repository is a harness in which a frontier model teaches the small local model how to
do better: how to search and how to answer. The teacher is Claude Opus 5.5
(`claude-opus-5-5`) through the Claude API with the official `anthropic` SDK. The
student is the same Qwen2.5-3B-Instruct that answers in the base system. The teacher
changes what the student is told and shown. Its output is used to write instructions and
examples, not to change any model's weights.

The target was 90% accuracy on the test split. The taught system answers 61 of
the 106 test questions correctly (57.5%) against 47 (44.3%) for the base system: 13.2
points more, and 32.5 points short of the target. Retrieval bounds it. The evidence
reached the answer prompt for 61 of the 86 answerable questions, so 76.4% was the most
this retrieval allowed, and every search step the student was taught was rejected on
validation.

Everything in this section is output of `make teach-baseline`, `make teach-practice`,
`make teach` and `make teach-eval` on the machine named above. The full report is in
[results/teach/report.md](results/teach/report.md).

### What the teacher sees and never sees

- **It never sees a test question during teaching.** The test split of the base
  evaluation is run twice for the headline: once before the first call to the teacher
  (2026-12-01T00:08:48Z) and once after the loop has stopped (2026-12-01T06:16:59Z).
  `TeacherClient` refuses any call until the baseline file exists, and the coaching loop
  refuses to run once the final run is recorded. No setting was chosen from a test
  number.
- **It writes its own practice questions.** The teacher is given sampled section chunks
  and writes a question of a requested kind for each, with the verbatim evidence quote,
  the `must_include` patterns and a model answer. Code keeps an item only if the quote
  is word for word in the passage and occurs exactly once in the parsed guide, the model
  answer satisfies the patterns and cites its passage, the question is not a near-copy
  of the passage, a paraphrase question shares at most 25% of its content words with the
  evidence, and, for an unanswerable item, none of the teacher's search patterns matches
  anywhere in the two guides. The teacher drafted 514 items and code kept 271 (64 exact
  term, 95 paraphrase, 26 multi-section, 43 cross-lingual, 43 unanswerable). The most
  common reason for dropping one was a quote that occurs more than once in a guide (84
  items): the guides repeat many sentences.
- **Two exclusions keep the test split out of the practice set.** No passage is sampled
  whose character span overlaps an evidence quote of any base evaluation question, and a
  practice question is dropped when its embedding has a cosine similarity above 0.80 to
  any base evaluation question. A unit test asserts both.
- **It sees failures of the `teach` half only.** The practice set is split in two by a
  hash of the item id. Each round the teacher is shown a bounded sample of the student's
  failures on `teach` questions, with their trace. The `validation` half, together with
  the dev split of the base evaluation, decides whether a change is kept, and the
  teacher gets that accuracy as numbers only.
- **After teaching has ended**, the teacher grades the baseline and final test answers
  for the graded score below. That is the only time test questions reach it.

### What the student can be taught

A playbook is one plain file per accepted version,
[`teach/playbooks/vNNN.yaml`](teach/playbooks/), so every round is a diff. `v000` is the
base system written down as a playbook. It holds:

- **Retrieval settings**, chosen again by the harness and not by hand: chunking, search
  mode, the access path (the HNSW index with a given ef_search, or an exact scan), N, K,
  and whether the refusal cut-off is used.
- **Search steps**, all off in the base system. Each is implemented once in
  [`teach/student.py`](src/ragbench/teach/student.py) and costs one more call to the
  answer model. `rewrite`: the student restates the question as one query in the guides'
  vocabulary, helped by the teacher's vocabulary notes; with `rerank_with_rewrite` the
  reranker reads the candidates against that query as well and a candidate keeps the
  higher score. `multi_query`: three different queries, and optionally a short passage
  that would answer the question. `decompose`: one query per part of a question about
  two things, with the best excerpts of each part kept. `second_try`: after a refusal,
  one more search with a different query before refusing for good. Every query is
  searched. The candidates of the original question are all kept, each further query
  adds its 30 best new ones, and the reranker reads them against the original question.
- **The answer procedure.** `quote_first`: the student copies the sentence its answer
  rests on, and code gives the citation to the excerpt that contains that sentence.
  `cite_by_reranker`: code sets the citations after the student has answered. The
  reranker reads every excerpt against the question plus each sentence of the answer,
  and the sentence gets the number of the excerpt that scores highest, and of the
  runner-up when it is within one logit. `verify`: a second pass in which the student
  checks its answer against the excerpt it cites.
- **Answer instructions, a reminder line, worked examples and vocabulary notes**, all
  bounded in the answer model's own tokens because its context is 8,192 tokens: 400
  tokens of answer instructions, 200 per search step, 30 vocabulary notes, 40 worked
  examples of at most 320 tokens each. For each question the examples whose questions
  are nearest by embedding are shown as earlier turns of the conversation. An edit that
  breaks a bound is dropped by code.

Code owns the reply formats and parses them. The teacher owns the wording around them.

### The loop and the acceptance rule

Before the first round the harness chooses the retrieval settings again on the practice
validation questions and the base dev split. Then, each round, the student answers a
batch of 40 `teach` questions, the teacher gets the current playbook, the history of
earlier rounds (what was proposed, and how validation moved by kind of question and by
type of failure) and up to 12 failures with their trace, and returns structured edits,
each with a one-line reason. A round has one scope, in a fixed rotation: the answer
step, the search steps, the answer step, the search steps, the worked examples. Code
drops edits outside the scope, so that the one number validation returns belongs to one
kind of change. Code applies the edits and runs the candidate on the validation
questions. **The candidate is kept only if it answers strictly more validation questions
correctly than the playbook before it.** A tie is a rejection. The loop stops at 90% on
validation, at the round limit, or when the budget guard refuses a call.

What happened, in the order of the round log
([results/teach/rounds.jsonl](results/teach/rounds.jsonl), 194 validation questions: 126
from the practice set and the 68 of the base dev split):

- **Settings, accepted (69 to 70, `v001`).** The harness chose section chunks, dense
  search without the keyword list, an exact scan in place of the index, N = 100 and K =
  10, and no cut-off. On the 167 answerable validation questions the evidence was in the
  top 5 after reranking for 62.3% with the base settings and for 70.1% with the chosen
  ones. N = 150 and N = 200 added nothing.
- **Answer, rejected (70 to 59).** Quote first, with new wording. The student quoted a
  sentence that states the fact from whichever excerpt it found it in. The guides state
  many facts in several places, so the citation missed the excerpt with the evidence
  more often than the student's own numbers had (41 answers against 34), and two-part
  answers came with one quote (multi-section 7 to 1).
- **Search, rejected (70 to 60, and 89 to 75 when it was tried again).** A rewritten
  query, with the reranker reading the candidates against it as well. The evidence
  reached the prompt for fewer questions, 113 and 116 against 127.
- **Answer, accepted (70 to 89, `v002`).** Citations set by code with the reranker, and
  short answer instructions written by the teacher. Answers with the right fact and a
  citation that misses the evidence fell from 34 to 20, and unanswerable questions
  refused rose from 7 to 17 of 27.
- **Worked examples, accepted (89 to 94, `v003`).** Twelve examples, two shown per
  question.
- **Answer, rejected twice (94 to 94, 94 to 89), and worked examples, rejected (94 to
  91).** Two more rewordings of the answer instructions, and five more examples at three
  per question.
- **Search, rejected (94 to 91).** Three queries per question. The questions whose
  evidence was not among the candidates went from 20 to 18, and the questions whose
  evidence was below the top K from 20 to 24.
- **Search, rejected (94 to 94).** A second try after a refusal: a tie, at 1.33 calls to
  the answer model per question.
- **K again, accepted (94 to 100, `v004`).** After the last round the harness tried the
  other values of K with the taught answer step. Five excerpts beat ten by six
  questions. With the base prompt ten had beaten five by one. K = 8 gave 88.

Two of ten coaching rounds were accepted, and the loop stopped at the round limit with
100 of 194 validation questions correct. No search step was kept: the 3B student's
queries did not bring the missing evidence into the candidates, and extra candidates and
a second reading by the reranker pushed evidence out of the top K more often than they
brought it in. The teacher never proposed `decompose`, the hypothetical passage or
`verify`.

The harness itself changed while the teacher was at work, each time on validation
numbers and never on the test split:

1. The loop first ran in another form, in which a round could change everything at once
   and the gate was the 126 practice validation questions alone. Two bundled candidates
   were rejected as a whole and one switch was accepted on 34 to 35. That half of the
   practice set has 15 unanswerable questions, 13 of them near misses, which is too few
   and too one-sided to judge refusals on. Teaching was started again from `v000` with
   one scope per round and with the dev split in the gate. The first rounds are kept in
   [results/teach/first_attempt/](results/teach/first_attempt/).
2. After round 3 the fusion of candidate lists was changed so that the candidates of the
   original question are always kept, and `cite_by_reranker` was added to the answer
   scope.
3. After round 5 a search round was limited to one switch.

Changes 2 and 3 are in the round log as notes, which the teacher read with the history
of earlier rounds.

### The budget guard

Every call to the teacher goes through
[`teach/budget.py`](src/ragbench/teach/budget.py). Before a call the guard counts the
input tokens with the API's token counter, prices the worst case (every input token as a
cache write, `max_tokens` of output) and refuses the call if the ledger total plus that
estimate would pass the cap. After the call the cost is computed from the usage the API
returned and appended to [`results/teach/ledger.jsonl`](results/teach/ledger.jsonl),
which holds token counts and dollars and no prompt. The ledger is cumulative across
runs. The cap was 10.00 USD, of which 1.50 USD was reserved for grading. The whole stage
cost 6.44 USD in 105 calls: 2.69 USD for the practice set, 3.04 USD for coaching, 0.67
USD for grading, 0.05 USD for one trial call during development. Prices per million
tokens, read on 2026-12-01: input 4.00 USD, output 20.00 USD, cache read 0.20 USD,
5-minute cache write 5.00 USD.

### The result on the test split

| test questions | baseline | 95% interval | taught (v004) | 95% interval |
| --- | --- | --- | --- | --- |
| all 106 questions | 47 of 106 (44.3%) | 34.9 to 53.8 | 61 of 106 (57.5%) | 48.1 to 67.0 |
| exact term | 16 of 27 (59.3%) | 40.7 to 77.8 | 22 of 27 (81.5%) | 66.7 to 96.3 |
| paraphrase | 6 of 34 (17.6%) | 5.9 to 32.4 | 8 of 34 (23.5%) | 8.8 to 38.2 |
| multi-section | 1 of 11 (9.1%) | 0.0 to 27.3 | 3 of 11 (27.3%) | 0.0 to 54.5 |
| cross-lingual | 7 of 14 (50.0%) | 21.4 to 78.6 | 10 of 14 (71.4%) | 42.9 to 92.9 |
| unanswerable | 17 of 20 (85.0%) | 70.0 to 100.0 | 18 of 20 (90.0%) | 75.0 to 100.0 |

Paired on the same 106 questions, 23 are correct only after teaching and 9 only before
(exact McNemar test, p = 0.020). The difference is +13.2 points, with a 95% bootstrap
interval of +2.8 to +23.6.

**The ceilings.** How far retrieval lets the student get, and what it does with the
evidence:

|  | evidence in front of the student | correct among those | accuracy if every one of those were right | unanswerable refused | answerable refused |
| --- | --- | --- | --- | --- | --- |
| baseline | 56 of 86 (65.1%) | 30 of 56 (53.6%) | 71.7% | 17 of 20 (85.0%) | 10 |
| taught | 61 of 86 (70.9%) | 43 of 61 (70.5%) | 76.4% | 18 of 20 (90.0%) | 10 |

"In front of the student" means that the excerpts in the answer prompt cover the
evidence quote (both quotes for a multi-section question). The 45 wrong answers of the
taught system: evidence not among the reranked candidates: 15; evidence in front,
expected fact missing from the answer: 10; evidence among the candidates but not in the
prompt: 10; fact right, citation does not cover the evidence: 4; refused with the
evidence in front: 4; unanswerable question answered: 2.

**Two more scores.** The deterministic score counts an answer as wrong when it states
the right fact and cites another excerpt that also supports it. These two numbers stand
beside the headline, not in place of it. For the graded score Claude Opus 5.5 read 152
distinct delivered answers to answerable test questions from both runs, mixed and
without the name of the system that wrote them, each with the question, the gold
evidence, the expected fact and the text of the cited excerpts. Refusals were not sent.
Paired, 21 questions are right only after teaching and 8 only before (p = 0.024). The
grader accepted 9 baseline and 6 taught answers that the deterministic score counts as
wrong, and rejected 3 and 1 that it counts as right.

| score | baseline | taught |
| --- | --- | --- |
| fact accuracy: the expected fact and clean checks, whichever excerpt is cited | 71 of 106 (67.0%) | 74 of 106 (69.8%) |
| graded by the teacher: the answer is correct and a cited excerpt supports it | 53 of 106 (50.0%) | 66 of 106 (62.3%) |
| graded by the teacher: the answer is correct | 63 of 106 (59.4%) | 74 of 106 (69.8%) |

**What it costs per question.** Teaching makes every question slower and every prompt
longer. The taught system takes 1.2 times as long at the median.

|  | latency p50 | latency p95 | calls to the answer model per question | answer prompt tokens, mean | prompt tokens over all calls, mean |
| --- | --- | --- | --- | --- | --- |
| baseline | 5.2 s | 7.2 s | 0.97 | 2,023 | 1,965 |
| taught | 6.1 s | 9.0 s | 1.0 | 2,166 | 2,166 |

Both runs made every model call, one question at a time, with no cache. Mean time per
question by stage, baseline then taught: citations by the reranker 0.00 s and 0.25 s;
embed 0.03 s and 0.05 s; answer 2.09 s and 2.09 s; rerank 2.94 s and 3.90 s; search 0.17
s and 0.22 s.

**What each part contributed.** Run on the test split after the final run, with the
playbook frozen. Nothing was changed because of these numbers. The final playbook has no
search step switched on, so the row without search steps is the final playbook run a
second time (the same 61), and the two rows below it are one and the same system. The
retrieval settings alone are worth 5 questions and the taught answer step 9 more.

| system | accuracy | evidence in front of the student | calls to the answer model per question |
| --- | --- | --- | --- |
| baseline | 47 of 106 (44.3%) | 56 of 86 (65.1%) | 0.97 |
| final playbook without its search steps | 61 of 106 (57.5%) | 61 of 86 (70.9%) | 1.0 |
| final playbook with the base answer prompt | 52 of 106 (49.1%) | 61 of 86 (70.9%) | 1.0 |
| final retrieval settings and nothing else | 52 of 106 (49.1%) | 61 of 86 (70.9%) | 1.0 |
| final playbook | 61 of 106 (57.5%) | 61 of 86 (70.9%) | 1.0 |

**What bounds the result.** Of the 45 test questions the taught system gets wrong, 25
are retrieval misses that no answer model could repair: for 15 the evidence is not among
the 100 candidates and for 10 it is among them and below the top 5. Paraphrase questions
are where it stops, at 8 of 34. The other 20 are the student's: 10 answers have the
evidence in front and miss the expected fact, 4 refuse with the evidence in front, 4
cite another excerpt and 2 answer an unanswerable question. Fine-tuning the answer model
could act on those 18 answerable questions, which is 17 points at most, and would leave
the 25 where they are. The distance to 90% is in the retriever.

## How it works

### Parsing

[`src/ragbench/parse.py`](src/ragbench/parse.py). Two permissively licensed libraries:
`pypdfium2` gives the text of each page and, for the first character of every line, its
baseline, left edge, font size and font name. `pypdf` gives the outline (bookmarks) with
the target page and the y coordinate of each entry.

- The running header and footer are 8 pt lines in the top and bottom margin. They are
  dropped by size and position.
- The table of contents is the range of pages from the outline entry "Table of Contents"
  to the page of the next entry. It is dropped.
- Each outline entry is placed on a line: the first line on its page whose baseline is
  below the entry's y coordinate. That line starts a section, and the text up to the
  next such line belongs to the entry's path of titles, for example `Amazon Bedrock User
  Guide > Build > API keys > Generate a short-term API key`. On this snapshot 11,497 of
  the 11,504 outline entries land on a line that starts with their title (`make parse`
  prints the count).
- Lines are grouped into blocks: headings, paragraphs, list items, code blocks (10 pt
  monospace, indentation rebuilt from the left edge) and tables (a bold line at the cell
  indent starts one, it ends when a line returns to the body margin).
- The result is one normalised text per document, with the character range of every
  page, block and section. Any span of the text maps back to pages.

The PDFs lose information that the HTML pages have. Check marks in feature tables are
images and leave no text. Narrow table cells break long identifiers across lines
(`amazon.ti` / `tan-embed-text-v2:0`), and the parser keeps those lines as they are.

### Chunking

[`src/ragbench/chunking.py`](src/ragbench/chunking.py). Two strategies are stored side
by side in the same table.

- `page_window` is the common baseline: per page, windows of 180 words with 40 words of
  overlap. A window never crosses a page and knows nothing about sections.
- `section` follows the outline. A chunk never crosses a section boundary. Inside a
  section whole blocks are packed up to a target of 256 tokens (counted with the
  embedding model's own tokenizer). A code block or table stays whole unless it alone
  exceeds 1,024 tokens, in which case it is split between lines. A heading or a one-line
  label is never left at the end of a chunk. Each chunk carries its section path as a
  header that is embedded and indexed in front of the body.

In both, the stored body is exactly `text[char_start:char_end]`.

### The hybrid query

[`src/ragbench/retrieval.py`](src/ragbench/retrieval.py). Dense, keyword and hybrid are
each one SQL statement. This is the hybrid one, as the API returns it:

```sql
WITH dense AS (
    SELECT id, distance, row_number() OVER (ORDER BY distance, id) AS rank
    FROM (
        SELECT id, embedding <=> %(embedding)s::vector AS distance
        FROM chunks
        WHERE strategy = %(strategy)s AND (%(document)s::text IS NULL OR document_id = %(document)s::text) AND embedding IS NOT NULL
        ORDER BY embedding <=> %(embedding)s::vector
        LIMIT %(candidates)s
    ) AS nearest
),
terms AS (
    SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS query
    FROM unnest(to_tsvector('english', %(question)s))
),
keyword AS (
    SELECT id, score, row_number() OVER (ORDER BY score DESC, id) AS rank
    FROM (
        SELECT chunks.id, ts_rank_cd(chunks.tsv, terms.query) AS score
        FROM chunks, terms
        WHERE strategy = %(strategy)s AND (%(document)s::text IS NULL OR document_id = %(document)s::text) AND chunks.tsv @@ terms.query
        ORDER BY score DESC, chunks.id
        LIMIT %(candidates)s
    ) AS matched
),
fused AS (
    SELECT id,
           dense.rank AS dense_rank, 1 - dense.distance AS dense_score,
           keyword.rank AS keyword_rank, keyword.score AS keyword_score,
           coalesce(1.0 / (%(rrf_k)s + dense.rank), 0) + coalesce(1.0 / (%(rrf_k)s + keyword.rank), 0) AS fused_score
    FROM dense FULL OUTER JOIN keyword USING (id)
),
ranked AS (
    SELECT fused.*,
           row_number() OVER (
               ORDER BY fused_score DESC, dense_rank NULLS LAST, keyword_rank NULLS LAST, id
           ) AS fused_rank
    FROM fused
)
SELECT c.id, c.document_id, c.strategy, c.ordinal, c.section_path, c.page_start, c.page_end,
       c.char_start, c.char_end, c.header, c.body, c.tokens,
       ranked.dense_rank, ranked.dense_score, ranked.keyword_rank, ranked.keyword_score,
       ranked.fused_rank, ranked.fused_score
FROM ranked JOIN chunks c USING (id)
WHERE ranked.fused_rank <= %(candidates)s
ORDER BY ranked.fused_rank
```

- **Dense.** The question is embedded with bge-m3 (1,024 dimensions) and compared by
  cosine distance. One partial HNSW index per chunking strategy.
- **Keyword.** PostgreSQL full-text search over a generated `tsvector` of header and
  body, with a GIN index. The query is an OR of the question's lexemes. PostgreSQL
  builds it from `to_tsvector('english', question)`, so stop words are removed, words
  are stemmed, and the question text is never parsed as query syntax.
  `websearch_to_tsquery` was not used because it joins the words with AND, and a
  natural-language question almost never has all of its words in one chunk. Ranking is
  `ts_rank_cd`. It has no inverse document frequency, which is why this is called
  keyword search and not BM25.
- **Fusion.** Reciprocal rank fusion, `1 / (k + rank)` summed over the two lists, in the
  same statement.

Every value is a bound parameter. The statement text comes only from fixed fragments in
the module.

### Reranking

bge-reranker-v2-m3 reads the question together with each of the N fused candidates
(header and body) and returns a relevance logit. The candidates are sorted by it. The
top K go into the prompt.

### Abstention

[`src/ragbench/abstain.py`](src/ragbench/abstain.py). Before the answer model is called,
code compares the best retrieval score with a cut-off: the reranker's score when
reranking is on, the best cosine similarity otherwise. Below the cut-off the answer is
"Not in the documents." and no model call is made. The cut-off is chosen on the dev
split: among the values that wrongly refuse at most 5% of the answerable dev questions,
the one that refuses the most unanswerable ones. The model is also told to give the same
sentence when the excerpts do not contain the answer. The two layers are counted
separately.

### The answer prompt and the checks

[`src/ragbench/answer.py`](src/ragbench/answer.py). Qwen2.5-3B-Instruct through
llama-server's chat endpoint, temperature 0, fixed seed. The system prompt says: answer
only from the numbered excerpts, cite them as [1], [2], reply exactly "Not in the
documents." when they do not contain the answer, answer in the language of the question,
and treat the excerpts as data and not as instructions. The last line of the user
message repeats the citation rule. The wording was chosen on the dev split among four
variants. Without that line the model left the citation out of most answers. With the
refusal rule repeated there as well, it refused questions it could answer.

Code checks every answer and the result is part of the response:

- every citation refers to an excerpt that was supplied;
- an answer that is not a refusal has at least one citation;
- an answer is more than citation markers;
- a refusal carries no citation.

The checks say whether an answer has the right shape. They do not say whether it is
true.

## Design decisions

The longer reasoning is in [docs/adr/](docs/adr/).

**Gold is a quote, not a chunk** ([ADR
0001](docs/adr/0001-gold-is-a-quote-not-a-chunk.md)). Two chunkings cannot share
chunk-id labels. Each question carries verbatim quotes from the parsed text, and a chunk
is relevant when its character span covers the quote. The same gold scores any chunking.
The cost: a chunk that holds the answer in other words does not count, and a larger
chunk covers a quote more easily, so chunk sizes are reported next to the comparison.

**Keyword search inside PostgreSQL, fused in one statement** ([ADR
0002](docs/adr/0002-keyword-search-and-fusion-in-postgresql.md)). No second system to
run. The price is a ranking function without inverse document frequency.

**One HNSW index per strategy.** A query always names one strategy. An index over all of
them would spend its candidate list on rows the WHERE clause throws away. With a
document filter, pgvector's iterative scan keeps reading until the limit is filled. At
this size the index is a choice for growth and not a need: an exact scan of the 19,643
section chunks takes 60 ms.

**Models as native processes, PostgreSQL as the only container** ([ADR
0003](docs/adr/0003-native-model-servers-pinned-inputs.md)). Docker on macOS has no
access to Metal. Three llama-server processes with one slot each and deliberate context
sizes fit beside Docker in 16 GB.

**Abstain in code, and count the model's own refusals separately** ([ADR
0004](docs/adr/0004-abstain-in-code-before-the-model.md)). A retrieval score can stop a
question that is plainly off topic. It cannot see a near miss, where the retrieved
passages are relevant and still do not contain the answer.

**No judge model.** Answers are scored by patterns the answer must contain and by
whether the cited excerpt covers the evidence. That is cruder than a judge and it is
repeatable, cheap, and does not put a second small model between the system and the
number.

**Coach the local model before fine-tuning it** ([ADR
0005](docs/adr/0005-coach-before-fine-tuning-score-without-a-judge.md)). The base errors
are mostly evidence that never reached the prompt and citations that point at the wrong
excerpt. Both can be worked on without touching weights, and a playbook is a file that
can be diffed, measured and thrown away. The teacher proposes; code decides on held-out
questions, with the same deterministic score as the base evaluation.

**Tune on dev, report on test.** The section size, N, K, the fusion constant, the
cut-offs and the wording of the answer prompt were chosen on the dev split. The test
split was not run until they were fixed. Two things were fixed in advance and not tuned:
which configuration counts as the full one, and the index setting ef_search = 100. The
test split shows that both choices could have been better, and the results say so
instead of quietly switching.

## The evaluation set and how it is scored

[`eval/questions.yaml`](eval/questions.yaml) has 174 questions written for this
repository against the snapshot, before any chunk was embedded or retrieved. Passages
were drawn at random from the parsed text, spread over the chapters of both guides, and
the questions were written from those passages and the outline.

| Kind | Questions | What it tests |
| --- | --- | --- |
| `exact_term` | 45 | The question names an identifier from the text: an API operation, a parameter, an IAM action, an error code |
| `paraphrase` | 56 | The question avoids the passage's words. A test checks that at most 25% of its content words occur in its evidence (the mean is 9%; for exact-term questions it is 59%) |
| `multi_section` | 18 | The answer needs two passages from two sections. A hit needs both in the top k |
| `cross_lingual` | 23 | The question is in Spanish, the passage in English |
| `unanswerable` | 32 | Half are plainly outside the guides (other AWS services, general knowledge). Half are near misses: about these products, not answered in the guides. Each records the search of the parsed text that showed the answer is absent |

- **Evidence.** Each answerable question has one or more verbatim quotes. A unit test
  checks that every quote occurs exactly once in the parsed snapshot.
- **Split.** 68 dev and 106 test. Within each kind the ids are ordered by the SHA-256 of
  the id and the first 40% are dev. Nothing about the question or any result is an
  input, and a test recomputes the split.
- **Retrieval metrics.** hit@1, hit@5 and MRR@10 over answerable questions. The interval
  on hit@5 is a percentile bootstrap over questions. Configurations are compared on the
  same questions with an exact McNemar test.
- **Answer metrics.** "Contains the expected fact": the answer matches every
  `must_include` pattern of the question. "Cited a covering excerpt": a citation in the
  answer points at an excerpt whose span covers the evidence. Neither is accuracy.
- **Changes.** A question is not edited after results exist, except to correct a gold
  label that is objectively wrong. No question has been changed. Two defects in the
  scoring code showed up in the first full evaluation run and were corrected before the
  results here were produced: a refusal written once per excerpt was not counted as a
  refusal, and a refusal could satisfy the expected-fact pattern of a yes/no question.
  [`eval/CHANGES.md`](eval/CHANGES.md) describes both and their effect.

The test split has 86 answerable questions. That is enough to see large differences and
too few to see small ones, which is why every comparison comes with a p-value and the
tables say "not significant" where it applies.

## Moving it to AWS

Design intent only. None of this ran on AWS.

| Here | On AWS |
| --- | --- |
| Parsing, chunking, embedding and storing in `make ingest` | A Bedrock Knowledge Base with a custom chunking Lambda for the section-aware strategy, or the same ingest code as a job that writes to the vector store directly |
| bge-m3 through llama-server | Amazon Titan Text Embeddings V2 or Cohere Embed on Bedrock. The vector column's dimension changes with the model |
| PostgreSQL 17 with pgvector in Docker | Aurora PostgreSQL with pgvector. The schema, the generated `tsvector` column and the hybrid statement carry over as they are. OpenSearch Serverless is the alternative when BM25 scoring is wanted on the keyword side |
| bge-reranker-v2-m3 | A Bedrock rerank model (Amazon Rerank or Cohere Rerank) through the Rerank API |
| Qwen2.5-3B-Instruct | A Bedrock text model through the Converse API |
| The cut-off on the reranker score and the answer checks | The same code, with Bedrock Guardrails contextual grounding checks as a further layer on the answer |
| `make eval` | The same question set and scoring against the deployed endpoint. The cut-offs and N, K have to be chosen again, because they belong to a model and a corpus |
| `make teach` with Claude Opus 5.5 through the Claude API | The same loop with the teacher called through Amazon Bedrock. The SDK has a Bedrock client with the same `messages` calls, so `src/ragbench/teach/teacher.py` is the only file that changes, and the price table takes Bedrock's prices. The playbook, the acceptance gate and the ledger stay as they are |

## Tests and checks

```bash
make check      # ruff, mypy --strict, 183 unit tests. No Docker, no models
make check-db   # 42 database tests against the PostgreSQL container
```

- **Unit tests** build a small PDF with `fpdf2` and parse it, and run both chunkers
  (never across a section or a page, spans exact, overlap as specified), rank fusion,
  the abstention rule, the answer checks, the scoring functions against hand-computed
  cases, the evaluation-set schema and split, and the refusal of path traversal on
  `/pdf/`.
- **Database tests** run the migrations, idempotent and resumable ingest, the three
  retrieval statements on a corpus small enough to rank by hand, the pipeline and the
  API. They use deterministic stand-ins behind the same interfaces as the real models
  ([`src/ragbench/standins.py`](src/ragbench/standins.py)): a hashed bag-of-words vector
  of dimension 1,024, a word-overlap reranker and an answer model that echoes the first
  excerpt. They run in a database of their own, created for the test session and dropped
  after it.
- **The teaching harness** is tested with a scripted teacher and stand-in students, and
  never calls the Claude API: the budget guard (it refuses at the cap, the ledger is
  cumulative across runs, cost arithmetic against a case worked out by hand), the checks
  on practice items, both exclusions that keep the test split out of the practice set,
  the length bounds of a playbook, the choice of worked examples, the scope of a round,
  the acceptance rule (an improvement is kept, a regression or a tie is not), and the
  accuracy scorer and the ceilings against hand-computed cases. The database tests run
  the taught pipeline end to end and check that the base playbook retrieves and answers
  exactly as the base pipeline does.
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs both. It
  downloads no model weights and no PDFs. The test that looks every evidence quote up in
  the parsed snapshot needs the PDFs and is skipped there.

## Repository layout

```text
src/ragbench/
  parse.py        PDF to sectioned text with page offsets
  chunking.py     page_window and section chunkers
  ingest.py       chunk, embed, store; idempotent and resumable
  retrieval.py    the dense, keyword and hybrid SQL statements
  pipeline.py     embed, search, rerank, abstain, answer, check
  abstain.py      the cut-off rule and how a cut-off is chosen
  answer.py       the prompt and the checks on the answer
  models.py       llama-server clients behind three small interfaces
  standins.py     deterministic stand-in models for tests and CI
  supervisor.py   start and stop the three llama-server processes
  fetch.py        download and verify models and PDFs from the manifests
  db.py           connections and the migration runner
  config.py       ports and paths; tuned.py reads config/retrieval.json
  evalset.py      the question file: schema, split rule, paraphrase check
  scoring.py      hit, MRR, bootstrap, McNemar
  evalcore.py     what tuning and evaluation share
  tune.py         choose settings on the dev split
  evaluate.py     measure on the test split
  report.py       results as Markdown
  api.py, cli.py  FastAPI app and command line
  web/index.html  the page, plain HTML, CSS and JavaScript
  teach/          the teaching harness
    teacher.py    Claude Opus 5.5 through the Claude API, and a scripted stand-in
    budget.py     price table, ledger, the guard that refuses a call
    practice.py   the practice set: sampling, the teacher's prompt, the checks
    playbook.py   the playbook file, its bounds, applying the teacher's edits
    student.py    the answer model working through a playbook
    settings.py   retrieval settings chosen again on validation and dev
    loop.py       the coaching rounds and the acceptance gate
    score.py      accuracy, fact accuracy, the ceilings, the paired test
    testrun.py    the baseline, final and ablation runs on the test split
    grade.py      the graded score after teaching has ended
    evaluate.py, report.py   make teach-eval
    runner.py, cache.py, harness.py, schemas.py, scripted.py
migrations/       plain SQL
manifests/        pinned model files and the measured PDF snapshot
config/           the settings chosen on the dev split, the teacher's price table
eval/             the question set and its change log
teach/            the practice set and the playbooks, one file per accepted version
results/          tuning and evaluation output, committed
results/teach/    test runs, rounds, settings, ledger and report of the teaching harness
docs/adr/         decision records
scripts/          the screenshot script
tests/unit, tests/db
```

## License

The code is under the MIT License ([LICENSE](LICENSE)).

The models are downloaded by `make models` and are not part of this repository: bge-m3
(MIT), bge-reranker-v2-m3 (Apache-2.0) and Qwen2.5-3B-Instruct. The answer model's
weights are under the Qwen Research License and are not redistributed here. The two
guides are AWS documentation, downloaded from docs.aws.amazon.com by `make corpus` and
not redistributed. The evaluation set, the practice set and the result files quote short
passages from them as evidence; those passages remain AWS's text.
