# Evaluation results

Written by `make eval` on 2026-11-30T23:05:22Z. Machine: Apple M5, 16 GB, Darwin 25.6.0 arm64; llama-server 0.7.0 (build 11669, commit 620d2225c); PostgreSQL 17.12 (Debian 17.12-1.pgdg12+1) with pgvector 0.8.7.

Everything below is measured on the test split: 106 questions, 86 answerable (27 exact term, 34 paraphrase, 11 multi-section, 14 cross-lingual) and 20 unanswerable.

Settings, chosen on the dev split (see [tuning.md](tuning.md)): section chunks of 256 tokens, 50 candidates (N), 5 excerpts in the prompt (K), fusion constant 10.

## Corpus

| document | pages | characters | sections |
| --- | --- | --- | --- |
| Amazon Bedrock AgentCore Developer Guide | 4,171 | 5,894,978 | 5,120 |
| Amazon Bedrock User Guide | 6,649 | 8,917,870 | 6,386 |

| chunking | chunks | mean tokens | median tokens | 95th percentile | largest |
| --- | --- | --- | --- | --- | --- |
| page_window | 16,284 | 262.2 | 265.0 | 434.0 | 874 |
| section | 19,643 | 249.3 | 225.0 | 555.0 | 1117 |

## 1. Retrieval

86 answerable test questions. A question is a hit at k when a chunk in the top k covers its evidence quote (both quotes for a multi-section question). The interval is a 95% percentile bootstrap over questions.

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

### hit@5 by kind of question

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

### MRR@10 by kind of question

| chunking, search | exact term | paraphrase | multi-section | cross-lingual |
| --- | --- | --- | --- | --- |
| page_window, dense | 0.434 | 0.195 | 0.158 | 0.411 |
| page_window, dense, rerank | 0.870 | 0.284 | 0.286 | 0.857 |
| page_window, keyword | 0.175 | 0.015 | 0.010 | 0.008 |
| page_window, keyword, rerank | 0.512 | 0.147 | 0.220 | 0.571 |
| page_window, hybrid | 0.407 | 0.151 | 0.130 | 0.432 |
| page_window, hybrid, rerank | 0.874 | 0.292 | 0.309 | 0.857 |
| section, dense | 0.510 | 0.191 | 0.208 | 0.619 |
| section, dense, rerank | 0.806 | 0.244 | 0.185 | 0.881 |
| section, keyword | 0.046 | 0.006 | 0.000 | 0.021 |
| section, keyword, rerank | 0.426 | 0.029 | 0.045 | 0.357 |
| section, hybrid | 0.486 | 0.108 | 0.114 | 0.487 |
| section, hybrid, rerank | 0.806 | 0.248 | 0.185 | 0.881 |

### Paired comparisons

Each row compares configuration b with configuration a on the same questions. The p-value is an exact McNemar test on hit@5 (only the questions that one configuration got and the other missed count). A difference is called significant below 0.05. The MRR@10 interval is a paired bootstrap; it excludes zero when marked with *.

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

## 2. Abstention

The rule refuses in code, before the answer model is called, when the best retrieval score is below the cut-off chosen on the dev split. To count the two layers separately the model was also called for the questions the rule refused. "Model alone" is how many it would have refused with no rule at all.

### Full configuration: section, hybrid, rerank

Signal: best rerank score. Cut-off: -5.7353.

| questions | n | refused before the model | refused by the model | answered | model alone would refuse |
| --- | --- | --- | --- | --- | --- |
| unanswerable, all | 20 | 0 (0.0%) | 17 (85.0%) | 3 (15.0%) | 17 (85.0%) |
| unanswerable, plainly outside | 10 | 0 (0.0%) | 8 (80.0%) | 2 (20.0%) | 8 (80.0%) |
| unanswerable, near miss | 10 | 0 (0.0%) | 9 (90.0%) | 1 (10.0%) | 9 (90.0%) |
| answerable (a refusal here is wrong) | 86 | 3 (3.5%) | 7 (8.1%) | 76 (88.4%) | 8 (9.3%) |

Of the 3 answerable questions the rule refused, 0 had their evidence among the 5 excerpts the model would have been given.

### Baseline: page_window, dense

Signal: best dense score. Cut-off: 0.5038.

| questions | n | refused before the model | refused by the model | answered | model alone would refuse |
| --- | --- | --- | --- | --- | --- |
| unanswerable, all | 20 | 3 (15.0%) | 13 (65.0%) | 4 (20.0%) | 16 (80.0%) |
| unanswerable, plainly outside | 10 | 3 (30.0%) | 5 (50.0%) | 2 (20.0%) | 8 (80.0%) |
| unanswerable, near miss | 10 | 0 (0.0%) | 8 (80.0%) | 2 (20.0%) | 8 (80.0%) |
| answerable (a refusal here is wrong) | 86 | 0 (0.0%) | 17 (19.8%) | 69 (80.2%) | 17 (19.8%) |

Of the 0 answerable questions the rule refused, 0 had their evidence among the 5 excerpts the model would have been given.

## 3. Answers

Answerable test questions, through the whole pipeline including the abstention rule. "Contains the expected fact" means the answer matches every `must_include` pattern of the question. It is a string check, not a judgement of correctness. "Cited a covering excerpt" means a citation in the answer points at an excerpt whose span covers the evidence quote. Shares are of all answerable questions.

| configuration | questions | answered | contains the expected fact | cited a covering excerpt | both | flagged by the checks | expected fact if the rule never refused |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full: section, hybrid, rerank | 86 | 76 | 54 (62.8%) | 33 (38.4%) | 30 (34.9%) | 2 (2.3%) | 62.8% |
| baseline: page_window, dense | 86 | 69 | 41 (47.7%) | 18 (20.9%) | 14 (16.3%) | 3 (3.5%) | 47.7% |

Full: 24 delivered answers contain the expected fact without citing a covering excerpt; for 17 of them the evidence was among the excerpts and the model cited a different one. Flags among delivered answers: only citations 2.
Baseline: 27 delivered answers contain the expected fact without citing a covering excerpt; for 15 of them the evidence was among the excerpts and the model cited a different one. Flags among delivered answers: only citations 3.

### Contains the expected fact, by kind

| configuration | exact term | paraphrase | multi-section | cross-lingual |
| --- | --- | --- | --- | --- |
| full | 23 of 27 | 16 of 34 | 6 of 11 | 9 of 14 |
| baseline | 14 of 27 | 10 of 34 | 6 of 11 | 11 of 14 |

## 4. Latency and ingest

Full configuration (section, hybrid, rerank), one pass over the 106 test questions with nothing cached. The reranker reads 21,026 tokens of excerpts per question on average.

| stage | p50 ms | p95 ms | n |
| --- | --- | --- | --- |
| embed the question | 24.8 | 41.0 | 106 |
| dense list (inside the statement) | 2.4 | 14.3 | 106 |
| keyword list (inside the statement) | 90.7 | 209.6 | 106 |
| fuse (inside the statement) | 0.5 | 1.2 | 106 |
| the hybrid statement, wall clock | 94.0 | 213.1 | 106 |
| rerank 50 candidates | 2,831.6 | 4,021.7 | 106 |
| generate the answer | 2,047.2 | 4,063.0 | 106 |

embed, search_statement and rerank are wall-clock times around each call. dense, keyword and fuse split the one hybrid statement using the node times of EXPLAIN (ANALYZE); they are measured in a second execution of the statement and include the instrumentation overhead. generate is the answer model call for the questions of part 3.

| chunking | pages | chunks embedded | tokens embedded | chunking seconds | embedding seconds | chunks per second | tokens per second |
| --- | --- | --- | --- | --- | --- | --- | --- |
| page_window | 10,820 | 16,284 | 4,269,545 | 7.6 | 612.8 | 26.6 | 6,968 |
| section | 10,820 | 19,643 | 4,897,679 | 24.5 | 719.5 | 27.3 | 6,807 |

Ingest times are the ones `make ingest` recorded when it embedded the chunks.

## 5. HNSW index against an exact scan

Top 10 by cosine distance for all 174 evaluation questions (142 answerable, 32 unanswerable; no labels are involved, so both splits are used). Recall@10 is the share of the exact top 10 that the index returned. The system runs with ef_search = 100.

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

What the approximation costs downstream: the answerable test questions again, with an exact scan in place of the index for the dense list.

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
