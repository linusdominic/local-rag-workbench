# Teaching the local model: results

Written by `make teach-eval` on 2026-12-01T06:35:23Z. Machine: Apple M5, 16 GB, Darwin 25.6.0 arm64; llama-server 0.7.0 (build 11669, commit 620d2225c).

Teacher: Claude Opus 5.5 (`claude-opus-5-5`) through the Claude API. Student: Qwen2.5-3B-Instruct (Q4_K_M) through llama-server. The teacher changed what the student is told and shown. No model's weights changed.

Both columns are measured on the test split of the base evaluation (106 questions). The baseline run was recorded on 2026-12-01T00:08:48Z, before the first call to the teacher. The final run was recorded on 2026-12-01T06:16:59Z, after the coaching loop had stopped, with playbook `v004`.

## 1. Accuracy on the test split

An answerable question is correct when the answer contains the expected fact, cites an excerpt that covers the evidence quote (every quote for a multi-section question) and passes the answer checks. An unanswerable question is correct when the system refuses. No judge model is involved. The interval is a 95% percentile bootstrap over questions.

| questions | baseline | 95% interval | taught | 95% interval |
| --- | --- | --- | --- | --- |
| all questions | 47 of 106 (44.3%) | 34.9 to 53.8 | 61 of 106 (57.5%) | 48.1 to 67.0 |
| exact term | 16 of 27 (59.3%) | 40.7 to 77.8 | 22 of 27 (81.5%) | 66.7 to 96.3 |
| paraphrase | 6 of 34 (17.6%) | 5.9 to 32.4 | 8 of 34 (23.5%) | 8.8 to 38.2 |
| multi-section | 1 of 11 (9.1%) | 0.0 to 27.3 | 3 of 11 (27.3%) | 0.0 to 54.5 |
| cross-lingual | 7 of 14 (50.0%) | 21.4 to 78.6 | 10 of 14 (71.4%) | 42.9 to 92.9 |
| unanswerable | 17 of 20 (85.0%) | 70.0 to 100.0 | 18 of 20 (90.0%) | 75.0 to 100.0 |

Paired on the same 106 questions: 23 are correct only after teaching and 9 only before. Exact McNemar test: p = 0.020. Difference in accuracy: +13.2 points (95% interval +2.8 to +23.6).

The taught system answers 61 of 106 (57.5%) of the test questions correctly, which is below the target of 90.0%. Retrieval put the evidence in front of the student for 61 of 86 (70.9%) of the answerable questions. With every one of those answered and cited correctly and every unanswerable question refused, accuracy would be 76.4%. With the evidence in front of it the student is right on 43 of 61 (70.5%). The 45 wrong answers: evidence not among the reranked candidates: 15; evidence in front, expected fact missing from the answer: 10; evidence among the candidates but not in the prompt: 10; fact right, citation does not cover the evidence: 4; refused with the evidence in front: 4; unanswerable question answered: 2.

## 2. The ceilings

|  | answerable questions with the evidence in front of the student | correct among those | accuracy if every one of those were right | unanswerable questions refused | answerable questions refused |
| --- | --- | --- | --- | --- | --- |
| baseline | 56 of 86 (65.1%) | 30 of 56 (53.6%) | 71.7% | 17 of 20 (85.0%) | 10 |
| taught | 61 of 86 (70.9%) | 43 of 61 (70.5%) | 76.4% | 18 of 20 (90.0%) | 10 |

"In front of the student" means that the excerpts in the answer prompt cover the evidence quote (both quotes for a multi-section question).

## 3. Two more scores

| score | baseline | taught |
| --- | --- | --- |
| fact accuracy (no citation condition) | 71 of 106 (67.0%) | 74 of 106 (69.8%) |
| graded by the teacher: answer correct and cited excerpts support it | 53 of 106 (50.0%) | 66 of 106 (62.3%) |
| graded by the teacher: answer correct | 63 of 106 (59.4%) | 74 of 106 (69.8%) |

Fact accuracy counts an answerable question as right when the answer contains the expected fact and passes the checks, whichever excerpt it cites.

The graded score: after the final run was recorded, Claude Opus 5.5 read 152 distinct delivered answers to answerable test questions from both runs, mixed and without the name of the system that wrote them, each with the question, the gold evidence, the expected fact and the text of the cited excerpts. A refusal was not sent: it is wrong for an answerable question and right for an unanswerable one. 0 answers stayed ungraded. Paired: 21 questions right only after teaching, 8 only before, McNemar p = 0.024. Against the deterministic score, the grader accepted 9 baseline and 6 taught answers that the deterministic score counts as wrong, and rejected 3 and 1 that it counts as right. Grading cost 0.6653 USD.

## 4. What the student costs per question

|  | latency p50 | latency p95 | calls to the answer model per question | answer prompt tokens, mean | answer prompt tokens, p95 | prompt tokens over all calls, mean |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 5.2 s | 7.2 s | 0.97 | 2022.6 | 4108.2 | 1965.4 |
| taught | 6.1 s | 9.0 s | 1.0 | 2165.6 | 4174.5 | 2165.6 |

Mean milliseconds per question by stage. Both runs made every model call (no cache), one question at a time.

| stage | baseline | taught |
| --- | --- | --- |
| citations set by the reranker | 0.0 | 247.2 |
| embed | 26.1 | 46.2 |
| answer (answer model) | 2090.0 | 2091.2 |
| rerank | 2935.3 | 3903.2 |
| search | 173.8 | 218.3 |

## 5. The final playbook

`teach/playbooks/v004.yaml`. Retrieval: section, dense, rerank, exact scan, N=100, K=5, no cut-off. Search steps on: none. Quote first: off. Citations set by the reranker: on. Second pass (verify): off. Worked examples: 12 in the bank, 2 shown per question. Vocabulary notes: 0.

## 6. Validation accuracy by round

A candidate playbook is kept only when it answers strictly more of the validation questions correctly than the playbook before it. The validation questions are the validation half of the practice set and the dev split of the base evaluation. The teacher never sees them.

| round | scope | from | what was proposed | validation before | validation after | result | teacher USD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | settings | v000 | harness: section, dense, rerank, exact scan, N=100, K=10, no cut-off | 69 of 194 | 70 of 194 | accepted as v001 | 0.0000 |
| 2 | answer | v001 | quote_first on; new wording for answer; new wording for answer_reminder | 70 of 194 | 59 of 194 | rejected | 0.1264 |
| 3 | search | v001 | rewrite on; rerank_with_rewrite on; new wording for rewrite; 15 vocabulary note(s) added | 70 of 194 | 60 of 194 | rejected | 0.1814 |
| 4 | answer | v001 | cite_by_reranker on; new wording for answer; new wording for answer_reminder | 70 of 194 | 89 of 194 | accepted as v002 | 0.1673 |
| 5 | search | v002 | rewrite on; rerank_with_rewrite on; new wording for rewrite; 18 vocabulary note(s) added | 89 of 194 | 75 of 194 | rejected | 0.2008 |
| 6 | worked examples | v002 | examples per question = 2; 12 worked example(s) added | 89 of 194 | 94 of 194 | accepted as v003 | 0.3477 |
| 7 | answer | v003 | new wording for answer | 94 of 194 | 94 of 194 | rejected | 0.2078 |
| 8 | search | v003 | multi_query on; new wording for multi_query; 20 vocabulary note(s) added | 94 of 194 | 91 of 194 | rejected | 0.2402 |
| 9 | answer | v003 | new wording for answer; new wording for answer_reminder | 94 of 194 | 89 of 194 | rejected | 0.2538 |
| 10 | search | v003 | second_try on; new wording for second_try; 20 vocabulary note(s) added | 94 of 194 | 94 of 194 | rejected | 0.2307 |
| 11 | worked examples | v003 | examples per question = 3; 5 worked example(s) added | 94 of 194 | 91 of 194 | rejected | 0.2798 |
| 12 | settings | v003 | harness: section, dense, rerank, exact scan, N=100, K=5, no cut-off | 94 of 194 | 100 of 194 | accepted as v004 | 0.0000 |
| 13 | settings | v004 | harness: section, dense, rerank, exact scan, N=100, K=8, no cut-off | 100 of 194 | 88 of 194 | rejected | 0.0000 |
| 14 | settings | v004 | harness: section, dense, rerank, exact scan, N=100, K=10, no cut-off | 100 of 194 | 94 of 194 | rejected | 0.0000 |

Of 10 coaching rounds 2 were accepted, 8 rejected. Of 4 proposals of the harness itself (retrieval settings) 2 were accepted. The loop stopped: round limit reached: 10 coaching rounds.

Round 4, accepted as v002. The teacher's note: The largest answer-step failure is a right fact with the wrong excerpt number (34 on validation). In failures 2 and 8 the student copied the gold sentence but cited a neighbouring excerpt. Other replies drop the key term or invent details (failures 1, 7, 12), and correct refusals fail because they carry stray numbers ('[5] Not in the documents.'). Round 2's quote_first cut multi_section from 7 to 1 because it allows a single quote, so this round leaves it off and turns on cite_by_reranker, which cites each sentence separately and keeps two-part answers. Short instructions push the student to copy the excerpt's exact terms and to write a refusal with no numbers, and the refusal rule stays out of the reminder.

Round 6, accepted as v003. The teacher's note: Many answer-step failures have the evidence in front but the reply is wrong in shape. The student echoes the question (3), gives a CLI command instead of the API name (7), writes a bare 'No' or '[2] 3.0' (9, 11), reverses a scope rule (12), takes details from a neighbouring excerpt (4), refuses over plain SDK parameter docs (6), or answers a near-miss with a figure for the wrong unit (5). This round adds the first worked-example bank and shows 2 examples per question. Most examples are answerable and set a distractor beside the right excerpt; the patterns covered are an API name over a CLI line, yes/no with a reason, two-part answers in two sentences, Spanish answers and default-parameter docs. Only two are refusals, so the student does not start over-refusing.

Changes to the harness between rounds, as they were written into the round log:

- 2026-12-01T03:27:13Z: Two changes to the harness after round 3. (1) Candidate lists are fused differently from round 4 on: every candidate of the original question is kept and each further query adds its 30 best new ones. Until round 3 the lists were fused by reciprocal rank and cut to N, so a rewritten query could push the question's own candidates out: in round 3 the evidence was in front of the student for 113 validation questions against 127 before. (2) From round 4 on the answer scope has one more switch, cite_by_reranker.
- 2026-12-01T04:15:43Z: One change to the harness after round 5: a search round now changes one switch only, the first one listed; the others are dropped. Rounds 3 and 5 switched rewrite and rerank_with_rewrite on together, so validation could not tell them apart. In round 5, with the question's own candidates all kept, the questions with the evidence not among the candidates stayed at 20 and the questions with the evidence below the top K rose from 20 to 31.

### The first form of the loop

The loop first ran in an earlier form: a round could change anything at once, and the gate was the 126 practice validation questions alone. Its rounds are below. It was stopped and teaching was started again from the base playbook with one scope per round and with the dev split added to the gate, because a candidate that changes several things is accepted or rejected as a whole, and because the practice validation half has few unanswerable questions, almost all of them near misses. The versions in this table were set aside (`results/teach/first_attempt/`). The teacher calls are in the ledger and in the spend below.

| round | scope | from | what was proposed | validation before | validation after | result | teacher USD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | settings | v000 | harness: section, dense, rerank, exact scan, N=100, K=10, no cut-off | 32 of 126 | 34 of 126 | accepted as v001 | 0.0000 |
| 2 | any | v001 | quote_first on; new wording for answer; new wording for answer_reminder | 34 of 126 | 29 of 126 | rejected | 0.1463 |
| 3 | any | v001 | new wording for answer; new wording for answer_reminder; examples per question = 2; 6 worked example(s) added | 34 of 126 | 31 of 126 | rejected | 0.2226 |
| 4 | answer procedure | v001 | quote_first on; verify off | 34 of 126 | 35 of 126 | accepted as v002 | 0.1462 |

## 7. Retrieval settings chosen again

Chosen on 126 practice validation questions and 68 questions of the base dev split (167 of them answerable). The test split is not an input. Started from: section, hybrid, rerank, HNSW ef_search=100, N=50, K=5, cut-off -5.7353. Chosen: section, dense, rerank, exact scan, N=100, K=10, no cut-off.

**chunking, search mode and access path** (evidence in the top 5 after reranking, then MRR@10, then the cheaper access path)

| settings | hit@1 | hit@5 | hit@10 | MRR@10 |  |
| --- | --- | --- | --- | --- | --- |
| section, dense, rerank, HNSW ef_search=100, N=50, K=5, cut-off -5.7353 | 41.9% | 64.7% | 70.1% | 0.5124 |  |
| section, dense, rerank, HNSW ef_search=400, N=50, K=5, cut-off -5.7353 | 42.5% | 65.3% | 71.3% | 0.5184 |  |
| section, dense, rerank, exact scan, N=50, K=5, cut-off -5.7353 | 43.7% | 65.3% | 72.5% | 0.5282 | chosen |
| section, hybrid, rerank, HNSW ef_search=100, N=50, K=5, cut-off -5.7353 | 39.5% | 62.3% | 67.1% | 0.4833 |  |
| section, hybrid, rerank, HNSW ef_search=400, N=50, K=5, cut-off -5.7353 | 41.3% | 63.5% | 67.7% | 0.4976 |  |
| section, hybrid, rerank, exact scan, N=50, K=5, cut-off -5.7353 | 41.9% | 64.1% | 68.3% | 0.5036 |  |
| page_window, dense, rerank, HNSW ef_search=100, N=50, K=5, cut-off -5.7353 | 36.5% | 60.5% | 64.1% | 0.4625 |  |
| page_window, dense, rerank, HNSW ef_search=400, N=50, K=5, cut-off -5.7353 | 37.1% | 59.9% | 64.1% | 0.4663 |  |
| page_window, dense, rerank, exact scan, N=50, K=5, cut-off -5.7353 | 37.1% | 59.9% | 64.1% | 0.4663 |  |
| page_window, hybrid, rerank, HNSW ef_search=100, N=50, K=5, cut-off -5.7353 | 35.9% | 56.9% | 62.9% | 0.4507 |  |
| page_window, hybrid, rerank, HNSW ef_search=400, N=50, K=5, cut-off -5.7353 | 35.9% | 56.9% | 62.9% | 0.4507 |  |
| page_window, hybrid, rerank, exact scan, N=50, K=5, cut-off -5.7353 | 35.9% | 56.9% | 62.9% | 0.4507 |  |

**candidates read by the reranker (N)** (evidence in the top 5 after reranking, then the smaller N)

| N | hit@1 | hit@5 | hit@10 | MRR@10 |  |
| --- | --- | --- | --- | --- | --- |
| 30 | 42.5% | 64.1% | 68.9% | 0.5138 |  |
| 50 | 43.7% | 65.3% | 72.5% | 0.5282 |  |
| 100 | 44.9% | 70.1% | 76.0% | 0.5486 | chosen |
| 150 | 44.9% | 70.1% | 76.6% | 0.5486 |  |
| 200 | 45.5% | 70.1% | 76.6% | 0.5522 |  |

**excerpts in the prompt (K)** (end-to-end accuracy with no cut-off, then the smaller K)

| K | correct | answerable questions with the evidence in front |  |
| --- | --- | --- | --- |
| 5 | 69 of 194 (35.6%) | 117 |  |
| 8 | 67 of 194 (34.5%) | 125 |  |
| 10 | 70 of 194 (36.1%) | 127 | chosen |

**refusal cut-off on the best reranker score** (end-to-end accuracy with the cut-off against without it; a tie keeps no cut-off)

Without a cut-off: 70 of 194 correct. With the cut-off -5.6698: 70 of 194. Chosen: no cut-off.

## 8. The practice set

The teacher drafted 514 items from 554 slots (0 calls failed). Code kept 271: 43 cross-lingual, 64 exact term, 26 multi-section, 95 paraphrase, 43 unanswerable. Split by a hash of the id: 145 teach, 126 validation. Passages were sampled from 15,282 section chunks, none of which overlaps one of the 160 evidence quotes of the base evaluation.

| dropped by code | items |
| --- | --- |
| an evidence quote is not found exactly once in the parsed text | 84 |
| a near-duplicate of another practice question | 39 |
| the teacher marked the passage as not usable | 38 |
| an exact-term question names no identifier of the passage | 23 |
| an evidence quote is too short or too long | 18 |
| the question is a near-copy of the passage | 14 |
| the question already contains the expected fact | 9 |
| a paraphrase question shares more than 25% of its content words with the evidence | 8 |
| a search pattern matches in bedrock-agentcore-dg, so the guides may answer the question | 5 |
| wrong number of evidence quotes | 2 |
| a search pattern matches in bedrock-ug, so the guides may answer the question | 1 |
| more similar than 0.8 to a question of the base evaluation | 1 |
| the model answer does not satisfy must_include | 1 |

## 9. What the teacher cost

| purpose | USD |
| --- | --- |
| coach | 3.0410 |
| grade | 0.6653 |
| practice | 2.6855 |
| trial | 0.0487 |
| total | 6.4405 |

105 calls, 1,023,388 input tokens (152,922 of them read from the prompt cache) and 143,173 output tokens, from `results/teach/ledger.jsonl`. The cap was 10.00 USD with 1.50 USD of it reserved for grading. Prices per million tokens, read on 2026-12-01: input 4.00, output 20.00, cache read 0.20, 5-minute cache write 5.00.

## 10. What each part contributed

Run on the test split after the final run, with the playbook frozen. Nothing was changed because of these numbers.

The final playbook has no search step switched on. The row without search steps is therefore the final playbook run a second time, and the two rows below it are one and the same system: the final retrieval settings with the base answer prompt.

| system | accuracy | answerable questions with the evidence in front | calls to the answer model per question |
| --- | --- | --- | --- |
| baseline | 47 of 106 (44.3%) | 56 of 86 (65.1%) | 0.97 |
| final playbook without its search steps | 61 of 106 (57.5%) | 61 of 86 (70.9%) | 1.0 |
| final playbook with the base answer prompt | 52 of 106 (49.1%) | 61 of 86 (70.9%) | 1.0 |
| final retrieval settings, nothing else | 52 of 106 (49.1%) | 61 of 86 (70.9%) | 1.0 |
| final playbook | 61 of 106 (57.5%) | 61 of 86 (70.9%) | 1.0 |
