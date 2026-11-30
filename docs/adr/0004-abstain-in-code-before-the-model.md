# ADR 0004: Decide in code whether to answer, before the model is called

Status: accepted, 2026-12-01

## Context

Some questions have no answer in the documents. A system that answers them anyway is
worse than one that says so. There are two places where "this is not in the documents"
can be decided:

1. **The answer model.** The prompt tells it to reply "Not in the documents." when the
   excerpts do not contain the answer. A small model follows that instruction some of
   the time. When it does not, it writes a fluent answer from excerpts that are merely
   on a nearby topic.
2. **The retrieval scores.** If the best candidate for a question scores low, the
   question is probably not covered. This can be checked before the model is called,
   costs nothing, and behaves the same on every run.

Neither is enough alone. The score cannot see a near miss: a question about a real
feature of these products, whose specific answer is not in the guides, retrieves
passages that are highly relevant and still do not contain the answer.

## Decision

Both layers, counted separately.

- `src/ragbench/abstain.py` refuses when there are no candidates or the best score is
  below a cut-off. The score is the reranker's when reranking is on, the best cosine
  similarity for dense and hybrid search without it, and the best `ts_rank_cd` for
  keyword search alone. Fused scores are not used: a reciprocal rank says where a
  candidate stood in its list and nothing about how good the list was.
- One cut-off per configuration, chosen on the dev split: among the values that wrongly
  refuse at most 5% of the answerable dev questions, the one that refuses the most
  unanswerable questions. The cut-offs are in `config/retrieval.json`.
- The first rule tried was a balanced one: maximise the share of unanswerable questions
  refused plus the share of answerable questions kept. On the dev split it refused 24 of
  56 answerable questions with reranking on page windows, to catch near-miss questions
  whose passages score as high as those of answerable ones. It was replaced on the dev
  split, before the test split was run. `results/tuning.md` shows both rules side by
  side.
- The model still gets the instruction to refuse, and code checks every answer: a
  refusal must not carry a citation, an answer must carry one, and every citation must
  point at an excerpt that was supplied.
- The API response says which layer refused (`refused_by`: `retrieval` or `model`) and
  shows the score and the cut-off.

The evaluation calls the model for every test question, also for the ones the rule
refuses, so that it can report four numbers: refused by the rule, refused by the model
after the rule let the question through, answered anyway, and how many the model would
have refused with no rule at all. It reports the cost on the other side too: the share
of answerable questions the rule refuses wrongly.

## Consequences

- Plainly off-topic questions are stopped without spending a model call.
- The cut-off is a property of a model, a corpus and a chunking. It has to be chosen
  again when any of them changes. `make tune` does that.
- The dev split has few unanswerable questions, so the chosen value is a coarse
  estimate. The evaluation shows how it carries over to the test split, split into plain
  misses and near misses.
- A cut-off trades wrong refusals for wrong answers. The 5% cap says that refusing a
  question the system could answer is the costlier mistake, because the answer model is
  a second layer behind the rule. A deployment that fears wrong answers more would raise
  the cap and read the new cut-off off the same dev scores, which are stored in
  `results/tuning.json`.
