# Changes to the evaluation set

`questions.yaml` was written on 2026-12-01 from the parsed text and the outline of the
snapshot recorded in `manifests/corpus.json`, before any chunk was embedded and before any
retrieval was run.

A question is never edited because of how the system did on it. The only edit allowed
after results exist is the correction of a gold label that is objectively wrong (an
evidence quote that does not contain the answer, a `must_include` pattern that rejects a
correct answer or accepts a wrong one). Every such correction is listed here with the
question id, what changed and why.

## Corrections to questions

None.

## Corrections to scoring

Two defects in how answers were scored showed up in the first full evaluation run and
were fixed before the results in `results/` were produced. Neither changes what the
system does. Both change how its answers are counted.

**A refusal written once per excerpt was not counted as a refusal.** The answer model
sometimes writes "[1] Not in the documents. [2] Not in the documents." The check
compared the whole answer with the refusal sentence and found it different, so these
answers were counted as "answered". `is_refusal` now accepts the sentence repeated
(`src/ragbench/answer.py`, with a unit test). An answer that says the same in other
words is still counted as answered, because code cannot tell that reliably.

**A refusal could count as "contains the expected fact".** For questions whose expected
answer is "no" or "not", the `must_include` pattern matched the word "Not" in "Not in the
documents." `contains_expected_fact` now returns false for a refusal
(`src/ragbench/evalset.py`, with a unit test).

The number of excerpts in the prompt (K) is chosen on the dev split by the share of
answers that contain the expected fact. With the corrected check, 5 and 8 excerpts tie
there and the rule takes the smaller, so `make tune` chose K = 5 where it had chosen
K = 8. `make tune` was run again after the correction and before the evaluation whose
results are in `results/`.

The full configuration (section, hybrid, rerank) on the test split, first run against
the run in `results/`. Both changes are in the second column: the corrected scoring and
K = 5.

| | first run (K = 8, before the corrections) | results/ (K = 5, corrected) |
| --- | --- | --- |
| unanswerable questions refused, of 20 | 10 | 17 |
| answerable questions whose answer contains the expected fact, of 86 | 56 | 54 |

Retrieval does not depend on either change. The rank of the evidence for every question
in every configuration is the same in both runs.
