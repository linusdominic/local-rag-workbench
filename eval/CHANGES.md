# Changes to the evaluation set

`questions.yaml` was written on 2026-12-01 from the parsed text and the outline of the
snapshot recorded in `manifests/corpus.json`, before any chunk was embedded and before any
retrieval was run.

A question is never edited because of how the system did on it. The only edit allowed
after results exist is the correction of a gold label that is objectively wrong (an
evidence quote that does not contain the answer, a `must_include` pattern that rejects a
correct answer or accepts a wrong one). Every such correction is listed here with the
question id, what changed and why.

## Corrections

None.
