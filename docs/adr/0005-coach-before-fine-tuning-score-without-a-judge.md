# ADR 0005: Coach the local model before fine-tuning it, and score without a judge model

Status: accepted, 2026-12-01

## Context

The base system answers 47 of the 106 test questions correctly when "correct" means the
expected fact, a citation that covers the evidence, and clean answer checks. A frontier
model could make the small local model better in two ways:

1. **Coaching.** The frontier model changes what the local model is told and shown: its
   instructions, worked examples, vocabulary notes, and which search and answer steps it
   runs. The weights stay as they are.
2. **Fine-tuning.** The frontier model writes training data and the local model's
   weights are trained on it.

The base results say where the errors are. Retrieval put the evidence in front of the
answer model for 56 of the 86 answerable test questions, so 30 could not be answered
whatever the model did, and of the 54 answers that contained the expected fact, 24 cited
an excerpt that does not cover the evidence. Neither is a weakness of the weights that
generate the answer text. The first is a search problem and the second is a bookkeeping
problem.

There is also a question of how to score. A teacher that proposes changes, and a judge
model that says whether the changes worked, would be the same kind of model marking its
own homework.

## Decision

Coaching first, as a harness in `src/ragbench/teach/`.

- The teacher is Claude Opus 5.5 through the Claude API. It writes a practice set from
  sampled passages and then revises a versioned playbook, `teach/playbooks/vNNN.yaml`,
  one round at a time. A playbook is a plain file, so every round is a diff.
- Code owns everything that has to be exact: the reply formats, the parsing, the citation
  that follows a quoted sentence, the bounds on prompt length, the retrieval settings.
  The teacher owns wording, examples and the choice of steps.
- A candidate playbook is kept only when it answers strictly more of the held-out
  practice validation questions correctly. The teacher never sees those questions.
- Accuracy is scored by code, with the same three conditions as the base evaluation and
  no judge model: `must_include` patterns, evidence quotes located as character spans,
  and the answer checks. The acceptance gate and the headline both use this score.
- The deterministic score counts an answer as wrong when it states the right fact and
  cites another excerpt that also supports it. Two more numbers are therefore reported
  beside the headline and never in place of it: fact accuracy without the citation
  condition, and a graded score for which the teacher reads the baseline and final test
  answers, blind to their origin, after teaching has ended.
- The test split of the base evaluation is run twice for the headline: before the first
  call to the teacher and after the loop has stopped. The teacher's first call is refused
  by code until the baseline file exists.
- Every call to the teacher passes a budget guard that prices the worst case before the
  call and writes the real cost to a ledger after it.

## Consequences

- Coaching costs calls: every search step is one more completion by the local model per
  question. The report states latency and calls per question before and after.
- A playbook is tied to this corpus and this answer model. The vocabulary notes map
  users' words to these guides' terms, and the wording was accepted for this model.
- The practice questions come from the same teacher that coaches. They are checked by
  code (verbatim, unique evidence; patterns satisfied by the model answer; the paraphrase
  word rule), and the claim rests on the base test split, which the teacher did not
  write and does not see during teaching.
- What coaching cannot fix is left measurable. The report gives the share of answerable
  questions for which the evidence reached the prompt, and accuracy among those. If the
  second number stays low after coaching while the first is high, the remaining errors
  are in how the model reads and writes, and that is the case for fine-tuning. If the
  first number is the bound, training the answer model would not move it; the retriever
  would have to change.
- The teacher's output is used to write instructions and examples for another model, not
  to change any model's weights.
