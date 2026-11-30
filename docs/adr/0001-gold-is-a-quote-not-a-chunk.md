# ADR 0001: Gold is an evidence quote in the parsed text, not a chunk id

Status: accepted, 2026-12-01

## Context

The repository compares two ways of chunking the same documents. A retrieval metric
needs to know, for each question, which retrieved chunks are right. The usual way is to
label chunk ids. That cannot work here: the two strategies produce different chunks, a
label made for one says nothing about the other, and any change to the chunker (a new
target size, a fix to table detection) would throw the labels away.

Three ways to define what is right were considered:

1. **Chunk ids per strategy.** Two label sets to keep in step, both void after any
   chunking change. It also invites writing questions from the chunks, which favours the
   strategy that was looked at.
2. **A judge model** that reads a retrieved chunk and says whether it answers the
   question. No labels to maintain, but the measurement then depends on a second small
   local model, is not repeatable to the last digit, and has no ground truth of its own.
3. **Character spans of verbatim quotes.** Each question carries one or more short
   quotes copied from the parsed text. A quote resolves to a character span in the
   document. A chunk is relevant when it is from the same document and its span covers
   the quote completely.

## Decision

Option 3. `eval/questions.yaml` stores the quotes. `ragbench.evalset.locate_evidence`
turns each into `(document, start, end)`, and `ragbench.scoring.covers` is the whole
relevance rule. Every chunk already stores its character span, because both chunkers
keep `body == text[char_start:char_end]`.

A unit test checks that every quote occurs exactly once in the parsed snapshot. A quote
that occurred twice would make two different passages count as the same evidence.

A multi-section question has two quotes from two sections and is a hit at k only when
both are covered within the top k. For the other kinds one covering chunk is enough.

Answers are scored the same way, without a judge: each answerable question lists
`must_include` patterns (a number, an identifier, a yes or no), and an answer "contains
the expected fact" when it matches all of them. A second check asks whether the answer
cited an excerpt that covers the quote.

## Consequences

- The same gold serves any chunking. Adding a third strategy needs no new labels.
- The definition is strict in one direction. A chunk that holds the answer in other
  words, or that holds half of a quote cut by a window boundary, does not count. The
  fixed-window baseline overlaps its windows by 40 words, which keeps most quotes whole
  in at least one window.
- A larger chunk covers a quote more easily. Chunk sizes are therefore reported next to
  every comparison, and the section target was chosen among sizes close to the
  baseline's.
- "Contains the expected fact" is a string check. It accepts an answer that states the
  fact inside a wrong sentence and rejects a correct answer phrased in a way the pattern
  did not foresee. The README reports it under that name and not as accuracy.
- The quotes tie the evaluation to one snapshot of the PDFs. AWS rebuilds them daily.
  On another download the evaluation skips the questions whose quote is gone and says
  how many.
