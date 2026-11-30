# Settings chosen on the dev split

Written by `make tune`. Every number here is from the dev split (68 questions: 56 answerable, 12 unanswerable). The test split is not touched by this command.

Chosen: section chunks of 256 tokens, 50 candidates (N), 5 excerpts in the prompt (K), fusion constant 10.

## Section chunk size

Rule: hit@5, then MRR@10, of hybrid+rerank; ties to the smaller size.

| target tokens | chunks | mean tokens | hybrid + rerank hit@5 | hybrid + rerank MRR@10 | dense hit@5 | dense MRR@10 |  |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 19,643 | 249.3 | 71.4% | 0.607 | 60.7% | 0.479 | chosen |
| 384 | 15,827 | 297.3 | 69.6% | 0.589 | 60.7% | 0.448 |  |
| 512 | 14,203 | 325.6 | 58.9% | 0.527 | 60.7% | 0.473 |  |

A larger chunk covers an evidence quote more easily, so hit@k favours larger chunks by construction. The mean size is shown so that the gain can be weighed against it.

## Fusion constant

Rule: MRR@10, then hit@5, of hybrid without rerank; ties to the value closest to 60.

| k | hit@1 | hit@5 | MRR@10 |  |
| --- | --- | --- | --- | --- |
| 10 | 26.8% | 53.6% | 0.381 | chosen |
| 30 | 17.9% | 53.6% | 0.315 |  |
| 60 | 16.1% | 53.6% | 0.304 |  |
| 100 | 14.3% | 53.6% | 0.295 |  |

## Candidates passed to the reranker (N)

Rule: hit@5, then MRR@10, of hybrid+rerank; ties to the smaller N.

| N | hit@1 | hit@5 | MRR@10 |  |
| --- | --- | --- | --- | --- |
| 10 | 51.8% | 60.7% | 0.558 |  |
| 20 | 55.4% | 69.6% | 0.617 |  |
| 30 | 53.6% | 71.4% | 0.605 |  |
| 50 | 51.8% | 73.2% | 0.604 | chosen |

## Excerpts in the prompt (K)

Rule: share of answers that contain the expected fact; ties to the smaller K. The answer model was called for every answerable dev question.

| K | contains the expected fact | refused by the model | flagged by the checks | mean prompt tokens | mean seconds per answer |  |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 67.9% | 16.1% | 14.3% | 1,201 | 1.57 |  |
| 5 | 73.2% | 8.9% | 10.7% | 1,945 | 2.24 | chosen |
| 8 | 73.2% | 10.7% | 12.5% | 2,845 | 3.07 |  |

## Abstention cut-offs

Rule: refuse the most unanswerable questions while wrongly refusing at most 5% of the answerable ones; ties to the lower cut-off. One cut-off per configuration, on that configuration's own signal.

| configuration | signal | cut-off | unanswerable refused | answerable wrongly refused | balanced rule: cut-off | balanced rule: unanswerable refused | balanced rule: answerable wrongly refused |
| --- | --- | --- | --- | --- | --- | --- | --- |
| page_window, dense | dense | 0.5038 | 3 of 12 | 1 of 56 | 0.6464 | 10 of 12 | 24 of 56 |
| page_window, dense, rerank | rerank | -5.6132 | 1 of 12 | 1 of 56 | 2.5762 | 12 of 12 | 24 of 56 |
| page_window, keyword | keyword | 0.9500 | 2 of 12 | 0 of 56 | 3.4500 | 10 of 12 | 35 of 56 |
| page_window, keyword, rerank | rerank | -6.2203 | 1 of 12 | 1 of 56 | 2.6263 | 12 of 12 | 36 of 56 |
| page_window, hybrid | dense | 0.5038 | 3 of 12 | 1 of 56 | 0.6464 | 10 of 12 | 24 of 56 |
| page_window, hybrid, rerank | rerank | -7.7967 | 0 of 12 | 0 of 56 | 2.6263 | 12 of 12 | 24 of 56 |
| section, dense | dense | 0.4835 | 3 of 12 | 0 of 56 | 0.5621 | 5 of 12 | 5 of 56 |
| section, dense, rerank | rerank | -5.9381 | 1 of 12 | 1 of 56 | 3.4128 | 12 of 12 | 25 of 56 |
| section, keyword | keyword | 1.4500 | 3 of 12 | 2 of 56 | 1.4500 | 3 of 12 | 2 of 56 |
| section, keyword, rerank | rerank | -5.8858 | 1 of 12 | 2 of 56 | 2.9500 | 12 of 12 | 36 of 56 |
| section, hybrid | dense | 0.4835 | 3 of 12 | 0 of 56 | 0.5621 | 5 of 12 | 5 of 56 |
| section, hybrid, rerank | rerank | -5.7353 | 1 of 12 | 1 of 56 | 3.4128 | 12 of 12 | 25 of 56 |

The balanced rule maximises the share of unanswerable questions refused plus the share of answerable questions kept. It was the first rule tried and is not used: to catch near-miss questions, whose passages score as high as those of answerable questions, it refuses a large share of the answerable ones.

With 12 unanswerable dev questions each cut-off is a coarse estimate. The test split shows how well it carries over.

### The trade-off behind the cap

The same rule at other caps, on the dev scores of two configurations. A higher cap refuses more unanswerable questions and more answerable ones.

page_window, dense (signal: best dense score)

| cap on wrong refusals | cut-off | unanswerable refused | answerable wrongly refused |
| --- | --- | --- | --- |
| 0% | 0.4577 | 2 of 12 | 0 of 56 |
| 5% | 0.5039 | 3 of 12 | 1 of 56 |
| 10% | 0.5344 | 4 of 12 | 3 of 56 |
| 20% | 0.5713 | 5 of 12 | 6 of 56 |
| 30% | 0.6072 | 6 of 12 | 16 of 56 |
| 50% | 0.6464 | 10 of 12 | 24 of 56 |

section, hybrid, rerank (signal: best rerank score)

| cap on wrong refusals | cut-off | unanswerable refused | answerable wrongly refused |
| --- | --- | --- | --- |
| 0% | -6.9858 | 0 of 12 | 0 of 56 |
| 5% | -5.7352 | 1 of 12 | 1 of 56 |
| 10% | -5.7352 | 1 of 12 | 1 of 56 |
| 20% | -3.1725 | 2 of 12 | 10 of 56 |
| 30% | -0.6614 | 6 of 12 | 16 of 56 |
| 50% | 3.4127 | 12 of 12 | 25 of 56 |
