# Week 2 Day 1 · TF-IDF development pilot

On the five provisional beartype queries with an earlier target, M0 retrieved one target in the first five suggestions and three in the first ten. Each query has one known target, so Hit and macro Recall coincide. One changed outcome moves either rate by 20 percentage points. The sample cannot support a general performance claim.

| k | Hits | Hit@k | Recall@k |
|---|---:|---:|---:|
| 1 | 1/5 | 0.20 | 0.20 |
| 5 | 1/5 | 0.20 | 0.20 |
| 10 | 3/5 | 0.60 | 0.60 |
| 20 | 3/5 | 0.60 | 0.60 |

![Hit and recall at four cutoffs](figures/week2-day1-tfidf.png)

**MRR@10 was 0.25.** In query order the reciprocal ranks were 1, 0, 0, 1/8 and 1/8. Missing the first ten contributes zero. Four reviewed queries with no known duplicate contributed to latency only. Week 1 excluded six related and five unknown cases. No binary classifier or alert policy was evaluated.

## Method

The [development corpus](DATA_CARD.md) has 386 reports. Each query could search 66–321 strictly earlier issues from the same repository. We excluded the query itself and fitted a fresh scikit-learn TfidfVectorizer on that history. M0 uses default lowercase word tokenization, unigrams and bigrams, smoothed inverse document frequency and L2 normalization. Only positive cosine scores are returned, ordered by descending score and then ascending issue ID, capped at 20. Current text may include later edits. The chronology rule protects document eligibility and term statistics but cannot undo edits.

## Examples inspected after the run

| Query | First suggestion | Known target | Interpretation |
|---|---|---|---|
| #89 | #56 | #56 at rank 1 | Both reports include dataclass decorator examples. |
| #168 | #102 | #117 at rank 8 | The linked reports discuss generic method resolution and protocol inheritance. The first result concerns keyword arguments. |
| #97 | #30 | #71 outside top 20 | The query shows a failing union expression. Its target names PEP 604. Different wording may contribute to this miss. |

## Reproduction and timing

The [CLI command](../docs/setup.md#week-2--day-1--tf-idf) produced run `20261228T113730091625Z-M0-00e1e535f7` on 2026-12-28. Input validation and loading took 3.18 seconds. Across nine successful CPU replays, p50 was 78.85 ms and p95 was 179.57 ms. Median fit time was 75.98 ms and median search time 2.39 ms. The first query took 56.63 ms. Timings exclude startup and report writing. History sizes vary, so this is a small workload observation.

A separate fresh-kernel run `20261228T113833833408Z-M0-00e1e535f7` reproduced the exact same ranks, IDs and scores. Both used replay-v1 manifest SHA-256 `851505a9d1ef32a186e5809166f3f249217c1f5a8143f8e03cf19ec5fffeb6e0`. Run manifests record source hashes because the Git head preceded uncommitted implementation changes. No holdout scoring, model selection or paid requests occurred.

## Week 2 Day 2 · BM25 versus TF-IDF

**BM25 did not improve Hit@5.** Both found one of five targets, on different queries. BM25 placed fewer targets in the first ten. With only five provisional links we cannot select a winner.

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | Recall@5 | MRR@10 | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 TF-IDF | 0.20 | 0.20 | 0.60 | 0.60 | 0.20 | 0.25 | 80.98 | 177.26 |
| M1 BM25 | 0.00 | 0.20 | 0.40 | 0.40 | 0.20 | 0.12 | 29.64 | 66.31 |

![Development retrieval by cutoff and reciprocal rank](figures/week2-day2-bm25.png)

| Query → known target | M0 rank | M1 rank | M1 first suggestion |
|---|---:|---:|---|
| #89 → #56 | 1 | 10 | #7 |
| #95 → #81 | >20 | >20 | #68 |
| #97 → #71 | >20 | >20 | #69 |
| #168 → #117 | 8 | >20 | #69 |
| #414 → #364 | 8 | 2 | #226 |

For #414 both #226 and #364 contain `BeartypeDecorHintForwardRefException`. An exact exception match alone cannot identify the linked issue. Even though #168 and #117 both contain `BeartypeDecorHintPep484Exception`, M1 missed the target in its top 20. Each method recovered one known link in 25 displayed slots across the five positives, giving known-link precision@5 of 0.04. Other matches may be unjudged. This does not measure alert precision.

M1 uses rank-bm25 0.2.2 BM25Okapi with k1 1.5, b 0.75 and epsilon 0.25. NFC-normalized lowercase words retain digits and underscores. Dotted names also contribute their components. We keep repeated terms. Both methods use the same sanitized text, positive scores only, and identical tie and chronology rules. Their tokenization differs, so the comparison measures both tokenization and scoring.

The [paired command](../docs/setup.md#week-2--day-2--bm25) produced M0 `20261228T114307983356Z-M0-00e1e535f7` and M1 `20261228T114312708065Z-M1-00e1e535f7` on the Day 1 benchmark. The evaluator checked each sorted history by SHA-256. All nine CPU replays per method succeeded. The timing columns include eligibility, fit and search. Process peak RSS reached 309,224 KiB at M0 and 343,852 KiB at M1, cumulative within the same process. Run order and caching may affect timings. These figures cannot isolate index memory or establish a general speed advantage.
