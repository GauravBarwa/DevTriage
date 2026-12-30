# DevTriage data card · Week 1

[Primordic IssueDupesLite](https://huggingface.co/datasets/primordic/IssueDupesLite/tree/902b5805afa93e8cb018bd3c860c0f3eba55029e) lists CC BY-SA 4.0. The local acquisition on 2026-12-22 used revision `902b5805afa93e8cb018bd3c860c0f3eba55029e`. Keep issue text and review files local. Check source terms before redistribution.

## What one row means

The raw file has repository identifiers, two issue numbers, titles, bodies and creation times, plus a closing comment and its timestamp. A link records a reported relationship. It cannot establish a common root cause. Each of 1,000 repositories contributes ten rows, so the sample cannot estimate the frequency of duplicates in live traffic.

![Raw character lengths and chronology](figures/day2-source.png)

| Measurement | Observed |
|---|---:|
| Raw rows / issue occurrences | 10,000 / 20,000 |
| Blank titles / blank bodies | 0 / 392 |
| Null title or body fields in CSV conversion | 0 |
| Occurrences matching annotation patterns | 84 |
| Median / 95th percentile / maximum characters | 592 / 4,514.3 / 205,128 |
| Earlier / later / tied primary timestamps | 8,420 / 1,529 / 51 |
| Excluded self-links / repeated unordered pairs / too short | 43 / 20 / 7 |
| Retained source edges / repositories | 9,930 / 1,000 |
| Distinct retained issues / components | 19,080 / 9,150 |
| Missing bodies / truncated bodies among retained issues | 370 / 87 |
| Reoriented edges / retained ties | 1,515 / 8 |

Title script counts overlap. Of 20,000 occurrences, 19,903 contain Latin letters, 270 Han, 13 Hangul, 7 Arabic, 4 Cyrillic and 2 Kana. Script presence is a rough language clue. Technical identifiers can contain Latin letters in any language.

## Rules and files

- `issues.jsonl` contains one record per lowercase repository and positive issue number. The first valid occurrence in the pinned file wins. Across 19,094 identities after excluding self-links, no changed bodies or titles were found. Conflicting creation dates would exclude incident pairs. Current text may contain later edits.
- Normalize NFC and line endings, decode HTML entities, preserve code fences and indentation, redact likely credentials and email addresses, remove explicit duplicate lines and issue references. Keep up to 24,000 body characters with space for the beginning, selected error or reproduction lines and the tail. Each endpoint needs ten cleaned characters excluding redaction placeholders. A useful title can stand alone.
- Only title and body enter `feature_text`. Checks found no residual recognized references, explicit paired issue numbers in the tested formats or exact paired closing comments of at least 15 characters. Pattern matching can miss obfuscated secrets, indirect clues or paraphrases and can remove useful references. Never publish these files as guaranteed anonymous.
- `pairs_positive.jsonl` stores one labeled edge per unordered pair with source row, revision, component and chronological IDs. The later issue is the query. Eight ties have no direction and are ineligible for replay. The other 9,922 edges have a time order. This count does not establish replay coverage.
- Components range from two to ten issues. Of 9,150 components, 611 have more than two members. A path between issues informs grouping only. The file contains no inferred transitive labels.
- `preprocessing_report.json` records counts. `manifest.json` binds them to input, code, configuration and output hashes.

## Review and limits

Seed 42 selected 30 raw rows without replacement. The assistant read titles and body excerpts, recording reasons locally. Thirteen looked like duplicates, thirteen appeared related and four remained unknown. These are provisional judgments with source labels visible. No human adjudication has occurred. A timer report's generic title concealed a matching counter-reset symptom. Two order creation failures instead involved different operations and errors. The review leaves source labels unchanged.

No negatives, splits, benchmark or model scores exist yet. Never infer negative labels from missing links or ambiguous reviews. Later work needs independently reviewed negatives, replay repository reservations, group and text-copy checks and coverage estimates. Public text may have appeared in pretrained models.

## Day 3 · Public GitHub history, acquired 2026-12-23

| Role | Public source | Pages | Mixed rows | PRs scanned | Issues in window | Query interval issues | Earlier targets present | Linked comments by affiliated accounts, counted by query |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Development | [beartype](https://github.com/beartype/beartype) | 5 | 500 | 63 | 386 | 325 | 10/10 | 10/10 |
| Final reservation | [RetroBar](https://github.com/dremin/RetroBar) | 10 | 1,000 | 290 | 673 | 594 | 10/10 | 8/10 |

The final fetched pages extend beyond the exclusive end dates. This accounts for 51 and 37 additional non-PR rows outside the windows. Both runs reached the cutoff without repeated issue IDs. Deleted or transferred issues may be absent and present-day text can include later edits. All snapshots are approximate.

The evidence check looks for “duplicate” and the expected issue reference in one of the first 100 comments per selected query. Any author matched 10 development and 9 final queries. The affiliated subset requires GitHub OWNER, MEMBER or COLLABORATOR. Association and word matches do not prove endorsement. No adjudicated negatives or verified benchmark totals yet. Additional annotation is needed for the target sample sizes.

## Day 4 · Repository-held-out splits

| Partition | Repositories | Positive source pairs | Components |
|---|---:|---:|---:|
| Training | 798 | 7,928 | 7,325 |
| Validation for model selection | 50 | 493 | 432 |
| Validation for calibration | 50 | 498 | 466 |
| Sealed pair test | 100 | 991 | 912 |
| Total | 998 | 9,910 | 9,135 |

Of 9,930 retained edges, 20 belong to the two replay repositories and were excluded. We found zero matching normalized full texts across source repositories and removed zero additional edges for copy overlap. Case folding and collapsing whitespace detect exact copies under that normalization. Near copies and prior exposure during foundation model pretraining remain possible. Source labels are unverified positives. No classifier negatives have been manufactured.

Seed 42 shuffles sorted repository IDs. The 30 repositories inspected on Day 2 go to training first, preserving the shuffled order within groups. Each split file is hashed and read back to check repository, component, issue, pair and text separation. The replay corpora supply blocked text hashes. The pair test and RetroBar replay are distinct holdouts.

![Training chronology](figures/day4-train.png)

## Development replay v1

The corpus includes all 386 collected beartype issues. Query timestamps define strict upper bounds. Candidates must be in the same repository, distinct and earlier. Only cleaned title and body form search text. Each query has 66–321 eligible candidates in this pilot. Treat all text as approximate because edits may postdate creation.

The assistant inspected 10 source-linked cases and a seed-42 sample of 10 other query-window reports drawn without replacement from sorted issue numbers. Review used title and body excerpts, targeted searches over earlier history, labels, references and selected thread evidence. Ten additional first-page threads yielded 39 comments. The initial review used targeted searches. Blinded multi-model review remains pending. The small sample is for pipeline checks only.

| Judgment | Count | Treatment |
|---|---:|---|
| Duplicate | 5 | Specific supported earlier target in qrels |
| No known duplicate | 4 | Reviewed within bounded history, no positive qrel |
| Related | 6 | Excluded from both classes |
| Unknown | 5 | Excluded from both classes |

A duplicate requires matching behavior and an explicit affiliated link. A qualified link or a shared umbrella tracker can be insufficient. No known duplicate means a search found no supported match within scope. Never infer this from missing labels or empty qrels. Missing, tied or future targets yield coverage exclusions. None of the five accepted links required exclusion.

The local corpus and queries contain no judgment fields. Judgments store reasons, links and provisional status. Qrels contain query_id, target_id, relevance and provenance. The [final plan](../configs/replay-v1-final.toml) fixes sampling rules for the separate RetroBar holdout. It requires additional evidence and human review before final query and qrel sealing. No retrieval metrics, threshold decisions or final examples were used for selection.

## Week 1 verification · 2026-12-28

The [offline validation check](../docs/setup.md#day-5--verify-the-local-package) confirms the saved partitions and the development pilot match their pinned inputs. Recreating the packages after source changes produced the same 12 data, allocation and report file hashes across the processed source, split and replay folders. Manifest IDs may change with code or acquisition metadata.

A human reviewer assessed the summary of [beartype #205](https://github.com/beartype/beartype/issues/205#issuecomment-1383378214) and [#198](https://github.com/beartype/beartype/issues/198) as unknown because the evidence was insufficient. The provisional review agreed. The case stays excluded. This was one review of an ambiguous development case. It does not validate the other judgments or establish an agreement rate.

The engineering gate permits development-only baseline work. The final replay remains blocked pending further annotation and human adjudication. Its criteria and snapshot are pinned. Final queries and relevance judgments have not been sealed. No final results or model quality estimates are available.
