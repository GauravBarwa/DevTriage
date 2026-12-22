# IssueDupesLite · Day 2 draft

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
