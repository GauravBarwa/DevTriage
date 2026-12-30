# Local setup and data preparation

From the project root on Ubuntu with Python 3.12 and uv, create the environment once.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cpu -r requirements.txt
python -m ipykernel install --sys-prefix --name devtriage --display-name "Python (DevTriage)"
uv pip check
```

With the environment installed, run these checks.

```bash
source .venv/bin/activate
python -m src.cli doctor
python -m src.cli data download
pytest -q
ruff check .
```

The doctor prints hardware, versions and safety settings. The download command checks an existing snapshot first. For a cache-only check use `python -m src.cli data download --offline`. With a separate copy of the pinned CSV, use `--source path/to/file.csv`. No token is needed. Override the default TOML with `--config` before the subcommand or set `DEVTRIAGE_CONFIG` in a local .env.

Open the [Week 1 notebooks](../notebooks/week1/README.md) in VS Code or run `jupyter lab`. Choose Python (DevTriage). Each day runs in a fresh kernel with the required files on disk. [Day 1](../notebooks/week1/day1_source_audit.ipynb) checks the manifest, displays the raw schema and shows three redacted pairs.

## Source and limits

[Primordic IssueDupesLite](https://huggingface.co/datasets/primordic/IssueDupesLite/tree/902b5805afa93e8cb018bd3c860c0f3eba55029e) lists CC BY-SA 4.0. The [configuration](../configs/default.toml) pins the revision and CSV checksum. The downloader preserves all 13 fields as strings in `data/raw/issuedupes/<revision>/pairs.jsonl` with a sibling `manifest.json`. The observed 10,000 rows span 1,000 repository names. Keep raw files local. Duplicate links need review and dates determine which issue came first. Closing comments must stay out of search inputs.

## Day 2 · Clean and inspect the source

From the activated environment, run the following offline commands after source acquisition.

```bash
python -m src.cli data preprocess
python -m src.cli data audit --sample 30
```

The first command prints the verified package path and counts. The second checks local judgments under `data/audit/` or creates a pending template if absent. Each `source_row` is a zero-based index into the pinned raw file. The command preserves existing reviews. [Day 2](../notebooks/week1/day2_data_cleaning.ipynb) runs the same functions and plots the results.

[Data card](../reports/DATA_CARD.md) · [Source charts](../reports/figures/day2-source.png)

The 9,930 retained edges are unsplit source labels. Only cleaned title and body are search inputs. Reserve replay repositories before allocating training and evaluation data.

## Day 3 · Public issue histories

[Replay settings](../configs/repositories.toml) reserve beartype/beartype for development and dremin/RetroBar for final evaluation. Both are excluded from the supervised split. [Day 3](../notebooks/week1/day3_github_history.ipynb) reads the pinned local files. Verify either history without network access.

```bash
python -m src.cli data fetch --replay dev --offline
python -m src.cli data fetch --replay final --offline
```

To collect new snapshots after downloading IssueDupesLite, use the following commands. Repeating a live fetch creates a new timestamped folder. A fresh checkout must either restore the original private local snapshots or deliberately update each snapshot ID and manifest_sha256 in the TOML for a new experiment. Get the hash with `sha256sum <folder>/manifest.json`. New acquisitions can differ from these results.

```bash
python -m src.cli data fetch --replay dev --dry-run
python -m src.cli data fetch --replay dev
python -m src.cli data fetch --replay final
```

For a small standalone probe use `python -m src.cli data fetch --repo pandas-dev/pandas --max-pages 1`. Pages run oldest first. The cap counts mixed GitHub pages including pull requests. The client rejects private repositories, redirects and unsafe identifiers. A long rate-limit delay stops collection. Wait for reset before retrying.

Under `data/raw/github/<owner>__<repo>/<snapshot>/`, issues.jsonl stores source fields, features.jsonl stores sanitized text with identity and timestamps, comments.jsonl holds annotation evidence, and manifest.json records coverage and checksums. Keep all four files local. The only search inputs are sanitized title and body.

### Optional GitHub token

Public reads work without credentials. For repeated collections, follow [GitHub's fine-grained token guide](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens). In Settings → Developer settings → Personal access tokens → Fine-grained tokens, choose Generate new token. Select your personal account, a short expiration and Public repositories (read-only). Leave additional permissions disabled. Generate and copy once. From the project root use `cp -n .env.example .env` and `chmod 600 .env`, then set GITHUB_TOKEN in that local file using your editor. Never share the value in chat, shell history or notebook cells. Existing environment variables take precedence.

## Day 4 · Split the pairs and build the development replay

From the activated environment with the pinned local snapshots, run these offline commands.

```bash
python -m src.cli data prepare --seed 42
python -m src.cli benchmark build --config-id replay-v1
```

The first command prints the split package path under `data/processed/<source>/splits/<id>/`. Each group has a separate JSONL file. Only text_a and text_b are model inputs. Leave test_pairs.jsonl closed during development. The second command prepares or verifies `data/benchmark/replay-v1/dev/`. [Day 4](../notebooks/week1/day4_splits_and_replay.ipynb) displays aggregate counts, training chronology and ambiguous development examples.

On a fresh machine, the separate review files under `data/audit/replay-v1/comments/` are also needed. Restore the original local evidence for an exact replay. For new evidence only, `python -m src.cli benchmark build --config-id replay-v1 --fetch-review-threads` requests missing public threads. Recheck the provisional judgments if evidence has changed. Keep existing artifacts immutable and version any revised benchmark separately.

See [the review notes](../configs/replay-v1-dev.jsonl), [final sampling plan](../configs/replay-v1-final.toml) and [data card](../reports/DATA_CARD.md). No final query set has been labeled or scored.

## Day 5 · Verify the local package

[Day 5](../notebooks/week1/day5_validation.ipynb) runs the offline integrity checks. With the original snapshots, raw manifest and review files restored, run from the project root in the activated environment.

```bash
python -m src.cli data prepare --seed 42
python -m src.cli benchmark build --config-id replay-v1
python -m src.cli benchmark validate --benchmark replay-v1
python -m src.cli data bundle-plan
```

The first two commands prepare missing artifacts. The final two are read-only. Validation returns JSON and exits successfully only if the local files match the [original checksums](../configs/replay-v1-checksums.json), seeded assignments, snapshot windows, reviewed links and eligible issue history. It checks the development pilot only. A successful result includes `integrity = passed` and `final = blocked_pending_annotation`. No token is required.

A fresh download can change timestamps and content. For exact reproduction preserve the original raw IssueDupesLite manifest, both GitHub snapshots, development review threads and benchmark files locally. A checksum failure means stop and investigate. Restore the pinned inputs or deliberately version a new experiment. Never edit the pins to force a pass.

The output of `python -m src.cli data bundle-plan` lists inputs for later training. Construct a separate sanitized export only after training data review. Allow only train and val_select with their own reduced manifest. Keep calibration, test, replay files, full split manifests, review notes, raw snapshots and credentials local. The plan command neither creates an archive nor contacts a cloud service.

## Week 2 · Day 1 · TF-IDF

With the verified Week 1 artifacts, run from the project root in the activated environment.

```bash
python -m src.cli eval --benchmark replay-v1 --split dev --variants M0
```

The command validates the pinned inputs and prints metrics and a new local folder under `reports/runs/`. Each run contains a manifest, metrics, ID-only rankings with scores and timings, a chart, cost record and summary. The [daily notebook](../notebooks/week2/day1_tfidf.ipynb) uses the same evaluator, creates a separate run and walks through three examples. No token, model download or paid service is needed.

## Week 2 · Day 2 · BM25

Use the same environment and local snapshots as Day 1.

```bash
python -m src.cli eval --benchmark replay-v1 --split dev --variants M0,M1
```

The printed folder contains BM25 results, `comparison.md` and `comparison.png`. Its manifest identifies the fresh TF-IDF reference run. For BM25 alone use `--variants M1`. The [Day 2 notebook](../notebooks/week2/day2_bm25.ipynb) runs both methods independently of the Day 1 notebook. Only the development pilot is enabled.

## Week 2 · Day 3 · MiniLM

Use the CPU installation command above and the verified Week 1 snapshots. On a new machine, populate the public Hugging Face cache once with `python -m src.cli fetch-minilm`. This command requests only the files in [the model lock](../configs/minilm.json) at the recorded revision without a token. With project offline mode enabled it only verifies local files. An existing complete cache needs no download.

Run the development benchmark from the root, or open the [Day 3 notebook](../notebooks/week2/day3_minilm.ipynb) with the DevTriage kernel to compare all three methods.

```bash
python -m src.cli eval --benchmark replay-v1 --split dev --variants M2
```

Evaluation checks model files locally, then builds or verifies `artifacts/indexes/minilm/<key>/vectors.npy` and its manifest. A missing model or failed checksum stops the run. Restore a damaged snapshot from the pinned source before retrying. For a damaged matrix, move just the affected cache folder aside and rerun. The printed `reports/runs/` folder contains the rankings, metrics, chart, costs, summary and model identity. Only the setup command can fetch model files. No issue text is sent to a model service.

Installation references include [PyTorch CPU setup](https://pytorch.org/get-started/locally/) and [Sentence Transformers](https://sbert.net/docs/installation.html).
