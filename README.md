# DevTriage

A local-first project to help maintainers find earlier GitHub issues describing the same problem. Recommendations will require human review. The current implementation covers Week 1 through Day 2, source acquisition, inspection and cleaning. No models or evaluation results yet. The incremental budget is $0.

## Run locally

From the project root on Ubuntu with Python 3.12 and uv, create the environment once.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name devtriage --display-name "Python (DevTriage)"
uv pip check
```

On this laptop the environment already exists. Start here.

```bash
source .venv/bin/activate
python -m src.cli doctor
python -m src.cli data download
pytest -q
ruff check .
```

The doctor prints hardware, versions and safety settings. The download command checks an existing snapshot first. For a cache-only check use `python -m src.cli data download --offline`. With a separate copy of the pinned CSV, use `--source path/to/file.csv`. No token is needed. Override the default TOML with `--config` before the subcommand or set `DEVTRIAGE_CONFIG` in a local .env.

Open [Notebook 01](notebooks/01_data_exploration.ipynb) in VS Code or run `jupyter lab`. Choose Python (DevTriage) and run all cells. It checks the manifest, displays the raw schema and shows three redacted pairs.

## Source and limits

[Primordic IssueDupesLite](https://huggingface.co/datasets/primordic/IssueDupesLite/tree/902b5805afa93e8cb018bd3c860c0f3eba55029e) lists CC BY-SA 4.0. The [configuration](configs/default.toml) pins the revision and CSV checksum. The downloader preserves all 13 fields as strings in `data/raw/issuedupes/<revision>/pairs.jsonl` with a sibling `manifest.json`. The observed 10,000 rows span 1,000 repository names. Keep raw files local. Duplicate links need review and dates determine which issue came first. Closing comments must stay out of search inputs.

See [progress](reports/PROGRESS.md), [environment](reports/environment.json), [decisions](reports/DECISIONS.md) and [costs](reports/COST_LEDGER.md).

## Day 2 · Clean and inspect the source

From the activated environment, run the following offline commands after source acquisition.

```bash
python -m src.cli data preprocess
python -m src.cli data audit --sample 30
```

The first command prints the verified package path and counts. The second checks local judgments under `data/audit/` or creates a pending template if absent. Each `source_row` is a zero-based index into the pinned raw file. The command preserves existing reviews. Notebook 01 sections 3 and 4 run the same functions and plot the results.

[Data card](reports/DATA_CARD.md) · [Source charts](reports/figures/day2-source.png)

The 9,930 retained edges are unsplit source labels. Only cleaned title and body are search inputs. Reserve replay repositories before allocating training and evaluation data.
