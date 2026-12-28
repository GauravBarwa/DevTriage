# DevTriage

A local-first project for finding duplicate GitHub issues. The data pipeline is in place. Model evaluation is still ahead.

## Quick start

With Python 3.12 and uv installed, run from the repository root.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -m src.cli doctor
pytest -q
```

## Data

With the [pinned snapshots](docs/setup.md#day-5--verify-the-local-package) in place, run `python -m src.cli benchmark validate --benchmark replay-v1` to check the splits and development pilot offline.

[Data setup](docs/setup.md) · [Exploration notebook](notebooks/01_data_exploration.ipynb) · [Data card](reports/DATA_CARD.md)
