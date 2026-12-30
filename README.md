# DevTriage

A local-first project for finding duplicate GitHub issues. [TF-IDF, BM25 and MiniLM](reports/EVALUATION.md) run on a small development pilot.

## Quick start

With Python 3.12 and uv installed, run from the repository root.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cpu -r requirements.txt
python -m src.cli doctor
pytest -q
```

## Data

With the [pinned snapshots](docs/setup.md#day-5--verify-the-local-package) in place, run `python -m src.cli benchmark validate --benchmark replay-v1` to check the splits and development pilot offline.

[Data setup](docs/setup.md) · [Week 1 notebooks](notebooks/week1/README.md) · [Week 2 Day 1](notebooks/week2/day1_tfidf.ipynb) · [Day 2](notebooks/week2/day2_bm25.ipynb) · [Day 3](notebooks/week2/day3_minilm.ipynb) · [Data card](reports/DATA_CARD.md)
