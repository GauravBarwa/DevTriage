from pathlib import Path

import pytest

from src.baselines import TfidfRetriever
from src.config import load_config
from src.evaluation import Document, evaluate_variant, replay_query, save_run
from src.metrics import (
    decision_metrics,
    latency_ms,
    pair_metrics,
    reciprocal_rank,
    retrieval_metrics,
)


def test_multi_target_and_missing():
    values = retrieval_metrics(
        {"a": ["x"], "b": ["x", "y", "z"], "c": [], "d": []},
        {"a": {"x", "w"}, "b": {"z"}, "c": {"w"}, "d": set()},
    )
    assert values["positive_queries"] == 3
    assert values["hit@1"] == pytest.approx(1 / 3)
    assert values["recall@1"] == pytest.approx(1 / 6)
    assert values["recall@5"] == 0.5
    assert values["mrr@10"] == pytest.approx((1 + 1 / 3) / 3)
    assert reciprocal_rank([str(i) for i in range(11)], {"10"}) == 0
    assert retrieval_metrics({"q": []}, {})["mrr@10"] is None
    assert retrieval_metrics({}, {})["hit@5"] is None


def test_invalid_measurements():
    with pytest.raises(ValueError):
        retrieval_metrics({}, {"q": {"a"}})
    with pytest.raises(ValueError):
        retrieval_metrics({"q": ["a", "a"]}, {"q": {"a"}})
    with pytest.raises(ValueError):
        latency_ms([-1])
    assert latency_ms([])["p50"] is None
    assert latency_ms([1, 2, 3])["p95"] == pytest.approx(2.9)


def test_decisions():
    metrics = decision_metrics(
        {"a": {"x"}, "b": {"y"}, "c": set(), "d": None, "e": {"i"}},
        {"a": "x", "b": "wrong", "c": "x", "d": "x"},
        {"e"},
    )
    assert metrics["precision"] == metrics["recall"] == pytest.approx(1 / 3)
    assert metrics["unjudged_alerts"] == 1 and metrics["false_alert_rate"] == 1
    assert metrics["coverage"] == 0.8 and metrics["abstention_rate"] == 0.2
    assert pair_metrics([1, 1, 0, 0], [1, 0, 1, 0])["f1"] == 0.5
    assert pair_metrics([], [])["precision"] is None


def test_word_order_ties_and_k():
    docs = {"z": "parser error", "a": "parser error", "b": "error parser"}
    model = TfidfRetriever().fit(docs)
    matches = model.search("parser error", 3, docs)
    assert [m.issue_id for m in matches] == ["a", "z", "b"]
    assert matches[0].score == pytest.approx(1)
    assert matches[0].score > matches[2].score
    assert model.search("parser error", 1, docs) == matches[:1]
    with pytest.raises(ValueError, match="Refit"):
        model.search("parser error", 2, ["a"])


@pytest.mark.parametrize("docs", [{}, {"a": "!!!"}, {"a": "other words"}])
def test_no_overlap(docs):
    model = TfidfRetriever().fit(docs)
    assert model.search("parser", 5, docs) == []
    assert model.search("", 5, docs) == []


def test_future_idf_guard():
    def doc(n, day, text, repo="demo/repo"):
        return Document(repo=repo, number=n, created_at=f"2024-01-0{day}T00:00:00Z", text=text)

    q = doc(3, 3, "parser error")
    docs = [doc(1, 1, "error open"), doc(2, 2, "parser failed"), q]

    def rank():
        return replay_query(q, {d.issue_id: d for d in docs})["candidates"]

    before = rank()
    docs.extend([doc(4, 4, "parser"), doc(5, 3, "parser"), doc(6, 1, "parser", "other/repo")])
    assert rank() == before and len(before) == 2


def test_dev_only():
    cfg = load_config(Path("configs/default.toml"))
    with pytest.raises(ValueError):
        evaluate_variant(cfg, split="final")
    with pytest.raises(ValueError):
        evaluate_variant(cfg, "M3")


def test_no_overwrite(tmp_path):
    (tmp_path / "old").mkdir()
    with pytest.raises(FileExistsError):
        save_run(tmp_path, {"run_id": "old"}, [], {})


def test_average_precision():
    assert pair_metrics([1, 0], [1, 0], [0.8, 0.9])["average_precision"] == 0.5
    assert pair_metrics([0], [0], [0.1])["average_precision"] is None
    with pytest.raises(ValueError):
        pair_metrics([1], [1], [])


def test_cli_blocks_final(monkeypatch):
    import sys

    from src.cli import main

    monkeypatch.setattr(
        sys,
        "argv",
        ["cli", "eval", "--benchmark", "replay-v1", "--split", "final", "--variants", "M0"],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_daily_notebook():
    import nbformat

    book = nbformat.read("notebooks/week2/day1_tfidf.ipynb", 4)
    nbformat.validate(book)
    assert book.metadata.kernelspec.name == "devtriage"
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, "day1_tfidf.ipynb", "exec")
