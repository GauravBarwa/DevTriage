import json

import nbformat
import pytest

from src.baselines import BM25Retriever, technical_tokens
from src.evaluation import Document, compare_runs, evaluate_variant, replay_query
from src.io_utils import sha256_file


def test_identifiers():
    assert technical_tokens("pandas.read_csv() UnicodeDecodeError E123 Cafe\u0301!") == [
        "pandas.read_csv",
        "pandas",
        "read_csv",
        "unicodedecodeerror",
        "e123",
        "café",
    ]


def test_exact_code_and_tie():
    docs = {"z": "E123", "a": "E123", "c": "E1234", "d": "E124", "b": "other"}
    engine = BM25Retriever().fit(docs)
    matches = engine.search("e123", 20, docs)
    assert [m.issue_id for m in matches] == ["a", "z"]
    assert engine.search("e123", 1, docs) == matches[:1]
    with pytest.raises(ValueError, match="Refit"):
        engine.search("E123", 2, ["a"])
    with pytest.raises(ValueError):
        engine.search("E123", 0, docs)
    assert engine.search("", 2, docs) == []
    assert engine.fit({}).search("E123", 1, []) == []


@pytest.mark.parametrize(
    "docs",
    [{}, {"a": "...!"}, {"a": "other"}, {"a": "parser"}, {"a": "parser", "b": "unrelated"}],
)
def test_no_positive_evidence(docs):
    assert BM25Retriever().fit(docs).search("parser", 5, docs) == []


@pytest.mark.parametrize(("k1", "b"), [(0, 0.5), (float("inf"), 0.5), (1, -1), (1, 1.1)])
def test_invalid_params(k1, b):
    with pytest.raises(ValueError):
        BM25Retriever(k1, b)


def test_only_history_affects_bm25():
    def doc(n, day, text, repo="demo/repo", **extra):
        return Document(
            repo=repo, number=n, created_at=f"2024-01-0{day}T00:00:00Z", text=text, **extra
        )

    with pytest.raises(ValueError, match="Pull requests"):
        doc(9, 1, "E123", pull_request={})
    q = doc(4, 4, "E123")
    docs = [doc(1, 1, "E123"), doc(2, 2, "other"), doc(3, 3, "third")]

    def replay():
        return replay_query(q, {d.issue_id: d for d in docs}, retriever=BM25Retriever())

    before = replay()
    docs.extend([q, doc(5, 4, "E123"), doc(6, 5, "E123"), doc(7, 1, "E123", "another/repo")])
    after = replay()
    assert after["eligible_count"] == 3
    assert before["candidates"] == after["candidates"]
    assert [m["issue_id"] for m in after["candidates"]] == ["demo/repo#1"]
    with pytest.raises(ValueError):
        evaluate_variant(None, "M1", split="final")


def test_comparison_refuses_different_history(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    for p in (stage, tmp_path):
        (p / "predictions.jsonl").write_text(
            json.dumps({"query_id": "q", "eligible_sha256": p.name}) + "\n"
        )
    (tmp_path / "metrics.json").write_text("{}")
    manifest = dict.fromkeys(
        ["benchmark_sha256", "inputs", "split", "config_sha256", "k", "source_sha256"], "same"
    )
    manifest.update(
        variant="M0",
        files={
            name: sha256_file(tmp_path / name) for name in ("predictions.jsonl", "metrics.json")
        },
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="histories differ"):
        compare_runs(tmp_path, stage, {**manifest, "variant": "M1"}, {})


def test_daily_notebook():
    book = nbformat.read("notebooks/week2/day2_bm25.ipynb", 4)
    nbformat.validate(book)
    assert book.metadata.kernelspec.name == "devtriage"
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, "day2_bm25.ipynb", "exec")
