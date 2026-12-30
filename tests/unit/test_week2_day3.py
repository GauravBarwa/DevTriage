import json
from pathlib import Path

import nbformat
import numpy as np
import pytest

from src.config import load_config
from src.embeddings import DIM, EmbeddingConfig, check_vectors, corpus_vectors, model_snapshot
from src.evaluation import Document, evaluate_variant, replay_query
from src.retrieval import ExactIndex


def unit(x=1, y=0):
    a = np.zeros(DIM, dtype=np.float32)
    a[:2] = [x, y]
    return a


def test_exact_order_and_mask():
    index = ExactIndex(
        ["self", "z", "a", "opposite"], np.stack([unit(), unit(0, 1), unit(0, 1), unit(-1)])
    )
    query = unit()[None, :]
    allowed = ["opposite", "z", "a"]
    assert index.search(query, 1, allowed)[0].issue_id == "a"
    assert [m.score for m in index.search(query, 5, allowed)] == [0, 0, -1]
    assert index.search(query, 2, []) == []
    for ids in [["unknown"], ["a", "a"]]:
        with pytest.raises(ValueError):
            index.search(query, 1, ids)
    with pytest.raises(ValueError):
        index.search(query, 0, allowed)
    with pytest.raises(ValueError):
        ExactIndex(["a", "a"], np.stack([unit(), unit()]))


@pytest.mark.parametrize(
    "bad", [unit(0), unit(np.nan), unit(2), unit()[:-1], unit().astype(float)]
)
def test_bad_vectors(bad):
    with pytest.raises(ValueError):
        check_vectors(bad[None, :], 1)


class FakeEncoder:
    config = EmbeddingConfig(**load_config(Path("configs/default.toml")).embedding)
    fingerprint = "fixture"
    calls = 0

    def encode(self, texts, *, progress=False):
        self.calls += 1
        return np.stack([unit() if t == "same" else unit(0, 1) for t in texts])

    def token_lengths(self, texts):
        return [len(t) for t in texts]


def test_cache_identity_and_corruption(tmp_path):
    encoder = FakeEncoder()
    docs = {"z": "same", "a": "x" * 300}

    def build(snapshot="v1"):
        return corpus_vectors(encoder, docs, tmp_path, snapshot)

    vectors, info = build()
    assert np.array_equal(vectors[0], unit(0, 1))
    assert not info["hit"] and info["truncated"] == 1
    assert build()[1]["hit"] and encoder.calls == 1
    assert not build("v2")[1]["hit"]
    docs["a"] = "changed"
    assert not build()[1]["hit"]
    encoder.fingerprint = "new"
    _, meta = build()
    assert not meta["hit"]
    (tmp_path / meta["key"] / "vectors.npy").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        build()


def test_replay_filters_before_dense_ranking():
    def doc(i, day, repo="demo/repo"):
        return Document(
            repo=repo, number=i, created_at=f"2024-01-0{day}T00:00:00Z", text="same"
        )

    docs = [doc(1, 1), doc(2, 2), doc(3, 2), doc(4, 3), doc(5, 1, "different/repo")]
    corpus = {d.issue_id: d for d in docs}
    index = ExactIndex(list(corpus), np.stack([unit(0, 1)] + [unit()] * 4))
    result = replay_query(docs[1], corpus, k=1, dense=(FakeEncoder(), index))
    assert result["eligible_count"] == 1
    assert result["candidates"] == [{"issue_id": docs[0].issue_id, "rank": 1, "score": 0.0}]


def test_offline_pins(monkeypatch, tmp_path):
    import huggingface_hub

    def snapshot(**kwargs):
        assert kwargs["local_files_only"] and kwargs["token"] is False
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    cfg = FakeEncoder.config
    assert cfg.revision == json.loads(Path("configs/minilm.json").read_text())["revision"]
    with pytest.raises(ValueError, match="revision"):
        model_snapshot(cfg.model_copy(update={"revision": "a" * 40}))
    with pytest.raises(ValueError, match="Missing or changed"):
        model_snapshot(cfg)
    for bad in [
        {"normalize": False},
        {"device": "cuda"},
        {"batch_size": 0},
        {"max_tokens": 257},
    ]:
        with pytest.raises(ValueError):
            EmbeddingConfig(**{**cfg.model_dump(), **bad})
    with pytest.raises(ValueError):
        evaluate_variant(None, "M2", split="final")


def test_day3_notebook():
    book = nbformat.read("notebooks/week2/day3_minilm.ipynb", 4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type == "code":
            assert not cell.outputs
            compile(cell.source, "day3_minilm.ipynb", "exec")
