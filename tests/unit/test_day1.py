from datetime import UTC
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.config import load_config
from src.dataset import FIELDS, download_pairs, snapshot_path
from src.io_utils import read_jsonl, sha256_file, write_jsonl_atomic
from src.schemas import IssueRef

DEFAULT = Path("configs/default.toml")


def test_fixture():
    rows = list(read_jsonl(Path("tests/fixtures/issues.jsonl")))
    issues = [IssueRef.model_validate(row) for row in rows]
    assert issues[0].issue_id == "demo/parser#1"
    assert rows[4]["duplicate_of"] == issues[0].number
    assert issues[0].created_at < issues[4].created_at < issues[5].created_at
    assert rows[2]["body"] is None and "pull_request" in rows[3]


@pytest.mark.parametrize(
    "field,value",
    [
        ("repo", "../org"),
        ("repo", "abc/.."),
        ("repo", "https://evil.test"),
        ("repo", "x/y?token"),
        ("number", 0),
        ("created_at", "yesterday"),
        ("created_at", "2020-01-01T12:00:00"),
    ],
)
def test_bad_identity(field, value):
    row = next(read_jsonl(Path("tests/fixtures/issues.jsonl")))
    with pytest.raises(ValueError):
        IssueRef.model_validate(row | {field: value})


def test_utc():
    issue = IssueRef(repo="a/b", number=1, created_at="2024-01-01T03:00:00+03:00")
    assert issue.created_at.tzinfo == UTC and issue.created_at.hour == 0


def test_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing")


@pytest.mark.parametrize(
    "old,new",
    [
        ("paid_api_enabled = false", "paid_api_enabled = true"),
        ("approved_spend = 0.0", "approved_spend = 1.0"),
        ("read_only = true", "read_only = false"),
        ("display_k = 5", "display_k = 21"),
        ('data_dir = "data"', 'data_dir = "../out"'),
        ("[project]", "[oops"),
    ],
)
def test_bad_config(tmp_path, old, new):
    path = tmp_path / "invalid.toml"
    path.write_text(DEFAULT.read_text().replace(old, new))
    with pytest.raises(ValueError):
        load_config(path)


def test_atomic(tmp_path):
    path = tmp_path / "test.jsonl"
    write_jsonl_atomic(path, [{"title": "日本語"}])
    with pytest.raises(TypeError):
        write_jsonl_atomic(path, [{}, {"bad": object()}])
    assert list(read_jsonl(path)) == [{"title": "日本語"}]
    assert list(tmp_path.iterdir()) == [path]


@pytest.fixture
def settings(tmp_path, monkeypatch):
    cfg = load_config(DEFAULT)
    monkeypatch.chdir(tmp_path)
    return cfg


def test_snapshot(settings, monkeypatch):
    path = Path("source.csv")
    path.write_text(",".join(FIELDS) + "\n" + ",".join(["example"] * len(FIELDS)) + "\n")
    settings.data.dataset_sha256 = sha256_file(path)
    response = Mock()
    response.iter_content.return_value = [path.read_bytes()]
    get = Mock()
    get.return_value.__enter__ = Mock(return_value=response)
    get.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr("src.dataset.requests.get", get)
    info = download_pairs(settings)
    assert info["raw_rows"] == 1 and download_pairs(settings, offline=True) == info
    get.assert_called_once()
    output = snapshot_path(settings) / "pairs.jsonl"
    output.write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        download_pairs(settings)
    assert output.read_text() == "corrupt"


def test_reject_source(settings):
    path = Path("bad.csv")
    path.write_text("changed\n")
    with pytest.raises(FileNotFoundError):
        download_pairs(settings, offline=True)
    with pytest.raises(ValueError, match="checksum"):
        download_pairs(settings, source=path)
    settings.data.dataset_sha256 = sha256_file(path)
    with pytest.raises(ValueError, match="header"):
        download_pairs(settings, source=path)
    assert not snapshot_path(settings).exists()
