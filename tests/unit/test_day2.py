from pathlib import Path

import pytest

from src.config import load_config
from src.dataset import audit, preprocess, snapshot_path
from src.io_utils import read_jsonl, write_jsonl_atomic
from src.preprocessing import cap_body, clean, feature_text
from src.relations import normalize_pairs

META = {
    "revision": "synthetic",
    "acquired_at": "2026-01-01T00:00:00Z",
    "jsonl_sha256": "synthetic",
    "raw_rows": 1,
}


def pair(a=1, b=2, **changes):
    row = {
        "owner": "Demo",
        "repo": "Parser",
        "name": "Demo/Parser",
        "duplicate_closing_comment": "private closing statement",
    }
    for side, num in (("primary", a), ("duplicate", b)):
        row.update(
            {
                side + "_issue_num": str(num),
                side + "_title": "Parser fails to load",
                side + "_body": None,
                side + "_issue_created_at": f"2020-01-{num:02}T00:00:00Z",
            }
        )
    return row | changes


def prepare(*rows):
    return normalize_pairs(list(rows), META, load_config(Path("configs/default.toml")).data)


def test_unicode_and_code():
    source = "Cafe\u0301\r\n```\r\n  read_csv E123 UnicodeDecodeError\nRevise.##10{Symbol}\n```"
    assert (
        clean(source)
        == "Café\n```\n  read_csv E123 UnicodeDecodeError\nRevise.##10{Symbol}\n```"
    )


@pytest.mark.parametrize(
    "hint",
    [
        "duplicate of #842",
        "Marked as duplicate",
        "Dupe of [old](https://github.com/org/r/issues/9)",
        "Issue 841",
        "/issues/5382",
        "issue#3772",
        "org/repo#222",
        "&#35;345",
    ],
)
def test_hints(hint):
    assert clean(f"read_csv\n{hint}") == "read_csv"


def test_private():
    text = clean(
        "ghp_" + "x" * 30 + "\nuser@example.com\nAuthorization: Bearer abc.def\npassword=hello"
    )
    assert text.splitlines() == ["[REDACTED]"] * 4


def test_truncate():
    source = "head" + "a" * 200 + "\nError E123\n" + "z" * 200 + "tail"
    out = cap_body(source, 100)
    assert (
        len(out) <= 100
        and out.startswith("head")
        and "Error E123" in out
        and out.endswith("tail")
    )
    assert out == cap_body(source, 100)


def test_chain_no_invented_edge():
    batch = prepare(pair(2, 1), pair(2, 3), pair(1, 2), pair(4, 4), pair(5, 6))
    assert len(batch.pairs) == 3
    first, second, third = batch.pairs
    assert first.component_id == second.component_id != third.component_id
    assert first.earlier_id == "demo/parser#1" and first.query_id == "demo/parser#2"
    assert batch.report["excluded"] == {"self_pair": 1, "repeated_pair": 1}
    assert batch.report["reoriented"] == 1


def test_tie_and_title_only():
    batch = prepare(pair(primary_issue_created_at="2020-01-02T00:00:00Z"))
    assert batch.pairs[0].query_id is batch.pairs[0].earlier_id is None
    assert all(i.missing_body for i in batch.issues)
    assert batch.report["nulls"]["body"] == 2


def test_versions():
    batch = prepare(pair(primary_body="first"), pair(1, 3, primary_body="later and longer"))
    assert batch.report["changed_bodies"] == 1
    assert batch.issues[0].body == "first"
    assert not prepare(
        pair(), pair(1, 3, primary_issue_created_at="2022-01-01T00:00:00Z")
    ).pairs


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"primary_title": "x"}, "short_text"),
        ({"name": "x/y"}, "inconsistent_repo"),
        ({"duplicate_issue_num": "-1"}, "invalid_number"),
        ({"primary_issue_created_at": "yesterday"}, "invalid_created_at"),
        ({"primary_body": 42}, "invalid_text"),
    ],
)
def test_reasons(changes, reason):
    batch = prepare(pair(**changes))
    assert not batch.pairs and batch.report["excluded"][reason] == 1


def test_leak_guard():
    batch = prepare(pair(primary_body="A real symptom\nDuplicate of #2"))
    assert (
        feature_text(batch.issues[0].title, batch.issues[0].body)
        == "Parser fails to load\nA real symptom"
    )
    with pytest.raises(ValueError, match="leakage"):
        prepare(pair(primary_body="private closing statement"))


def test_package_and_audit(tmp_path, monkeypatch):
    cfg = load_config(Path("configs/default.toml"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.dataset.verify_snapshot", lambda _: META)
    raw = snapshot_path(cfg) / "pairs.jsonl"
    write_jsonl_atomic(raw, [pair(primary_body="duplicate of #2")])
    folder = preprocess(cfg)
    assert preprocess(cfg) == folder
    assert "duplicate of #2" in raw.read_text()
    output = folder / "issues.jsonl"
    assert (
        "duplicate of #2" not in output.read_text()
        and "private closing" not in output.read_text()
    )
    with pytest.raises(ValueError):
        audit(cfg, 2)
    path = Path(audit(cfg, 1)["path"])
    notes = list(read_jsonl(path))
    assert notes[0]["judgement"] == "pending"
    notes[0].update(judgement="related", reason="Different triggers")
    write_jsonl_atomic(path, notes)
    assert audit(cfg, 1)["counts"] == {"related": 1}
    output.write_text("corrupt")
    with pytest.raises(ValueError, match="mismatch"):
        preprocess(cfg)
