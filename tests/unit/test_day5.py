import json
import sys
from pathlib import Path

import pytest

from src import cli, validation
from src.benchmark import Judgment, build_replay_benchmark
from src.config import load_config
from src.dataset import preprocess
from src.github_snapshot import reservations
from src.io_utils import sha256_file
from src.preprocessing import clean, feature_text
from src.splits import validate_splits


def test_missing_source_is_not_rebuilt(tmp_path, monkeypatch):
    settings = load_config(Path("configs/default.toml"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "src.dataset.verify_snapshot",
        lambda _: {"jsonl_sha256": "mock", "revision": "abc", "acquired_at": "now"},
    )
    with pytest.raises(FileNotFoundError, match="data prepare"):
        preprocess(settings, verify_only=True)
    assert not list(tmp_path.iterdir())


def test_pin_detects_corruption_even_if_manifest_updated(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text("{}\n")
    pins = {path.name: sha256_file(path)}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"checksums": pins}))
    validation.check_files(tmp_path, pins)
    path.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        validation.check_files(tmp_path, pins)
    manifest.write_text(json.dumps({"checksums": {path.name: sha256_file(path)}}))
    with pytest.raises(ValueError, match="pins"):
        validation.check_files(tmp_path, pins)


@pytest.fixture
def pilot():
    window = reservations()["dev"]
    features = []
    corpus = []
    for number in [1, 2, 3]:
        meta = {
            "issue_id": f"{window.repo.lower()}#{number}",
            "repo": window.repo,
            "number": number,
            "url": f"https://github.com/{window.repo}/issues/{number}",
            "created_at": f"2023-02-0{number}T00:00:00Z",
            "snapshot_quality": "approximate_current_text",
        }
        title = f"Synthetic issue {number}"
        body = clean("Parser exception\nDuplicate of #1")
        features.append(meta | {"title": title, "body": body})
        corpus.append(meta | {"text": feature_text(title, body)})
    notes = [
        Judgment(
            number=2,
            target=1,
            comment=55,
            judgement="duplicate",
            reason="Matching trace in synthetic case",
        )
    ]
    batch = build_replay_benchmark(features, notes, window, "mock")
    manifest = {
        "counts": {k: len(v) for k, v in batch.items()},
        "excluded": {},
        "checksums": {"corpus.jsonl": "mock"},
    }
    batch["corpus"] = corpus
    return features, notes, batch, manifest


@pytest.mark.parametrize(
    "file,change",
    [
        ("qrels", {"target_id": "beartype/beartype#3"}),
        ("qrels", {"target_id": "beartype/beartype#2"}),
        ("qrels", {"target_id": "other/repo#1"}),
        ("queries", {"eligible_count": 2}),
        ("queries", {"as_of": "2030-01-01T00:00:00Z"}),
        ("queries", {"target_id": "beartype/beartype#1"}),
        ("corpus", {"text": "Parser exception\nDuplicate of #1"}),
        ("corpus", {"labels": ["duplicate"]}),
        ("judgements", {"judgement": "unknown"}),
    ],
)
def test_invalid_replay_content(pilot, file, change):
    assert validation.check_replay(*pilot)["candidate_range"] == [1, 1]
    pilot[2][file][0].update(change)
    with pytest.raises(ValueError):
        validation.check_replay(*pilot)


def test_missing_target_is_an_exclusion(pilot):
    features, notes, _, _ = pilot
    result = build_replay_benchmark(features[1:], notes, reservations()["dev"], "mock")
    assert result["queries"] == result["qrels"] == []
    assert result["judgements"][0]["excluded_reason"] == "target_missing_or_ineligible"


def test_normalized_cross_split_copy():
    parts = {}
    for name in ("train", "val_select", "val_calibrate", "test"):
        repo = f"org/{name}"
        parts[name] = [
            {
                "repo": repo,
                "split": name,
                "pair_id": name,
                "component_id": name,
                "issue_a_id": repo + "#1",
                "issue_b_id": repo + "#2",
                "text_a": name + " sample",
                "text_b": name + " report",
            }
        ]
    parts["test"][0]["text_b"] = " TRAIN\n SAMPLE "
    with pytest.raises(ValueError, match="text overlap"):
        validate_splits(parts, set(), set())


def test_plan_excludes_test_and_calibration(monkeypatch):
    monkeypatch.setattr(
        validation,
        "validate_benchmark",
        lambda _: {"split_pairs": {"train": 4, "val_select": 2}},
    )
    plan = validation.bundle_plan(load_config(Path("configs/default.toml")))
    assert [f["file"] for f in plan["source_files"]] == [
        "train_pairs.jsonl",
        "val_select_pairs.jsonl",
    ]
    assert plan["status"] == "plan_only"


def test_cli_failure(monkeypatch, capsys):
    def fail(_):
        raise ValueError("Unexpected replay input")

    monkeypatch.setattr(validation, "validate_benchmark", fail)
    monkeypatch.setattr(
        sys, "argv", ["cli", "benchmark", "validate", "--benchmark", "replay-v1"]
    )
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 2 and "Unexpected replay input" in capsys.readouterr().err
