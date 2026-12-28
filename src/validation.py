"""Offline integrity checks for the frozen Week 1 development pilot."""

import json
import tomllib
from collections import Counter
from pathlib import Path

from src.benchmark import Judgment, build_replay_benchmark, check_review
from src.config import Settings
from src.dataset import verify_snapshot
from src.github_snapshot import reservations, verified_history
from src.io_utils import read_jsonl, sha256_file
from src.preprocessing import feature_text
from src.splits import prepare

PINS = Path("configs/replay-v1-checksums.json")
DEV_FILES = ("corpus", "queries", "qrels", "judgements")


def check_files(folder: Path, expected: dict[str, str]) -> dict:
    """An edited file and its edited local manifest must not validate together."""
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["checksums"] != expected:
        raise ValueError(f"Manifest differs from replay-v1 pins in {folder}")
    for name, checksum in expected.items():
        if Path(name).name != name or sha256_file(folder / name) != checksum:
            raise ValueError(f"File checksum mismatch in {folder}")
    return manifest


def check_corpus(features: list[dict], corpus: list[dict]) -> None:
    """Exact projection prevents GitHub state, labels or raw bodies entering replay."""
    if len(features) != len(corpus) or not corpus:
        raise ValueError("Corpus size mismatch")
    fields = ("repo", "number", "issue_id", "url", "created_at", "snapshot_quality")
    for issue, row in zip(features, corpus, strict=True):
        expected = {key: issue[key] for key in fields}
        expected["text"] = feature_text(issue["title"], issue["body"])
        if row != expected:
            raise ValueError("Corpus differs from sanitized features")


def check_replay(
    features: list[dict], notes: list[Judgment], batch: dict, manifest: dict
) -> dict:
    check_corpus(features, batch["corpus"])
    expected = build_replay_benchmark(
        features, notes, reservations()["dev"], manifest["checksums"]["corpus.jsonl"]
    )
    for key, rows in expected.items():
        if rows != batch[key]:
            raise ValueError(f"Replay {key} differ from reviewed evidence or eligibility")
    counts = {k: len(rows) for k, rows in expected.items()}
    excluded = Counter(
        j["excluded_reason"] for j in expected["judgements"] if j["excluded_reason"]
    )
    if counts != manifest["counts"] or excluded != manifest["excluded"]:
        raise ValueError("Incorrect replay counts")
    if not expected["qrels"]:
        raise ValueError("No eligible development positives")
    sizes = [q["eligible_count"] for q in expected["queries"]]
    return {
        **counts,
        "corpus": len(features),
        "excluded": dict(excluded),
        "no_known_duplicate": sum(
            j["judgement"] == "no_known_duplicate" and not j["excluded_reason"]
            for j in expected["judgements"]
        ),
        "candidate_range": [min(sizes), max(sizes)],
    }


def validate_dev(settings: Settings, pins: dict[str, str]) -> dict:
    folder = settings.project.data_dir / "benchmark" / "replay-v1" / "dev"
    info = check_files(folder, pins)
    history, meta = verified_history(settings, "dev")
    notes_path = Path("configs/replay-v1-dev.jsonl")
    plan = Path("configs/replay-v1-final.toml")
    policy = tomllib.loads(plan.read_text())
    final = tomllib.loads(Path("configs/repositories.toml").read_text())["final"]
    if (
        policy["snapshot_manifest_sha256"] != final["manifest_sha256"]
        or policy["status"] != "blocked_pending_annotation"
    ):
        raise ValueError("Unexpected final holdout policy")
    notes = [Judgment.model_validate(n) for n in read_jsonl(notes_path)]
    threads = settings.project.data_dir / "audit" / "replay-v1" / "comments"
    expected = {
        "version": "replay-v1",
        "role": "dev",
        "seed": 42,
        "snapshot": sha256_file(history / "manifest.json"),
        "notes": sha256_file(notes_path),
        "final_plan": sha256_file(plan),
        "reservations": sha256_file(Path("configs/repositories.toml")),
        "code": sha256_file(Path(__file__).with_name("benchmark.py")),
        "review_threads": {
            str(n.number): sha256_file(threads / f"{n.number}.jsonl")
            for n in notes
            if not n.target
        },
    }
    if info["identity"] != expected or info["status"] != "provisional_assistant_review":
        raise ValueError("Replay inputs or review status changed")
    if (
        not meta["coverage"]["complete"]
        or info["coverage"] != meta["coverage"]
        or info["window"] != meta["window"]
    ):
        raise ValueError("Replay history or window mismatch")
    features = list(read_jsonl(history / "features.jsonl"))
    check_review(settings, history, notes, features)
    batch = {k: list(read_jsonl(folder / f"{k}.jsonl")) for k in DEV_FILES}
    return check_replay(features, notes, batch, info)


def validate_benchmark(settings: Settings) -> dict:
    """Never acquire, regenerate, repair or score data during validation."""
    pins = json.loads(PINS.read_text())
    splits = prepare(settings, verify_only=True)
    source = splits.parent.parent
    check_files(source, pins["source"])
    check_files(splits, pins["splits"])
    report = json.loads((source / "preprocessing_report.json").read_text())
    groups = json.loads((splits / "splits.json").read_text())
    if verify_snapshot(settings)["raw_rows"] != report["raw_pairs"]:
        raise ValueError("Raw row count mismatch")
    return {
        "benchmark": "replay-v1",
        "integrity": "passed",
        "split_path": str(splits),
        "raw_pairs": report["raw_pairs"],
        "clean_pairs": report["retained_pairs"],
        "split_pairs": {k: v["pairs"] for k, v in groups["counts"].items()},
        "dev": validate_dev(settings, pins["dev"]),
        "final": "blocked_pending_annotation",
    }


def bundle_plan(settings: Settings) -> dict:
    """Describe future inputs without copying issue text or including holdout metadata."""
    result = validate_benchmark(settings)
    pins = json.loads(PINS.read_text())["splits"]
    files = []
    for split in ("train", "val_select"):
        filename = f"{split}_pairs.jsonl"
        files.append(
            {
                "file": filename,
                "split": split,
                "pairs": result["split_pairs"][split],
                "sha256": pins[filename],
            }
        )
    return {
        "status": "plan_only",
        "seed": settings.project.seed,
        "source_revision": settings.data.dataset_revision,
        "source_files": files,
        "model_inputs": ["text_a", "text_b"],
        "future_manifest": [
            "project_seed",
            "dataset_revision",
            "file_checksums",
            "split_counts",
            "training_config",
        ],
        "requires_review_before_export": True,
    }
