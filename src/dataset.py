"""Acquire the single published CSV without inferring types or executing Hub code."""

import csv
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from src.config import Settings, fingerprint
from src.io_utils import sha256_file, write_jsonl_atomic

FIELDS = [
    "name",  # name made from repo+owner
    "owner",
    "repo",
    "primary_issue_num",
    "primary_title",
    "primary_body",
    "primary_issue_created_at",
    "duplicate_issue_num",
    "duplicate_title",
    "duplicate_body",
    "duplicate_issue_created_at",
    "duplicate_closing_comment",
    "comment_created_at",
]


def csv_rows(path: Path) -> Iterator[dict]:
    csv.field_size_limit(10_000_000)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected IssueDupesLite CSV header")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Invalid CSV width near line {reader.line_num}")
            yield row


def snapshot_path(settings: Settings) -> Path:
    return settings.project.data_dir / "raw" / "issuedupes" / settings.data.dataset_revision


def verify_snapshot(settings: Settings) -> dict:
    root = snapshot_path(settings)
    info = json.loads((root / "manifest.json").read_text())
    if (
        info["revision"] != settings.data.dataset_revision
        or info["source_sha256"] != settings.data.dataset_sha256
        or info["jsonl_sha256"] != sha256_file(root / "pairs.jsonl")
    ):
        raise ValueError("Snapshot checksum or revision mismatch")
    return info


def download_pairs(
    settings: Settings, *, source: Path | None = None, offline: bool = False
) -> dict:
    """Stage privately, then rename the complete snapshot. Never repair in place."""
    root = snapshot_path(settings)
    if root.exists():
        return verify_snapshot(settings)
    if source is None and (offline or settings.project.offline):
        raise FileNotFoundError("Offline snapshot missing. Run data download first.")
    data = settings.data
    page = f"https://huggingface.co/datasets/{data.dataset_id}"
    url = f"{page}/resolve/{data.dataset_revision}/Primordic_IssueDupesLite.csv"
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)
        if source is None:
            source = stage / "download.csv"
            with (
                requests.get(url, stream=True, timeout=30) as response,
                source.open("wb") as out,
            ):
                response.raise_for_status()
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
        if sha256_file(source) != data.dataset_sha256:
            raise ValueError("Unexpected source checksum")
        output = stage / "pairs.jsonl"
        write_jsonl_atomic(output, csv_rows(source))
        with output.open("rb") as stream:
            count = sum(1 for _ in stream)
        if not count:
            raise ValueError("Empty dataset")
        info = {
            "source_url": url,
            "revision": data.dataset_revision,
            "attribution": data.dataset_id,
            "license": "cc-by-sa-4.0",
            "acquired_at": datetime.now(UTC).isoformat(),
            "raw_rows": count,
            "fields": FIELDS,
            "source_sha256": data.dataset_sha256,
            "jsonl_sha256": sha256_file(output),
            "config_hash": fingerprint(settings),
            "command": "python -m src.cli data download",
            "input_mode": "download" if source == stage / "download.csv" else "local CSV",
        }
        if source == stage / "download.csv":
            source.unlink()
        (stage / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        stage.rename(root)
    return info


def preprocess(settings: Settings, *, verify_only: bool = False) -> Path:
    """Write one content-addressed package. No training split is assigned here."""
    from src.io_utils import read_jsonl
    from src.preprocessing import digest
    from src.relations import normalize_pairs

    source = verify_snapshot(settings)
    code_hash = digest(
        "".join(
            sha256_file(Path(__file__).with_name(name + ".py"))
            for name in (
                "dataset",
                "preprocessing",
                "relations",
                "schemas",
                "io_utils",
                "config",
            )
        )
    )
    identity = {
        "source_sha256": source["jsonl_sha256"],
        "revision": source["revision"],
        "retrieved_at": source["acquired_at"],
        "config_hash": fingerprint(settings),
        "code_hash": code_hash,
        "seed": settings.project.seed,
    }
    key = digest(json.dumps(identity, sort_keys=True))[:20]
    root = settings.project.data_dir / "processed" / key
    files = ("issues.jsonl", "pairs_positive.jsonl", "preprocessing_report.json")
    if root.exists():
        metadata = json.loads((root / "manifest.json").read_text())
        if metadata["identity"] != identity or any(
            sha256_file(root / name) != metadata["checksums"][name] for name in files
        ):
            raise ValueError("Processed package mismatch. Preserve it for investigation.")
        return root
    if verify_only:
        raise FileNotFoundError("Missing processed package. Run data prepare first.")
    rows = list(read_jsonl(snapshot_path(settings) / "pairs.jsonl"))
    if len(rows) != source["raw_rows"]:
        raise ValueError("Source row count mismatch")
    batch = normalize_pairs(rows, source, settings.data)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)
        write_jsonl_atomic(
            stage / files[0],
            (
                dict(x.model_dump(mode="json"), issue_id=x.issue_id, url=x.url)
                for x in batch.issues
            ),
        )
        write_jsonl_atomic(stage / files[1], (x.model_dump() for x in batch.pairs))
        report = batch.report | {"source_sha256": source["jsonl_sha256"]}
        (stage / files[2]).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        info = {
            "identity": identity,
            "created_at": datetime.now(UTC).isoformat(),
            "stage": "unsplit",
            "reserved_repos": None,
            "counts": report,
            "checksums": {name: sha256_file(stage / name) for name in files},
        }
        (stage / "manifest.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
        stage.rename(root)
    return root


def audit(settings: Settings, sample: int = 30) -> dict:
    """Keep provisional judgments in a separate file outside the feature package."""
    import random
    from collections import Counter

    from src.io_utils import read_jsonl

    info = verify_snapshot(settings)
    if not 1 <= sample <= info["raw_rows"]:
        raise ValueError("Sample must fit the raw dataset")
    seed = settings.project.seed
    indices = random.Random(seed).sample(range(info["raw_rows"]), sample)
    base = settings.project.data_dir / "audit"
    name = f"{info['revision']}-{seed}-{sample}"
    path = base / (name + ".jsonl")
    if not path.exists():
        write_jsonl_atomic(
            path, ({"source_row": i, "judgement": "pending", "reason": ""} for i in indices)
        )
    notes = list(read_jsonl(path))
    if [n["source_row"] for n in notes] != indices:
        raise ValueError("Audit rows differ from the seeded sample")
    for n in notes:
        if n["judgement"] not in {
            "pending",
            "duplicate",
            "related",
            "unknown",
            "not_duplicate",
        } or (n["judgement"] != "pending" and not n["reason"].strip()):
            raise ValueError("Invalid audit judgement or missing reason")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "counts": dict(Counter(n["judgement"] for n in notes)),
    }
