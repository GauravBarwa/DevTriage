"""Build a small development replay. Never construct final labels in this command."""

import json
import random
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, Field, PositiveInt, model_validator

from src.config import Settings
from src.dataset import snapshot_path
from src.github_client import GitHubClient, Window
from src.github_snapshot import replay_summary, reservations
from src.io_utils import read_jsonl, sha256_file, write_jsonl_atomic
from src.preprocessing import feature_text
from src.schemas import IssueRef


class Judgment(BaseModel, extra="forbid"):
    number: PositiveInt
    target: PositiveInt | None = None
    comment: PositiveInt | None = None
    judgement: Literal["duplicate", "related", "unknown", "no_known_duplicate"]
    reason: str = Field(min_length=10)

    @model_validator(mode="after")
    def check_link(self):
        if (
            (self.target is None) != (self.comment is None)
            or (self.judgement == "duplicate" and not self.target)
            or (self.judgement == "no_known_duplicate" and self.target)
        ):
            raise ValueError("Inconsistent duplicate evidence")
        return self


def eligible_ids(query: IssueRef, corpus: list[IssueRef]) -> list[str]:
    """Apply this before fitting statistics or taking the top k."""
    return sorted(
        i.issue_id
        for i in corpus
        if i.repo.lower() == query.repo.lower()
        and i.issue_id != query.issue_id
        and i.created_at < query.created_at
    )


def build_replay_benchmark(
    records: list[dict], judgments: list[Judgment], window: Window, corpus_id: str
) -> dict:
    refs = {}
    for row in records:
        item = IssueRef.model_validate(row)
        if (
            row["issue_id"] != item.issue_id
            or item.issue_id in refs
            or item.repo.lower() != window.repo.lower()
            or not window.start <= item.created_at < window.end
        ):
            raise ValueError("Invalid or repeated corpus identity")
        refs[item.issue_id] = item
    queries = []
    qrels = []
    audit = []
    seen = set()
    for note in sorted(judgments, key=lambda x: x.number):
        key = f"{window.repo.lower()}#{note.number}"
        if key in seen:
            raise ValueError("Repeated judgment")
        seen.add(key)
        query = refs.get(key)
        target = f"{window.repo.lower()}#{note.target}" if note.target else None
        reason = None
        eligible = eligible_ids(query, list(refs.values())) if query else []
        if not query or query.created_at < (window.query_start or window.start):
            reason = "outside_query_window"
        elif note.judgement in {"unknown", "related"}:
            reason = note.judgement
        elif target and target not in eligible:
            reason = "target_missing_or_ineligible"
        elif not eligible:
            reason = "empty_history"
        url = f"https://github.com/{window.repo}/issues/{note.number}"
        evidence = url + f"#issuecomment-{note.comment}" if note.comment else url
        audit.append(
            note.model_dump()
            | {
                "query_id": key,
                "excluded_reason": reason,
                "source": evidence,
                "reviewer": "assistant",
                "confidence": "provisional",
                "snapshot_quality": "approximate_current_text",
            }
        )
        if reason:
            continue
        queries.append(
            {
                "query_id": key,
                "repo": window.repo,
                "as_of": query.created_at.isoformat(),
                "eligible_corpus_id": corpus_id,
                "eligible_count": len(eligible),
                "judgement_scope": "bounded_history",
                "snapshot_quality": "approximate_current_text",
            }
        )
        if target:
            qrels.append(
                {"query_id": key, "target_id": target, "relevance": 1, "provenance": evidence}
            )
    return {"queries": queries, "qrels": qrels, "judgements": audit}


def check_review(
    settings: Settings, folder: Path, notes: list[Judgment], records: list[dict]
) -> None:
    window = reservations()["dev"]
    pairs = {
        (int(r["duplicate_issue_num"]), int(r["primary_issue_num"]))
        for r in read_jsonl(snapshot_path(settings) / "pairs.jsonl")
        if r["name"].lower() == window.repo.lower()
    }
    if {(n.number, n.target) for n in notes if n.target} != pairs:
        raise ValueError("Source pairs changed")
    pool = sorted(
        r["number"]
        for r in records
        if datetime.fromisoformat(r["created_at"]) >= window.query_start
        and r["number"] not in {q for q, _ in pairs}
    )
    if [n.number for n in notes if not n.target] != random.Random(42).sample(pool, 10):
        raise ValueError("Review sample changed")
    comments = {c["id"]: c for c in read_jsonl(folder / "comments.jsonl")}
    for n in notes:
        if not n.target:
            continue
        c = comments[n.comment]
        if (
            c["number"] != n.number
            or c["association"] not in {"MEMBER", "OWNER", "COLLABORATOR"}
            or not re.search(
                rf"\bduplicate\b[^\n]{{0,80}}#{n.target}\b", c["body"], re.IGNORECASE
            )
        ):
            raise ValueError("Missing affiliated duplicate reference")


def collect_review_threads(settings: Settings) -> None:
    """Explicit opt-in for a new acquisition. Never update a cached thread."""
    window = reservations()["dev"]
    folder = Path(replay_summary(settings, "dev")["folder"])
    notes = [
        Judgment.model_validate(n) for n in read_jsonl(Path("configs/replay-v1-dev.jsonl"))
    ]
    check_review(settings, folder, notes, list(read_jsonl(folder / "features.jsonl")))
    client = GitHubClient(settings)
    for note in notes:
        path = (
            settings.project.data_dir
            / "audit"
            / "replay-v1"
            / "comments"
            / f"{note.number}.jsonl"
        )
        if note.target or path.exists():
            continue
        comments = client.list_comments(window.repo, note.number)
        meta = {
            "number": note.number,
            "acquired_at": datetime.now(UTC).isoformat(),
            "request": client.trace[-1],
        }
        write_jsonl_atomic(path, [meta, *comments])


def build_dev(settings: Settings) -> Path:
    paths = reservations()
    dev = replay_summary(settings, "dev")
    folder = Path(dev["folder"])
    if not dev["coverage"]["complete"]:
        raise ValueError("Incomplete development snapshot")
    notes_path = Path("configs/replay-v1-dev.jsonl")
    notes = [Judgment.model_validate(n) for n in read_jsonl(notes_path)]
    records = list(read_jsonl(folder / "features.jsonl"))
    check_review(settings, folder, notes, records)
    corpus = [
        {
            k: r[k]
            for k in ("issue_id", "repo", "number", "created_at", "url", "snapshot_quality")
        }
        | {"text": feature_text(r["title"], r["body"])}
        for r in records
    ]
    base = settings.project.data_dir / "benchmark" / "replay-v1"
    base.mkdir(parents=True, exist_ok=True)
    dest = base / "dev"
    identity = {
        "version": "replay-v1",
        "role": "dev",
        "snapshot": sha256_file(folder / "manifest.json"),
        "notes": sha256_file(notes_path),
        "final_plan": sha256_file(Path("configs/replay-v1-final.toml")),
        "review_threads": {
            str(n.number): sha256_file(
                settings.project.data_dir
                / "audit"
                / "replay-v1"
                / "comments"
                / f"{n.number}.jsonl"
            )
            for n in notes
            if not n.target
        },
        "reservations": sha256_file(Path("configs/repositories.toml")),
        "code": sha256_file(Path(__file__)),
        "seed": 42,
    }
    if dest.exists():
        info = json.loads((dest / "manifest.json").read_text())
        if info["identity"] != identity:
            raise ValueError("Frozen development inputs changed. Use a new benchmark version.")
        for name in ("corpus", "queries", "qrels", "judgements"):
            filename = name + ".jsonl"
            if sha256_file(dest / filename) != info["checksums"][filename]:
                raise ValueError("Development benchmark checksum mismatch")
        return dest
    with TemporaryDirectory(dir=base) as tmp:
        stage = Path(tmp)
        write_jsonl_atomic(stage / "corpus.jsonl", corpus)
        batch = build_replay_benchmark(
            records, notes, paths["dev"], sha256_file(stage / "corpus.jsonl")
        )
        for name, rows in batch.items():
            write_jsonl_atomic(stage / (name + ".jsonl"), rows)
        info = {
            "identity": identity,
            "created_at": datetime.now(UTC).isoformat(),
            "coverage": dev["coverage"],
            "window": dev["window"],
            "status": "provisional_assistant_review",
            "counts": {k: len(v) for k, v in batch.items()},
            "excluded": dict(
                Counter(
                    n["excluded_reason"] for n in batch["judgements"] if n["excluded_reason"]
                )
            ),
            "checksums": {p.name: sha256_file(p) for p in sorted(stage.iterdir())},
        }
        (stage / "manifest.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
        stage.rename(dest)
    return dest
