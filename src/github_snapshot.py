"""Keep current GitHub text, replay features and adjudication evidence separate."""

import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import Settings, fingerprint
from src.dataset import snapshot_path, verify_snapshot
from src.github_client import GitHubClient, GitHubIssue, Window
from src.io_utils import read_jsonl, sha256_file, write_jsonl_atomic
from src.preprocessing import cap_body, clean, digest, feature_text


def reservations(path: Path = Path("configs/repositories.toml")) -> dict[str, Window]:
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    windows = {role: Window(**config[role]) for role in ("dev", "final")}
    if windows["dev"].repo.lower() == windows["final"].repo.lower():
        raise ValueError("Separate replay repositories required")
    return windows


def feature(issue: GitHubIssue, limit: int) -> dict:
    title = clean(issue.title)
    body = cap_body(clean(issue.body or ""), limit)
    return {
        "issue_id": issue.issue_id,
        "repo": issue.repo,
        "number": issue.number,
        "url": issue.url,
        "created_at": issue.created_at.isoformat(),
        "title": title,
        "body": body,
        "content_hash": digest(feature_text(title, body)),
        "snapshot_quality": "approximate_current_text",
    }


def fetch(
    settings: Settings,
    window: Window,
    *,
    role: str | None = None,
    client: GitHubClient | None = None,
) -> Path:
    client = client or GitHubClient(settings)
    started = datetime.now(UTC)
    candidates = set()
    if role:
        verify_snapshot(settings)
        candidates = {
            int(row["duplicate_issue_num"])
            for row in read_jsonl(snapshot_path(settings) / "pairs.jsonl")
            if row["name"].lower() == window.repo.lower()
        }
    issues, coverage = client.list_issues(window)
    comments = []
    selected = []
    for issue in issues:
        if issue.number in candidates and issue.created_at >= (
            window.query_start or window.start
        ):
            selected.append(issue.number)
            comments.extend(client._comments(issue.repo, issue.number))
    root = settings.project.data_dir / "raw" / "github" / window.repo.replace("/", "__")
    root.mkdir(parents=True, exist_ok=True)
    dest = root / started.strftime("%Y%m%dT%H%M%S%fZ")
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        write_jsonl_atomic(
            stage / "issues.jsonl",
            (i.model_dump(mode="json") | {"issue_id": i.issue_id} for i in issues),
        )
        write_jsonl_atomic(
            stage / "features.jsonl", (feature(i, settings.data.max_body_chars) for i in issues)
        )
        write_jsonl_atomic(stage / "comments.jsonl", comments)
        manifest = {
            "window": window.model_dump(mode="json"),
            "role": role,
            "coverage": coverage,
            "started": started.isoformat(),
            "acquired_at": datetime.now(UTC).isoformat(),
            "config_hash": fingerprint(settings),
            "page_size": settings.github["page_size"],
            "evidence_revision": settings.data.dataset_revision if role else None,
            "comments_first_page_only": selected,
            "requests": client.trace,
            "checksums": {p.name: sha256_file(p) for p in sorted(stage.glob("*.jsonl"))},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(dest)
    return dest


def verify(folder: Path) -> dict:
    info = json.loads((folder / "manifest.json").read_text())
    for name in ("issues.jsonl", "features.jsonl", "comments.jsonl"):
        if sha256_file(folder / name) != info["checksums"][name]:
            raise ValueError(f"Snapshot mismatch in {name}")
    return info


def evidence_counts(folder: Path, source: Path) -> dict:
    """Count source targets independently supported by a GitHub comment. No gold labels."""
    import re

    info = verify(folder)
    repo = info["window"]["repo"]
    dates = {
        i["number"]: datetime.fromisoformat(i["created_at"])
        for i in read_jsonl(folder / "features.jsonl")
    }
    targets = {
        (int(r["duplicate_issue_num"]), int(r["primary_issue_num"]))
        for r in read_jsonl(source)
        if r["name"].lower() == repo.lower()
    }
    eligible = {
        (q, t)
        for q, t in targets
        if q in dates
        and t in dates
        and dates[t] < dates[q]
        and q in info["comments_first_page_only"]
    }
    linked = set()
    affiliated = set()
    for comment in read_jsonl(folder / "comments.jsonl"):
        text = comment["body"] or ""
        for q, t in eligible:
            if q != comment["number"]:
                continue
            reference = rf"(?:#|https://github\.com/{re.escape(repo)}/issues/){t}(?!\d)"
            if re.search(r"\bduplicate\b", text, re.IGNORECASE) and re.search(
                reference, text, re.IGNORECASE
            ):
                linked.add(q)
                if comment["association"] in {"MEMBER", "OWNER", "COLLABORATOR"}:
                    affiliated.add(q)
    return {
        "source_pairs": len(targets),
        "earlier_in_window": len(eligible),
        "linked_queries": len(linked),
        "affiliated_links": len(affiliated),
    }


def verified_history(
    settings: Settings, role: str, path: Path = Path("configs/repositories.toml")
) -> tuple[Path, dict]:
    """Verify file integrity without interpreting any adjudication comments."""
    window = reservations(path)[role]
    with path.open("rb") as stream:
        pin = tomllib.load(stream)[role]
        snapshot = pin["snapshot"]
    datetime.strptime(snapshot, "%Y%m%dT%H%M%S%fZ")
    folder = (
        settings.project.data_dir / "raw" / "github" / window.repo.replace("/", "__") / snapshot
    )
    info = verify(folder)
    if sha256_file(folder / "manifest.json") != pin["manifest_sha256"]:
        raise ValueError("Pinned manifest checksum mismatch")
    if info["window"] != window.model_dump(mode="json") or info["role"] != role:
        raise ValueError("Window does not match snapshot")
    verify_snapshot(settings)
    if info["evidence_revision"] != settings.data.dataset_revision:
        raise ValueError("Evidence revision mismatch")
    return folder, info


def replay_summary(
    settings: Settings, role: str, path: Path = Path("configs/repositories.toml")
) -> dict:
    folder, info = verified_history(settings, role, path)
    summary = {
        "folder": str(folder),
        "window": info["window"],
        "coverage": info["coverage"],
        "evidence": evidence_counts(folder, snapshot_path(settings) / "pairs.jsonl"),
    }
    if role == "dev":
        summary["sample_links"] = [
            r["url"] for r in list(read_jsonl(folder / "features.jsonl"))[:3]
        ]
    return summary
