"""Partition whole repositories. No supervised split may see a replay repository."""

import json
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import Settings
from src.dataset import preprocess, snapshot_path
from src.github_snapshot import reservations, verified_history
from src.io_utils import read_jsonl, sha256_file, write_jsonl_atomic
from src.preprocessing import digest, feature_text

PARTS = ("train", "val_select", "val_calibrate", "test")


def copy_key(text: str) -> str:
    return digest(" ".join(text.casefold().split()))


def validate_splits(
    parts: dict[str, list[dict]], reserved: set[str], blocked: set[str]
) -> None:
    """Recheck the serialized feature texts and identifiers, not just the shuffle."""
    owners = {}
    pair_ids = set()
    for name in PARTS:
        if not parts[name]:
            raise ValueError(f"Empty {name} split")
        for row in parts[name]:
            repo = row["repo"].lower()
            if repo in reserved or row["split"] != name:
                raise ValueError("Reserved repository or wrong split")
            if row["pair_id"] in pair_ids:
                raise ValueError("Repeated pair")
            pair_ids.add(row["pair_id"])
            keys = [("repo", repo), ("component", row["component_id"])]
            for side in ("a", "b"):
                issue = row[f"issue_{side}_id"]
                key = copy_key(row[f"text_{side}"])
                if issue.split("#")[0] != repo or key in blocked:
                    raise ValueError("Foreign issue or reserved text")
                keys.extend([("issue", issue), ("text", key)])
            for key in keys:
                if owners.setdefault(key, name) != name:
                    raise ValueError(f"Cross-split {key[0]} overlap")


def make_group_splits(
    edges: list[dict],
    texts: dict[str, str],
    reserved: set[str],
    blocked: set[str],
    reviewed: set[str],
    settings: Settings,
) -> tuple[dict, dict]:
    owners = defaultdict(set)
    for issue, text in texts.items():
        owners[copy_key(text)].add(issue.split("#")[0])
    shared = {key for key, repos in owners.items() if len(repos) > 1}
    eligible = defaultdict(list)
    excluded = {"reserved": 0, "copied_text": 0}
    for edge in edges:
        repo = edge["repo"].lower()
        if repo in reserved:
            excluded["reserved"] += 1
            continue
        a, b = (texts[edge[f"issue_{s}_id"]] for s in ("a", "b"))
        if any(copy_key(t) in shared or copy_key(t) in blocked for t in (a, b)):
            excluded["copied_text"] += 1
            continue
        eligible[repo].append(
            edge
            | {
                "text_a": a,
                "text_b": b,
                "judgement": "source_duplicate",
                "audit_status": "unverified",
            }
        )
    repos = sorted(eligible)
    random.Random(settings.project.seed).shuffle(repos)
    # Previously inspected examples must not become held-out examples.
    repos.sort(key=lambda r: r not in reviewed)
    n = len(repos)
    train = round(n * settings.data.train_fraction)
    val = round(n * settings.data.validation_fraction)
    if train < len(reviewed.intersection(repos)):
        raise ValueError("Training allocation cannot fit reviewed repositories")
    cuts = [0, train, train + val // 2, train + val, n]
    groups = {name: sorted(repos[cuts[i] : cuts[i + 1]]) for i, name in enumerate(PARTS)}
    parts = {
        name: [row | {"split": name} for repo in group for row in eligible[repo]]
        for name, group in groups.items()
    }
    validate_splits(parts, reserved, blocked)
    return parts, {
        "repositories": groups,
        "reserved": sorted(reserved),
        "excluded": excluded,
        "reviewed_train_repos": sorted(reviewed.intersection(repos)),
        "cross_repo_text_keys": len(shared),
        "counts": {
            k: {
                "repos": len(groups[k]),
                "pairs": len(v),
                "components": len({r["component_id"] for r in v}),
            }
            for k, v in parts.items()
        },
    }


def prepare(settings: Settings, seed: int | None = None, *, verify_only: bool = False) -> Path:
    source = preprocess(settings, verify_only=verify_only)
    settings = settings.model_copy(deep=True)
    if seed is not None:
        settings.project.seed = seed
    reserved = {w.repo.lower() for w in reservations().values()}
    blocked = set()
    snapshots = {}
    for role in ("dev", "final"):
        folder, _ = verified_history(settings, role)
        snapshots[role] = sha256_file(folder / "manifest.json")
        blocked.update(
            copy_key(feature_text(i["title"], i["body"]))
            for i in read_jsonl(folder / "features.jsonl")
        )
    issues = read_jsonl(source / "issues.jsonl")
    texts = {r["issue_id"]: feature_text(r["title"], r["body"]) for r in issues}
    edges = list(read_jsonl(source / "pairs_positive.jsonl"))
    # Day 2's inspection was fixed at seed 42, independent of future split seeds.
    raw = list(read_jsonl(snapshot_path(settings) / "pairs.jsonl"))
    reviewed = {r["name"].lower() for r in random.Random(42).sample(raw, 30)}
    parts, summary = make_group_splits(edges, texts, reserved, blocked, reviewed, settings)
    identity = {
        "source": source.name,
        "source_manifest": sha256_file(source / "manifest.json"),
        "snapshots": snapshots,
        "seed": settings.project.seed,
        "code": sha256_file(Path(__file__)),
    }
    dest = source / "splits" / digest(json.dumps(identity, sort_keys=True))[:20]
    if not dest.exists():
        if verify_only:
            raise FileNotFoundError("Missing split package. Run data prepare first.")
        dest.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)
            for name, rows in parts.items():
                write_jsonl_atomic(stage / f"{name}_pairs.jsonl", rows)
            (stage / "splits.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n"
            )
            info = {
                "identity": identity,
                "created_at": datetime.now(UTC).isoformat(),
                "checksums": {p.name: sha256_file(p) for p in sorted(stage.iterdir())},
            }
            (stage / "manifest.json").write_text(
                json.dumps(info, indent=2, sort_keys=True) + "\n"
            )
            stage.rename(dest)
    info = json.loads((dest / "manifest.json").read_text())
    if (
        info["identity"] != identity
        or json.loads((dest / "splits.json").read_text()) != summary
    ):
        raise ValueError("Split identity mismatch")
    for filename in ["splits.json", *(f"{k}_pairs.jsonl" for k in PARTS)]:
        if sha256_file(dest / filename) != info["checksums"][filename]:
            raise ValueError("Split checksum mismatch")
    saved = {k: list(read_jsonl(dest / f"{k}_pairs.jsonl")) for k in PARTS}
    validate_splits(saved, reserved, blocked)
    if saved != parts:
        raise ValueError("Split records differ from the seeded source assignments")
    return dest
