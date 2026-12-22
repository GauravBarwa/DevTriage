"""Profile raw occurrences separately from distinct issues and undirected edges."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from pydantic import ValidationError

from src.config import Data
from src.preprocessing import MARKER, REFERENCE, digest, feature_text, normalize, sanitize_issue
from src.schemas import PositiveEdge, SanitizedIssue

SIDES = ("primary", "duplicate")
SCRIPTS = {
    "Han": r"[\u3400-\u9fff]",
    "Kana": r"[\u3040-\u30ff]",
    "Cyrillic": r"[\u0400-\u04ff]",
    "Arabic": r"[\u0600-\u06ff]",
    "Latin": r"[a-zA-Z]",
    "Hangul": r"[가-힣]",
}


@dataclass
class Prepared:
    issues: list[SanitizedIssue]
    pairs: list[PositiveEdge]
    report: dict
    lengths: list[int]


def components(edges: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Connected issues share the smallest ID. Paths are not new positive labels."""
    neighbors = defaultdict(set)
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    result = {}
    for root in sorted(neighbors):
        if root in result:
            continue
        stack = [root]
        while stack:
            node = stack.pop()
            if node not in result:
                result[node] = root
                stack.extend(neighbors[node])
    return result


def profile(rows: list[dict]) -> tuple[dict, list[int]]:
    lengths = []
    empty = Counter()
    nulls = Counter()
    scripts = Counter()
    markers = 0
    repos = Counter()
    for row in rows:
        repos[str(row.get("name", "")).lower()] += 1
        for side in SIDES:
            for field in ("title", "body"):
                value = row.get(f"{side}_{field}")
                nulls[field] += value is None
                empty[field] += isinstance(value, str) and not value.strip()
            title = str(row.get(side + "_title") or "")
            body = str(row.get(side + "_body") or "")
            text = feature_text(title, body)
            lengths.append(len(text))
            markers += any(
                MARKER.search(line) is not None for line in normalize(text).splitlines()
            )
            for name, pattern in SCRIPTS.items():
                scripts[name] += bool(re.search(pattern, title))
    pct = [0, 25, 50, 75, 90, 95, 99, 100]
    return {
        "raw_pairs": len(rows),
        "raw_occurrences": len(lengths),
        "repositories": len(repos),
        "rows_per_repo_histogram": dict(Counter(repos.values())),
        "nulls": dict(nulls),
        "blank": dict(empty),
        "title_scripts": dict(scripts),
        "marker_occurrences": markers,
        "length_percentiles": dict(
            zip(map(str, pct), np.percentile(lengths, pct).tolist(), strict=True)
        ),
    }, lengths


def normalize_pairs(rows: list[dict], manifest: dict, config: Data) -> Prepared:
    if not rows:
        raise ValueError("No input pairs")
    report, lengths = profile(rows)
    issues = {}
    edges = {}
    versions = defaultdict(set)
    bodies = defaultdict(set)
    dates = defaultdict(set)
    chronology = Counter(primary_earlier=0, primary_later=0, tied=0)
    drops = Counter(self_pair=0, repeated_pair=0)
    for index, row in enumerate(rows):
        repo = row.get("name")
        if (
            not isinstance(repo, str)
            or repo.lower() != f"{row.get('owner')}/{row.get('repo')}".lower()
        ):
            drops["inconsistent_repo"] += 1
            continue
        try:
            a, b = [sanitize_issue(row, s, manifest, config.max_body_chars) for s in SIDES]
        except ValidationError as exc:
            drops["invalid_" + str(exc.errors()[0]["loc"][0])] += 1
            continue
        except (ValueError, TypeError) as exc:
            drops[str(exc)] += 1
            continue
        direction = (
            "tied"
            if a.created_at == b.created_at
            else ("primary_earlier" if a.created_at < b.created_at else "primary_later")
        )
        chronology[direction] += 1
        if a.issue_id == b.issue_id:
            drops["self_pair"] += 1
            continue
        for side, issue in zip(SIDES, (a, b), strict=True):
            key = issue.issue_id
            bodies[key].add(digest(row.get(side + "_body") or ""))
            versions[key].add((row.get(side + "_title"), digest(row.get(side + "_body") or "")))
            dates[key].add(issue.created_at)
            # First occurrence in the immutable file wins, even if a later copy is longer.
            issues.setdefault(key, issue)
        edge = tuple(sorted((a.issue_id, b.issue_id)))
        if edge in edges:
            drops["repeated_pair"] += 1
        else:
            edges[edge] = index

    accepted = {}
    for edge, index in edges.items():
        if any(len(dates[key]) > 1 for key in edge):
            drops["conflicting_dates"] += 1
        elif any(
            len(feature_text(issues[k].title, issues[k].body).replace("[REDACTED]", "").strip())
            < config.min_text_chars
            for k in edge
        ):
            drops["short_text"] += 1
        else:
            accepted[edge] = index
    groups = components(accepted)
    retained = [issues[k] for k in sorted(groups)]
    pairs = []
    for a, b in sorted(accepted):
        earlier, later = sorted((a, b), key=lambda k: issues[k].created_at)
        tied = issues[a].created_at == issues[b].created_at
        pairs.append(
            PositiveEdge(
                pair_id=f"{a}|{b}",
                repo=issues[a].repo.lower(),
                issue_a_id=a,
                issue_b_id=b,
                component_id=groups[a],
                query_id=None if tied else later,
                earlier_id=None if tied else earlier,
                source_row=accepted[a, b],
                source_revision=manifest["revision"],
            )
        )
    for issue in retained:
        text = feature_text(issue.title, issue.body)
        if REFERENCE.search(text) or any(MARKER.search(line) for line in text.splitlines()):
            raise ValueError(f"Residual issue reference in {issue.issue_id}")
    # Independently compare against the other endpoint, without feeding labels to clean().
    for pair in pairs:
        comment = (rows[pair.source_row].get("duplicate_closing_comment") or "").strip()
        a, b = pair.issue_a_id, pair.issue_b_id
        for key, other in ((a, b), (b, a)):
            text = feature_text(issues[key].title, issues[key].body)
            refs = re.findall(r"(?i)(?:(?<!#)#|issues?/|issue +)([0-9]+)\b", text)
            if str(issues[other].number) in refs or (len(comment) >= 15 and comment in text):
                raise ValueError(f"Possible answer leakage in {key}")
    sizes = Counter(groups.values())
    report.update(
        chronology=dict(chronology),
        excluded=dict(drops),
        distinct_before=len(issues),
        changed_bodies=sum(len(v) > 1 for v in bodies.values()),
        changed_versions=sum(len(v) > 1 for v in versions.values()),
        retained_pairs=len(pairs),
        retained_issues=len(retained),
        components=len(sizes),
        component_sizes=dict(Counter(sizes.values())),
        truncated=sum(x.truncated for x in retained),
        missing_body=sum(x.missing_body for x in retained),
        residual_references=0,
        retained_ties=sum(p.query_id is None for p in pairs),
        reoriented=sum(
            p.query_id == p.repo + "#" + str(rows[p.source_row]["primary_issue_num"])
            for p in pairs
        ),
        retained_repos=len({p.repo for p in pairs}),
    )
    return Prepared(retained, pairs, report, lengths)
