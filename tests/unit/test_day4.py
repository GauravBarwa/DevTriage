from pathlib import Path

import pytest

from src.benchmark import Judgment, build_replay_benchmark, eligible_ids
from src.config import load_config
from src.github_client import Window
from src.schemas import IssueRef
from src.splits import copy_key, make_group_splits, validate_splits


def issue(n, day, repo="Demo/Test"):
    return IssueRef(number=n, repo=repo, created_at=f"2024-01-{day:02}T00:00:00Z")


def test_earlier_only():
    q = issue(3, 3)
    corpus = [
        q,
        issue(3, 1),
        issue(2, 3),
        issue(4, 4),
        issue(5, 1, "Other/Test"),
        issue(1, 2, "demo/test"),
    ]
    assert eligible_ids(q, corpus) == ["demo/test#1"]


def test_separate_answers_and_exclusions():
    corpus = [
        i.model_dump() | {"issue_id": i.issue_id} for i in [issue(n, n) for n in range(1, 8)]
    ]
    notes = [
        Judgment(
            number=n,
            target=t,
            comment=10 if t else None,
            judgement=j,
            reason="Synthetic review",
        )
        for n, t, j in [
            (1, 2, "duplicate"),
            (2, 9, "duplicate"),
            (3, 1, "duplicate"),
            (4, None, "no_known_duplicate"),
            (5, None, "unknown"),
            (6, 7, "duplicate"),
            (7, 2, "related"),
        ]
    ]
    window = Window(repo="Demo/Test", max_pages=1, query_start="2024-01-02T00:00:00Z")
    batch = build_replay_benchmark(corpus, notes, window, "mock")
    assert [q["eligible_count"] for q in batch["queries"]] == [2, 3]
    assert all("target_id" not in q and "judgement" not in q for q in batch["queries"])
    assert len(batch["qrels"]) == 1 and batch["qrels"][0]["target_id"] == "demo/test#1"
    assert [n["excluded_reason"] for n in batch["judgements"]] == [
        "outside_query_window",
        "target_missing_or_ineligible",
        None,
        None,
        "unknown",
        "target_missing_or_ineligible",
        "related",
    ]
    with pytest.raises(ValueError):
        build_replay_benchmark(corpus, notes + notes, window, "mock")


def test_unsupported_label():
    with pytest.raises(ValueError):
        Judgment(number=1, judgement="duplicate", reason="No target given")


def sample():
    settings = load_config(Path("configs/default.toml"))
    edges = []
    texts = {}
    for i in range(24):
        repo = f"demo/repo{i}"
        a, b = repo + "#1", repo + "#2"
        texts[a], texts[b] = f"report {i}", f"other {i}"
        edges.append(
            {
                "repo": repo,
                "issue_a_id": a,
                "issue_b_id": b,
                "component_id": a,
                "pair_id": a + "|" + b,
            }
        )
    texts["demo/repo1#1"] = " REPORT  2 "
    return make_group_splits(
        edges, texts, {"demo/repo0"}, {copy_key("other 3")}, {"demo/repo4"}, settings
    )


def test_seeded_groups_and_copy_exclusion():
    parts, info = sample()
    assert sample() == (parts, info)
    assert info["excluded"] == {"reserved": 1, "copied_text": 3}
    assert "demo/repo4" in info["repositories"]["train"]
    assert [len(parts[k]) for k in ("train", "val_select", "val_calibrate", "test")] == [
        16,
        1,
        1,
        2,
    ]


@pytest.mark.parametrize("key", ["component_id", "text_a", "issue_b_id", "pair_id", "repo"])
def test_overlap(key):
    parts, _ = sample()
    parts["test"][0][key] = parts["train"][0][key]
    with pytest.raises(ValueError):
        validate_splits(parts, set(), set())
