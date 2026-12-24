from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from src.config import load_config
from src.github_client import GitHubClient, Window
from src.github_snapshot import fetch, reservations, verify
from src.io_utils import read_jsonl

REPO = "Demo/Parser"
WINDOW = Window(repo=REPO, max_pages=3)
PUBLIC = {"full_name": REPO, "private": False}


def response(payload=None, status=200, **headers):
    r = Mock(status_code=status, headers=headers, text="")
    r.json.return_value = payload
    return r


def row(number):
    date = f"2024-01-{number:02}T00:00:00Z"
    return {
        "number": number,
        "created_at": date,
        "updated_at": date,
        "closed_at": None,
        "state": "open",
        "title": "Parser failure",
        "body": "Traceback\nDuplicate of #9",
        "labels": [{"name": "secret-label"}],
        "html_url": f"https://github.com/{REPO}/issues/{number}",
    }


@pytest.fixture
def client(monkeypatch):
    cfg = load_config(Path("configs/default.toml"))
    cfg.github.update(page_size=2, max_retries=1)
    monkeypatch.setenv("GITHUB_TOKEN", "synthetic")
    monkeypatch.setattr("src.github_client.time.sleep", Mock())
    return GitHubClient(cfg, Mock())


def test_pr_only_page(client):
    client.session.get.side_effect = [
        response(PUBLIC),
        response(
            [row(i) | {"pull_request": {}} for i in (1, 2)],
            Link='<https://bad.example/>; rel="next"',
        ),
        response([row(3)]),
    ]
    issues, counts = client.list_issues(WINDOW)
    assert [i.issue_id for i in issues] == ["demo/parser#3"]
    assert counts["prs"] == 2 and counts["complete"]
    for call in client.session.get.call_args_list:
        assert call.args[0].startswith("https://api.github.com/repos/Demo/Parser")
        assert not call.kwargs["allow_redirects"] and call.kwargs["timeout"] == 30
        assert call.kwargs["headers"]["Authorization"] == "Bearer synthetic"
    assert client.session.get.call_args.kwargs["params"]["page"] == 2
    assert "synthetic" not in str(client.trace)


@pytest.mark.parametrize(
    "failure",
    [response(status=429, **{"Retry-After": "1"}), response(status=503), requests.Timeout()],
)
def test_retry(client, failure):
    client.session.get.side_effect = [failure, response(PUBLIC)]
    assert client.check_public(REPO)["public"]
    assert client.session.get.call_count == 2


@pytest.mark.parametrize(
    "failure,reason,calls",
    [
        (response(status=403), "HTTP 403", 1),
        (response(status=302), "HTTP 302", 1),
        (response(status=403, **{"X-RateLimit-Remaining": "0"}), "rate limit", 1),
        (response(status=429, **{"Retry-After": "120"}), "rate limit", 1),
        (requests.Timeout(), "unavailable", 2),
        (response(status=500), "unavailable", 2),
        (response(PUBLIC | {"private": True}), "public", 1),
    ],
)
def test_failure(client, failure, reason, calls):
    client.session.get.side_effect = [failure, failure]
    with pytest.raises(ValueError, match=reason):
        client.list_issues(WINDOW)
    assert client.session.get.call_count == calls


def test_limits(client):
    client.session.get.side_effect = [response(PUBLIC), response([row(1), row(2)])]
    _, coverage = client.list_issues(Window(repo=REPO, max_pages=1))
    assert coverage["stop"] == "cap" and not coverage["complete"]


def test_offline_and_bad_input(client):
    with pytest.raises(ValueError):
        client.check_public("foo/../bar")
    with pytest.raises(ValueError):
        client.list_comments(REPO, -1)
    client.offline = True
    with pytest.raises(ValueError, match="offline"):
        client.list_issues(WINDOW)
    client.session.get.assert_not_called()
    assert len({w.repo.lower() for w in reservations().values()}) == 2


def test_snapshot(client, tmp_path, monkeypatch):
    cfg = load_config(Path("configs/default.toml"))
    monkeypatch.chdir(tmp_path)
    client.session.get.side_effect = [response(PUBLIC), response([row(1), row(2)])]
    folder = fetch(
        cfg, Window(repo=REPO, max_pages=1, end="2024-01-02T00:00:00Z"), client=client
    )
    assert verify(folder)["coverage"]["issues"] == 1
    assert "secret-label" in (folder / "issues.jsonl").read_text()
    feature = next(read_jsonl(folder / "features.jsonl"))
    assert feature["body"] == "Traceback" and "labels" not in feature and "state" not in feature
    (folder / "features.jsonl").write_text("bad")
    with pytest.raises(ValueError, match="mismatch"):
        verify(folder)


def test_evidence_separation(client, tmp_path, monkeypatch):
    from src.github_snapshot import evidence_counts
    from src.io_utils import write_jsonl_atomic

    cfg = load_config(Path("configs/default.toml"))
    monkeypatch.chdir(tmp_path)
    raw = Path("data/source")
    write_jsonl_atomic(
        raw / "pairs.jsonl",
        [{"name": REPO, "primary_issue_num": "1", "duplicate_issue_num": "2"}],
    )
    monkeypatch.setattr("src.github_snapshot.verify_snapshot", lambda _: None)
    monkeypatch.setattr("src.github_snapshot.snapshot_path", lambda _: raw)
    comment = {
        "body": "Duplicate of #1",
        "id": 42,
        "author_association": "MEMBER",
        "created_at": "2024-01-04T00:00:00Z",
    }
    client.session.get.side_effect = [
        response(PUBLIC),
        response([row(1), row(2)]),
        response([]),
        response([comment]),
    ]
    folder = fetch(cfg, WINDOW, role="dev", client=client)
    assert evidence_counts(folder, raw / "pairs.jsonl")["affiliated_links"] == 1
    assert comment["body"] not in (folder / "features.jsonl").read_text()
    assert client.session.get.call_args.args[0].endswith("/issues/2/comments")


def test_zero_quota_stops_before_next_page(client):
    client.session.get.return_value = response(PUBLIC, **{"X-RateLimit-Remaining": "0"})
    with pytest.raises(ValueError, match="quota"):
        client.list_issues(WINDOW)
    client.session.get.assert_called_once()


def test_invalid_windows():
    with pytest.raises(ValueError):
        Window(repo=REPO, max_pages=0)
    with pytest.raises(ValueError):
        Window(repo=REPO, max_pages=1, start="2025-01-01T00:00Z", end="2024-01-01T00:00Z")
