"""Bounded read-only access to public GitHub issue histories."""

import os
import random
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal

import requests
from pydantic import (
    AwareDatetime,
    BaseModel,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from src.config import Settings
from src.schemas import IssueRef


class Window(BaseModel):
    repo: str
    start: AwareDatetime = datetime.min.replace(tzinfo=UTC)
    query_start: AwareDatetime | None = None
    end: AwareDatetime = datetime.max.replace(tzinfo=UTC)
    max_pages: int = Field(gt=0, le=100, strict=True)

    @field_validator("repo")
    @classmethod
    def repo_name(cls, value: str) -> str:
        return IssueRef.validate_repo(value)

    @model_validator(mode="after")
    def ordered(self):
        if not self.start <= (self.query_start or self.start) < self.end:
            raise ValueError("Invalid history or query interval")
        return self


class GitHubIssue(IssueRef):
    title: str
    body: str | None
    updated_at: AwareDatetime
    closed_at: AwareDatetime | None
    state: Literal["open", "closed"]
    labels: list[str]
    url: str


class GitHubClient:
    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self.cfg = settings.github
        self.offline = settings.project.offline
        self.session = session or requests.Session()
        self.headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "DevTriage-read-only",
        }
        if token := os.getenv("GITHUB_TOKEN"):
            self.headers["Authorization"] = f"Bearer {token}"
        self.trace = []
        self.exhausted = False
        for name, low, high in (
            ("page_size", 1, 100),
            ("timeout_seconds", 1, 300),
            ("max_retries", 0, 8),
            ("max_pages_per_repo", 1, 100),
        ):
            value = self.cfg.get(name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Invalid github.{name}")

    def _get(self, repo: str, suffix: str = "", **params):
        IssueRef.validate_repo(repo)
        if self.offline:
            raise ValueError("GitHub disabled in offline mode")
        url = f"https://api.github.com/repos/{repo}{suffix}"
        for attempt in range(self.cfg["max_retries"] + 1):
            if self.exhausted:
                raise ValueError("GitHub quota exhausted. Wait for reset.")
            delay = 2**attempt + random.random()
            try:
                response = self.session.get(
                    url,
                    params=params,
                    headers=self.headers,
                    timeout=self.cfg["timeout_seconds"],
                    allow_redirects=False,
                )
            except requests.RequestException:
                status = 0
                headers = {}
            else:
                status = response.status_code
                headers = response.headers
            remaining = headers.get("X-RateLimit-Remaining")
            self.trace.append(
                {
                    "endpoint": suffix or "metadata",
                    "page": params.get("page"),
                    "status": status,
                    "remaining": remaining,
                    "reset": headers.get("X-RateLimit-Reset"),
                }
            )
            if status == 200:
                self.exhausted = remaining == "0"
                try:
                    return response.json()
                except ValueError:
                    raise ValueError("Invalid JSON from GitHub") from None
            retry = headers.get("Retry-After")
            limited = status == 429 or (
                status == 403
                and (
                    retry is not None
                    or remaining == "0"
                    or "rate limit" in response.text.lower()
                )
            )
            if not limited and status and not 500 <= status < 600:
                raise ValueError(
                    f"GitHub HTTP {status}. Check public access and repository name. Redirects disabled."
                )
            if retry is not None:
                wait = (
                    int(retry)
                    if retry.isdigit()
                    else parsedate_to_datetime(retry).timestamp() - time.time()
                )
                delay = max(delay, wait)
            elif limited:
                delay = max(delay, 60)
            if remaining == "0":
                delay = max(delay, int(headers.get("X-RateLimit-Reset", "0")) - time.time() + 1)
            if delay > 30 or attempt == self.cfg["max_retries"]:
                if limited or remaining == "0":
                    raise ValueError(
                        f"GitHub rate limit. Wait at least {int(delay) + 1}s before retrying."
                    )
                raise ValueError(
                    f"GitHub unavailable (status {status}, 0 means network failure)"
                )
            time.sleep(delay)

    def check_public(self, repo: str) -> dict:
        meta = self._get(repo)
        if (
            not isinstance(meta, dict)
            or meta.get("private") is not False
            or str(meta.get("full_name")).lower() != repo.lower()
        ):
            raise ValueError("Expected a matching public repository")
        return {"license": (meta.get("license") or {}).get("spdx_id"), "public": True}

    def list_issues(self, window: Window) -> tuple[list[GitHubIssue], dict]:
        """Paginate in creation order. Only the unfiltered page tells us when to stop."""
        if window.max_pages > self.cfg["max_pages_per_repo"]:
            raise ValueError("Page budget exceeds configuration")
        coverage = self.check_public(window.repo)
        size = self.cfg["page_size"]
        issues = {}
        prs = duplicates = scanned = 0
        stop = "cap"
        previous = None
        for page in range(1, window.max_pages + 1):
            rows = self._get(
                window.repo,
                "/issues",
                state="all",
                sort="created",
                direction="asc",
                page=page,
                per_page=size,
            )
            if not isinstance(rows, list) or len(rows) > size:
                raise ValueError("Expected a GitHub issue page")
            scanned += len(rows)
            for row in rows:
                if not isinstance(row, dict):
                    raise TypeError("Malformed GitHub row")
                try:
                    ref = IssueRef(
                        repo=window.repo, number=row["number"], created_at=row["created_at"]
                    )
                except (ValidationError, KeyError):
                    raise ValueError("Invalid GitHub identity or timestamp") from None
                if previous and ref.created_at < previous:
                    raise ValueError("GitHub page order changed during collection")
                previous = ref.created_at
                if "pull_request" in row:
                    prs += 1
                    continue
                if not window.start <= ref.created_at < window.end:
                    continue
                url = f"https://github.com/{ref.repo}/issues/{ref.number}"
                if str(row.get("html_url")).lower() != url.lower():
                    raise ValueError("Unexpected issue URL")
                try:
                    item = GitHubIssue(
                        **ref.model_dump(),
                        url=url,
                        title=row["title"],
                        body=row["body"],
                        updated_at=row["updated_at"],
                        closed_at=row["closed_at"],
                        state=row["state"],
                        labels=[label["name"] for label in row["labels"]],
                    )
                except (KeyError, TypeError, ValidationError):
                    raise ValueError("Malformed GitHub issue") from None
                duplicates += ref.number in issues
                issues[ref.number] = item
            if previous and previous >= window.end:
                stop = "window_end"
                break
            if len(rows) < size:
                stop = "exhausted"
                break
        ordered = sorted(issues.values(), key=lambda x: (x.created_at, x.number))
        coverage.update(
            pages=page,
            scanned=scanned,
            prs=prs,
            duplicates=duplicates,
            issues=len(ordered),
            stop=stop,
            complete=stop != "cap" and not duplicates,
            first=ordered[0].created_at.isoformat() if ordered else None,
            last=ordered[-1].created_at.isoformat() if ordered else None,
            query_window=sum(
                x.created_at >= (window.query_start or window.start) for x in ordered
            ),
        )
        return ordered, coverage

    def list_comments(self, repo: str, number: int) -> list[dict]:
        """One page per selected issue. Keep evidence separate from search text."""
        if type(number) is not int or number <= 0:
            raise ValueError("Invalid issue number")
        self.check_public(repo)
        return self._comments(repo, number)

    def _comments(self, repo: str, number: int) -> list[dict]:
        rows = self._get(repo, f"/issues/{number}/comments", per_page=100, page=1)
        if not isinstance(rows, list):
            raise TypeError("Expected a GitHub comment page")
        return [
            {
                "number": number,
                "id": r["id"],
                "body": r["body"],
                "association": r["author_association"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
