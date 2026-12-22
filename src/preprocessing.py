"""Clean only the title and body. Never pass a source row to a model."""

import hashlib
import re
import unicodedata
from html import unescape

from src.schemas import SanitizedIssue

# Remove the complete annotation line, including Markdown link destinations.
MARKER = re.compile(
    r"\b(?:(?:duplicate(?:d|s)?|dupe?)\s+(?:of|to|by|for|issue\s*#)\b|"
    r"(?:marked|closed|closing)\s+(?:this\s+)?as\s+(?:a\s+)?duplicate|"
    r"(?:dup(?:e|licate)?|same as|see also)\s*[:=-]?\s*(?:#|https?://)|"
    r"(?:duplicate|dupe)\s*[:=-]?\s*\w[\w.-]*/[\w.-]+#)|"
    r"^\s*\[duplicate\]",
    re.IGNORECASE,
)
REFERENCE = re.compile(
    r"https?://github\.com/[\w.-]+/[\w.-]+/(?:issues|pull)/\d+\S*|\bissue\s*#?\s*\d+\b|/issues?/\d+\b|(?<![\w#])(?:[\w.-]{1,39}/[\w.-]{1,100})?#\d+\b",
    re.IGNORECASE,
)
SECRET = re.compile(
    r"-----BEGIN [^-]*PRIVATE KEY-----[\s\S]*?(?:-----END [^-]*PRIVATE KEY-----|\Z)|"
    r"\b(?:gh[pousr]_|github_pat_|sk-|AKIA)[\w-]{12,}|"
    r"\b(?:password|passwd|api[_-]?key|access[_-]?token|token|secret|authorization)[\"']?\s*[:=]\s*(?:bearer\s+|basic\s+)?[^\s,;]+|"
    r"\bbearer\s+[\w.=-]+|https?://[^/\s]+:[^/\s]+@|"
    r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[a-z]{2,}",
    re.IGNORECASE,
)
IMPORTANT = re.compile(
    r"error|exception|traceback|reproduc|steps to|failed|panic", re.IGNORECASE
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def redact(text: str) -> str:
    return SECRET.sub("[REDACTED]", text)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", unescape(text)).replace("\u200b", "")
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


def clean(text: str) -> str:
    lines = redact(normalize(text)).splitlines()
    kept = [line for line in lines if not MARKER.search(line)]
    return re.sub(r"\n{3,}", "\n\n", REFERENCE.sub("", "\n".join(kept))).strip()


def cap_body(body: str, limit: int) -> str:
    """Reserve half for context, a quarter for errors, and the rest for the tail."""
    if len(body) <= limit:
        return body
    if limit < 16:
        return body[:limit]
    room = limit - 6
    start, end = room // 2, room // 4
    middle = body[start:-end]
    evidence = "\n".join(line for line in middle.splitlines() if IMPORTANT.search(line))
    return body[:start] + "\n…\n" + evidence[: room - start - end] + "\n…\n" + body[-end:]


def feature_text(title: str, body: str) -> str:
    return f"{title}\n{body}".strip()


def sanitize_issue(row: dict, side: str, manifest: dict, limit: int) -> SanitizedIssue:

    number = str(row.get(side + "_issue_num", ""))
    if not re.fullmatch(r"[1-9][0-9]*", number):
        raise ValueError("invalid_number")
    title = row.get(side + "_title") or ""
    body = row.get(side + "_body") or ""
    if not isinstance(body, str) or not isinstance(title, str):
        raise TypeError("invalid_text")
    title = clean(title)
    full = clean(body)
    clipped = cap_body(full, limit)
    return SanitizedIssue(
        repo=row["name"],
        number=int(number),
        created_at=row.get(side + "_issue_created_at"),
        title=title,
        body=clipped,
        missing_body=not body.strip(),
        truncated=len(full) > limit,
        content_hash=digest(feature_text(title, clipped)),
        snapshot_id=manifest["revision"],
        retrieved_at=manifest["acquired_at"],
    )
