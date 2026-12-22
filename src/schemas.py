"""Identity and time checks shared by issue sources."""

import re
from datetime import UTC, datetime

from pydantic import AwareDatetime, BaseModel, Field, field_validator


class IssueRef(BaseModel):
    repo: str
    number: int = Field(gt=0, strict=True)
    created_at: AwareDatetime

    @field_validator("repo")
    @classmethod
    def validate_repo(cls, value: str) -> str:
        if not re.fullmatch(
            r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*/[A-Za-z0-9_.-]+", value
        ) or value.split("/")[1] in {".", ".."}:
            raise ValueError("Expected owner/repository")
        return value

    @field_validator("created_at", mode="before")
    @classmethod
    def parse_date(cls, value: str | datetime) -> datetime:
        if isinstance(value, str):
            return datetime.fromisoformat(value)
        if not isinstance(value, datetime):
            raise ValueError("Expected ISO timestamp")  # noqa: TRY004 - wrapped by Pydantic
        return value

    @field_validator("created_at")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @property
    def issue_id(self) -> str:
        return f"{self.repo.lower()}#{self.number}"


class SanitizedIssue(IssueRef):
    """Day 2 source subset. No GitHub state or label fields."""

    schema_version: int = 1
    title: str
    body: str
    missing_body: bool
    truncated: bool
    content_hash: str
    snapshot_id: str
    retrieved_at: AwareDatetime
    sanitized: bool = True

    @property
    def url(self) -> str:
        return f"https://github.com/{self.repo}/issues/{self.number}"


class PositiveEdge(BaseModel):
    """Unordered source relation with optional chronological orientation."""

    pair_id: str
    repo: str
    issue_a_id: str
    issue_b_id: str
    component_id: str
    query_id: str | None
    earlier_id: str | None
    source_row: int
    source_revision: str
    provenance: str = "primordic/IssueDupesLite"
    label: int = 1
