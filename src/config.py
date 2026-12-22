"""Validate active settings and safety defaults before touching the network."""

import hashlib
import json
import os
import tomllib
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DATASET = "primordic/IssueDupesLite"


class Project(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int
    data_dir: Path
    artifact_dir: Path
    report_dir: Path
    offline: bool
    paid_api_enabled: Literal[False]

    @field_validator("data_dir", "artifact_dir", "report_dir")
    @classmethod
    def local(cls, path: Path) -> Path:
        if (
            path.is_absolute()
            or ".." in path.parts
            or not path.resolve().is_relative_to(Path.cwd())
        ):
            raise ValueError("Use a project-relative path")
        return path


class Data(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: Literal[DATASET]
    dataset_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    train_fraction: float = Field(gt=0, lt=1)
    validation_fraction: float = Field(gt=0, lt=1)
    test_fraction: float = Field(gt=0, lt=1)
    min_text_chars: int = Field(gt=0)
    max_body_chars: int = Field(gt=0)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project: Project
    data: Data
    github: dict
    retrieval: dict
    budget: dict
    planner: dict
    decision: dict
    embedding: dict
    reranker: dict
    training: dict
    rag: dict
    llm: dict

    @model_validator(mode="after")
    def check_limits(self):
        if (
            self.github.get("base_url") != "https://api.github.com"
            or self.github.get("read_only") is not True
        ):
            raise ValueError("Only read-only GitHub access allowed")
        if (
            self.decision.get("auto_action") is not False
            or self.planner.get("human_review_required") is not True
        ):
            raise ValueError("Human review required")
        b = self.budget
        if (
            b.get("currency") != "USD"
            or b.get("approved_spend") != 0
            or not 0 <= b.get("max_total_spend", -1) <= 5
        ):
            raise ValueError("No spend approved")
        d = self.data
        if abs(d.train_fraction + d.validation_fraction + d.test_fraction - 1) > 1e-9:
            raise ValueError("Split fractions must sum to one")
        r = self.retrieval
        if (
            not 0
            < r.get("display_k", 0)
            <= r.get("candidate_k", 0)
            <= min(r.get("lexical_k", 0), r.get("dense_k", 0))
        ):
            raise ValueError("Invalid retrieval depths")
        return self


def load_config(path: Path | None = None) -> Settings:
    load_dotenv(".env", interpolate=False)
    path = path or Path(os.getenv("DEVTRIAGE_CONFIG", "configs/default.toml"))
    with path.open("rb") as stream:
        return Settings.model_validate(tomllib.load(stream))


def fingerprint(settings: Settings) -> str:
    payload = json.dumps(settings.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()
