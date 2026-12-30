"""Pinned CPU MiniLM inference and a content-addressed corpus cache."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.io_utils import sha256_file

DIM = 384


class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    base_model: Literal["sentence-transformers/all-MiniLM-L6-v2"]
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    max_tokens: int = Field(ge=4, le=256)
    batch_size: int = Field(gt=0)
    normalize: Literal[True]
    device: Literal["cpu"]

    @field_validator("revision", mode="before")
    @classmethod
    def resolve_pin(cls, value: str) -> str:
        # Keep the original replay-v1 preparation config hash stable.
        if value == "":
            return json.loads(Path("configs/minilm.json").read_text())["revision"]
        return value


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def model_snapshot(config: EmbeddingConfig, *, download: bool = False) -> tuple[Path, dict]:
    """Only the explicit setup command may download public model files."""
    from huggingface_hub import snapshot_download

    pin = json.loads(Path("configs/minilm.json").read_text())
    if (pin["model"], pin["revision"]) != (config.base_model, config.revision):
        raise ValueError("MiniLM revision differs from configs/minilm.json")
    try:
        path = Path(
            snapshot_download(
                repo_id=config.base_model,
                revision=config.revision,
                allow_patterns=list(pin["files"]),
                local_files_only=not download,
                token=False,
            )
        )
    except OSError as exc:
        raise ValueError("MiniLM unavailable. Run python -m src.cli fetch-minilm") from exc
    for name, expected in pin["files"].items():
        if not (path / name).is_file() or sha256_file(path / name) != expected:
            raise ValueError(
                f"Missing or changed MiniLM file {name}. Check the pinned snapshot."
            )
    return path, pin


def check_vectors(vectors: np.ndarray, rows: int) -> None:
    if vectors.shape != (rows, DIM) or vectors.dtype != np.float32:
        raise ValueError(f"Expected {rows} x {DIM} float32 vectors")
    if not np.isfinite(vectors).all() or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-5
    ):
        raise ValueError("Expected finite unit vectors")


class EmbeddingModel:
    def __init__(self, config: EmbeddingConfig):
        import torch
        from sentence_transformers import SentenceTransformer

        path, pin = model_snapshot(config)
        self.config = config
        self.model = SentenceTransformer(
            str(path),
            device=config.device,
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        self.model.eval()
        self.model.max_seq_length = config.max_tokens
        if self.model.get_embedding_dimension() != DIM or self.model.device.type != "cpu":
            raise ValueError("Expected CPU MiniLM with 384 dimensions")
        self.metadata = {
            "model": config.base_model,
            "embedding": config.model_dump(),
            "weights_sha256": pin["files"]["model.safetensors"],
            "snapshot_sha256": digest(pin),
            "dimension": DIM,
            "threads": torch.get_num_threads(),
            "embedding_packages": {
                p: version(p)
                for p in (
                    "torch",
                    "sentence-transformers",
                    "transformers",
                    "tokenizers",
                    "numpy",
                )
            },
            "encoder_sha256": sha256_file(Path(__file__)),
        }
        self.fingerprint = digest(self.metadata)

    def encode(self, texts: list[str], *, progress: bool = False) -> np.ndarray:
        import torch

        if not texts:
            return np.empty((0, DIM), dtype=np.float32)
        if any(not text.strip() for text in texts):
            raise ValueError("Cannot embed blank issue text")
        with torch.inference_mode():
            vectors = self.model.encode(
                texts,
                batch_size=self.config.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=progress,
            )
        check_vectors(vectors, len(texts))
        return vectors

    def token_lengths(self, texts: list[str]) -> list[int]:
        """Include special tokens before the configured truncation limit."""
        return [
            len(ids)
            for ids in self.model.tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        ]


def corpus_vectors(
    model: EmbeddingModel, records: dict[str, str], root: Path, snapshot: str
) -> tuple[np.ndarray, dict]:
    """Rows always follow sorted IDs. Publish a complete matrix in one rename."""
    texts = [records[i] for i in sorted(records)]
    key = digest(
        {
            "model": model.fingerprint,
            "snapshot": snapshot,
            "preprocessing": sha256_file(Path("src/preprocessing.py")),
            "rows": [(i, digest(records[i])) for i in sorted(records)],
        }
    )
    folder = root / key
    hit = folder.exists()
    if not hit:
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as temp:
            stage = Path(temp)
            vectors = model.encode(texts, progress=True)
            check_vectors(vectors, len(texts))
            np.save(stage / "vectors.npy", vectors, allow_pickle=False)
            meta = {
                "key": key,
                "model": model.fingerprint,
                "snapshot": snapshot,
                "sha256": sha256_file(stage / "vectors.npy"),
                "truncated": sum(
                    n > model.config.max_tokens for n in model.token_lengths(texts)
                ),
            }
            (stage / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
            stage.rename(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    file = folder / "vectors.npy"
    if (
        meta.get("key") != key
        or meta.get("model") != model.fingerprint
        or meta.get("snapshot") != snapshot
        or meta.get("sha256") != sha256_file(file)
    ):
        raise ValueError("Invalid MiniLM cache fingerprint or checksum")
    vectors = np.load(file, allow_pickle=False)
    check_vectors(vectors, len(texts))
    return vectors, {
        **meta,
        "hit": hit,
        "vector_bytes": vectors.nbytes,
        "disk_bytes": sum(p.stat().st_size for p in folder.iterdir()),
    }
