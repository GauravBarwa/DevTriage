"""Exhaustive cosine search over only the permitted rows."""

import numpy as np
from pydantic import BaseModel, Field

from src.embeddings import check_vectors


class DenseMatch(BaseModel, frozen=True):
    issue_id: str
    score: float = Field(allow_inf_nan=False)


class ExactIndex:
    def __init__(self, ids: list[str], vectors: np.ndarray):
        check_vectors(vectors, len(ids))
        self.rows = {item: i for i, item in enumerate(ids)}
        if len(self.rows) != len(ids):
            raise ValueError("Duplicate index ID")
        self.vectors = vectors

    def search(self, query: np.ndarray, k: int, eligible_ids: list[str]) -> list[DenseMatch]:
        if k < 1:
            raise ValueError("k must be positive")
        check_vectors(query, 1)
        if len(set(eligible_ids)) != len(eligible_ids) or not self.rows.keys() >= set(
            eligible_ids
        ):
            raise ValueError("Invalid eligible IDs")
        # Select before scoring. Cosine equals the dot product for unit vectors.
        rows = [self.rows[i] for i in eligible_ids]
        scores = self.vectors[rows] @ query[0]
        ranked = sorted(
            zip(eligible_ids, scores, strict=True), key=lambda item: (-item[1], item[0])
        )
        return [DenseMatch(issue_id=i, score=float(score)) for i, score in ranked[:k]]
