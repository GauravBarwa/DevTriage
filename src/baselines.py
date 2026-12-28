"""Lexical retrieval over a single eligible history at a time."""

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Match(BaseModel, frozen=True):
    issue_id: str
    score: float = Field(gt=0, allow_inf_nan=False)


class TfidfRetriever:
    """Fit word and adjacent-word weights on history, then transform only the query."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.ids: list[str] = []
        self.matrix = None

    def fit(self, records: Mapping[str, str]) -> "TfidfRetriever":
        self.ids = sorted(records)
        self.matrix = None
        if self.ids:
            try:
                self.matrix = self.vectorizer.fit_transform(records[i] for i in self.ids)
            except ValueError as exc:
                # All-empty or punctuation-only histories have no searchable terms.
                if "empty vocabulary" not in str(exc):
                    raise
        return self

    def search(self, query: str, k: int, eligible_ids: Iterable[str]) -> list[Match]:
        if k < 1:
            raise ValueError("k must be positive")
        if set(eligible_ids) != set(self.ids):
            raise ValueError("Refit TF-IDF on exactly the eligible documents")
        if self.matrix is None:
            return []
        vector = self.vectorizer.transform([query])
        if not vector.nnz:
            return []
        scores = cosine_similarity(vector, self.matrix, dense_output=False).tocoo()
        ranked = sorted(
            (
                (self.ids[i], float(s))
                for i, s in zip(scores.col, scores.data, strict=True)
                if s > 0
            ),
            key=lambda x: (-x[1], x[0]),
        )
        return [Match(issue_id=i, score=s) for i, s in ranked[:k]]


def technical_tokens(text: str) -> list[str]:
    """Keep qualified names and add each component for unqualified searches."""
    tokens = []
    for term in re.findall(r"\w+(?:\.\w+)*", unicodedata.normalize("NFC", text).lower()):
        tokens.append(term)
        if "." in term:
            tokens.extend(term.split("."))
    return tokens


class BM25Retriever:
    """Okapi BM25 over the same historical text used by M0."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if not math.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires finite k1 > 0 and b in [0, 1]")
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.index: BM25Okapi | None = None

    def fit(self, records: Mapping[str, str]) -> "BM25Retriever":
        self.ids = sorted(records)
        docs = [technical_tokens(records[i]) for i in self.ids]
        # Okapi needs a nonempty vocabulary to compute average IDF.
        self.index = BM25Okapi(docs, k1=self.k1, b=self.b) if any(docs) else None
        return self

    def search(self, query: str, k: int, eligible_ids: Iterable[str]) -> list[Match]:
        if k < 1:
            raise ValueError("k must be positive")
        if set(eligible_ids) != set(self.ids):
            raise ValueError("Refit BM25 on exactly the eligible documents")
        if self.index is None:
            return []
        scores = self.index.get_scores(technical_tokens(query))
        ranked = sorted(
            ((i, float(s)) for i, s in zip(self.ids, scores, strict=True) if s > 0),
            key=lambda item: (-item[1], item[0]),
        )
        return [Match(issue_id=i, score=s) for i, s in ranked[:k]]
