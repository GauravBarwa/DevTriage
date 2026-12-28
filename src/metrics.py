"""Pure metric calculations. Undefined rates are represented by None."""

import math
from collections.abc import Mapping, Sequence
from statistics import mean

import numpy as np


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float | None:
    if k < 1:
        raise ValueError("k must be positive")
    return float(bool(relevant.intersection(ranked[:k]))) if relevant else None


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float | None:
    if k < 1:
        raise ValueError("k must be positive")
    return ratio(len(relevant.intersection(ranked[:k])), len(relevant))


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float | None:
    if k < 1:
        raise ValueError("k must be positive")
    if not relevant:
        return None
    return next((1 / rank for rank, key in enumerate(ranked[:k], 1) if key in relevant), 0.0)


def retrieval_metrics(
    rankings: Mapping[str, Sequence[str]], targets: Mapping[str, set[str]]
) -> dict:
    """Macro average over queries with known targets, including empty result lists."""
    if targets.keys() - rankings.keys():
        raise ValueError("Missing predictions for a judged query")
    if any(len(ids) != len(set(ids)) for ids in rankings.values()):
        raise ValueError("Repeated candidate ID")
    cases = [(rankings[q], truth) for q, truth in targets.items() if truth]
    result = {"positive_queries": len(cases), "total_queries": len(rankings)}
    for k in (1, 5, 10, 20):
        for label, fn in (("hit", hit_at_k), ("recall", recall_at_k)):
            result[f"{label}@{k}"] = mean(fn(ids, t, k) for ids, t in cases) if cases else None
    result["mrr@10"] = mean(reciprocal_rank(ids, t) for ids, t in cases) if cases else None
    return result


def latency_ms(values: Sequence[float]) -> dict:
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Invalid latency")
    return {
        "n": len(values),
        "p50": float(np.percentile(values, 50)) if values else None,
        "p95": float(np.percentile(values, 95)) if values else None,
    }


def pair_metrics(
    labels: Sequence[int], predictions: Sequence[int], scores: Sequence[float] | None = None
) -> dict:
    """For future reviewed binary pairs only. M0 produces no binary predictions."""
    if any(x not in (0, 1) for row in (labels, predictions) for x in row):
        raise ValueError("Binary labels required")
    ap = None
    if scores is not None:
        from sklearn.metrics import average_precision_score

        if len(scores) != len(labels) or not all(map(math.isfinite, scores)):
            raise ValueError("One finite score per pair required")
        if sum(labels):
            ap = float(average_precision_score(labels, scores))
    pairs = list(zip(labels, predictions, strict=True))
    tp, fp, tn, fn = (pairs.count(pair) for pair in ((1, 1), (0, 1), (0, 0), (1, 0)))
    return {
        "support": len(pairs),
        "average_precision": ap,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def decision_metrics(
    targets: Mapping[str, set[str] | None], alerts: Mapping[str, str], abstained: set[str]
) -> dict:
    """Empty target set means reviewed no-known-duplicate. None means unjudged."""
    if alerts.keys() & abstained or (alerts.keys() | abstained) - targets.keys():
        raise ValueError("Inconsistent decision IDs")
    positives = {q for q, t in targets.items() if t}
    negatives = {q for q, t in targets.items() if t == set()}
    judged = alerts.keys() & (positives | negatives)
    correct = sum(alerts[q] in targets[q] for q in judged)
    return {
        "precision": ratio(correct, len(judged)),
        "recall": ratio(correct, len(positives)),
        "correct_alerts": correct,
        "f1": ratio(2 * correct, len(judged) + len(positives)),
        "positive_queries": len(positives),
        "reviewed_negatives": len(negatives),
        "abstentions": len(abstained),
        "total_queries": len(targets),
        "judged_alerts": len(judged),
        "unjudged_alerts": len(alerts) - len(judged),
        "false_alert_rate": ratio(len(negatives & judged), len(negatives)),
        "abstention_rate": ratio(len(abstained), len(targets)),
        "coverage": ratio(len(targets) - len(abstained), len(targets)),
    }
