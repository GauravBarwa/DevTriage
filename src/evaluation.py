"""Offline, development-only evaluation on the pinned replay-v1 pilot."""

import hashlib
import json
import platform
import resource
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil
from pydantic import model_validator

from src.baselines import BM25Retriever, TfidfRetriever
from src.benchmark import eligible_ids
from src.config import Settings, fingerprint
from src.embeddings import EmbeddingConfig, EmbeddingModel, corpus_vectors
from src.io_utils import read_jsonl, sha256_file, write_jsonl_atomic
from src.metrics import latency_ms, retrieval_metrics
from src.retrieval import ExactIndex
from src.schemas import IssueRef
from src.validation import validate_benchmark

COMMAND = "python -m src.cli eval --benchmark replay-v1 --split dev --variants "
LABELS = {"M0": "TF-IDF", "M1": "BM25", "M2": "MiniLM"}


class Document(IssueRef):
    text: str

    @model_validator(mode="before")
    @classmethod
    def reject_pr(cls, row: object) -> object:
        if isinstance(row, dict) and "pull_request" in row:
            raise ValueError("Pull requests cannot enter replay")
        return row


def replay_query(
    query: Document,
    corpus: dict[str, Document],
    k: int = 20,
    *,
    retriever: TfidfRetriever | BM25Retriever | None = None,
    dense: tuple[EmbeddingModel, ExactIndex] | None = None,
) -> dict:
    """Filter before fitting. The ranker receives no judgments or future text."""
    start = perf_counter()
    ids = eligible_ids(query, list(corpus.values()))
    fit_start = perf_counter()
    if dense is not None:
        encoder, index = dense
        vector = encoder.encode([query.text])
        search_start = perf_counter()
        matches = index.search(vector, k, ids)
    else:
        engine = (retriever or TfidfRetriever()).fit({i: corpus[i].text for i in ids})
        search_start = perf_counter()
        matches = engine.search(query.text, k, ids)
    end = perf_counter()
    return {
        "query_id": query.issue_id,
        "eligible_count": len(ids),
        "eligible_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "candidates": [
            {"rank": rank, **item.model_dump()} for rank, item in enumerate(matches, 1)
        ],
        "timing_ms": {
            "eligibility": 1000 * (fit_start - start),
            ("embedding" if dense else "fit"): 1000 * (search_start - fit_start),
            "search": 1000 * (end - search_start),
            "total": 1000 * (end - start),
        },
    }


def plot_retrieval(metrics: dict, variant: str = "M0"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ks = [1, 5, 10, 20]
    for offset, label, color in [(-0.18, "hit", "#226580"), (0.18, "recall", "#ca692b")]:
        bars = ax.bar(
            [i + offset for i in range(4)],
            [metrics[f"{label}@{k}"] for k in ks],
            width=0.35,
            label=label.title(),
            color=color,
        )
        ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.set(
        xticks=range(4),
        xticklabels=ks,
        xlabel="Results inspected (k)",
        ylabel="Fraction",
        ylim=(0, 1.2),
        title=f"{variant} · {LABELS[variant]} on {metrics['positive_queries']} provisional positive queries",
    )
    ax.legend(loc="upper left", ncols=2)
    return fig


def save_run(
    root: Path,
    manifest: dict,
    predictions: list[dict],
    metrics: dict,
    reference: Path | None = None,
) -> Path:
    """Publish all artifacts together and refuse to replace a previous run."""
    import matplotlib.pyplot as plt

    dest = root / manifest["run_id"]
    root.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError("Run already exists")
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        write_jsonl_atomic(stage / "predictions.jsonl", predictions)
        for name, values in (
            ("metrics", metrics),
            ("cost", {"currency": "USD", "paid_spend": 0}),
        ):
            (stage / f"{name}.json").write_text(
                json.dumps(values, indent=2, allow_nan=False) + "\n"
            )
        r = metrics["retrieval"]
        variant = manifest["variant"]
        fig = plot_retrieval(r, variant)
        fig.savefig(stage / "retrieval.png", dpi=150)
        plt.close(fig)
        (stage / "summary.md").write_text(
            f"# {variant} · Development replay\n\n{r['positive_queries']} of {r['total_queries']} queries had a known target. "
            f"Hit@5 was {r['hit@5']:.3f}, Recall@5 was {r['recall@5']:.3f} and MRR@10 was {r['mrr@10']:.3f}. "
            f"Median replay time was {metrics['total_ms']['p50']:.2f} ms across all queries, including eligibility, query processing and search.\n\n"
            "Single repository, provisional judgments and approximate historical text. No decisions or final evaluation.\n"
        )
        if reference is not None:
            compare_runs(reference, stage, manifest, metrics)
        manifest["files"] = {p.name: sha256_file(p) for p in sorted(stage.iterdir())}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(dest)
    return dest


def revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def evaluate_variant(
    settings: Settings,
    variant: str = "M0",
    *,
    split: str = "dev",
    reference: Path | None = None,
) -> Path:
    if variant not in LABELS or split != "dev" or (reference and variant != "M1"):
        raise ValueError("Only development M0, M1, M2 or M0,M1 is enabled")
    engine = None
    dense = None
    setup = {}
    if variant == "M2":
        config = EmbeddingConfig.model_validate(settings.embedding)
    elif variant == "M1":
        engine = BM25Retriever(settings.retrieval["bm25_k1"], settings.retrieval["bm25_b"])
        model = {
            "model": "BM25Okapi",
            "k1": engine.k1,
            "b": engine.b,
            "epsilon": 0.25,
            "tokenizer": "technical_tokens v1: NFC lowercase words, dotted names plus components",
        }
    else:
        engine = TfidfRetriever()
        model = {"model": "TfidfVectorizer", "ngram_range": [1, 2], "similarity": "cosine"}
    started = datetime.now(UTC)
    timer = perf_counter()
    checked = validate_benchmark(settings)
    base = settings.project.data_dir / "benchmark" / "replay-v1" / "dev"
    info = json.loads((base / "manifest.json").read_text())
    corpus = {
        row["issue_id"]: Document.model_validate(row)
        for row in read_jsonl(base / "corpus.jsonl")
    }
    queries = list(read_jsonl(base / "queries.jsonl"))
    ingest_ms = 1000 * (perf_counter() - timer)
    if variant == "M2":
        load_start = perf_counter()
        encoder = EmbeddingModel(config)
        build_start = perf_counter()
        vectors, cache = corpus_vectors(
            encoder,
            {i: doc.text for i, doc in corpus.items()},
            settings.project.artifact_dir / "indexes" / "minilm",
            sha256_file(base / "corpus.jsonl"),
        )
        dense = (encoder, ExactIndex(sorted(corpus), vectors))
        ready = perf_counter()
        lengths = encoder.token_lengths([corpus[q["query_id"]].text for q in queries])
        setup = {
            "model_load_ms": 1000 * (build_start - load_start),
            "index_ready_ms": 1000 * (ready - build_start),
            "query_tokens": lengths,
            "queries_truncated": sum(n > config.max_tokens for n in lengths),
        }
        model = {
            **encoder.metadata,
            "model_fingerprint": encoder.fingerprint,
            "cache": cache,
            "similarity": "exact cosine",
        }
    predictions = []
    for q in queries:
        result = replay_query(corpus[q["query_id"]], corpus, retriever=engine, dense=dense)
        if result["eligible_count"] != q["eligible_count"]:
            raise ValueError("Candidate history differs from benchmark")
        predictions.append(result)
    # Join the evaluation-only answers after generating all rankings.
    targets = defaultdict(set)
    for row in read_jsonl(base / "qrels.jsonl"):
        targets[row["query_id"]].add(row["target_id"])
    rankings = {p["query_id"]: [c["issue_id"] for c in p["candidates"]] for p in predictions}
    times = [p["timing_ms"]["total"] for p in predictions]
    metrics = {
        **setup,
        "retrieval": retrieval_metrics(rankings, targets),
        "total_ms": latency_ms(times),
        "stages_ms": {
            stage: latency_ms([p["timing_ms"][stage] for p in predictions])
            for stage in ("eligibility", "embedding" if dense else "fit", "search")
        },
        "first_query_ms": times[0],
        "remaining_ms": latency_ms(times[1:]),
        "validation_and_load_ms": ingest_ms,
        "failures": 0,
        "excluded": checked["dev"]["excluded"],
        "corpus": len(corpus),
        "candidate_range": checked["dev"]["candidate_range"],
    }
    cfg = fingerprint(settings)
    manifest = {
        "run_id": started.strftime("%Y%m%dT%H%M%S%fZ") + f"-{variant}-{cfg[:10]}",
        "started": started.isoformat(),
        "evaluation_finished": datetime.now(UTC).isoformat(),
        "elapsed_seconds": perf_counter() - timer,
        "command": COMMAND + ("M0,M1" if reference else variant),
        "benchmark": "replay-v1",
        "benchmark_sha256": sha256_file(base / "manifest.json"),
        "inputs": info["checksums"],
        "status": info["status"],
        "variant": variant,
        "split": split,
        "seed": settings.project.seed,
        "config_sha256": cfg,
        "git_head": revision(),
        "source_sha256": {p.name: sha256_file(p) for p in sorted(Path("src").glob("*.py"))},
        **model,
        "ranking": ("cosine" if dense else "positive scores")
        + " descending, issue ID ascending",
        "k": 20,
        "fit": "frozen encoder, eligible rows only"
        if dense
        else "strictly earlier same-repository history per query",
        "device": "cpu",
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "logical_cpus": psutil.cpu_count(),
        "memory_bytes": psutil.virtual_memory().total,
        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "python": platform.python_version(),
        "packages": {
            p: version(p) for p in ("scikit-learn", "numpy", "scipy", "matplotlib", "rank-bm25")
        },
    }
    return save_run(
        settings.project.report_dir / "runs", manifest, predictions, metrics, reference
    )


def compare_runs(reference: Path, stage: Path, manifest: dict, metrics: dict) -> None:
    """Pair only runs with the same frozen inputs and exact per-query history."""
    import matplotlib.pyplot as plt

    prior = json.loads((reference / "manifest.json").read_text())
    keys = ("benchmark_sha256", "inputs", "split", "config_sha256", "k", "source_sha256")
    if prior["variant"] != "M0" or any(prior[key] != manifest[key] for key in keys):
        raise ValueError("Reference run has different inputs or settings")
    for name in ("metrics.json", "predictions.jsonl"):
        if sha256_file(reference / name) != prior["files"][name]:
            raise ValueError("Reference results changed")

    def histories(folder: Path) -> list[tuple[str, str]]:
        return [
            (r["query_id"], r["eligible_sha256"])
            for r in read_jsonl(folder / "predictions.jsonl")
        ]

    if histories(reference) != histories(stage):
        raise ValueError("Eligible histories differ")
    manifest["reference_run"] = prior["run_id"]
    first = json.loads((reference / "metrics.json").read_text())
    columns = ["hit@1", "hit@5", "hit@10", "hit@20", "recall@5", "mrr@10"]
    table = ["| Model | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for variant, data, offset, color in [
        ("M0", first, -0.19, "#226580"),
        ("M1", metrics, 0.19, "#ca692b"),
    ]:
        values = [data["retrieval"][key] for key in columns]
        table.append(f"| {variant} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
        bars = ax.bar(
            [i + offset for i in range(len(columns))],
            values,
            width=0.37,
            label=LABELS[variant],
            color=color,
        )
        ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.set(
        xticks=range(len(columns)),
        xticklabels=columns,
        ylim=(0, 1.2),
        title=f"Development replay · {metrics['retrieval']['positive_queries']} provisional positive queries",
    )
    ax.legend(ncols=2)
    fig.savefig(stage / "comparison.png", dpi=150)
    plt.close(fig)
    (stage / "comparison.md").write_text("\n".join(table) + "\n")
