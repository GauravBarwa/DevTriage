"""Run from the repository root with python -m src.cli."""

import argparse
import csv
import json
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

import psutil
import requests
from pydantic import ValidationError

from src.config import DATASET, Settings, fingerprint, load_config
from src.dataset import audit, download_pairs, preprocess
from src.github_client import Window
from src.github_snapshot import fetch, replay_summary, reservations, verify


def doctor(settings: Settings) -> dict:
    return {
        "python": platform.python_version(),
        "os": platform.freedesktop_os_release()["PRETTY_NAME"],
        "logical_cpus": psutil.cpu_count(),
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "free_gib": round(shutil.disk_usage(".").free / 2**30, 1),
        "device": settings.embedding["device"],
        "paid_api": settings.project.paid_api_enabled,
        "github_read_only": settings.github["read_only"],
        "config_hash": fingerprint(settings),
        "packages": {
            p: version(p)
            for p in (
                "datasets",
                "pydantic",
                "requests",
                "ipykernel",
                "numpy",
                "pandas",
                "scikit-learn",
            )
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check the local environment")
    commands.add_parser("fetch-minilm", help="Cache and verify the pinned public CPU encoder")
    evaluation = commands.add_parser(
        "eval", help="Evaluate retrieval on the offline development pilot"
    )
    evaluation.add_argument("--benchmark", choices=["replay-v1"], required=True)
    evaluation.add_argument("--split", choices=["dev"], required=True)
    evaluation.add_argument("--variants", choices=["M0", "M1", "M2", "M0,M1"], required=True)
    data = commands.add_parser("data").add_subparsers(dest="action", required=True)
    data.add_parser("preprocess", help="Clean and group the verified offline snapshot")
    split = data.add_parser(
        "prepare", help="Create and verify grouped splits with pinned reservations"
    )
    split.add_argument("--seed", type=int)
    benchmark = commands.add_parser("benchmark").add_subparsers(dest="task", required=True)
    data.add_parser(
        "bundle-plan", help="Print a train and validation input plan without exporting data"
    )
    validate = benchmark.add_parser("validate", help="Check existing replay-v1 files offline")
    validate.add_argument("--benchmark", choices=["replay-v1"], default="replay-v1")
    build = benchmark.add_parser("build", help="Build the development replay only")
    build.add_argument(
        "--fetch-review-threads",
        action="store_true",
        help="Fetch missing development review comments only",
    )
    build.add_argument("--config-id", choices=["replay-v1"], default="replay-v1")
    review = data.add_parser("audit", help="Create or check a local review file")
    review.add_argument("--sample", type=int, default=30)
    collect = data.add_parser(
        "fetch", help="Collect public GitHub issues or a reserved replay window"
    )
    mode = collect.add_mutually_exclusive_group(required=True)
    mode.add_argument("--repo")
    mode.add_argument("--replay", choices=["dev", "final"])
    collect.add_argument("--max-pages", type=int)
    collect.add_argument("--dry-run", action="store_true")
    collect.add_argument(
        "--offline", action="store_true", help="Verify a pinned replay snapshot"
    )
    get = data.add_parser("download", help="Verify or acquire the pinned issue pairs")
    get.add_argument("--dataset", choices=[DATASET], default=DATASET)
    get.add_argument("--source", type=Path, help="Use a local copy of the pinned CSV")
    get.add_argument("--offline", action="store_true")
    get.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        settings = load_config(args.config)
        if args.command == "doctor":
            result = doctor(settings)
        elif args.command == "fetch-minilm":
            from src.embeddings import EmbeddingConfig, model_snapshot

            _, result = model_snapshot(
                EmbeddingConfig.model_validate(settings.embedding),
                download=not settings.project.offline,
            )
        elif args.command == "eval":
            from src.evaluation import evaluate_variant

            paired = args.variants == "M0,M1"
            reference = evaluate_variant(settings) if paired else None
            folder = evaluate_variant(
                settings,
                "M1" if paired else args.variants,
                split=args.split,
                reference=reference,
            )
            result = {
                "folder": str(folder),
                "metrics": json.loads((folder / "metrics.json").read_text()),
            }
        elif args.command == "benchmark" and args.task == "validate":
            from src.validation import validate_benchmark

            result = validate_benchmark(settings)
        elif args.command == "benchmark":
            from src.benchmark import build_dev, collect_review_threads

            if args.fetch_review_threads:
                collect_review_threads(settings)

            folder = build_dev(settings)
            manifest = json.loads((folder / "manifest.json").read_text())
            result = {
                "folder": str(folder),
                "counts": manifest["counts"],
                "excluded": manifest["excluded"],
                "status": manifest["status"],
            }
        elif args.action == "prepare":
            from src.splits import prepare

            folder = prepare(settings, seed=args.seed)
            split_info = json.loads((folder / "splits.json").read_text())
            result = {
                "folder": str(folder),
                "counts": split_info["counts"],
                "excluded": split_info["excluded"],
            }
        elif args.action == "bundle-plan":
            from src.validation import bundle_plan

            result = bundle_plan(settings)
        elif args.action == "fetch":
            if args.replay and args.max_pages is not None:
                parser.error("Reserved windows have fixed page budgets")
            window = (
                reservations()[args.replay]
                if args.replay
                else Window(
                    repo=args.repo, max_pages=1 if args.max_pages is None else args.max_pages
                )
            )
            result = window.model_dump(mode="json")
            if window.max_pages > settings.github["max_pages_per_repo"]:
                parser.error("Page budget exceeds configuration")
            if args.offline:
                if not args.replay or args.dry_run:
                    parser.error("--offline requires --replay without --dry-run")
                result = replay_summary(settings, args.replay)
            elif not args.dry_run:
                folder = fetch(settings, window, role=args.replay)
                result.update(folder=str(folder), coverage=verify(folder)["coverage"])
        elif args.action == "preprocess":
            folder = preprocess(settings)
            result = {
                "folder": str(folder),
                "report": json.loads((folder / "preprocessing_report.json").read_text()),
            }
        elif args.action == "audit":
            result = audit(settings, args.sample)
        elif args.dry_run:
            result = settings.data.model_dump()
        else:
            result = download_pairs(settings, source=args.source, offline=args.offline)
    except requests.RequestException:
        parser.error("Dataset request failed. Retry or supply the pinned CSV with --source.")
    except ValidationError as exc:
        parser.error(str(exc.errors(include_input=False, include_url=False)))
    except (OSError, ValueError, csv.Error, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
