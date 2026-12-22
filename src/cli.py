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
    data = commands.add_parser("data").add_subparsers(dest="action", required=True)
    data.add_parser("preprocess", help="Clean and group the verified offline snapshot")
    review = data.add_parser("audit", help="Create or check a local review file")
    review.add_argument("--sample", type=int, default=30)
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
