"""Command-line importer for the bundled structured CSV dataset."""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path
from typing import Sequence

from hospital_bots.data_store import load_dataset


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load the hospital bot CSV files into a local SQLite database."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=_project_root() / "doctor_bot_dataset",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=_project_root() / "data" / "hospital_bots.sqlite3",
        help="Database file to create or refresh",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        row_counts = load_dataset(args.database, args.dataset_dir)
    except (OSError, csv.Error, sqlite3.Error, ValueError) as error:
        print(f"Error loading dataset: {error}", file=sys.stderr)
        return 1

    total = sum(row_counts.values())
    print(f"Loaded {total:,} rows into {args.database}")
    for table, count in row_counts.items():
        print(f"  {table}: {count:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
