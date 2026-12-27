"""Load the bundled CSV dataset into a local SQLite database."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Sequence

DATASET_FILES = {
    "patients": "patients.csv",
    "physicians": "physicians.csv",
    "admissions": "admissions.csv",
    "admission_diagnoses": "admission_diagnoses.csv",
    "admission_procedures": "admission_procedures.csv",
    "patient_conditions": "patient_conditions.csv",
    "medications": "medications.csv",
    "allergies": "allergies.csv",
    "clinical_notes": "clinical_notes.csv",
    "drug_lookup": "drug_lookup.csv",
    "medical_knowledge_base": "medical_knowledge_base.csv",
    "kb_coverage_for_admission_reasons": "kb_coverage_for_admission_reasons.csv",
    "data_dictionary": "data_dictionary.csv",
}

INDEX_COLUMNS = (
    ("admissions", ("patient_id",)),
    ("admissions", ("admit_datetime",)),
    ("admissions", ("department",)),
    ("admissions", ("physician_id",)),
    ("admission_diagnoses", ("admission_id",)),
    ("admission_diagnoses", ("patient_id",)),
    ("admission_procedures", ("admission_id",)),
    ("patient_conditions", ("patient_id",)),
    ("medications", ("patient_id",)),
    ("medications", ("admission_id",)),
    ("allergies", ("patient_id",)),
    ("clinical_notes", ("admission_id",)),
    ("clinical_notes", ("patient_id",)),
    ("clinical_notes", ("note_datetime",)),
)
IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _quote_identifier(identifier: str) -> str:
    if not IDENTIFIER_PATTERN.fullmatch(identifier):
        raise ValueError(f"Unsupported SQL identifier: {identifier!r}")
    return f'"{identifier}"'


def _database_path(value: Path | str) -> str:
    path_string = str(value)
    if path_string != ":memory:":
        Path(path_string).parent.mkdir(parents=True, exist_ok=True)
    return path_string


def load_dataset(
    database_path: Path | str,
    dataset_dir: Path,
    files: Sequence[str] | None = None,
) -> dict[str, int]:
    """Replace selected tables with CSV contents and return row counts.

    Every imported table is a raw staging table: all source columns are TEXT,
    with `_source_row` preserving the row's location in the CSV.
    """
    selected_files = tuple(files) if files is not None else tuple(DATASET_FILES)
    unknown_tables = set(selected_files) - DATASET_FILES.keys()
    if unknown_tables:
        raise ValueError(f"Unknown dataset tables: {', '.join(sorted(unknown_tables))}")

    db_path = _database_path(database_path)
    connection = sqlite3.connect(db_path)
    row_counts: dict[str, int] = {}
    try:
        with connection:
            for table in selected_files:
                csv_path = dataset_dir / DATASET_FILES[table]
                if not csv_path.is_file():
                    raise FileNotFoundError(f"Dataset file not found: {csv_path}")

                with csv_path.open(newline="", encoding="utf-8-sig") as source:
                    reader = csv.DictReader(source)
                    columns = reader.fieldnames
                    if not columns:
                        raise ValueError(f"CSV has no header: {csv_path}")
                    if len(columns) != len(set(columns)):
                        raise ValueError(f"CSV has duplicate column names: {csv_path}")
                    if "_source_row" in columns:
                        raise ValueError(
                            f"CSV uses reserved column name _source_row: {csv_path}"
                        )
                    quoted_table = _quote_identifier(table)
                    quoted_columns = [_quote_identifier(column) for column in columns]
                    connection.execute(f"DROP TABLE IF EXISTS {quoted_table}")
                    connection.execute(
                        f"CREATE TABLE {quoted_table} "
                        f"({_quote_identifier('_source_row')} INTEGER PRIMARY KEY, "
                        + ", ".join(f"{column} TEXT" for column in quoted_columns)
                        + ")"
                    )
                    insert_sql = (
                        f"INSERT INTO {quoted_table} "
                        f"({_quote_identifier('_source_row')}, "
                        + ", ".join(quoted_columns)
                        + ") VALUES ("
                        + ", ".join("?" for _ in range(len(columns) + 1))
                        + ")"
                    )
                    count = 0
                    batch: list[tuple[str | int, ...]] = []
                    for source_row, raw_row in enumerate(reader, start=2):
                        if None in raw_row:
                            raise ValueError(
                                f"CSV row {source_row} has more fields than its header: "
                                f"{csv_path}"
                            )
                        batch.append(
                            (
                                source_row,
                                *(raw_row.get(column) or "" for column in columns),
                            )
                        )
                        if len(batch) >= 1000:
                            connection.executemany(insert_sql, batch)
                            count += len(batch)
                            batch.clear()
                    if batch:
                        connection.executemany(insert_sql, batch)
                        count += len(batch)
                    row_counts[table] = count

            for index_number, (table, columns) in enumerate(INDEX_COLUMNS):
                if table not in selected_files:
                    continue
                quoted_table = _quote_identifier(table)
                for column in columns:
                    if column not in reader_columns(connection, table):
                        continue
                    index_name = _quote_identifier(f"idx_{table}_{column}_{index_number}")
                    connection.execute(
                        f"CREATE INDEX {index_name} ON {quoted_table} "
                        f"({_quote_identifier(column)})"
                    )
    finally:
        connection.close()
    return row_counts


def reader_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    """Return column names for an already imported table."""
    if not IDENTIFIER_PATTERN.fullmatch(table):
        raise ValueError(f"Unsupported SQL identifier: {table!r}")
    return {
        str(row[1])
        for row in connection.execute(f"PRAGMA table_info({_quote_identifier(table)})")
    }
