"""Ingest clinical notes and medical knowledge into Pinecone."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_DIMENSIONS = 1536
DEFAULT_BATCH_SIZE = 50
DEFAULT_MAX_CHARS = 6000
DEFAULT_OVERLAP_CHARS = 300
NOTES_NAMESPACE = "clinical-notes"
KNOWLEDGE_NAMESPACE = "medical-knowledge"


class IngestionError(Exception):
    """An input or configuration error that should be shown to the CLI user."""


@dataclass(frozen=True)
class VectorDocument:
    """Text and metadata to embed and store as one vector."""

    vector_id: str
    text: str
    metadata: dict[str, str | int]


def _chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    if max_chars < 1:
        raise ValueError("max_chars must be greater than zero")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be between zero and max_chars - 1")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = max(
                text.rfind("\n", start, end),
                text.rfind(" ", start, end),
            )
            if boundary > start + max_chars // 2:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


def documents_for_note(
    row: Mapping[str, str],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[VectorDocument]:
    note_id = row.get("note_id", "").strip()
    note_text = row.get("note_text", "").strip()
    if not note_id:
        raise IngestionError("Clinical note row is missing note_id")
    if not note_text:
        raise IngestionError(f"Clinical note {note_id} has empty note_text")

    chunks = _chunk_text(note_text, max_chars, overlap_chars)
    documents: list[VectorDocument] = []
    for chunk_index, chunk in enumerate(chunks):
        metadata: dict[str, str | int] = {
            "record_type": "clinical_note",
            "source_file": "clinical_notes.csv",
            "note_id": note_id,
            "chunk_index": chunk_index,
            "chunk_count": len(chunks),
            "text": chunk,
        }
        for key in (
            "patient_id",
            "admission_id",
            "note_type",
            "note_datetime",
            "author_physician_id",
        ):
            value = row.get(key, "").strip()
            if value:
                metadata[key] = value
        documents.append(
            VectorDocument(
                vector_id=f"note-{note_id}-{chunk_index:04d}",
                text=chunk,
                metadata=metadata,
            )
        )
    return documents


def documents_for_knowledge_row(
    row: Mapping[str, str],
    source_row: int,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[VectorDocument]:
    question = row.get("question", "").strip()
    answer = row.get("answer", "").strip()
    if not question or not answer:
        raise IngestionError(
            f"Knowledge-base row {source_row} is missing question or answer"
        )

    context_fields = (
        ("Topic", row.get("topic", "")),
        ("Question type", row.get("question_type", "")),
        ("Question", question),
        ("Answer", ""),
    )
    prefix = "\n".join(
        f"{label}: {value}" if value else label
        for label, value in context_fields
    )
    answer_budget = max_chars - len(prefix) - 1
    if answer_budget <= overlap_chars:
        raise ValueError(
            f"Knowledge-base row {source_row} leaves too little room for an answer "
            "chunk; increase --max-chars or reduce --overlap-chars"
        )

    answer_chunks = _chunk_text(answer, answer_budget, overlap_chars)
    if not answer_chunks:
        raise IngestionError(f"Knowledge-base row {source_row} has empty answer")

    metadata: dict[str, str | int] = {
        "record_type": "knowledge_answer",
        "source_file": "medical_knowledge_base.csv",
        "source_row": source_row,
        "text": "",
    }
    for key in (
        "kb_id",
        "topic",
        "topic_category",
        "question_type",
        "source",
        "source_url",
    ):
        value = row.get(key, "").strip()
        if value:
            metadata[key] = value

    documents: list[VectorDocument] = []
    for chunk_index, answer_chunk in enumerate(answer_chunks):
        text = f"{prefix} {answer_chunk}"
        chunk_metadata = {
            **metadata,
            "chunk_index": chunk_index,
            "chunk_count": len(answer_chunks),
            "text": text,
        }
        documents.append(
            VectorDocument(
                vector_id=f"kb-row-{source_row:06d}-{chunk_index:04d}",
                text=text,
                metadata=chunk_metadata,
            )
        )
    return documents


def _read_rows(
    path: Path,
    required_fields: Sequence[str],
) -> Iterator[tuple[int, dict[str, str]]]:
    if not path.is_file():
        raise IngestionError(f"Required CSV file not found: {path}")

    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise IngestionError(f"CSV file has no header: {path}")
        missing = sorted(set(required_fields) - set(reader.fieldnames))
        if missing:
            raise IngestionError(
                f"{path.name} is missing required columns: {', '.join(missing)}"
            )

        for line_number, raw_row in enumerate(reader, start=2):
            row = {
                key: value or ""
                for key, value in raw_row.items()
                if key is not None
            }
            yield line_number, row


def iter_source_documents(
    dataset_dir: Path,
    source: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> Iterator[VectorDocument]:
    if source == "notes":
        path = dataset_dir / "clinical_notes.csv"
        for _, row in _read_rows(
            path,
            ("note_id", "patient_id", "admission_id", "note_text"),
        ):
            yield from documents_for_note(row, max_chars, overlap_chars)
        return

    if source == "knowledge":
        path = dataset_dir / "medical_knowledge_base.csv"
        for source_row, row in _read_rows(
            path,
            ("kb_id", "question", "answer"),
        ):
            yield from documents_for_knowledge_row(
                row,
                source_row,
                max_chars,
                overlap_chars,
            )
        return

    raise ValueError(f"Unknown source: {source}")


def _batches(
    documents: Iterable[VectorDocument],
    batch_size: int,
) -> Iterator[list[VectorDocument]]:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")

    batch: list[VectorDocument] = []
    for document in documents:
        batch.append(document)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _attribute(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _ensure_index(
    pinecone: Any,
    index_name: str,
    dimensions: int,
    cloud: str | None,
    region: str | None,
    serverless_spec: Callable[..., Any],
) -> Any:
    index_names = pinecone.list_indexes().names()
    if index_name not in index_names:
        if not cloud or not region:
            raise IngestionError(
                f"Pinecone index {index_name!r} does not exist. Set "
                "PINECONE_CLOUD and PINECONE_REGION in .env to create a "
                "serverless index."
            )
        pinecone.create_index(
            name=index_name,
            dimension=dimensions,
            metric="cosine",
            spec=serverless_spec(cloud=cloud, region=region),
        )
        print(f"Created Pinecone index {index_name!r}; waiting until it is ready.")

    ready_by = time.monotonic() + 120
    while True:
        description = pinecone.describe_index(index_name)
        status = _attribute(description, "status")
        if _attribute(status, "ready") is True:
            break
        if time.monotonic() >= ready_by:
            raise IngestionError(
                f"Pinecone index {index_name!r} did not become ready within 120 seconds"
            )
        time.sleep(1)

    actual_dimensions = _attribute(description, "dimension")
    if actual_dimensions != dimensions:
        raise IngestionError(
            f"Pinecone index {index_name!r} has dimension {actual_dimensions}; "
            f"the embedding configuration requires {dimensions}"
        )
    metric = _attribute(description, "metric")
    if metric and str(metric).lower() != "cosine":
        raise IngestionError(
            f"Pinecone index {index_name!r} uses metric {metric!r}; "
            "create it with cosine similarity"
        )
    return description


def _report_namespaces(index: Any, namespaces: Iterable[str]) -> None:
    stats = index.describe_index_stats()
    existing = _attribute(stats, "namespaces") or {}
    for namespace in namespaces:
        if namespace not in existing:
            print(
                f"Namespace {namespace!r} does not exist; Pinecone will create "
                "it on the first upsert.",
                file=sys.stderr,
            )


def _upload_source(
    client: Any,
    index: Any,
    dataset_dir: Path,
    source: str,
    namespace: str,
    embedding_model: str,
    dimensions: int,
    batch_size: int,
    max_chars: int,
    overlap_chars: int,
) -> int:
    documents = iter_source_documents(
        dataset_dir,
        source,
        max_chars,
        overlap_chars,
    )
    uploaded = 0
    for batch_number, batch in enumerate(_batches(documents, batch_size), start=1):
        response = client.embeddings.create(
            model=embedding_model,
            input=[document.text for document in batch],
            dimensions=dimensions,
        )
        embeddings = sorted(response.data, key=lambda item: item.index)
        if len(embeddings) != len(batch):
            raise IngestionError(
                f"Embedding response count mismatch for {source} batch {batch_number}"
            )

        vectors: list[dict[str, Any]] = []
        for document, embedding in zip(batch, embeddings):
            if len(embedding.embedding) != dimensions:
                raise IngestionError(
                    f"Embedding dimension mismatch for {document.vector_id}"
                )
            vectors.append(
                {
                    "id": document.vector_id,
                    "values": embedding.embedding,
                    "metadata": document.metadata,
                }
            )

        index.upsert(vectors=vectors, namespace=namespace, show_progress=False)
        uploaded += len(vectors)
        print(f"{source}: uploaded {uploaded:,} vectors", file=sys.stderr)
    return uploaded


def upload_sources(
    dataset_dir: Path,
    sources: Sequence[str],
    index_name: str,
    notes_namespace: str,
    knowledge_namespace: str,
    embedding_model: str,
    dimensions: int,
    batch_size: int,
    max_chars: int,
    overlap_chars: int,
    rebuild: bool = False,
) -> dict[str, int]:
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not pinecone_api_key or not openai_api_key:
        missing = [
            name
            for name, value in (
                ("PINECONE_API_KEY", pinecone_api_key),
                ("OPENAI_API_KEY", openai_api_key),
            )
            if not value
        ]
        raise IngestionError(
            "Set required environment variable(s): " + ", ".join(missing)
        )

    try:
        from openai import OpenAI
        from pinecone import Pinecone, ServerlessSpec
    except ImportError as error:
        raise IngestionError(
            'Install ingestion dependencies with: python -m pip install -e ".[ingestion]"'
        ) from error

    pinecone = Pinecone(api_key=pinecone_api_key)
    _ensure_index(
        pinecone,
        index_name,
        dimensions,
        os.getenv("PINECONE_CLOUD"),
        os.getenv("PINECONE_REGION"),
        ServerlessSpec,
    )
    index_host = os.getenv("PINECONE_INDEX_HOST")
    index = (
        pinecone.Index(host=index_host)
        if index_host
        else pinecone.Index(index_name)
    )
    client = OpenAI(api_key=openai_api_key)
    namespaces = {
        "notes": notes_namespace,
        "knowledge": knowledge_namespace,
    }
    _report_namespaces(index, (namespaces[source] for source in sources))
    if rebuild:
        for source in sources:
            index.delete(delete_all=True, namespace=namespaces[source])

    results: dict[str, int] = {}
    for source in sources:
        results[source] = _upload_source(
            client,
            index,
            dataset_dir,
            source,
            namespaces[source],
            embedding_model,
            dimensions,
            batch_size,
            max_chars,
            overlap_chars,
        )
    return results


def _default_dataset_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "doctor_bot_dataset"


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if result < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return result


def _load_environment_file() -> None:
    env_file = Path(__file__).resolve().parents[2] / ".env"
    if not env_file.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError as error:
        raise IngestionError(
            'Install ingestion dependencies to load .env: '
            'python -m pip install -e ".[ingestion]"'
        ) from error
    load_dotenv(dotenv_path=env_file, override=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Embed and upload clinical notes and medical knowledge CSVs to Pinecone."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=_default_dataset_dir(),
        help="Directory containing clinical_notes.csv and medical_knowledge_base.csv",
    )
    parser.add_argument(
        "--source",
        choices=("all", "notes", "knowledge"),
        default="all",
        help="Which text corpus to process",
    )
    parser.add_argument(
        "--index-name",
        default=os.getenv("PINECONE_INDEX_NAME"),
        help="Existing Pinecone index name (or set PINECONE_INDEX_NAME)",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    )
    parser.add_argument(
        "--dimensions",
        type=_positive_int,
        default=DEFAULT_DIMENSIONS,
        help="Embedding dimensions; the Pinecone index must match",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
        help="Records per embedding/upsert batch (maximum 100)",
    )
    parser.add_argument(
        "--max-chars",
        type=_positive_int,
        default=DEFAULT_MAX_CHARS,
        help="Maximum characters in each embedded record",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=DEFAULT_OVERLAP_CHARS,
        help="Character overlap between chunks",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and count records without contacting external services",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete selected namespaces before uploading (destructive)",
    )
    parser.add_argument(
        "--notes-namespace",
        default=os.getenv("PINECONE_NOTES_NAMESPACE", NOTES_NAMESPACE),
    )
    parser.add_argument(
        "--knowledge-namespace",
        default=os.getenv("PINECONE_KNOWLEDGE_NAMESPACE", KNOWLEDGE_NAMESPACE),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if "--dry-run" not in arguments and "--help" not in arguments:
        try:
            _load_environment_file()
        except IngestionError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1

    parser = build_parser()
    args = parser.parse_args(arguments)
    if args.batch_size > 100:
        parser.error("--batch-size must be 100 or less")
    if args.overlap_chars < 0 or args.overlap_chars >= args.max_chars:
        parser.error("--overlap-chars must be between zero and max-chars - 1")
    if args.notes_namespace == args.knowledge_namespace:
        parser.error("notes and knowledge must use different Pinecone namespaces")

    sources = (
        ("notes", "knowledge")
        if args.source == "all"
        else (args.source,)
    )
    try:
        if args.dry_run:
            counts = {
                source: sum(
                    1
                    for _ in iter_source_documents(
                        args.dataset_dir,
                        source,
                        args.max_chars,
                        args.overlap_chars,
                    )
                )
                for source in sources
            }
            print(f"Dry run: would upload {sum(counts.values()):,} vectors")
            for source, count in counts.items():
                print(f"  {source}: {count:,}")
            print("No API credentials or external services were used.")
            return 0

        counts = {
            source: sum(
                1
                for _ in iter_source_documents(
                    args.dataset_dir,
                    source,
                    args.max_chars,
                    args.overlap_chars,
                )
            )
            for source in sources
        }
        for source, count in counts.items():
            print(f"Validated {source}: {count:,} vectors", file=sys.stderr)
        if not args.index_name:
            parser.error("set PINECONE_INDEX_NAME or pass --index-name")
        results = upload_sources(
            args.dataset_dir,
            sources,
            args.index_name,
            args.notes_namespace,
            args.knowledge_namespace,
            args.embedding_model,
            args.dimensions,
            args.batch_size,
            args.max_chars,
            args.overlap_chars,
            args.rebuild,
        )
    except (IngestionError, OSError, csv.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Uploaded {sum(results.values()):,} vectors to {args.index_name!r}")
    for source, count in results.items():
        namespace = (
            args.notes_namespace if source == "notes" else args.knowledge_namespace
        )
        print(f"  {source}: {count:,} vectors in namespace {namespace!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
