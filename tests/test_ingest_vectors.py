import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from hospital_bots.ingest_vectors import (
    IngestionError,
    _ensure_index,
    _report_namespaces,
    documents_for_knowledge_row,
    documents_for_note,
    iter_source_documents,
)


class FakeIndexList:
    def __init__(self, names: list[str]) -> None:
        self._names = names

    def names(self) -> list[str]:
        return self._names


class FakePinecone:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.created: list[dict[str, object]] = []

    def list_indexes(self) -> FakeIndexList:
        return FakeIndexList(self.names)

    def create_index(self, **kwargs: object) -> None:
        self.created.append(kwargs)
        self.names.append(str(kwargs["name"]))

    def describe_index(self, name: str) -> dict[str, object]:
        return {
            "dimension": 1536,
            "metric": "cosine",
            "status": {"ready": True},
        }


class NoteDocumentTests(unittest.TestCase):
    def test_long_note_is_chunked_with_stable_source_metadata(self) -> None:
        row = {
            "note_id": "N0000001",
            "patient_id": "P00001",
            "admission_id": "ADM000001",
            "note_type": "Progress Note",
            "note_datetime": "2025-01-01 10:00",
            "author_physician_id": "DR0001",
            "note_text": "clinical detail " * 20,
        }

        documents = documents_for_note(row, max_chars=60, overlap_chars=10)

        self.assertGreater(len(documents), 1)
        self.assertEqual(
            [document.vector_id for document in documents],
            [f"note-N0000001-{index:04d}" for index in range(len(documents))],
        )
        self.assertTrue(all(len(document.text) <= 60 for document in documents))
        self.assertTrue(
            all(
                document.metadata["admission_id"] == "ADM000001"
                and document.metadata["patient_id"] == "P00001"
                for document in documents
            )
        )

    def test_note_without_text_is_rejected(self) -> None:
        with self.assertRaises(IngestionError):
            documents_for_note({"note_id": "N0000001", "note_text": ""})


class KnowledgeDocumentTests(unittest.TestCase):
    def test_reused_kb_id_gets_distinct_vector_ids(self) -> None:
        first = {
            "kb_id": "0000013_2-1",
            "topic": "Example topic",
            "question_type": "information",
            "question": "What is the first example?",
            "answer": "First answer.",
            "source": "Example source",
            "source_url": "https://example.org/first",
        }
        second = {
            **first,
            "question": "What is the second example?",
            "answer": "Second answer.",
            "source_url": "https://example.org/second",
        }

        first_document = documents_for_knowledge_row(first, source_row=2)[0]
        second_document = documents_for_knowledge_row(second, source_row=3)[0]

        self.assertEqual(first_document.metadata["kb_id"], second_document.metadata["kb_id"])
        self.assertNotEqual(first_document.vector_id, second_document.vector_id)
        self.assertEqual(first_document.metadata["source_row"], 2)
        self.assertEqual(
            first_document.metadata["source_url"], "https://example.org/first"
        )
        self.assertIn("Question: What is the first example?", first_document.text)

    def test_long_answer_chunks_preserve_question_context(self) -> None:
        row = {
            "kb_id": "kb-1",
            "topic": "Example",
            "question_type": "information",
            "question": "What is this?",
            "answer": "answer text " * 30,
            "source": "Example source",
            "source_url": "https://example.org",
        }

        documents = documents_for_knowledge_row(
            row,
            source_row=2,
            max_chars=100,
            overlap_chars=10,
        )

        self.assertGreater(len(documents), 1)
        self.assertTrue(
            all("Question: What is this?" in document.text for document in documents)
        )
        self.assertTrue(all(len(document.text) <= 100 for document in documents))


class CsvIngestionTests(unittest.TestCase):
    def test_csv_rows_keep_unique_knowledge_source_row_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory)
            fields = [
                "kb_id",
                "source",
                "source_url",
                "topic",
                "topic_category",
                "synonyms",
                "question_type",
                "question",
                "answer",
                "answer_words",
            ]
            rows = [
                {
                    "kb_id": "same-id",
                    "source": "Example",
                    "source_url": "https://example.org/1",
                    "topic": "Topic",
                    "topic_category": "Disease",
                    "synonyms": "",
                    "question_type": "information",
                    "question": "What is one?",
                    "answer": "One.",
                    "answer_words": "1",
                },
                {
                    "kb_id": "same-id",
                    "source": "Example",
                    "source_url": "https://example.org/2",
                    "topic": "Topic",
                    "topic_category": "Disease",
                    "synonyms": "",
                    "question_type": "information",
                    "question": "What is two?",
                    "answer": "Two.",
                    "answer_words": "1",
                },
            ]
            with (dataset_dir / "medical_knowledge_base.csv").open(
                "w",
                newline="",
                encoding="utf-8",
            ) as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

            documents = list(
                iter_source_documents(
                    dataset_dir,
                    "knowledge",
                    max_chars=100,
                    overlap_chars=10,
                )
            )

        self.assertEqual(
            [document.vector_id for document in documents],
            ["kb-row-000002-0000", "kb-row-000003-0000"],
        )


class PineconeSetupTests(unittest.TestCase):
    def test_missing_index_is_created_with_serverless_location(self) -> None:
        pinecone = FakePinecone([])

        description = _ensure_index(
            pinecone,
            "hospital-bots-poc",
            dimensions=1536,
            cloud="aws",
            region="us-east-1",
            serverless_spec=lambda **kwargs: kwargs,
        )

        self.assertEqual(description["dimension"], 1536)
        self.assertEqual(
            pinecone.created,
            [
                {
                    "name": "hospital-bots-poc",
                    "dimension": 1536,
                    "metric": "cosine",
                    "spec": {"cloud": "aws", "region": "us-east-1"},
                }
            ],
        )

    def test_missing_index_requires_cloud_and_region(self) -> None:
        with self.assertRaisesRegex(IngestionError, "PINECONE_CLOUD"):
            _ensure_index(
                FakePinecone([]),
                "hospital-bots-poc",
                dimensions=1536,
                cloud=None,
                region=None,
                serverless_spec=lambda **kwargs: kwargs,
            )

    def test_missing_namespace_is_created_by_first_upsert(self) -> None:
        class FakeIndex:
            def describe_index_stats(self) -> dict[str, object]:
                return {"namespaces": {"clinical-notes": {"vector_count": 1}}}

        output = io.StringIO()
        with redirect_stderr(output):
            _report_namespaces(
                FakeIndex(),
                ("clinical-notes", "medical-knowledge"),
            )

        self.assertIn("medical-knowledge", output.getvalue())
        self.assertIn("first upsert", output.getvalue())


if __name__ == "__main__":
    unittest.main()
