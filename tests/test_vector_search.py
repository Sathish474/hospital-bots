import unittest
from types import SimpleNamespace

from hospital_bots.vector_search import PineconeVectorSearch


class FakeOpenAI:
    def __init__(self) -> None:
        self.embeddings = self
        self.last_request: dict[str, object] | None = None

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.last_request = kwargs
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])],
            usage=SimpleNamespace(prompt_tokens=12),
        )


class FakeIndex:
    def __init__(self) -> None:
        self.last_request: dict[str, object] | None = None
        self.matches = [
            SimpleNamespace(
                id="note-N1-0000",
                score=0.91,
                metadata={
                    "note_id": "N1",
                    "admission_id": "ADM1",
                    "source_file": "clinical_notes.csv",
                    "text": "Example note",
                },
            )
        ]

    def query(self, **kwargs: object) -> SimpleNamespace:
        self.last_request = kwargs
        return SimpleNamespace(matches=self.matches)


class VectorSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.openai = FakeOpenAI()
        self.index = FakeIndex()
        self.search = PineconeVectorSearch(
            openai_client=self.openai,
            index=self.index,
            embedding_model="test-model",
            dimensions=3,
            notes_namespace="notes",
            knowledge_namespace="knowledge",
        )

    def test_note_search_requires_candidates_and_filters_by_admission(self) -> None:
        with self.assertRaisesRegex(ValueError, "admission_ids"):
            self.search.search_clinical_notes("note query", [])

        results = self.search.search_clinical_notes(
            "note query",
            ["ADM1", "ADM2", "ADM1"],
        )

        self.assertEqual(results[0]["source_id"], "N1")
        self.assertEqual(self.index.last_request["namespace"], "notes")
        self.assertEqual(
            self.index.last_request["filter"],
            {"admission_id": {"$in": ["ADM1", "ADM2"]}},
        )
        self.assertEqual(self.openai.last_request["dimensions"], 3)
        self.assertEqual(
            self.search.usage_snapshot(),
            {"embedding_queries": 1, "embedding_tokens": 12},
        )

    def test_knowledge_search_returns_source_metadata(self) -> None:
        self.index.matches = [
            SimpleNamespace(
                id="kb-row-000002-0000",
                score=0.88,
                metadata={
                    "kb_id": "duplicate-id",
                    "source_url": "https://example.org",
                    "text": "Reference answer",
                },
            )
        ]

        result = self.search.search_medical_knowledge("general query", topic="Topic")

        self.assertEqual(result[0]["metadata"]["source_url"], "https://example.org")
        self.assertEqual(self.index.last_request["namespace"], "knowledge")
        self.assertEqual(self.index.last_request["filter"], {"topic": {"$eq": "Topic"}})


if __name__ == "__main__":
    unittest.main()
