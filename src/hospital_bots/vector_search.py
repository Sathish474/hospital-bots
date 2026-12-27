"""Pinecone-backed semantic search for notes and reference knowledge."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from hospital_bots.ingest_vectors import (
    DEFAULT_EMBEDDING_MODEL,
    _load_environment_file,
)


class PineconeVectorSearch:
    """Query the two namespaces created by the vector ingestion command."""

    def __init__(
        self,
        openai_client: Any | None = None,
        index: Any | None = None,
        embedding_model: str | None = None,
        dimensions: int | None = None,
        notes_namespace: str | None = None,
        knowledge_namespace: str | None = None,
    ) -> None:
        if openai_client is None or index is None:
            _load_environment_file()
            openai_key = os.getenv("OPENAI_API_KEY")
            pinecone_key = os.getenv("PINECONE_API_KEY")
            index_name = os.getenv("PINECONE_INDEX_NAME")
            if not openai_key or not pinecone_key or not index_name:
                raise ValueError(
                    "Set OPENAI_API_KEY, PINECONE_API_KEY, and "
                    "PINECONE_INDEX_NAME before using vector search"
                )
            try:
                from openai import OpenAI
                from pinecone import Pinecone
            except ImportError as error:
                raise RuntimeError(
                    'Install vector dependencies with: python -m pip install -e ".[ingestion]"'
                ) from error

            pinecone = Pinecone(api_key=pinecone_key)
            description = pinecone.describe_index(index_name)
            dimensions = dimensions or getattr(description, "dimension", None)
            index_host = os.getenv("PINECONE_INDEX_HOST")
            index = (
                pinecone.Index(host=index_host)
                if index_host
                else pinecone.Index(index_name)
            )
            openai_client = OpenAI(api_key=openai_key)

        self._openai = openai_client
        self._index = index
        self.embedding_model = (
            embedding_model
            or os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        )
        self.dimensions = dimensions or 1536
        self.notes_namespace = (
            notes_namespace
            or os.getenv("PINECONE_NOTES_NAMESPACE", "clinical-notes")
        )
        self.knowledge_namespace = (
            knowledge_namespace
            or os.getenv("PINECONE_KNOWLEDGE_NAMESPACE", "medical-knowledge")
        )
        self.reset_usage()

    def reset_usage(self) -> None:
        self._embedding_queries = 0
        self._embedding_tokens = 0
        self._embedding_usage_complete = True

    def usage_snapshot(self) -> dict[str, int | None]:
        return {
            "embedding_queries": self._embedding_queries,
            "embedding_tokens": (
                self._embedding_tokens
                if self._embedding_usage_complete
                else None
            ),
        }

    def _embed_query(self, query: str) -> list[float]:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        self._embedding_queries += 1
        response = self._openai.embeddings.create(
            model=self.embedding_model,
            input=[query],
            dimensions=self.dimensions,
        )
        usage = getattr(response, "usage", None)
        if isinstance(usage, Mapping):
            token_count = usage.get("prompt_tokens")
            if token_count is None:
                token_count = usage.get("total_tokens")
        else:
            token_count = getattr(usage, "prompt_tokens", None)
            if token_count is None:
                token_count = getattr(usage, "total_tokens", None)
        if token_count is None:
            self._embedding_usage_complete = False
        else:
            self._embedding_tokens += int(token_count)
        if not response.data:
            raise RuntimeError("Embedding service returned no vector for the query")
        return response.data[0].embedding

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")

    @staticmethod
    def _result(match: Any) -> dict[str, Any]:
        raw_metadata = getattr(match, "metadata", None) or {}
        metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        vector_id = getattr(match, "id", None)
        return {
            "vector_id": vector_id,
            "score": getattr(match, "score", None),
            "text": metadata.get("text"),
            "source_file": metadata.get("source_file"),
            "source_id": (
                metadata.get("note_id")
                or metadata.get("kb_id")
                or metadata.get("source_row")
            ),
            "metadata": dict(metadata),
        }

    def search_medical_knowledge(
        self,
        query: str,
        top_k: int = 5,
        topic: str | None = None,
        question_type: str | None = None,
    ) -> list[dict[str, Any]]:
        self._validate_top_k(top_k)
        metadata_filter: dict[str, Any] = {}
        if topic:
            metadata_filter["topic"] = {"$eq": topic}
        if question_type:
            metadata_filter["question_type"] = {"$eq": question_type}

        response = self._index.query(
            vector=self._embed_query(query),
            top_k=top_k,
            namespace=self.knowledge_namespace,
            include_metadata=True,
            **({"filter": metadata_filter} if metadata_filter else {}),
        )
        return [self._result(match) for match in response.matches]

    def search_clinical_notes(
        self,
        query: str,
        admission_ids: Sequence[str],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        self._validate_top_k(top_k)
        candidate_ids = list(
            dict.fromkeys(value.strip() for value in admission_ids if value.strip())
        )
        if not candidate_ids:
            raise ValueError(
                "Provide admission_ids from a structured admission search; "
                "unrestricted note search is not supported"
            )
        if len(candidate_ids) > 100:
            raise ValueError("At most 100 admission_ids can be searched at once")

        response = self._index.query(
            vector=self._embed_query(query),
            top_k=top_k,
            namespace=self.notes_namespace,
            include_metadata=True,
            filter={"admission_id": {"$in": candidate_ids}},
        )
        return [self._result(match) for match in response.matches]
