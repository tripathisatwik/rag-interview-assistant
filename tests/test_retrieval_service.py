from collections.abc import Iterator

import pytest
from qdrant_client import QdrantClient

from app.repositories.vector_repository import VectorRepository
from app.services.chunking_service import TextChunk
from app.services.retrieval_service import RetrievalService


class FakeEmbeddingService:
    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        return [1.0] + [0.0] * 383


@pytest.fixture
def retrieval_service() -> Iterator[RetrievalService]:
    client = QdrantClient(location=":memory:")
    repository = VectorRepository(
        client=client,
        collection_name="test_retrieval",
        embedding_dimension=384,
    )
    chunks = [
        TextChunk(0, "Python is used for backend development.", 0, 42),
        TextChunk(1, "SQL is used for querying relational databases.", 43, 91),
    ]
    embeddings = [
        [1.0] + [0.0] * 383,
        [0.0, 1.0] + [0.0] * 382,
    ]
    repository.upsert_chunks(
        document_id="test-document-001",
        filename="technical-guide.txt",
        strategy="fixed",
        chunks=chunks,
        embeddings=embeddings,
    )

    yield RetrievalService(
        embedding_service=FakeEmbeddingService(),
        vector_repository=repository,
    )
    client.close()


def test_retrieve_relevant_chunks(retrieval_service: RetrievalService) -> None:
    results = retrieval_service.retrieve(query="Tell me about Python", limit=2)

    assert len(results) == 2
    assert results[0].filename == "technical-guide.txt"
    assert results[0].document_id == "test-document-001"
    assert results[0].chunk_index == 0
    assert "Python" in results[0].text
    assert results[0].score >= results[1].score


def test_retrieve_with_document_filter(retrieval_service: RetrievalService) -> None:
    results = retrieval_service.retrieve(
        query="Tell me about Python",
        document_id="nonexistent-document",
    )
    assert results == []


@pytest.mark.parametrize(
    ("query", "limit"),
    [
        ("   ", 5),
        ("Python", 0),
    ],
)
def test_retrieve_invalid_input(
    retrieval_service: RetrievalService,
    query: str,
    limit: int,
) -> None:
    with pytest.raises(ValueError):
        retrieval_service.retrieve(query=query, limit=limit)