from qdrant_client import QdrantClient
from app.repositories.vector_repository import VectorRepository
from app.services.chunking_service import TextChunk


def test_qdrant_upsert_and_search():
    client = QdrantClient(location=":memory:")
    repository = VectorRepository(client)

    chunks = [
        TextChunk(
            index=0,
            content="Python is a programming language.",
            start_char=0,
            end_char=35,
        ),
        TextChunk(
            index=1,
            content="FastAPI is a Python web framework.",
            start_char=36,
            end_char=70,
        ),
    ]

    embeddings = [
        [0.1] * 384,
        [0.2] * 384,
    ]

    stored = repository.upsert_chunks(
        document_id="test-document",
        filename="test.txt",
        strategy="fixed",
        chunks=chunks,
        embeddings=embeddings,
    )

    assert stored == 2

    results = repository.search(
        query_vector=[0.1] * 384,
        limit=2,
        document_id="test-document",
    )

    assert len(results) == 2
    assert results[0].payload["document_id"] == "test-document"


def test_qdrant_document_deletion():
    client = QdrantClient(location=":memory:")
    repository = VectorRepository(client)

    chunks = [
        TextChunk(
            index=0,
            content="Test document content.",
            start_char=0,
            end_char=23,
        )
    ]

    repository.upsert_chunks(
        document_id="delete-me",
        filename="test.txt",
        strategy="fixed",
        chunks=chunks,
        embeddings=[[0.1] * 384],
    )

    repository.delete_document("delete-me")

    results = repository.search(
        query_vector=[0.1] * 384,
        limit=5,
        document_id="delete-me",
    )

    assert len(results) == 0
