from dataclasses import dataclass
from qdrant_client import models
from app.repositories.vector_repository import VectorRepository
from app.services.embedding_service import EmbeddingService

@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float
    start_char: int
    end_char: int

class RetrievalService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_repository: VectorRepository,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_repository = vector_repository

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if limit <= 0:
            raise ValueError("Limit must be positive.")

        query_vector = self.embedding_service.embed_query(query)
        points = self.vector_repository.search(
            query_vector=query_vector,
            limit=limit,
            document_id=document_id,
        )
        return [self._to_retrieved_chunk(point) for point in points]

    @staticmethod
    def _to_retrieved_chunk(point: models.ScoredPoint) -> RetrievedChunk:
        payload = point.payload or {}
        return RetrievedChunk(
            document_id=str(payload["document_id"]),
            filename=str(payload["filename"]),
            chunk_index=int(payload["chunk_index"]),
            text=str(payload["chunk_text"]),
            score=float(point.score),
            start_char=int(payload["start_char"]),
            end_char=int(payload["end_char"]),
        )