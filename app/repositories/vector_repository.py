from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5
from qdrant_client import QdrantClient, models
from app.core.config import settings
from app.services.chunking_service import TextChunk


class VectorRepository:
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str | None = None,
        embedding_dimension: int | None = None,
    ) -> None:
        self.client = client
        self.collection_name = collection_name or settings.qdrant_collection
        self.embedding_dimension = embedding_dimension or settings.embedding_dimension

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.embedding_dimension,
                distance=models.Distance.COSINE,
            ),
        )

    def upsert_chunks(
        self,
        document_id: str,
        filename: str,
        strategy: str,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[list[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        if not chunks:
            return 0

        self.ensure_collection()

        points = [
            self._build_point(document_id, filename, strategy, chunk, embedding)
            for chunk, embedding in zip(chunks, embeddings)
        ]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return len(points)

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
        document_id: str | None = None,
    ) -> list[models.ScoredPoint]:
        if limit <= 0:
            raise ValueError("limit must be positive.")

        if not self.client.collection_exists(self.collection_name):
            return []

        query_filter = (
            self._document_filter(document_id) if document_id is not None else None
        )

        result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return result.points

    def delete_document(self, document_id: str) -> None:
        if not self.client.collection_exists(self.collection_name):
            return

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=self._document_filter(document_id)
            ),
            wait=True,
        )

    def _build_point(
        self,
        document_id: str,
        filename: str,
        strategy: str,
        chunk: TextChunk,
        embedding: list[float],
    ) -> models.PointStruct:
        if len(embedding) != self.embedding_dimension:
            raise ValueError("Embedding dimension does not match collection.")

        return models.PointStruct(
            id=str(uuid5(NAMESPACE_URL, f"{document_id}:{chunk.index}")),
            vector=embedding,
            payload={
                "document_id": document_id,
                "filename": filename,
                "chunk_index": chunk.index,
                "chunk_text": chunk.content,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "chunking_strategy": strategy,
            },
        )

    @staticmethod
    def _document_filter(document_id: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )