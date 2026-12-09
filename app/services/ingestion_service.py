from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from uuid import uuid4
from sqlalchemy.orm import Session
from app.models.document import Document
from app.repositories.document_repository import DocumentRepository
from app.repositories.vector_repository import VectorRepository
from app.services.chunking_service import (
    TextChunk,
    fixed_size_chunking,
    recursive_chunking,
)
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.extraction_service import extract_text

_CHUNKERS: dict[str, Callable[[str], list[TextChunk]]] = {
    "fixed": fixed_size_chunking,
    "recursive": recursive_chunking,
}

class IngestionError(Exception):
    pass

class IngestionService:
    def __init__(
        self,
        db: Session,
        vector_repository: VectorRepository,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.document_repository = DocumentRepository(db)
        self.vector_repository = vector_repository
        self.embedding_service = embedding_service or get_embedding_service()

    def ingest(self, filename: str, file_content: bytes, strategy: str) -> Document:
        document_id = str(uuid4())
        extension = Path(filename).suffix.lower()

        document = Document(
            id=document_id,
            filename=filename,
            file_type=extension.lstrip("."),
            file_size=len(file_content),
            chunking_strategy=strategy,
            total_chunks=0,
            status="processing",
        )
        self.document_repository.create(document)

        try:
            chunker = _CHUNKERS.get(strategy)
            if chunker is None:
                raise ValueError(f"Unsupported chunking strategy: {strategy}")

            text = extract_text(file_content, filename)
            chunks = chunker(text)
            if not chunks:
                raise ValueError("No chunks were generated.")

            embeddings = self.embedding_service.embed_documents(
                [chunk.content for chunk in chunks]
            )
            self.vector_repository.upsert_chunks(
                document_id=document_id,
                filename=filename,
                strategy=strategy,
                chunks=chunks,
                embeddings=embeddings,
            )

            completed = self.document_repository.update_status(
                document_id=document_id,
                status="completed",
                total_chunks=len(chunks),
            )
            if completed is None:
                raise IngestionError("Document metadata disappeared.")

            return completed

        except Exception as exc:
            self._rollback(document_id)
            raise IngestionError(f"Failed to ingest document: {exc}") from exc

    def _rollback(self, document_id: str) -> None:
        with suppress(Exception):
            self.vector_repository.delete_document(document_id)
        with suppress(Exception):
            self.document_repository.update_status(
                document_id=document_id,
                status="failed",
            )