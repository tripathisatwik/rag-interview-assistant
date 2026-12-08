from collections.abc import Sequence
from fastembed import TextEmbedding
from app.core.config import settings
from functools import lru_cache

class EmbeddingService:
    def __init__(self, model_name: str | None = None) -> None:
        self.model = TextEmbedding(model_name=model_name or settings.embedding_model)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Input texts cannot contain empty values.")

        return [vector.tolist() for vector in self.model.embed(list(texts))]

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        return self.embed_documents([query])[0]

@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()