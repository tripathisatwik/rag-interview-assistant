"""App config file"""

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "RAG Interview Assistant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "document_chunks"
    database_url: str = "sqlite:///./rag_assistant.db"
    
    embedding_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dimension: int = 384

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()