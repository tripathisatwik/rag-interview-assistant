from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api.routes.documents import router as documents_router
from app.core.config import settings
from app.db.init_db import initialize_database

@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield

app = FastAPI(
    title=settings.app_name,
    description="Document ingestion and conversational RAG assistant.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(
    documents_router,
    prefix="/api/v1",
)

@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "healthy"}