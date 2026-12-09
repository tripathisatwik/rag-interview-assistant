from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, status
from app.core.config import settings
from app.db.qdrant import get_qdrant_client
from app.db.redis import get_redis_client
from app.repositories.vector_repository import VectorRepository
from app.schemas.chat import ChatRequest, ChatResponse, ChatSource
from app.services.conversation_service import ConversationService
from app.services.embedding_service import get_embedding_service
from app.services.llm_service import GeminiService
from app.services.memory_service import ConversationMemory
from app.services.retrieval_service import RetrievalService
from app.services.booking_service import BookingService
from app.db.database import get_db
from sqlalchemy.orm import Session
import logging

router = APIRouter(tags=["Chat"])
logger = logging.getLogger(__name__)

def get_conversation_service(
    db: Annotated[Session, Depends(get_db)],
) -> ConversationService:
    if not settings.gemini_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gemini API key is not configured.",
        )

    return ConversationService(
        memory_service=ConversationMemory(client=get_redis_client()),
        retrieval_service=RetrievalService(
            embedding_service=get_embedding_service(),
            vector_repository=VectorRepository(client=get_qdrant_client()),
        ),
        llm_service=GeminiService(),
        booking_service=BookingService(db),
    )

ConversationServiceDep = Annotated[
    ConversationService, Depends(get_conversation_service)
]

@router.post("/chat", response_model=ChatResponse, status_code=status.HTTP_200_OK)
def chat(
    request: ChatRequest,
    conversation_service: ConversationServiceDep,
) -> ChatResponse:
    try:
        result = conversation_service.ask(
            session_id=request.session_id,
            message=request.message,
            document_id=request.document_id,
            top_k=request.top_k,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The conversation service could not generate a response.",
        ) from exc

    return ChatResponse(
        session_id=request.session_id,
        answer=result.answer,
        sources=[
            ChatSource(
                document_id=s.document_id,
                filename=s.filename,
                chunk_index=s.chunk_index,
                text=s.text,
                score=s.score,
            )
            for s in result.sources
        ],
        booking_id=result.booking_id,
        booking_status=result.booking_status,
    )