from pathlib import Path
from typing import Annotated, Literal
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.db.qdrant import get_qdrant_client
from app.repositories.vector_repository import VectorRepository
from app.schemas.document import DocumentResponse
from app.services.extraction_service import DocumentExtractionError
from app.services.ingestion_service import (
    IngestionError,
    IngestionService,
)

router = APIRouter(prefix="/documents", tags=["Documents"])

MAX_FILE_SIZE = 10 * 1024 * 1024

@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: Annotated[UploadFile, File()],
    chunking_strategy: Annotated[
        Literal["fixed", "recursive"],
        Form(),
    ],
    db: Annotated[Session, Depends(get_db)],
) -> DocumentResponse:

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    filename = Path(file.filename).name

    if Path(filename).suffix.lower() not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported.",
        )

    file_content = await file.read()

    if not file_content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(file_content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB limit.",
        )

    vector_repository = VectorRepository(
        get_qdrant_client()
    )

    ingestion_service = IngestionService(
        db=db,
        vector_repository=vector_repository,
    )

    try:
        document = ingestion_service.ingest(
            filename=filename,
            file_content=file_content,
            strategy=chunking_strategy,
        )

        return DocumentResponse.model_validate(document)

    except DocumentExtractionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except IngestionError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

@router.get("/", response_model=list[DocumentResponse])
def list_documents(
    db: Annotated[Session, Depends(get_db)],
) -> list[DocumentResponse]:

    from app.repositories.document_repository import DocumentRepository

    repository = DocumentRepository(db)

    return [
        DocumentResponse.model_validate(document)
        for document in repository.list_all()
    ]