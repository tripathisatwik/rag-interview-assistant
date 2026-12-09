from pydantic import BaseModel, ConfigDict, Field, field_validator

class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=10_000)
    document_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("document_id")
    @classmethod
    def empty_to_none(cls, value: str | None) -> str | None:
        return value or None

class ChatSource(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[ChatSource]
    booking_id: str | None = None
    booking_status: str | None = None