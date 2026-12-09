import pytest
from pydantic import ValidationError
from app.schemas.chat import ChatRequest, ChatResponse, ChatSource

def test_valid_chat_request():
    request = ChatRequest(
        session_id="session-001",
        message="What is Python?",
        document_id="document-001",
        top_k=3,
    )

    assert request.session_id == "session-001"
    assert request.message == "What is Python?"
    assert request.document_id == "document-001"
    assert request.top_k == 3

def test_chat_request_defaults():
    request = ChatRequest(
        session_id="session-001",
        message="Explain Python.",
    )

    assert request.document_id is None
    assert request.top_k == 5

@pytest.mark.parametrize(
    "data",
    [
        {"session_id": " ", "message": "Hello"},
        {"session_id": "session-001", "message": " "},
        {"session_id": "", "message": "Hello"},
    ],
)
def test_blank_values_are_rejected(data):
    with pytest.raises(ValidationError):
        ChatRequest(**data)

@pytest.mark.parametrize("top_k", [0, 11, -1])
def test_invalid_top_k_is_rejected(top_k):
    with pytest.raises(ValidationError):
        ChatRequest(
            session_id="session-001",
            message="Hello",
            top_k=top_k,
        )

def test_blank_document_id_becomes_none():
    request = ChatRequest(
        session_id="session-001",
        message="Hello",
        document_id="   ",
    )

    assert request.document_id is None

def test_chat_response():
    response = ChatResponse(
        session_id="session-001",
        answer="Python is a programming language.",
        sources=[
            ChatSource(
                document_id="document-001",
                filename="python-guide.txt",
                chunk_index=0,
                text="Python is a programming language.",
                score=0.95,
            )
        ],
    )

    assert response.session_id == "session-001"
    assert len(response.sources) == 1
    assert response.sources[0].score == 0.95