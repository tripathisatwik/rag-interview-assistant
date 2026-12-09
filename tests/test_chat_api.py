import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.api.routes.chat import get_conversation_service
from app.services.conversation_service import ConversationResult
from app.services.retrieval_service import RetrievedChunk

class FakeConversationService:
    def ask(
        self,
        session_id,
        message,
        document_id=None,
        top_k=5,
    ):
        return ConversationResult(
            answer="Python is a programming language.",
            sources=[
                RetrievedChunk(
                    document_id="document-001",
                    filename="python-guide.txt",
                    chunk_index=0,
                    text="Python is a programming language.",
                    score=0.95,
                    start_char=0,
                    end_char=34,
                )
            ],
        )

@pytest.fixture
def client():
    app.dependency_overrides[get_conversation_service] = (
        lambda: FakeConversationService()
    )

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()

def test_chat_endpoint_returns_answer_and_sources(client):
    response = client.post(
        "/api/v1/chat",
        json={
            "session_id": "session-001",
            "message": "What is Python?",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["session_id"] == "session-001"
    assert data["answer"] == "Python is a programming language."

    assert len(data["sources"]) == 1
    assert data["sources"][0]["filename"] == "python-guide.txt"
    assert data["sources"][0]["score"] == 0.95

def test_chat_endpoint_accepts_document_filter(client):
    response = client.post(
        "/api/v1/chat",
        json={
            "session_id": "session-001",
            "message": "Explain Python.",
            "document_id": "document-001",
            "top_k": 3,
        },
    )

    assert response.status_code == 200

def test_chat_endpoint_rejects_invalid_request(client):
    response = client.post(
        "/api/v1/chat",
        json={
            "session_id": "session-001",
            "message": "Hello",
            "top_k": 20,
        },
    )

    assert response.status_code == 422