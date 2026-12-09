import pytest
import redis
from app.core.config import settings
from app.services.memory_service import ConversationMemory

@pytest.fixture
def memory():
    client = redis.Redis.from_url(
        settings.redis_url,
        decode_responses=True,
    )

    client.ping()

    service = ConversationMemory(client)
    session_id = "test-memory-session"

    service.clear_history(session_id)

    yield service

    service.clear_history(session_id)
    client.close()

def test_add_and_retrieve_messages(memory):
    session_id = "test-memory-session"

    memory.add_message(
        session_id,
        "user",
        "What is RAG?",
    )

    memory.add_message(
        session_id,
        "assistant",
        "RAG combines retrieval and generation.",
    )

    history = memory.get_history(session_id)
    
    assert len(history) == 2

    assert history[0] == {
        "role": "user",
        "content": "What is RAG?",
    }

    assert history[1] == {
        "role": "assistant",
        "content": "RAG combines retrieval and generation.",
    }

def test_history_is_limited(memory):
    session_id = "test-memory-session"

    for index in range(settings.redis_max_messages + 5):
        memory.add_message(
            session_id,
            "user",
            f"Message {index}",
        )

    history = memory.get_history(session_id)

    assert len(history) == settings.redis_max_messages
    assert history[-1]["content"] == (
        f"Message {settings.redis_max_messages + 4}"
    )

def test_clear_history(memory):
    session_id = "test-memory-session"

    memory.add_message(
        session_id,
        "user",
        "Hello",
    )

    memory.clear_history(session_id)
    assert memory.get_history(session_id) == []

def test_empty_session_id_is_rejected(memory):
    with pytest.raises(ValueError):
        memory.add_message("", "user", "Hello")

def test_empty_message_is_rejected(memory):
    with pytest.raises(ValueError):
        memory.add_message("test-session", "user", "   ")