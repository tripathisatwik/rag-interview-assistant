import pytest
from app.services.conversation_service import ConversationService
from app.services.retrieval_service import RetrievedChunk

class FakeMemoryService:
    def __init__(self):
        self.history = []
        self.saved_messages = []

    def get_history(self, session_id):
        return self.history.copy()

    def add_message(self, session_id, role, content):
        self.saved_messages.append({
            "session_id": session_id,
            "role": role,
            "content": content,
        })

class FakeRetrievalService:
    def __init__(self, results=None):
        self.results = results or []
        self.last_query = None
        self.last_limit = None
        self.last_document_id = None

    def retrieve(self, query, limit=5, document_id=None):
        self.last_query = query
        self.last_limit = limit
        self.last_document_id = document_id
        return self.results

class FakeLLMService:
    def __init__(self, answer="Generated answer"):
        self.answer = answer
        self.last_prompt = None

    def generate_response(self, prompt):
        self.last_prompt = prompt
        return self.answer

@pytest.fixture
def conversation_components():
    source = RetrievedChunk(
        document_id="document-001",
        filename="python-guide.txt",
        chunk_index=0,
        text="Python is a programming language.",
        score=0.95,
        start_char=0,
        end_char=34,
    )

    memory = FakeMemoryService()
    retrieval = FakeRetrievalService(results=[source])
    llm = FakeLLMService()

    service = ConversationService(
        memory_service=memory,
        retrieval_service=retrieval,
        llm_service=llm,
    )

    return service, memory, retrieval, llm

def test_ask_returns_answer_and_sources(conversation_components):
    service, memory, retrieval, llm = conversation_components

    result = service.ask(
        session_id="session-001",
        message="What is Python?",
    )

    assert result.answer == "Generated answer"
    assert len(result.sources) == 1
    assert result.sources[0].filename == "python-guide.txt"

    assert retrieval.last_query == "What is Python?"
    assert retrieval.last_limit == 5

    assert len(memory.saved_messages) == 2
    assert memory.saved_messages[0]["role"] == "user"
    assert memory.saved_messages[1]["role"] == "assistant"

def test_prompt_contains_retrieved_context(conversation_components):
    service, memory, retrieval, llm = conversation_components

    service.ask(
        session_id="session-001",
        message="What is Python?",
    )

    assert "Python is a programming language." in llm.last_prompt
    assert "python-guide.txt" in llm.last_prompt
    assert "What is Python?" in llm.last_prompt

def test_previous_history_is_included(conversation_components):
    service, memory, retrieval, llm = conversation_components

    memory.history = [
        {
            "role": "user",
            "content": "What is Python?",
        },
        {
            "role": "assistant",
            "content": "Python is a programming language.",
        },
    ]

    service.ask(
        session_id="session-001",
        message="What is it used for?",
    )

    assert "What is Python?" in llm.last_prompt
    assert "Python is a programming language." in llm.last_prompt
    assert "What is it used for?" in llm.last_prompt

def test_document_filter_is_forwarded(conversation_components):
    service, memory, retrieval, llm = conversation_components

    service.ask(
        session_id="session-001",
        message="Explain this topic.",
        document_id="document-001",
        top_k=3,
    )

    assert retrieval.last_document_id == "document-001"
    assert retrieval.last_limit == 3

def test_messages_are_not_saved_if_llm_fails(conversation_components):
    service, memory, retrieval, llm = conversation_components

    def raise_error(prompt):
        raise RuntimeError("LLM unavailable")

    llm.generate_response = raise_error

    with pytest.raises(RuntimeError, match="LLM unavailable"):
        service.ask(
            session_id="session-001",
            message="What is Python?",
        )

    assert memory.saved_messages == []

@pytest.mark.parametrize(
    ("session_id", "message", "top_k"),
    [
        ("   ", "Hello", 5),
        ("session-001", "   ", 5),
        ("session-001", "Hello", 0),
    ],
)
def test_invalid_input_is_rejected(
    conversation_components,
    session_id,
    message,
    top_k,
):
    service, memory, retrieval, llm = conversation_components

    with pytest.raises(ValueError):
        service.ask(
            session_id=session_id,
            message=message,
            top_k=top_k,
        )