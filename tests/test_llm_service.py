from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from app.services.llm_service import GeminiService, settings

def _mock_client(response_text: str | None) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(text=response_text)
    return client

def test_generate_response() -> None:
    client = _mock_client("Python is a programming language.")
    service = GeminiService(client=client, model_name="test-model")

    result = service.generate_response("What is Python?")

    assert result == "Python is a programming language."
    client.models.generate_content.assert_called_once_with(
        model="test-model",
        contents="What is Python?",
    )

def test_empty_prompt_is_rejected() -> None:
    service = GeminiService(client=_mock_client("Some answer"))
    with pytest.raises(ValueError):
        service.generate_response("   ")

@pytest.mark.parametrize("response_text", ["   ", "", None])
def test_empty_model_response_is_rejected(response_text: str | None) -> None:
    service = GeminiService(client=_mock_client(response_text))
    with pytest.raises(RuntimeError):
        service.generate_response("Explain Python.")

def test_missing_api_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiService()