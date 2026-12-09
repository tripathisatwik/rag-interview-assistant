from google import genai
from app.core.config import settings

class GeminiService:
    def __init__(
        self,
        client: genai.Client | None = None,
        model_name: str | None = None,
    ) -> None:
        self.model_name = model_name or settings.gemini_model
        self.client = client if client is not None else self._create_client()

    @staticmethod
    def _create_client() -> genai.Client:
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is not configured. Add it to your .env file."
            )
        return genai.Client(api_key=settings.gemini_api_key)

    def generate_response(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")

        return text