from google import genai
from app.core.config import settings
import json
import re
from collections.abc import Sequence
from datetime import date
from typing import Any

_BOOKING_BOOL_FIELDS = ("booking_intent", "confirm_booking")
_BOOKING_STR_FIELDS = ("full_name", "email", "preferred_date", "preferred_time")
_BOOKING_FIELDS = frozenset((*_BOOKING_BOOL_FIELDS, *_BOOKING_STR_FIELDS))

_BOOKING_EXTRACTION_PROMPT = """\
You are an information extraction component for an interview booking assistant.

Extract information ONLY from the candidate's CURRENT MESSAGE.

Current date: {today}

Conversation history (context only):
{history}

Existing validated booking draft (context only):
{existing_draft}

Candidate's current message:
{message}

Return ONLY one valid JSON object with exactly these six keys:

{{
    "booking_intent": false,
    "confirm_booking": false,
    "full_name": null,
    "email": null,
    "preferred_date": null,
    "preferred_time": null
}}

Rules:
1. booking_intent is true only if the current message expresses an intention
   to arrange or book an interview.
2. confirm_booking is true only if the current message explicitly confirms
   the booking details already presented to the candidate.
3. Never interpret a question, uncertainty, or request for changes as confirmation.
4. Extract full_name only if the candidate explicitly provides their name.
5. Extract email only if the candidate explicitly provides an email address.
6. Extract preferred_date as YYYY-MM-DD.
7. Extract preferred_time in 24-hour HH:MM format.
8. Resolve relative dates using the supplied current date when unambiguous.
9. Do not invent missing information.
10. Do not copy values from the existing draft or conversation history into
    the extracted fields. Those values are managed separately by the application.
11. Use null for any field not explicitly supplied in the current message.
12. Return JSON only. Do not include Markdown fences or explanations."""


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

    def extract_booking_details(
        self,
        message: str,
        history: Sequence[dict[str, str]],
        existing_draft: dict[str, str | None] | None = None,
    ) -> dict[str, Any]:
        if not message.strip():
            raise ValueError("Message cannot be empty.")

        prompt = _BOOKING_EXTRACTION_PROMPT.format(
            today=date.today().isoformat(),
            history=json.dumps(history, ensure_ascii=False),
            existing_draft=json.dumps(existing_draft or {}, ensure_ascii=False),
            message=message,
        )
        return self._parse_booking_payload(self.generate_response(prompt))

    @staticmethod
    def _parse_booking_payload(raw: str) -> dict[str, Any]:
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw.strip(),
            flags=re.IGNORECASE,
        )
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Gemini returned invalid JSON during booking extraction."
            ) from exc

        if not isinstance(data, dict):
            raise RuntimeError("Gemini booking extraction must return a JSON object.")

        if set(data) != _BOOKING_FIELDS:
            raise RuntimeError("Gemini returned an unexpected booking data structure.")

        for field in _BOOKING_BOOL_FIELDS:
            if not isinstance(data[field], bool):
                raise RuntimeError(f"Invalid {field} value.")

        for field in _BOOKING_STR_FIELDS:
            value = data[field]
            if value is not None and not isinstance(value, str):
                raise RuntimeError(f"Invalid value for {field}.")

        return data