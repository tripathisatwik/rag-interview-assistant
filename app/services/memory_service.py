import json
from typing import Literal
import redis
from app.core.config import settings

MessageRole = Literal["user", "assistant"]
BookingDraftData = dict[str, str | None]

class ConversationMemory:
    def __init__(
        self,
        client: redis.Redis,
        max_messages: int | None = None,
        ttl: int | None = None,
    ) -> None:
        self.client = client
        self.max_messages = max_messages or settings.redis_max_messages
        self.ttl = ttl or settings.redis_history_ttl

    @staticmethod
    def _key(namespace: str, session_id: str) -> str:
        if not session_id.strip():
            raise ValueError("Session ID cannot be empty.")
        return f"chat:{namespace}:{session_id}"

    def add_message(self, session_id: str, role: MessageRole, content: str) -> None:
        if not content.strip():
            raise ValueError("Message content cannot be empty.")

        key = self._key("history", session_id)
        payload = json.dumps({"role": role, "content": content})

        pipeline = self.client.pipeline()
        pipeline.rpush(key, payload)
        pipeline.ltrim(key, -self.max_messages, -1)
        pipeline.expire(key, self.ttl)
        pipeline.execute()

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        key = self._key("history", session_id)
        return [json.loads(msg) for msg in self.client.lrange(key, 0, -1)]

    def clear_history(self, session_id: str) -> None:
        self.client.delete(self._key("history", session_id))

    def get_booking_draft(self, session_id: str) -> BookingDraftData | None:
        raw = self.client.get(self._key("booking_draft", session_id))
        return json.loads(raw) if raw is not None else None

    def save_booking_draft(self, session_id: str, draft: BookingDraftData) -> None:
        key = self._key("booking_draft", session_id)
        self.client.setex(key, self.ttl, json.dumps(draft))

    def clear_booking_draft(self, session_id: str) -> None:
        self.client.delete(self._key("booking_draft", session_id))