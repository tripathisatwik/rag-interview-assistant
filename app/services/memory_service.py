"""Redis conversation history"""

import json
from typing import Literal
import redis
from app.core.config import settings

MessageRole = Literal["user", "assistant"]

class ConversationMemory:
    """Store and retrieve conversation messages in Redis."""

    def __init__(self, client: redis.Redis) -> None:
        self.client = client

    @staticmethod
    def _get_key(session_id: str) -> str:
        return f"chat:history:{session_id}"

    def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
    ) -> None:
        """Save a message and enforce history limits."""

        if not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        if not content.strip():
            raise ValueError("Message content cannot be empty.")

        key = self._get_key(session_id)

        message = json.dumps({
            "role": role,
            "content": content,
        })

        pipeline = self.client.pipeline()

        pipeline.rpush(key, message)
        pipeline.ltrim(
            key,
            -settings.redis_max_messages,
            -1,
        )
        pipeline.expire(
            key,
            settings.redis_history_ttl,
        )

        pipeline.execute()

    def get_history(
        self,
        session_id: str,
    ) -> list[dict[str, str]]:
        """Return all retained messages in chronological order."""

        if not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        key = self._get_key(session_id)

        messages = self.client.lrange(key, 0, -1)

        return [
            json.loads(message)
            for message in messages
        ]

    def clear_history(self, session_id: str) -> None:
        """Delete the history for a session."""

        if not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        self.client.delete(self._get_key(session_id))