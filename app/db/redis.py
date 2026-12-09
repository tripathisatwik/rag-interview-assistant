"""Redis client config"""

from functools import lru_cache
import redis
from app.core.config import settings

@lru_cache(maxsize=1)
def get_redis_client() -> redis.Redis:
    """Return a cached Redis client."""
    return redis.Redis.from_url(
        settings.redis_url,
        decode_responses=True,
    )