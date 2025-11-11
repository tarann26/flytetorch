"""Redis-backed shared cache for preprocessed dataset items."""
from __future__ import annotations

from typing import Any

try:
    import redis as _redis_module
except ImportError:
    _redis_module = None  # type: ignore[assignment]

from flytetorch.common.logging import get_logger

logger = get_logger(__name__)


def _create_redis_client(redis_url: str) -> Any:
    """Create a Redis client from a URL. Returns None if redis is unavailable."""
    if _redis_module is None:
        logger.warning("redis package not installed, cache will be disabled")
        return None
    try:
        client = _redis_module.Redis.from_url(redis_url)
        client.ping()
        return client
    except Exception:
        logger.warning("Failed to connect to Redis at %s", redis_url)
        return None


class DatasetCache:
    """Redis-backed shared cache for preprocessed dataset items."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        namespace: str = "flytetorch",
        _client: Any = None,
    ) -> None:
        """Initialize the cache with a Redis connection.

        Args:
            redis_url: Redis connection URL.
            namespace: Key namespace prefix for cache isolation.
            _client: Optional pre-created Redis client (for testing).
        """
        self._namespace = namespace
        if _client is not None:
            self._client = _client
        else:
            self._client = _create_redis_client(redis_url)

    def _make_key(self, key: str) -> str:
        """Create a namespaced key."""
        return f"{self._namespace}:{key}"

    def get(self, key: str) -> bytes | None:
        """Retrieve a cached item by key."""
        if self._client is None:
            return None
        try:
            return self._client.get(self._make_key(key))
        except Exception:
            logger.warning("Cache get failed for key=%s", key)
            return None

    def set(self, key: str, value: bytes, ttl_seconds: int | None = None) -> bool:
        """Store an item in the cache."""
        if self._client is None:
            return False
        try:
            full_key = self._make_key(key)
            if ttl_seconds is not None:
                self._client.set(full_key, value, ex=ttl_seconds)
            else:
                self._client.set(full_key, value)
            return True
        except Exception:
            logger.warning("Cache set failed for key=%s", key)
            return False

    def delete(self, key: str) -> bool:
        """Delete an item from the cache."""
        if self._client is None:
            return False
        try:
            result = self._client.delete(self._make_key(key))
            return result > 0
        except Exception:
            logger.warning("Cache delete failed for key=%s", key)
            return False

    def exists(self, key: str) -> bool:
        """Check if a key exists in the cache."""
        if self._client is None:
            return False
        try:
            return bool(self._client.exists(self._make_key(key)))
        except Exception:
            logger.warning("Cache exists failed for key=%s", key)
            return False

    def clear_namespace(self) -> int:
        """Delete all keys in the current namespace.

        Returns:
            Number of keys deleted.
        """
        if self._client is None:
            return 0
        try:
            pattern = f"{self._namespace}:*"
            keys = list(self._client.scan_iter(match=pattern))
            if not keys:
                return 0
            pipe = self._client.pipeline()
            for key in keys:
                pipe.delete(key)
            pipe.execute()
            return len(keys)
        except Exception:
            logger.warning("Cache clear_namespace failed")
            return 0
