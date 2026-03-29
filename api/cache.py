"""
cache.py
========
MongoDB-backed TTL cache for recommendations and query results.

The cache collection uses a MongoDB TTL index so expired entries are
automatically purged.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from pymongo import MongoClient

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import MONGODB_URI, MONGODB_DB, CACHE_TTL_SECONDS

logger = logging.getLogger(__name__)


class RecommendationCache:
    """
    Simple TTL cache backed by MongoDB.

    Each cache entry is stored as:
        {
            "cache_key":  "<type>:<identifier>",
            "data":       <arbitrary JSON-serialisable payload>,
            "created_at": <datetime>,
        }
    """

    def __init__(self, uri: str = MONGODB_URI, db_name: str = MONGODB_DB):
        self.client = MongoClient(uri)
        self.db = self.client[db_name]
        self.collection = self.db["cache"]

    def close(self):
        self.client.close()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------
    def get(self, cache_key: str) -> Optional[Any]:
        """
        Retrieve a cached entry by key.
        Returns ``None`` if the key does not exist or has expired.
        """
        doc = self.collection.find_one({"cache_key": cache_key})
        if doc is None:
            logger.debug("Cache MISS: %s", cache_key)
            return None
        logger.debug("Cache HIT: %s", cache_key)
        return doc.get("data")

    def set(self, cache_key: str, data: Any) -> None:
        """Insert or update a cache entry (resets TTL)."""
        self.collection.update_one(
            {"cache_key": cache_key},
            {
                "$set": {
                    "data": data,
                    "created_at": datetime.now(timezone.utc),
                }
            },
            upsert=True,
        )
        logger.debug("Cache SET: %s", cache_key)

    def invalidate(self, cache_key: str) -> None:
        """Remove a specific cache entry."""
        self.collection.delete_one({"cache_key": cache_key})
        logger.debug("Cache INVALIDATED: %s", cache_key)

    def clear_all(self) -> int:
        """Remove all cache entries. Returns deleted count."""
        result = self.collection.delete_many({})
        logger.info("Cache cleared: %d entries removed.", result.deleted_count)
        return result.deleted_count
