"""
load_to_mongodb.py
==================
Stores item metadata in MongoDB and creates the cache collection with TTL index.

Collections created
-------------------
- items         — full item metadata (one document per item)
- users         — user demographics
- cache         — TTL-indexed collection for recommendation caching

Usage:
    python -m data_pipeline.load_to_mongodb
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pymongo import MongoClient, ASCENDING

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import MONGODB_URI, MONGODB_DB, PROCESSED_DATA_DIR, CACHE_TTL_SECONDS

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")


class MongoLoader:
    """Manages MongoDB connections and data loading."""

    def __init__(self, uri: str = MONGODB_URI, db_name: str = MONGODB_DB):
        self.client = MongoClient(uri)
        self.db = self.client[db_name]
        logger.info("Connected to MongoDB at %s, database: %s", uri, db_name)

    def close(self):
        self.client.close()

    # ------------------------------------------------------------------
    # Collection helpers
    # ------------------------------------------------------------------
    def _upsert_documents(self, collection_name: str, docs: list[dict], key_field: str):
        """Upsert documents by a key field."""
        collection = self.db[collection_name]
        for doc in docs:
            collection.update_one(
                {key_field: doc[key_field]},
                {"$set": doc},
                upsert=True,
            )
        logger.info("Upserted %d documents into '%s'.", len(docs), collection_name)

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------
    def load_items(self, items_csv: Path):
        """Load item metadata."""
        df = pd.read_csv(items_csv)
        df["genres"] = df["genres"].fillna("")
        # Convert genres string to list for easier querying
        df["genre_list"] = df["genres"].apply(lambda g: [x.strip() for x in g.split("|") if x.strip()])
        records = df.to_dict("records")
        self._upsert_documents("items", records, "itemId")

    def load_users(self, users_csv: Path):
        """Load user demographics."""
        df = pd.read_csv(users_csv)
        records = df.to_dict("records")
        self._upsert_documents("users", records, "userId")

    def setup_cache_collection(self):
        """
        Create the cache collection with a TTL index on ``created_at``.
        Documents expire after CACHE_TTL_SECONDS.
        """
        coll = self.db["cache"]
        # Drop existing TTL index if present (idempotent setup)
        existing = coll.index_information()
        for idx_name, idx_info in existing.items():
            if "expireAfterSeconds" in idx_info:
                coll.drop_index(idx_name)

        coll.create_index(
            [("created_at", ASCENDING)],
            expireAfterSeconds=CACHE_TTL_SECONDS,
            name="ttl_cache_index",
        )
        # Also index by cache key for fast lookups
        coll.create_index([("cache_key", ASCENDING)], unique=True, name="cache_key_index")
        logger.info("Cache collection configured with TTL = %d seconds.", CACHE_TTL_SECONDS)

    def setup_batch_recommendations_collection(self):
        """Create indexes for batch-generated recommendations."""
        coll = self.db["batch_recommendations"]
        coll.create_index([("userId", ASCENDING)], unique=True, name="batch_user_index")
        coll.create_index(
            [("generated_at", ASCENDING)],
            expireAfterSeconds=86400,  # expire after 24 h
            name="batch_ttl_index",
        )
        logger.info("Batch recommendations collection configured.")

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------
    def load_all(self, data_dir: Path = PROCESSED_DATA_DIR):
        """Run the full MongoDB load pipeline."""
        self.load_items(data_dir / "items.csv")
        self.load_users(data_dir / "users.csv")
        self.setup_cache_collection()
        self.setup_batch_recommendations_collection()
        logger.info("✅ All data loaded into MongoDB.")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    loader = MongoLoader()
    try:
        loader.load_all()
    finally:
        loader.close()
