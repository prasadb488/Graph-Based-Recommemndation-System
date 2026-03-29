"""
batch.py
========
Batch recommendation generator.

Designed to run as a nightly job (cron/scheduler).  For every user in the
system it pre-computes graph-based recommendations and stores them in
MongoDB so that the API can serve them instantly.

Usage:
    python -m api.batch              # run once
    python -m api.batch --sample 100  # only process 100 users (dev mode)
"""

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from pymongo import MongoClient

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import MONGODB_URI, MONGODB_DB, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, DEFAULT_TOP_N
from recommender.graph_recommender import GraphRecommender

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")


def generate_batch_recommendations(sample: int | None = None):
    """
    Pre-compute recommendations for all (or a sample of) users and
    store in MongoDB ``batch_recommendations`` collection.
    """
    # --- MongoDB setup ---
    mongo = MongoClient(MONGODB_URI)
    db = mongo[MONGODB_DB]
    batch_coll = db["batch_recommendations"]

    # --- Get all user IDs from MongoDB ---
    user_ids = [doc["userId"] for doc in db["users"].find({}, {"userId": 1})]
    if sample:
        user_ids = user_ids[:sample]
    logger.info("Generating batch recommendations for %d users.", len(user_ids))

    # --- Graph recommender ---
    recommender = GraphRecommender(
        uri=NEO4J_URI, user=NEO4J_USER, password=NEO4J_PASSWORD
    )

    start = time.perf_counter()
    success, errors = 0, 0

    for uid in user_ids:
        try:
            recs = recommender.recommend(uid, top_n=DEFAULT_TOP_N)
            doc = {
                "userId": uid,
                "recommendations": [
                    {
                        "itemId": r.item_id,
                        "title": r.title,
                        "score": r.score,
                        "method": r.method,
                        "explanation": r.explanation_text,
                    }
                    for r in recs
                ],
                "generated_at": datetime.now(timezone.utc),
            }
            batch_coll.update_one(
                {"userId": uid},
                {"$set": doc},
                upsert=True,
            )
            success += 1
        except Exception as exc:
            logger.error("Failed for user %d: %s", uid, exc)
            errors += 1

    elapsed = time.perf_counter() - start
    logger.info(
        "✅ Batch complete: %d success, %d errors in %.1f seconds (%.2f users/sec).",
        success, errors, elapsed, success / elapsed if elapsed > 0 else 0,
    )

    recommender.close()
    mongo.close()


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch recommendation generator")
    parser.add_argument("--sample", type=int, default=None, help="Process only N users")
    args = parser.parse_args()
    generate_batch_recommendations(sample=args.sample)
