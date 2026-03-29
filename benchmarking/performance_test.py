"""
performance_test.py
===================
Load-testing and performance benchmarking using Locust.

This module provides:
1. A Locust user class for load testing the recommendation API
2. A standalone benchmark script for direct Neo4j query timing

Usage (Locust):
    locust -f benchmarking/performance_test.py --host http://localhost:8000

Usage (standalone):
    python -m benchmarking.performance_test
"""

import json
import logging
import random
import statistics
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")


# ═══════════════════════════════════════════════════════════════════════════
# Locust load test
# ═══════════════════════════════════════════════════════════════════════════
try:
    from locust import HttpUser, between, task

    class RecommendationUser(HttpUser):
        """Simulates a user hitting the recommendation API."""

        wait_time = between(0.5, 2.0)

        def on_start(self):
            # Pick random user IDs from MovieLens range (1-943)
            self.user_ids = list(range(1, 944))

        @task(5)
        def get_recommendations(self):
            uid = random.choice(self.user_ids)
            self.client.get(
                f"/api/v1/recommendations/{uid}?top_n=10",
                name="/api/v1/recommendations/[user_id]",
            )

        @task(3)
        def get_similar_users(self):
            uid = random.choice(self.user_ids)
            self.client.get(
                f"/api/v1/similar-users/{uid}",
                name="/api/v1/similar-users/[user_id]",
            )

        @task(2)
        def get_item(self):
            iid = random.randint(1, 1682)  # MovieLens 100K has 1682 items
            self.client.get(
                f"/api/v1/item/{iid}",
                name="/api/v1/item/[item_id]",
            )

        @task(1)
        def run_benchmark(self):
            self.client.get("/api/v1/benchmark?sample_size=5")

except ImportError:
    logger.info("Locust not installed — load testing classes unavailable.")


# ═══════════════════════════════════════════════════════════════════════════
# Standalone benchmark (direct Neo4j queries)
# ═══════════════════════════════════════════════════════════════════════════
def run_standalone_benchmark(
    sample_size: int = 50,
    top_n: int = 10,
):
    """
    Benchmark recommendation methods directly against Neo4j.
    Prints a summary table to stdout.
    """
    from recommender.graph_recommender import GraphRecommender
    from recommender.collaborative_filtering import CollaborativeFilteringRecommender

    # Random sample of users
    user_ids = random.sample(range(1, 944), min(sample_size, 943))

    results = {}

    # ------ Graph: path_count ------
    graph_rec = GraphRecommender()
    latencies = []
    for uid in user_ids:
        t0 = time.perf_counter()
        try:
            graph_rec.path_count_recommendations(uid, top_n=top_n)
        except Exception:
            continue
        latencies.append((time.perf_counter() - t0) * 1000)
    if latencies:
        results["graph_path_count"] = _summarise(latencies)

    # ------ Graph: jaccard ------
    latencies = []
    for uid in user_ids:
        t0 = time.perf_counter()
        try:
            graph_rec.jaccard_recommendations(uid, top_n=top_n)
        except Exception:
            continue
        latencies.append((time.perf_counter() - t0) * 1000)
    if latencies:
        results["graph_jaccard"] = _summarise(latencies)

    # ------ Graph: pagerank (cypher approx) ------
    latencies = []
    for uid in user_ids:
        t0 = time.perf_counter()
        try:
            graph_rec.pagerank_recommendations(uid, top_n=top_n)
        except Exception:
            continue
        latencies.append((time.perf_counter() - t0) * 1000)
    if latencies:
        results["graph_pagerank"] = _summarise(latencies)

    graph_rec.close()

    # ------ Collaborative Filtering (ALS) ------
    cf = CollaborativeFilteringRecommender()
    cf.fit()
    latencies = []
    for uid in user_ids:
        t0 = time.perf_counter()
        try:
            cf.recommend(uid, top_n=top_n)
        except Exception:
            continue
        latencies.append((time.perf_counter() - t0) * 1000)
    if latencies:
        results["cf_als"] = _summarise(latencies)

    # ------ Print results ------
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS")
    print("=" * 80)
    print(f"{'Method':<25} {'Avg (ms)':>10} {'Med (ms)':>10} {'P95 (ms)':>10} {'Min (ms)':>10} {'Max (ms)':>10} {'N':>5}")
    print("-" * 80)
    for name, stats in results.items():
        print(
            f"{name:<25} {stats['avg']:>10.2f} {stats['median']:>10.2f} "
            f"{stats['p95']:>10.2f} {stats['min']:>10.2f} {stats['max']:>10.2f} {stats['n']:>5}"
        )
    print("=" * 80)

    # Also write to JSON
    out_path = Path(__file__).resolve().parent.parent / "data" / "benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    return results


def _summarise(latencies: list[float]) -> dict:
    """Compute summary statistics for a list of latencies (in ms)."""
    latencies.sort()
    n = len(latencies)
    p95_idx = int(n * 0.95)
    return {
        "avg": statistics.mean(latencies),
        "median": statistics.median(latencies),
        "p95": latencies[p95_idx] if p95_idx < n else latencies[-1],
        "min": min(latencies),
        "max": max(latencies),
        "n": n,
    }


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_standalone_benchmark()
