"""
run_pipeline.py
===============
Master orchestration script that runs the full data pipeline:

1. Download MovieLens 100K dataset
2. Preprocess data (clean, compute similarities)
3. Load data into Neo4j
4. Load metadata into MongoDB

Usage:
    python run_pipeline.py
    python run_pipeline.py --skip-download     # skip download if data exists
    python run_pipeline.py --skip-neo4j        # skip Neo4j loading
"""

import argparse
import logging
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("pipeline")


def main():
    parser = argparse.ArgumentParser(description="Run the full data pipeline")
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download")
    parser.add_argument("--skip-neo4j", action="store_true", help="Skip Neo4j loading")
    parser.add_argument("--skip-mongodb", action="store_true", help="Skip MongoDB loading")
    parser.add_argument("--clear-graph", action="store_true", default=True, help="Clear Neo4j before loading")
    args = parser.parse_args()

    overall_start = time.perf_counter()

    # ── Step 1: Download ───────────────────────────────────────────────
    if not args.skip_download:
        logger.info("=" * 60)
        logger.info("STEP 1: Downloading MovieLens 100K dataset")
        logger.info("=" * 60)
        from data_pipeline.download_data import download_movielens_100k
        download_movielens_100k()
    else:
        logger.info("⏭  Skipping download.")

    # ── Step 2: Preprocess ─────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2: Preprocessing data")
    logger.info("=" * 60)
    from data_pipeline.preprocess import preprocess
    outputs = preprocess()
    for name, path in outputs.items():
        logger.info("  ✓ %s → %s", name, path)

    # ── Step 3: Load into Neo4j ────────────────────────────────────────
    if not args.skip_neo4j:
        logger.info("=" * 60)
        logger.info("STEP 3: Loading data into Neo4j")
        logger.info("=" * 60)
        from data_pipeline.load_to_neo4j import Neo4jLoader
        loader = Neo4jLoader()
        try:
            loader.load_all(clear=args.clear_graph)
        finally:
            loader.close()
    else:
        logger.info("⏭  Skipping Neo4j loading.")

    # ── Step 4: Load into MongoDB ──────────────────────────────────────
    if not args.skip_mongodb:
        logger.info("=" * 60)
        logger.info("STEP 4: Loading metadata into MongoDB")
        logger.info("=" * 60)
        from data_pipeline.load_to_mongodb import MongoLoader
        loader = MongoLoader()
        try:
            loader.load_all()
        finally:
            loader.close()
    else:
        logger.info("⏭  Skipping MongoDB loading.")

    # ── Done ───────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - overall_start
    logger.info("=" * 60)
    logger.info("✅ Pipeline complete in %.1f seconds", elapsed)
    logger.info("=" * 60)
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Start the API:   uvicorn api.main:app --reload")
    logger.info("  2. Open docs:       http://localhost:8000/docs")
    logger.info("  3. Run benchmark:   python -m benchmarking.performance_test")


if __name__ == "__main__":
    main()
