"""
load_to_neo4j.py
================
Bulk-loads preprocessed CSV data into Neo4j.

Graph schema
------------
Nodes:
    (:User   {userId, age, gender, occupation, zip_code})
    (:Item   {itemId, title, release_date})
    (:Genre  {name})

Relationships:
    (:User)-[:RATED {rating, timestamp}]->(:Item)
    (:Item)-[:BELONGS_TO]->(:Genre)
    (:User)-[:SIMILAR_TO {similarity}]->(:User)

Usage:
    python -m data_pipeline.load_to_neo4j
"""

import logging
from pathlib import Path

import pandas as pd
from neo4j import GraphDatabase

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
    PROCESSED_DATA_DIR, BATCH_SIZE,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")


class Neo4jLoader:
    """Handles connection and bulk-load operations for Neo4j."""

    def __init__(self, uri: str = NEO4J_URI, user: str = NEO4J_USER, password: str = NEO4J_PASSWORD):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        logger.info("Connected to Neo4j at %s", uri)

    def close(self):
        self.driver.close()

    # ------------------------------------------------------------------
    # Schema helpers
    # ------------------------------------------------------------------
    def create_constraints(self):
        """Create uniqueness constraints and indexes for fast lookups."""
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (u:User) REQUIRE u.userId IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (i:Item) REQUIRE i.itemId IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (g:Genre) REQUIRE g.name IS UNIQUE",
        ]
        with self.driver.session() as session:
            for stmt in constraints:
                session.run(stmt)
        logger.info("Constraints created / verified.")

    def clear_graph(self):
        """Remove all nodes and relationships (use with caution)."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        logger.info("Graph cleared.")

    # ------------------------------------------------------------------
    # Batch writers
    # ------------------------------------------------------------------
    def _batch_run(self, query: str, records: list[dict], label: str = ""):
        """Execute a Cypher query in batches using UNWIND."""
        total = len(records)
        with self.driver.session() as session:
            for start in range(0, total, BATCH_SIZE):
                batch = records[start : start + BATCH_SIZE]
                session.run(query, rows=batch)
                logger.info("  %s: loaded %d / %d", label, min(start + BATCH_SIZE, total), total)

    def load_users(self, users_csv: Path):
        df = pd.read_csv(users_csv)
        records = df.to_dict("records")
        query = """
        UNWIND $rows AS row
        MERGE (u:User {userId: row.userId})
        SET u.age        = row.age,
            u.gender     = row.gender,
            u.occupation = row.occupation,
            u.zip_code   = row.zip_code
        """
        self._batch_run(query, records, "Users")

    def load_items(self, items_csv: Path):
        df = pd.read_csv(items_csv)
        df["genres"] = df["genres"].fillna("")
        records = df.to_dict("records")
        query = """
        UNWIND $rows AS row
        MERGE (i:Item {itemId: row.itemId})
        SET i.title        = row.title,
            i.release_date = row.release_date,
            i.genres       = row.genres
        """
        self._batch_run(query, records, "Items")

    def load_genres(self, items_csv: Path):
        """Create Genre nodes and BELONGS_TO relationships."""
        df = pd.read_csv(items_csv)
        df["genres"] = df["genres"].fillna("")
        # Explode genres
        genre_edges = []
        for _, row in df.iterrows():
            for g in row["genres"].split("|"):
                g = g.strip()
                if g:
                    genre_edges.append({"itemId": row["itemId"], "genre": g})

        # Create genre nodes
        unique_genres = list({e["genre"] for e in genre_edges})
        with self.driver.session() as session:
            session.run(
                "UNWIND $genres AS g MERGE (:Genre {name: g})",
                genres=unique_genres,
            )
        logger.info("Created %d Genre nodes.", len(unique_genres))

        # Create BELONGS_TO edges
        query = """
        UNWIND $rows AS row
        MATCH (i:Item {itemId: row.itemId})
        MATCH (g:Genre {name: row.genre})
        MERGE (i)-[:BELONGS_TO]->(g)
        """
        self._batch_run(query, genre_edges, "BELONGS_TO")

    def load_ratings(self, ratings_csv: Path):
        df = pd.read_csv(ratings_csv)
        records = df.to_dict("records")
        query = """
        UNWIND $rows AS row
        MATCH (u:User {userId: row.userId})
        MATCH (i:Item {itemId: row.itemId})
        MERGE (u)-[r:RATED]->(i)
        SET r.rating    = row.rating,
            r.timestamp = row.timestamp
        """
        self._batch_run(query, records, "RATED")

    def load_user_similarity(self, sim_csv: Path):
        df = pd.read_csv(sim_csv)
        records = df.to_dict("records")
        query = """
        UNWIND $rows AS row
        MATCH (a:User {userId: row.user_a})
        MATCH (b:User {userId: row.user_b})
        MERGE (a)-[s:SIMILAR_TO]->(b)
        SET s.similarity = row.similarity
        """
        self._batch_run(query, records, "SIMILAR_TO")

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------
    def load_all(self, data_dir: Path = PROCESSED_DATA_DIR, clear: bool = True):
        """Run the full load pipeline."""
        if clear:
            self.clear_graph()
        self.create_constraints()
        self.load_users(data_dir / "users.csv")
        self.load_items(data_dir / "items.csv")
        self.load_genres(data_dir / "items.csv")
        self.load_ratings(data_dir / "ratings.csv")
        self.load_user_similarity(data_dir / "user_similarity.csv")
        logger.info("✅ All data loaded into Neo4j.")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    loader = Neo4jLoader()
    try:
        loader.load_all()
    finally:
        loader.close()
