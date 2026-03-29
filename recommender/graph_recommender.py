"""
graph_recommender.py
====================
Graph-based recommendation engine built on Neo4j.

Implements three scoring strategies:
1. **Path-count scoring** — counts multi-hop paths to candidate items
2. **Personalized PageRank** — runs PPR seeded from the target user
3. **Node similarity (Jaccard)** — Jaccard overlap of rated-item neighbours

Each method returns top-N recommendations with explanation metadata.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from neo4j import GraphDatabase

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, DEFAULT_TOP_N

logger = logging.getLogger(__name__)


@dataclass
class Recommendation:
    """A single recommendation result with score and explanation path."""
    item_id: int
    title: str
    score: float
    method: str
    explanation_path: list[str] = field(default_factory=list)
    explanation_text: str = ""


class GraphRecommender:
    """
    Generates recommendations by traversing the Neo4j graph.

    The recommender connects to Neo4j once and exposes three strategies.
    All public methods return ``list[Recommendation]``.
    """

    def __init__(
        self,
        uri: str = NEO4J_URI,
        user: str = NEO4J_USER,
        password: str = NEO4J_PASSWORD,
    ):
        self.driver = GraphDatabase.driver(uri, auth=(user, password)) #creates a Neo4j connection driver
        logger.info("GraphRecommender connected to Neo4j at %s", uri)

    def close(self):
        self.driver.close()

    # ------------------------------------------------------------------
    # 1. Path-count scoring
    # ------------------------------------------------------------------
    def path_count_recommendations(
        self,
        user_id: int,
        top_n: int = DEFAULT_TOP_N,
    ) -> list[Recommendation]:
        """
        Score candidate items by the number of 2-hop and 3-hop paths
        from the source user:

        Path patterns counted:
            User → RATED → Item ← RATED ← User → RATED → CandidateItem
            User → SIMILAR_TO → User → RATED → CandidateItem

        Items already rated by the user are excluded.
        """
        query = """
        // ---------- 2-hop via co-ratings ----------
        MATCH (u:User {userId: $userId})-[:RATED]->(i:Item)<-[:RATED]-(other:User)-[:RATED]->(rec:Item)
        WHERE NOT (u)-[:RATED]->(rec) AND u <> other
        WITH rec, count(*) AS pathCount

        // ---------- 3-hop via similar users ----------
        OPTIONAL MATCH (u2:User {userId: $userId})-[:SIMILAR_TO]-(sim:User)-[:RATED]->(rec)
        WITH rec, pathCount, count(sim) AS simCount
        WITH rec, pathCount + simCount AS totalScore

        MATCH (rec)
        RETURN rec.itemId  AS itemId,
               rec.title   AS title,
               totalScore  AS score
        ORDER BY score DESC
        LIMIT $topN
        """
        start = time.perf_counter()
        with self.driver.session() as session:
            results = session.run(query, userId=user_id, topN=top_n).data()
        elapsed = time.perf_counter() - start
        logger.info("path_count for user %d: %d results in %.3fs", user_id, len(results), elapsed)

        return [
            Recommendation(
                item_id=r["itemId"],
                title=r["title"] or "",
                score=float(r["score"]),
                method="path_count",
                explanation_path=[
                    f"User({user_id})",
                    "RATED → Item ← RATED",
                    "OtherUser → RATED",
                    f"Item({r['itemId']})",
                ],
                explanation_text=(
                    f"Recommended because multiple users who rated the same movies "
                    f"as you also rated '{r['title']}'."
                ),
            )
            for r in results
        ]

    # ------------------------------------------------------------------
    # 2. Personalized PageRank
    # ------------------------------------------------------------------
    def pagerank_recommendations(
        self,
        user_id: int,
        top_n: int = DEFAULT_TOP_N,
        damping: float = 0.85,
        iterations: int = 20,
    ) -> list[Recommendation]:
        """
        Approximate Personalized PageRank via iterative Cypher.

        Uses GDS library if available; otherwise falls back to a manual
        BFS-style random walk approximation.
        """
        # Try GDS-native PPR first
        try:
            return self._ppr_gds(user_id, top_n, damping, iterations)
        except Exception:
            logger.info("GDS not available — falling back to Cypher-based PPR approximation.")
            return self._ppr_cypher(user_id, top_n)

    def _ppr_gds(
        self, user_id: int, top_n: int, damping: float, iterations: int
    ) -> list[Recommendation]:
        """Run PPR via Neo4j Graph Data Science library."""
        query = """
        CALL gds.pageRank.stream({
            nodeProjection: '*',
            relationshipProjection: {
                ALL: { type: '*', orientation: 'UNDIRECTED' }
            },
            maxIterations: $iterations,
            dampingFactor: $damping,
            sourceNodes: [gds.util.asNode(id(src))]
        })
        YIELD nodeId, score
        WITH gds.util.asNode(nodeId) AS node, score
        WHERE node:Item AND NOT EXISTS {
            MATCH (u:User {userId: $userId})-[:RATED]->(node)
        }
        RETURN node.itemId AS itemId, node.title AS title, score
        ORDER BY score DESC
        LIMIT $topN
        """
        with self.driver.session() as session:
            # Resolve internal node id for source user
            src_id = session.run(
                "MATCH (u:User {userId: $uid}) RETURN id(u) AS nid", uid=user_id
            ).single()["nid"]
            results = session.run(
                query, userId=user_id, iterations=iterations, damping=damping, topN=top_n, src=src_id
            ).data()

        return [
            Recommendation(
                item_id=r["itemId"],
                title=r["title"] or "",
                score=float(r["score"]),
                method="personalized_pagerank",
                explanation_path=[
                    f"User({user_id})",
                    "PageRank propagation",
                    f"Item({r['itemId']})",
                ],
                explanation_text=(
                    f"'{r['title']}' has high PageRank relevance to your viewing graph."
                ),
            )
            for r in results
        ]

    def _ppr_cypher(self, user_id: int, top_n: int) -> list[Recommendation]:
        """
        Cypher-only PPR approximation: weight items by inverse hop distance
        through the user's neighbourhood (up to 3 hops).
        """
        query = """
        // Hop-1: items rated by similar users (weight 1.0)
        MATCH (u:User {userId: $userId})-[:SIMILAR_TO]-(sim:User)-[:RATED]->(i1:Item)
        WHERE NOT (u)-[:RATED]->(i1)
        WITH i1 AS item, sum(1.0) AS w1

        // Hop-2: items from co-raters (weight 0.5)
        OPTIONAL MATCH (u2:User {userId: $userId})-[:RATED]->(:Item)<-[:RATED]-(co:User)-[:RATED]->(item)
        WHERE NOT (u2)-[:RATED]->(item) AND u2 <> co
        WITH item, w1, count(co) AS coCount
        WITH item, w1 + coalesce(coCount * 0.5, 0) AS combinedScore

        RETURN item.itemId  AS itemId,
               item.title   AS title,
               combinedScore AS score
        ORDER BY score DESC
        LIMIT $topN
        """
        start = time.perf_counter()
        with self.driver.session() as session:
            results = session.run(query, userId=user_id, topN=top_n).data()
        elapsed = time.perf_counter() - start
        logger.info("ppr_cypher for user %d: %d results in %.3fs", user_id, len(results), elapsed)

        return [
            Recommendation(
                item_id=r["itemId"],
                title=r["title"] or "",
                score=float(r["score"]),
                method="personalized_pagerank_approx",
                explanation_path=[
                    f"User({user_id})",
                    "SIMILAR_TO / co-rating propagation",
                    f"Item({r['itemId']})",
                ],
                explanation_text=(
                    f"'{r['title']}' is highly connected to your neighbourhood in the graph."
                ),
            )
            for r in results
        ]

    # ------------------------------------------------------------------
    # 3. Node similarity (Jaccard)
    # ------------------------------------------------------------------
    def jaccard_recommendations(
        self,
        user_id: int,
        top_n: int = DEFAULT_TOP_N,
    ) -> list[Recommendation]:
        """
        Recommend items rated by users with highest Jaccard similarity
        (intersection / union of rated item sets).
        """
        query = """
        MATCH (u:User {userId: $userId})-[:RATED]->(m:Item)<-[:RATED]-(other:User)
        WHERE u <> other
        WITH u, other,
             count(m)                                   AS intersection,
             size([(u)-[:RATED]->(x) | x])              AS uCount,
             size([(other)-[:RATED]->(y) | y])           AS otherCount
        WITH other, 
             toFloat(intersection) / (uCount + otherCount - intersection) AS jaccard
        ORDER BY jaccard DESC
        LIMIT 20

        MATCH (other)-[:RATED]->(rec:Item)
        WHERE NOT EXISTS { MATCH (:User {userId: $userId})-[:RATED]->(rec) }
        RETURN rec.itemId  AS itemId,
               rec.title   AS title,
               sum(jaccard) AS score
        ORDER BY score DESC
        LIMIT $topN
        """
        start = time.perf_counter()
        with self.driver.session() as session:
            results = session.run(query, userId=user_id, topN=top_n).data()
        elapsed = time.perf_counter() - start
        logger.info("jaccard for user %d: %d results in %.3fs", user_id, len(results), elapsed)

        return [
            Recommendation(
                item_id=r["itemId"],
                title=r["title"] or "",
                score=float(r["score"]),
                method="jaccard_similarity",
                explanation_path=[
                    f"User({user_id})",
                    "Jaccard overlap → similar users",
                    "→ RATED",
                    f"Item({r['itemId']})",
                ],
                explanation_text=(
                    f"Users with similar taste (Jaccard overlap) rated '{r['title']}' highly."
                ),
            )
            for r in results
        ]

    # ------------------------------------------------------------------
    # Composite: merge all strategies
    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int,
        top_n: int = DEFAULT_TOP_N,
        methods: Optional[list[str]] = None,
    ) -> list[Recommendation]:
        """
        Generate recommendations using one or more strategies, then
        merge and re-rank by normalised score.

        Parameters
        ----------
        methods : list[str] | None
            Subset of ``["path_count", "pagerank", "jaccard"]``.
            Defaults to all three.
        """
        method_map = {
            "path_count": self.path_count_recommendations,
            "pagerank": self.pagerank_recommendations,
            "jaccard": self.jaccard_recommendations,
        }
        methods = methods or list(method_map.keys())

        all_recs: dict[int, Recommendation] = {}
        for m in methods:
            fn = method_map.get(m)
            if fn is None:
                logger.warning("Unknown method '%s' — skipping.", m)
                continue
            try:
                recs = fn(user_id, top_n=top_n * 2)  # over-fetch for merging
            except Exception as exc:
                logger.error("Method '%s' failed: %s", m, exc)
                continue

            # Normalize scores within this method to [0, 1]
            if recs:
                max_score = max(r.score for r in recs) or 1.0
                for r in recs:
                    r.score /= max_score
                    # Merge: keep highest-scoring version
                    existing = all_recs.get(r.item_id)
                    if existing is None or r.score > existing.score:
                        all_recs[r.item_id] = r

        # Sort by merged score and return top_n
        merged = sorted(all_recs.values(), key=lambda r: r.score, reverse=True)[:top_n]
        return merged

    # ------------------------------------------------------------------
    # Similar users
    # ------------------------------------------------------------------
    def get_similar_users(self, user_id: int, top_n: int = 10) -> list[dict]:
        """Return users connected via SIMILAR_TO, sorted by similarity."""
        query = """
        MATCH (u:User {userId: $userId})-[s:SIMILAR_TO]-(other:User)
        RETURN other.userId   AS userId,
               other.age      AS age,
               other.gender   AS gender,
               other.occupation AS occupation,
               s.similarity   AS similarity
        ORDER BY s.similarity DESC
        LIMIT $topN
        """
        with self.driver.session() as session:
            return session.run(query, userId=user_id, topN=top_n).data()
