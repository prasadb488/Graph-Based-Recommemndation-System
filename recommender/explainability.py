"""
explainability.py
=================
Generates human-readable explanation paths for recommendations.

Given a source user and a recommended item, this module queries Neo4j to
find the actual graph paths that justify the recommendation and converts
them into structured explanation objects.

Usage:
    from recommender.explainability import ExplainabilityEngine
    engine = ExplainabilityEngine()
    paths = engine.explain(user_id=1, item_id=42)
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from neo4j import GraphDatabase

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

logger = logging.getLogger(__name__)


@dataclass
class ExplanationPath:
    """A single justification path for a recommendation."""
    path_type: str          # e.g. "co_rating", "similar_user", "genre"
    nodes: list[str]        # human-readable node descriptions
    relationships: list[str]  # relationship types traversed
    description: str        # natural-language summary
    strength: float = 0.0   # optional numeric weight


class ExplainabilityEngine:
    """
    Queries Neo4j for actual graph paths between a user and a recommended
    item, then formats them into human-readable explanations.
    """

    def __init__(
        self,
        uri: str = NEO4J_URI,
        user: str = NEO4J_USER,
        password: str = NEO4J_PASSWORD,
    ):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        logger.info("ExplainabilityEngine connected to Neo4j.")

    def close(self):
        self.driver.close()

    # ------------------------------------------------------------------
    # Path queries
    # ------------------------------------------------------------------
    def explain(
        self,
        user_id: int,
        item_id: int,
        max_paths: int = 5,
    ) -> list[ExplanationPath]:
        """
        Find explanation paths between a user and an item.

        Tries multiple path patterns and returns up to ``max_paths`` results.
        """
        explanations: list[ExplanationPath] = []
        explanations.extend(self._co_rating_paths(user_id, item_id, max_paths))
        explanations.extend(self._similar_user_paths(user_id, item_id, max_paths))
        explanations.extend(self._genre_paths(user_id, item_id, max_paths))

        # Sort by strength descending and limit
        explanations.sort(key=lambda e: e.strength, reverse=True)
        return explanations[:max_paths]

    def _co_rating_paths(
        self, user_id: int, item_id: int, limit: int
    ) -> list[ExplanationPath]:
        """
        Pattern: User → RATED → SharedItem ← RATED ← OtherUser → RATED → RecItem
        """
        query = """
        MATCH (u:User {userId: $userId})-[r1:RATED]->(shared:Item)<-[r2:RATED]-(other:User)-[r3:RATED]->(rec:Item {itemId: $itemId})
        WHERE u <> other
        RETURN shared.title AS sharedMovie,
               shared.itemId AS sharedId,
               other.userId AS otherUserId,
               r1.rating AS userRating,
               r3.rating AS otherRating
        LIMIT $limit
        """
        with self.driver.session() as session:
            results = session.run(query, userId=user_id, itemId=item_id, limit=limit).data()

        paths = []
        for r in results:
            paths.append(
                ExplanationPath(
                    path_type="co_rating",
                    nodes=[
                        f"User({user_id})",
                        f"Movie: {r['sharedMovie']}",
                        f"User({r['otherUserId']})",
                        f"Item({item_id})",
                    ],
                    relationships=["RATED", "RATED_BY", "RATED"],
                    description=(
                        f"You rated '{r['sharedMovie']}' ({r['userRating']}★). "
                        f"User {r['otherUserId']}, who also rated it, "
                        f"gave this movie {r['otherRating']}★."
                    ),
                    strength=float(r.get("otherRating", 0)),
                )
            )
        return paths

    def _similar_user_paths(
        self, user_id: int, item_id: int, limit: int
    ) -> list[ExplanationPath]:
        """
        Pattern: User → SIMILAR_TO → SimilarUser → RATED → RecItem
        """
        query = """
        MATCH (u:User {userId: $userId})-[s:SIMILAR_TO]-(sim:User)-[r:RATED]->(rec:Item {itemId: $itemId})
        RETURN sim.userId   AS simUserId,
               s.similarity AS similarity,
               r.rating     AS rating
        LIMIT $limit
        """
        with self.driver.session() as session:
            results = session.run(query, userId=user_id, itemId=item_id, limit=limit).data()

        paths = []
        for r in results:
            paths.append(
                ExplanationPath(
                    path_type="similar_user",
                    nodes=[
                        f"User({user_id})",
                        f"SimilarUser({r['simUserId']}) [sim={r['similarity']:.2f}]",
                        f"Item({item_id})",
                    ],
                    relationships=["SIMILAR_TO", "RATED"],
                    description=(
                        f"User {r['simUserId']} (similarity: {r['similarity']:.2f}) "
                        f"rated this movie {r['rating']}★."
                    ),
                    strength=float(r.get("similarity", 0)) * float(r.get("rating", 0)),
                )
            )
        return paths

    def _genre_paths(
        self, user_id: int, item_id: int, limit: int
    ) -> list[ExplanationPath]:
        """
        Pattern: User → RATED → LikedItem → BELONGS_TO → Genre ← BELONGS_TO ← RecItem
        """
        query = """
        MATCH (u:User {userId: $userId})-[r:RATED]->(liked:Item)-[:BELONGS_TO]->(g:Genre)<-[:BELONGS_TO]-(rec:Item {itemId: $itemId})
        WHERE r.rating >= 4
        RETURN liked.title AS likedMovie,
               g.name     AS genre,
               r.rating   AS userRating
        LIMIT $limit
        """
        with self.driver.session() as session:
            results = session.run(query, userId=user_id, itemId=item_id, limit=limit).data()

        paths = []
        for r in results:
            paths.append(
                ExplanationPath(
                    path_type="genre",
                    nodes=[
                        f"User({user_id})",
                        f"Movie: {r['likedMovie']}",
                        f"Genre: {r['genre']}",
                        f"Item({item_id})",
                    ],
                    relationships=["RATED", "BELONGS_TO", "BELONGS_TO"],
                    description=(
                        f"You rated '{r['likedMovie']}' {r['userRating']}★ — it shares the "
                        f"'{r['genre']}' genre with this recommendation."
                    ),
                    strength=float(r.get("userRating", 0)),
                )
            )
        return paths

    # ------------------------------------------------------------------
    # Batch explain
    # ------------------------------------------------------------------
    def explain_recommendations(
        self,
        user_id: int,
        item_ids: list[int],
        max_paths_per_item: int = 3,
    ) -> dict[int, list[ExplanationPath]]:
        """Explain a batch of recommendations at once."""
        return {
            item_id: self.explain(user_id, item_id, max_paths_per_item)
            for item_id in item_ids
        }
