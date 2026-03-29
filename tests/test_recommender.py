"""
tests/test_recommender.py
=========================
Unit and integration tests for the recommendation engine.

Usage:
    pytest tests/ -v
    pytest tests/ -v -k "test_preprocess"  # run specific tests
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ═══════════════════════════════════════════════════════════════════════════
# Data Pipeline Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestPreprocessing:
    """Tests for data_pipeline.preprocess module."""

    def test_compute_user_similarity_basic(self):
        """User similarity should produce edges with valid cosine scores."""
        from data_pipeline.preprocess import compute_user_similarity

        ratings = pd.DataFrame({
            "userId": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "itemId": [10, 20, 30, 10, 20, 40, 20, 30, 40],
            "rating": [5, 4, 3, 5, 4, 2, 3, 5, 4],
        })

        sim_df = compute_user_similarity(ratings, top_k=5, min_similarity=0.0)

        assert not sim_df.empty, "Should produce at least one similarity edge"
        assert set(sim_df.columns) == {"user_a", "user_b", "similarity"}
        assert (sim_df["similarity"] >= 0).all()
        assert (sim_df["similarity"] <= 1.0).all()

    def test_compute_user_similarity_no_overlap(self):
        """Users with no shared items should not be similar."""
        from data_pipeline.preprocess import compute_user_similarity

        ratings = pd.DataFrame({
            "userId": [1, 1, 2, 2],
            "itemId": [10, 20, 30, 40],
            "rating": [5, 4, 5, 4],
        })

        sim_df = compute_user_similarity(ratings, top_k=5, min_similarity=0.01)
        assert sim_df.empty, "No similarity edges expected for non-overlapping users"

    def test_compute_user_similarity_identical_users(self):
        """Identical rating patterns should produce similarity near 1.0."""
        from data_pipeline.preprocess import compute_user_similarity

        ratings = pd.DataFrame({
            "userId": [1, 1, 1, 2, 2, 2],
            "itemId": [10, 20, 30, 10, 20, 30],
            "rating": [5, 4, 3, 5, 4, 3],
        })

        sim_df = compute_user_similarity(ratings, top_k=5, min_similarity=0.0)
        assert not sim_df.empty
        max_sim = sim_df["similarity"].max()
        assert max_sim > 0.99, f"Identical users should have ~1.0 similarity, got {max_sim}"


# ═══════════════════════════════════════════════════════════════════════════
# Recommendation Engine Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestRecommendationDataclass:
    """Test the Recommendation dataclass."""

    def test_recommendation_creation(self):
        from recommender.graph_recommender import Recommendation

        rec = Recommendation(
            item_id=42,
            title="Test Movie",
            score=0.85,
            method="path_count",
            explanation_path=["User(1)", "RATED", "Item(42)"],
            explanation_text="Test explanation",
        )
        assert rec.item_id == 42
        assert rec.score == 0.85
        assert rec.method == "path_count"
        assert len(rec.explanation_path) == 3

    def test_recommendation_defaults(self):
        from recommender.graph_recommender import Recommendation

        rec = Recommendation(item_id=1, title="X", score=0.5, method="test")
        assert rec.explanation_path == []
        assert rec.explanation_text == ""


# ═══════════════════════════════════════════════════════════════════════════
# Collaborative Filtering Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestCollaborativeFiltering:
    """Tests for the CF baseline recommender."""

    @pytest.fixture
    def sample_data(self, tmp_path):
        """Create minimal CSV files for testing."""
        ratings = pd.DataFrame({
            "userId": [1, 1, 1, 2, 2, 2, 3, 3, 3, 3],
            "itemId": [10, 20, 30, 10, 20, 40, 20, 30, 40, 50],
            "rating": [5, 4, 3, 5, 4, 2, 3, 5, 4, 1],
            "timestamp": [0] * 10,
        })
        items = pd.DataFrame({
            "itemId": [10, 20, 30, 40, 50],
            "title": ["Movie A", "Movie B", "Movie C", "Movie D", "Movie E"],
            "release_date": ["1996"] * 5,
            "genres": ["Action", "Comedy", "Drama", "Sci-Fi", "Horror"],
        })
        ratings.to_csv(tmp_path / "ratings.csv", index=False)
        items.to_csv(tmp_path / "items.csv", index=False)
        return tmp_path

    def test_cf_fit_and_recommend(self, sample_data):
        """CF model should fit and produce recommendations."""
        from recommender.collaborative_filtering import CollaborativeFilteringRecommender

        cf = CollaborativeFilteringRecommender(data_dir=sample_data, factors=4, iterations=5)
        cf.fit()

        recs = cf.recommend(user_id=1, top_n=3)
        assert isinstance(recs, list)
        # User 1 rated items 10, 20, 30 → should recommend from 40, 50
        rec_ids = {r.item_id for r in recs}
        assert all(iid not in {10, 20, 30} for iid in rec_ids), "Should not recommend already-rated items"

    def test_cf_unknown_user(self, sample_data):
        """Unknown user should return empty list."""
        from recommender.collaborative_filtering import CollaborativeFilteringRecommender

        cf = CollaborativeFilteringRecommender(data_dir=sample_data, factors=4, iterations=5)
        cf.fit()

        recs = cf.recommend(user_id=999, top_n=5)
        assert recs == []


# ═══════════════════════════════════════════════════════════════════════════
# Explainability Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestExplanationPath:
    """Test the ExplanationPath dataclass."""

    def test_explanation_path_creation(self):
        from recommender.explainability import ExplanationPath

        path = ExplanationPath(
            path_type="co_rating",
            nodes=["User(1)", "Movie: Inception", "User(5)", "Item(42)"],
            relationships=["RATED", "RATED_BY", "RATED"],
            description="You rated 'Inception' 5★. User 5, who also rated it, gave this movie 4★.",
            strength=4.0,
        )
        assert path.path_type == "co_rating"
        assert len(path.nodes) == 4
        assert path.strength == 4.0


# ═══════════════════════════════════════════════════════════════════════════
# Cache Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestCache:
    """Tests for the cache module (mocked MongoDB)."""

    @patch("api.cache.MongoClient")
    def test_cache_get_miss(self, mock_client):
        """Cache miss should return None."""
        mock_db = MagicMock()
        mock_collection = MagicMock()
        mock_collection.find_one.return_value = None
        mock_db.__getitem__.return_value = mock_collection
        mock_client.return_value.__getitem__.return_value = mock_db

        from api.cache import RecommendationCache
        cache = RecommendationCache.__new__(RecommendationCache)
        cache.client = mock_client()
        cache.db = mock_db
        cache.collection = mock_collection

        result = cache.get("nonexistent_key")
        assert result is None

    @patch("api.cache.MongoClient")
    def test_cache_get_hit(self, mock_client):
        """Cache hit should return stored data."""
        mock_db = MagicMock()
        mock_collection = MagicMock()
        mock_collection.find_one.return_value = {"cache_key": "test", "data": {"foo": "bar"}}
        mock_db.__getitem__.return_value = mock_collection
        mock_client.return_value.__getitem__.return_value = mock_db

        from api.cache import RecommendationCache
        cache = RecommendationCache.__new__(RecommendationCache)
        cache.client = mock_client()
        cache.db = mock_db
        cache.collection = mock_collection

        result = cache.get("test")
        assert result == {"foo": "bar"}


# ═══════════════════════════════════════════════════════════════════════════
# API Response Model Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestAPIModels:
    """Test Pydantic response models."""

    def test_recommendation_response_model(self):
        from api.routes import RecommendationResponse

        resp = RecommendationResponse(
            itemId=42,
            title="Test Movie",
            score=0.85,
            method="path_count",
            explanation_text="Test reason",
        )
        assert resp.item_id == 42
        assert resp.score == 0.85

    def test_item_response_model(self):
        from api.routes import ItemResponse

        resp = ItemResponse(
            itemId=10,
            title="Star Wars",
            release_date="1977",
            genres="Sci-Fi|Action",
            genre_list=["Sci-Fi", "Action"],
        )
        assert resp.title == "Star Wars"
        assert len(resp.genre_list) == 2

    def test_benchmark_result_model(self):
        from api.routes import BenchmarkResult

        result = BenchmarkResult(
            test_name="path_count",
            avg_latency_ms=15.5,
            min_latency_ms=8.2,
            max_latency_ms=45.1,
            throughput_rps=120.5,
            sample_size=50,
        )
        assert result.avg_latency_ms == 15.5
