"""
tests/test_api.py
=================
Integration tests for the FastAPI endpoints using TestClient.

Usage:
    pytest tests/test_api.py -v
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def client():
    """Create a TestClient with mocked dependencies."""
    # Mock Neo4j and MongoDB connections before importing the app
    with patch("api.routes._get_graph_rec") as mock_gr, \
         patch("api.routes._get_explainer") as mock_exp, \
         patch("api.routes._get_cache") as mock_cache, \
         patch("api.routes._get_mongo_db") as mock_db:

        # Setup mock graph recommender
        mock_rec_instance = MagicMock()
        mock_gr.return_value = mock_rec_instance

        # Setup mock explainer
        mock_exp_instance = MagicMock()
        mock_exp.return_value = mock_exp_instance

        # Setup mock cache (always miss)
        mock_cache_instance = MagicMock()
        mock_cache_instance.get.return_value = None
        mock_cache.return_value = mock_cache_instance

        # Setup mock MongoDB
        mock_db_instance = MagicMock()
        mock_db.return_value = mock_db_instance

        from api.main import app
        yield TestClient(app), mock_rec_instance, mock_exp_instance, mock_cache_instance, mock_db_instance


class TestHealthEndpoints:
    """Test infrastructure endpoints."""

    def test_health(self, client):
        test_client = client[0]
        response = test_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    def test_root(self, client):
        test_client = client[0]
        response = test_client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "service" in data
        assert "version" in data


class TestItemEndpoint:
    """Test GET /api/v1/item/{item_id}."""

    def test_get_item_found(self, client):
        test_client, _, _, _, mock_db = client
        mock_items = MagicMock()
        mock_items.find_one.return_value = {
            "itemId": 42,
            "title": "Star Wars (1977)",
            "release_date": "01-Jan-1977",
            "genres": "Sci-Fi|Action|Adventure",
            "genre_list": ["Sci-Fi", "Action", "Adventure"],
        }
        mock_db.__getitem__.return_value = mock_items

        response = test_client.get("/api/v1/item/42")
        assert response.status_code == 200
        data = response.json()
        assert data["title"] == "Star Wars (1977)"

    def test_get_item_not_found(self, client):
        test_client, _, _, _, mock_db = client
        mock_items = MagicMock()
        mock_items.find_one.return_value = None
        mock_db.__getitem__.return_value = mock_items

        response = test_client.get("/api/v1/item/99999")
        assert response.status_code == 404


class TestSimilarUsersEndpoint:
    """Test GET /api/v1/similar-users/{user_id}."""

    def test_similar_users_found(self, client):
        test_client, mock_rec, _, _, _ = client
        mock_rec.get_similar_users.return_value = [
            {
                "userId": 5,
                "age": 30,
                "gender": "M",
                "occupation": "engineer",
                "similarity": 0.92,
            }
        ]

        response = test_client.get("/api/v1/similar-users/1")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["similarity"] == 0.92

    def test_similar_users_not_found(self, client):
        test_client, mock_rec, _, _, _ = client
        mock_rec.get_similar_users.return_value = []

        response = test_client.get("/api/v1/similar-users/99999")
        assert response.status_code == 404


class TestCacheClearEndpoint:
    """Test POST /api/v1/cache/clear."""

    def test_cache_clear(self, client):
        test_client, _, _, mock_cache, _ = client
        mock_cache.clear_all.return_value = 15

        response = test_client.post("/api/v1/cache/clear")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["deleted"] == 15
