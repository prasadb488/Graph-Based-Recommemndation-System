"""
routes.py
=========
FastAPI route definitions for the Graph-Based Recommendation Engine.

Endpoints:
    GET  /recommendations/{user_id}   — top-N recommendations with explanations
    GET  /similar-users/{user_id}     — similar users
    GET  /item/{item_id}              — item details from MongoDB
    GET  /benchmark                   — performance benchmark results
    POST /cache/clear                 — flush the recommendation cache
"""

import logging
import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from pymongo import MongoClient

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import MONGODB_URI, MONGODB_DB, DEFAULT_TOP_N
from recommender.graph_recommender import GraphRecommender, Recommendation
from recommender.explainability import ExplainabilityEngine
from api.cache import RecommendationCache

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------

class ExplanationPathResponse(BaseModel):
    path_type: str
    nodes: list[str]
    relationships: list[str]
    description: str
    strength: float


class RecommendationResponse(BaseModel):
    item_id: int = Field(..., alias="itemId")
    title: str
    score: float
    method: str
    explanation_text: str = ""
    explanation_paths: list[ExplanationPathResponse] = []

    model_config = {"populate_by_name": True}


class RecommendationsEnvelope(BaseModel):
    user_id: int
    count: int
    source: str  # "cache", "batch", "realtime"
    latency_ms: float
    recommendations: list[RecommendationResponse]


class SimilarUserResponse(BaseModel):
    user_id: int = Field(..., alias="userId")
    age: Optional[int] = None
    gender: Optional[str] = None
    occupation: Optional[str] = None
    similarity: float

    model_config = {"populate_by_name": True}


class ItemResponse(BaseModel):
    item_id: int = Field(..., alias="itemId")
    title: str
    release_date: Optional[str] = None
    genres: Optional[str] = None
    genre_list: list[str] = []

    model_config = {"populate_by_name": True}


class BenchmarkResult(BaseModel):
    test_name: str
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    throughput_rps: float
    sample_size: int


class BenchmarkEnvelope(BaseModel):
    benchmarks: list[BenchmarkResult]


# ---------------------------------------------------------------------------
# Singletons (initialised when the module is first imported by the app)
# ---------------------------------------------------------------------------
_graph_rec: GraphRecommender | None = None
_explainer: ExplainabilityEngine | None = None
_cache: RecommendationCache | None = None
_mongo: MongoClient | None = None


def _get_graph_rec() -> GraphRecommender:
    global _graph_rec
    if _graph_rec is None:
        _graph_rec = GraphRecommender()
    return _graph_rec


def _get_explainer() -> ExplainabilityEngine:
    global _explainer
    if _explainer is None:
        _explainer = ExplainabilityEngine()
    return _explainer


def _get_cache() -> RecommendationCache:
    global _cache
    if _cache is None:
        _cache = RecommendationCache()
    return _cache


def _get_mongo_db():
    global _mongo
    if _mongo is None:
        _mongo = MongoClient(MONGODB_URI)
    return _mongo[MONGODB_DB]


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
router = APIRouter()


@router.get(
    "/recommendations/{user_id}",
    response_model=RecommendationsEnvelope,
    summary="Get recommendations for a user",
    description="Returns top-N recommendations with scores and explanation paths. "
                "Results are served from cache > batch > real-time graph queries.",
)
async def get_recommendations(
    user_id: int,
    top_n: int = Query(DEFAULT_TOP_N, ge=1, le=100, description="Number of recommendations"),
    method: Optional[str] = Query(None, description="Scoring method: path_count, pagerank, jaccard"),
    skip_cache: bool = Query(False, description="Force real-time computation"),
):
    start = time.perf_counter()
    cache = _get_cache()
    cache_key = f"recs:{user_id}:{top_n}:{method}"

    # ------- 1. Check cache -------
    if not skip_cache:
        cached = cache.get(cache_key)
        if cached is not None:
            elapsed = (time.perf_counter() - start) * 1000
            return RecommendationsEnvelope(
                user_id=user_id,
                count=len(cached),
                source="cache",
                latency_ms=round(elapsed, 2),
                recommendations=cached,
            )

    # ------- 2. Check batch recommendations -------
    if not skip_cache:
        db = _get_mongo_db()
        batch_doc = db["batch_recommendations"].find_one({"userId": user_id})
        if batch_doc and batch_doc.get("recommendations"):
            recs_data = batch_doc["recommendations"][:top_n]
            # Convert to response format
            recs_response = [
                {
                    "itemId": r["itemId"],
                    "title": r.get("title", ""),
                    "score": r.get("score", 0),
                    "method": r.get("method", "batch"),
                    "explanation_text": r.get("explanation", ""),
                    "explanation_paths": [],
                }
                for r in recs_data
            ]
            cache.set(cache_key, recs_response)
            elapsed = (time.perf_counter() - start) * 1000
            return RecommendationsEnvelope(
                user_id=user_id,
                count=len(recs_response),
                source="batch",
                latency_ms=round(elapsed, 2),
                recommendations=recs_response,
            )

    # ------- 3. Real-time graph query -------
    rec_engine = _get_graph_rec()
    methods = [method] if method else None

    try:
        recs = rec_engine.recommend(user_id, top_n=top_n, methods=methods)
    except Exception as exc:
        logger.error("Recommendation failed for user %d: %s", user_id, exc)
        raise HTTPException(status_code=500, detail=f"Recommendation engine error: {exc}")

    if not recs:
        raise HTTPException(status_code=404, detail=f"No recommendations found for user {user_id}")

    # Enrich with explanation paths
    explainer = _get_explainer()
    recs_response = []
    for r in recs:
        try:
            paths = explainer.explain(user_id, r.item_id, max_paths=3)
            exp_paths = [
                ExplanationPathResponse(
                    path_type=p.path_type,
                    nodes=p.nodes,
                    relationships=p.relationships,
                    description=p.description,
                    strength=p.strength,
                )
                for p in paths
            ]
        except Exception:
            exp_paths = []

        recs_response.append({
            "itemId": r.item_id,
            "title": r.title,
            "score": r.score,
            "method": r.method,
            "explanation_text": r.explanation_text,
            "explanation_paths": [p.model_dump() for p in exp_paths],
        })

    # Cache the result
    cache.set(cache_key, recs_response)

    elapsed = (time.perf_counter() - start) * 1000
    return RecommendationsEnvelope(
        user_id=user_id,
        count=len(recs_response),
        source="realtime",
        latency_ms=round(elapsed, 2),
        recommendations=recs_response,
    )


@router.get(
    "/similar-users/{user_id}",
    response_model=list[SimilarUserResponse],
    summary="Get similar users",
)
async def get_similar_users(
    user_id: int,
    top_n: int = Query(10, ge=1, le=50),
):
    rec_engine = _get_graph_rec()
    try:
        users = rec_engine.get_similar_users(user_id, top_n=top_n)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    if not users:
        raise HTTPException(status_code=404, detail=f"No similar users found for user {user_id}")
    return users


@router.get(
    "/item/{item_id}",
    response_model=ItemResponse,
    summary="Get item details",
)
async def get_item(item_id: int):
    db = _get_mongo_db()
    doc = db["items"].find_one({"itemId": item_id}, {"_id": 0})
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Item {item_id} not found")
    return doc


@router.get(
    "/benchmark",
    response_model=BenchmarkEnvelope,
    summary="Run inline performance benchmark",
    description="Runs a quick benchmark: measures recommendation latency for a sample of users.",
)
async def run_benchmark(
    sample_size: int = Query(20, ge=5, le=100),
):
    import random

    db = _get_mongo_db()
    all_users = [d["userId"] for d in db["users"].find({}, {"userId": 1})]
    test_users = random.sample(all_users, min(sample_size, len(all_users)))

    rec_engine = _get_graph_rec()
    benchmarks: list[BenchmarkResult] = []

    # --- Benchmark: path_count ---
    latencies = []
    for uid in test_users:
        t0 = time.perf_counter()
        try:
            rec_engine.path_count_recommendations(uid, top_n=10)
        except Exception:
            continue
        latencies.append((time.perf_counter() - t0) * 1000)

    if latencies:
        total_time = sum(latencies) / 1000  # seconds
        benchmarks.append(BenchmarkResult(
            test_name="path_count_recommendations",
            avg_latency_ms=round(sum(latencies) / len(latencies), 2),
            min_latency_ms=round(min(latencies), 2),
            max_latency_ms=round(max(latencies), 2),
            throughput_rps=round(len(latencies) / total_time, 2) if total_time > 0 else 0,
            sample_size=len(latencies),
        ))

    # --- Benchmark: jaccard ---
    latencies = []
    for uid in test_users:
        t0 = time.perf_counter()
        try:
            rec_engine.jaccard_recommendations(uid, top_n=10)
        except Exception:
            continue
        latencies.append((time.perf_counter() - t0) * 1000)

    if latencies:
        total_time = sum(latencies) / 1000
        benchmarks.append(BenchmarkResult(
            test_name="jaccard_recommendations",
            avg_latency_ms=round(sum(latencies) / len(latencies), 2),
            min_latency_ms=round(min(latencies), 2),
            max_latency_ms=round(max(latencies), 2),
            throughput_rps=round(len(latencies) / total_time, 2) if total_time > 0 else 0,
            sample_size=len(latencies),
        ))

    # --- Benchmark: similar users ---
    latencies = []
    for uid in test_users:
        t0 = time.perf_counter()
        try:
            rec_engine.get_similar_users(uid, top_n=10)
        except Exception:
            continue
        latencies.append((time.perf_counter() - t0) * 1000)

    if latencies:
        total_time = sum(latencies) / 1000
        benchmarks.append(BenchmarkResult(
            test_name="similar_users",
            avg_latency_ms=round(sum(latencies) / len(latencies), 2),
            min_latency_ms=round(min(latencies), 2),
            max_latency_ms=round(max(latencies), 2),
            throughput_rps=round(len(latencies) / total_time, 2) if total_time > 0 else 0,
            sample_size=len(latencies),
        ))

    return BenchmarkEnvelope(benchmarks=benchmarks)


@router.post(
    "/cache/clear",
    summary="Clear recommendation cache",
)
async def clear_cache():
    cache = _get_cache()
    deleted = cache.clear_all()
    return {"status": "ok", "deleted": deleted}
