# Graph-Based Recommendation Engine — Project Walkthrough

## ✅ Project Status: Complete

All **32 files** created, **20/20 tests passing**.

---

## Architecture Overview

```mermaid
graph LR
    A["MovieLens 100K"] --> B["Data Pipeline"]
    B --> C["Neo4j (Graph)"]
    B --> D["MongoDB (Metadata)"]
    C --> E["Graph Recommender"]
    E --> F["Explainability Engine"]
    F --> G["FastAPI"]
    D --> G
    H["CF Baseline (ALS)"] --> G
    I["MongoDB Cache (TTL)"] --> G
```

---

## File Structure (32 files)

| Module | File | Purpose |
|--------|------|---------|
| **Config** | [config.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/config.py) | Centralized env-based configuration |
| **Config** | [.env](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/.env) | Local environment variables |
| **Config** | [.env.docker](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/.env.docker) | Docker container environment |
| **Pipeline** | [download_data.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/data_pipeline/download_data.py) | Downloads MovieLens 100K |
| **Pipeline** | [preprocess.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/data_pipeline/preprocess.py) | Cleans data + computes user similarity |
| **Pipeline** | [load_to_neo4j.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/data_pipeline/load_to_neo4j.py) | Bulk-loads graph into Neo4j |
| **Pipeline** | [load_to_mongodb.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/data_pipeline/load_to_mongodb.py) | Stores metadata + configures TTL cache |
| **Recommender** | [graph_recommender.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/recommender/graph_recommender.py) | 3 strategies: Path Count, PageRank, Jaccard |
| **Recommender** | [collaborative_filtering.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/recommender/collaborative_filtering.py) | ALS/NMF baseline |
| **Recommender** | [explainability.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/recommender/explainability.py) | Graph path explanation engine |
| **API** | [main.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/api/main.py) | FastAPI app entry point |
| **API** | [routes.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/api/routes.py) | REST endpoints + Pydantic models |
| **API** | [cache.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/api/cache.py) | MongoDB TTL cache |
| **API** | [batch.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/api/batch.py) | Nightly batch recommendation job |
| **Benchmark** | [performance_test.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/benchmarking/performance_test.py) | Locust load test + standalone benchmark |
| **Viz** | [visualize.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/visualization/visualize.py) | NetworkX graph visualization |
| **Docker** | [docker-compose.yml](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/docker/docker-compose.yml) | Neo4j + MongoDB + App orchestration |
| **Docker** | [Dockerfile](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/docker/Dockerfile) | Multi-stage build |
| **Tests** | [test_recommender.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/tests/test_recommender.py) | Unit tests (13 tests) |
| **Tests** | [test_api.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/tests/test_api.py) | API integration tests (7 tests) |
| **Orchestrator** | [run_pipeline.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/run_pipeline.py) | Full pipeline runner |
| **Experiments** | [experiments.py](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/notebooks/experiments.py) | Data exploration + method comparison |
| **Docs** | [README.md](file:///Users/saiprasadbanda/Documents/graphBasedRecomendationsystem/README.md) | Full project documentation |

---

## Recommendation Methods

### Graph-Based (Primary)

````carousel
### Path Count Scoring
Counts 2-hop and 3-hop paths to candidate items:
```
User → RATED → Item ← RATED ← OtherUser → RATED → Candidate
User → SIMILAR_TO → SimilarUser → RATED → Candidate  
```
Items with the most paths get the highest scores.
<!-- slide -->
### Personalized PageRank
Propagates relevance from the target user through the graph:
- Uses **Neo4j GDS** if available
- Falls back to **Cypher-based approximation** (weighted by hop distance)
<!-- slide -->
### Jaccard Similarity  
Finds users with maximum Jaccard overlap of rated movies:
```
Jaccard(u, v) = |rated_by_u ∩ rated_by_v| / |rated_by_u ∪ rated_by_v|
```
Then recommends items rated by the top-k most similar users.
<!-- slide -->
### Composite Merge
All three strategies are run, scores **normalized to [0, 1]**, and merged:
- Highest-scoring version of each item is kept  
- Final list sorted by merged score
````

### Collaborative Filtering (Baseline)
- **ALS** via `implicit` library (primary)
- **NMF** via `scikit-learn` (automatic fallback)

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/recommendations/{user_id}` | GET | Top-N recs with explanations |
| `/api/v1/similar-users/{user_id}` | GET | Similar users via graph |
| `/api/v1/item/{item_id}` | GET | Item metadata from MongoDB |
| `/api/v1/benchmark` | GET | Inline performance benchmark |
| `/api/v1/cache/clear` | POST | Flush recommendation cache |
| `/docs` | GET | Swagger UI |
| `/health` | GET | Health check |

### 3-Tier Serving Strategy
```
Request → MongoDB Cache (TTL) → Batch Results (24h) → Real-time Neo4j Query
```

---

## How to Run

### Quick Start (Docker)
```bash
cd docker
docker-compose up -d
docker exec -it graph-rec-app python run_pipeline.py
# API: http://localhost:8000/docs
# Neo4j Browser: http://localhost:7474
```

### Local Development
```bash
pip install -r requirements.txt
cd docker && docker-compose up -d neo4j mongodb && cd ..
python run_pipeline.py
uvicorn api.main:app --reload
```

### Run Tests
```bash
pytest tests/ -v     # all 20 tests
```

---

## Test Results

```
tests/test_api.py::TestHealthEndpoints::test_health                    PASSED
tests/test_api.py::TestHealthEndpoints::test_root                      PASSED
tests/test_api.py::TestItemEndpoint::test_get_item_found               PASSED
tests/test_api.py::TestItemEndpoint::test_get_item_not_found           PASSED
tests/test_api.py::TestSimilarUsersEndpoint::test_similar_users_found  PASSED
tests/test_api.py::TestSimilarUsersEndpoint::test_similar_users_not_found PASSED
tests/test_api.py::TestCacheClearEndpoint::test_cache_clear            PASSED
tests/test_recommender.py::TestPreprocessing (3 tests)                 PASSED
tests/test_recommender.py::TestRecommendationDataclass (2 tests)       PASSED
tests/test_recommender.py::TestCollaborativeFiltering (2 tests)        PASSED
tests/test_recommender.py::TestExplanationPath (1 test)                PASSED
tests/test_recommender.py::TestCache (2 tests)                         PASSED
tests/test_recommender.py::TestAPIModels (3 tests)                     PASSED

20 passed in 1.73s ✅
```
