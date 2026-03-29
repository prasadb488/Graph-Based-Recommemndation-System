# Graph-Based Recommendation Engine — Implementation Plan

## Architecture Overview

```mermaid
graph TD
    A[MovieLens Dataset] --> B[Data Pipeline]
    B --> C[Neo4j Graph DB]
    B --> D[MongoDB Metadata]
    C --> E[Graph Recommender]
    C --> F[Collaborative Filtering]
    E --> G[Explainability Engine]
    F --> G
    G --> H[FastAPI Layer]
    H --> I[REST API Endpoints]
    D --> H
    J[Redis/MongoDB Cache] --> H
    K[Benchmarking] --> H
```

## Components

### 1. Data Pipeline
- **download_data.py**: Download MovieLens 100K dataset
- **preprocess.py**: Clean, transform, create user similarity
- **load_to_neo4j.py**: Bulk load into Neo4j graph
- **load_to_mongodb.py**: Store item metadata + cache

### 2. Recommender Engine
- **graph_recommender.py**: Path-based ranking, Personalized PageRank, node similarity
- **collaborative_filtering.py**: Matrix factorization baseline (ALS)
- **explainability.py**: Generate explanation paths for each recommendation

### 3. API Layer (FastAPI)
- `GET /recommendations/{user_id}` — top-N with explanations
- `GET /similar-users/{user_id}` — similar users
- `GET /item/{item_id}` — item details
- `GET /benchmark` — performance metrics

### 4. Caching
- MongoDB-based cache with TTL
- Hot recommendations pre-computed

### 5. Benchmarking
- Locust load testing
- Neo4j query timing
- API latency measurement

### 6. Docker Deployment
- Neo4j container
- MongoDB container
- FastAPI app container
- docker-compose orchestration

### 7. Visualization
- NetworkX-based path visualization
- Export as PNG/HTML

## Tech Stack
| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Graph DB | Neo4j 5.x |
| Document DB | MongoDB 7.x |
| API | FastAPI + Uvicorn |
| ML | scikit-learn, implicit |
| Visualization | NetworkX, matplotlib |
| Load Testing | Locust |
| Containerization | Docker + docker-compose |
