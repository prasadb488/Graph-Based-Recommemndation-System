# 🔗 Graph-Based Recommendation Engine

A production-ready, **explainable recommendation engine** that models users, items, and behaviors as a graph. Built with **Neo4j**, **MongoDB**, **FastAPI**, and **Python**.

Recommendations are generated using **path-based graph traversals** and compared against a traditional **collaborative filtering** baseline. Every recommendation includes a human-readable explanation of *why* it was suggested.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Client / Browser                        │
│                     GET /recommendations/1                     │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │   FastAPI (Uvicorn)  │
                    │   /api/v1/...       │
                    └──┬────────┬────┬────┘
                       │        │    │
          ┌────────────▼──┐  ┌──▼────▼────────────┐
          │    Neo4j       │  │     MongoDB         │
          │  Graph Queries │  │ Metadata + Cache    │
          │  PPR, Jaccard  │  │ Batch Results       │
          └────────────────┘  └─────────────────────┘
```

### Data Flow

1. **Data Pipeline** downloads MovieLens 100K, preprocesses it, and loads into both databases
2. **Neo4j** stores the graph (users, items, genres, relationships)
3. **MongoDB** stores item metadata, user profiles, and cached recommendations
4. **FastAPI** serves recommendations in a 3-tier strategy: **Cache → Batch → Real-time**

---

## 📊 Graph Schema

```
(:User {userId, age, gender, occupation, zip_code})
    │
    ├──[:RATED {rating, timestamp}]──> (:Item {itemId, title, release_date, genres})
    │                                        │
    ├──[:SIMILAR_TO {similarity}]──> (:User)  ├──[:BELONGS_TO]──> (:Genre {name})
    │                                        │
    └────────────────────────────────────────┘
```

### Node Types
| Node     | Properties                                | Count (ML-100K) |
|----------|-------------------------------------------|-----------------|
| `User`   | userId, age, gender, occupation, zip_code | 943             |
| `Item`   | itemId, title, release_date, genres       | 1,682           |
| `Genre`  | name                                      | 19              |

### Relationship Types
| Relationship  | Properties          | Description                          |
|---------------|---------------------|--------------------------------------|
| `RATED`       | rating, timestamp   | User rated an item (1-5 stars)       |
| `BELONGS_TO`  | —                   | Item belongs to a genre              |
| `SIMILAR_TO`  | similarity (cosine) | Users with similar taste profiles    |

---

## 🧠 Recommendation Methods

### 1. Graph-Based Recommender (Primary)

Three scoring strategies, merged and re-ranked:

| Strategy                    | Description                                                         |
|-----------------------------|---------------------------------------------------------------------|
| **Path Count Scoring**      | Counts 2-hop and 3-hop paths to candidate items                     |
| **Personalized PageRank**   | Propagates relevance from the user through the graph (GDS or Cypher)|
| **Jaccard Similarity**      | Recommends items from users with highest Jaccard overlap            |

**Path patterns used:**
```
User → RATED → Item ← RATED ← OtherUser → RATED → CandidateItem
User → SIMILAR_TO → SimilarUser → RATED → CandidateItem
User → RATED → Item → BELONGS_TO → Genre ← BELONGS_TO ← CandidateItem
```

### 2. Collaborative Filtering Baseline

- **ALS (Alternating Least Squares)** via the `implicit` library
- Falls back to **NMF (Non-Negative Matrix Factorization)** via scikit-learn
- Used as a comparison baseline for the graph-based approach

---

## 💡 Explainability

Every recommendation includes a **reason** with the actual graph path that justified it:

```json
{
  "path_type": "co_rating",
  "nodes": ["User(1)", "Movie: Toy Story", "User(42)", "Item(50)"],
  "relationships": ["RATED", "RATED_BY", "RATED"],
  "description": "You rated 'Toy Story' 5★. User 42, who also rated it, gave this movie 4★.",
  "strength": 4.0
}
```

Three explanation path types:
- **Co-rating**: `User → Rated → SharedMovie ← Rated ← OtherUser → Rated → Rec`
- **Similar user**: `User → SimilarTo → SimilarUser → Rated → Rec`
- **Genre**: `User → Rated → LikedMovie → BelongsTo → Genre ← BelongsTo ← Rec`

---

## 🚀 Quick Start

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) & [Docker Compose](https://docs.docker.com/compose/install/)
- Python 3.11+ (for local development)

### Option 1: Docker (Recommended)

```bash
# Clone the repository
git clone <repo-url>
cd graphBasedRecomendationsystem

# Start all services
cd docker
docker-compose up -d

# Wait for services to be healthy (~30s)
docker-compose ps

# Run the data pipeline inside the app container
docker exec -it graph-rec-app python run_pipeline.py

# API is now available at http://localhost:8000
# Neo4j Browser at http://localhost:7474
```

### Option 2: Local Development

```bash
# 1. Install dependencies
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows
pip install -r requirements.txt

# 2. Start Neo4j and MongoDB (Docker)
cd docker
docker-compose up -d neo4j mongodb
cd ..

# 3. Run the data pipeline
python run_pipeline.py

# 4. Start the API server
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

---

## 📡 API Endpoints

Base URL: `http://localhost:8000/api/v1`

### `GET /recommendations/{user_id}`

Returns top-N recommendations with scores and explanation paths.

**Query Parameters:**
| Parameter    | Type   | Default | Description                               |
|-------------|--------|---------|-------------------------------------------|
| `top_n`     | int    | 10      | Number of recommendations (1-100)         |
| `method`    | string | null    | Specific method: path_count, pagerank, jaccard |
| `skip_cache`| bool   | false   | Force real-time computation               |

**Example:**
```bash
curl http://localhost:8000/api/v1/recommendations/1?top_n=5
```

**Response:**
```json
{
  "user_id": 1,
  "count": 5,
  "source": "realtime",
  "latency_ms": 152.34,
  "recommendations": [
    {
      "itemId": 258,
      "title": "Contact (1997)",
      "score": 0.9523,
      "method": "path_count",
      "explanation_text": "Recommended because multiple users who rated the same movies as you also rated 'Contact (1997)'.",
      "explanation_paths": [...]
    }
  ]
}
```

### `GET /similar-users/{user_id}`

```bash
curl http://localhost:8000/api/v1/similar-users/1?top_n=5
```

### `GET /item/{item_id}`

```bash
curl http://localhost:8000/api/v1/item/50
```

### `GET /benchmark`

Runs an inline performance benchmark across all recommendation methods.

```bash
curl http://localhost:8000/api/v1/benchmark?sample_size=20
```

### `POST /cache/clear`

```bash
curl -X POST http://localhost:8000/api/v1/cache/clear
```

### Interactive Docs

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 🔄 Real-Time + Batch Processing

### Batch (Nightly)
Pre-compute recommendations for all users and store in MongoDB:

```bash
# Full batch
python -m api.batch

# Dev mode (100 users only)
python -m api.batch --sample 100
```

Batch results are stored in `batch_recommendations` collection with a 24h TTL.

### Real-Time
When no cached/batch result exists, recommendations are computed on-demand via Neo4j graph queries.

### Serving Strategy
```
Request → Cache (MongoDB TTL) → Batch Results → Real-time Neo4j Query
```

---

## 📈 Benchmarking

### Standalone Benchmark (Direct Neo4j)

```bash
python -m benchmarking.performance_test
```

Outputs a table with avg/median/P95/min/max latency for each method.

### Load Testing (Locust)

```bash
locust -f benchmarking/performance_test.py --host http://localhost:8000
# Open http://localhost:8089 in your browser
```

---

## 🎨 Visualization

Generate graph visualizations of recommendation paths:

```bash
# Full recommendation subgraph for a user
python -m visualization.visualize --user-id 1

# Explanation paths between a user and specific item
python -m visualization.visualize --user-id 1 --item-id 50

# Save to custom path
python -m visualization.visualize --user-id 1 --save output.png
```

---

## 🗂️ Project Structure

```
graphBasedRecomendationsystem/
│
├── config.py                    # Centralized configuration (reads .env)
├── run_pipeline.py              # Master pipeline orchestrator
├── requirements.txt             # Python dependencies
├── .env                         # Local environment variables
├── .env.docker                  # Docker environment variables
│
├── data_pipeline/               # ETL pipeline
│   ├── download_data.py         # Downloads MovieLens 100K
│   ├── preprocess.py            # Cleans data, computes user similarity
│   ├── load_to_neo4j.py         # Bulk loads graph into Neo4j
│   └── load_to_mongodb.py       # Stores metadata + sets up cache
│
├── recommender/                 # Recommendation algorithms
│   ├── graph_recommender.py     # Path count, PageRank, Jaccard strategies
│   ├── collaborative_filtering.py  # ALS/NMF baseline
│   └── explainability.py        # Graph path explanation engine
│
├── api/                         # FastAPI application
│   ├── main.py                  # App entry point + middleware
│   ├── routes.py                # REST endpoint definitions
│   ├── cache.py                 # MongoDB TTL cache
│   └── batch.py                 # Nightly batch recommendation job
│
├── benchmarking/                # Performance testing
│   └── performance_test.py      # Locust + standalone benchmarks
│
├── visualization/               # Graph visualization
│   └── visualize.py             # NetworkX + Matplotlib rendering
│
├── docker/                      # Docker configuration
│   ├── docker-compose.yml       # Neo4j + MongoDB + App orchestration
│   └── Dockerfile               # Multi-stage build for the API
│
├── notebooks/                   # Experiments
│   └── experiments.py           # Data exploration + method comparison
│
└── tests/                       # Test suite
    ├── test_recommender.py      # Unit tests for recommender modules
    └── test_api.py              # API integration tests
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_recommender.py -v

# Run with coverage
pytest tests/ -v --cov=recommender --cov=api
```

---

## ⚙️ Configuration

All settings are managed via environment variables (`.env` file):

| Variable              | Default                          | Description                    |
|-----------------------|----------------------------------|--------------------------------|
| `NEO4J_URI`           | `bolt://localhost:7687`          | Neo4j connection URI           |
| `NEO4J_USER`          | `neo4j`                          | Neo4j username                 |
| `NEO4J_PASSWORD`      | `recommendation_engine_2024`     | Neo4j password                 |
| `MONGODB_URI`         | `mongodb://localhost:27017`      | MongoDB connection URI         |
| `MONGODB_DB`          | `graph_recommender`              | MongoDB database name          |
| `API_HOST`            | `0.0.0.0`                        | API bind host                  |
| `API_PORT`            | `8000`                            | API bind port                  |
| `CACHE_TTL_SECONDS`   | `3600`                            | Cache TTL (1 hour)             |
| `DEFAULT_TOP_N`       | `10`                              | Default recommendation count   |
| `BATCH_SIZE`          | `1000`                            | Neo4j bulk load batch size     |

---

## 📊 Dataset

**MovieLens 100K** from [GroupLens Research](https://grouplens.org/datasets/movielens/)

- 943 users
- 1,682 movies
- 100,000 ratings (1-5 stars)
- 19 genres
- Timestamps from 1997-1998

The pipeline automatically downloads and preprocesses this dataset.

---

## 🛠️ Tech Stack

| Component        | Technology                    |
|-----------------|-------------------------------|
| **Graph DB**     | Neo4j 5.x (Community)         |
| **Document DB**  | MongoDB 7.x                   |
| **API**          | FastAPI + Uvicorn              |
| **ML**           | implicit (ALS), scikit-learn   |
| **Visualization**| NetworkX, Matplotlib           |
| **Load Testing** | Locust                         |
| **Containers**   | Docker + Docker Compose        |
| **Language**     | Python 3.11+                   |

---

## 📄 License

MIT License. See [MovieLens README](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) for dataset terms.
