"""
experiments.py
==============
Experimentation script (Jupyter-compatible via `jupytext` or run as plain Python).

This script demonstrates:
1. Loading and exploring the preprocessed data
2. Running graph-based recommendations
3. Running collaborative filtering baseline
4. Comparing both methods
5. Generating visualizations

Usage:
    python notebooks/experiments.py

    # Or convert to notebook:
    pip install jupytext
    jupytext --to notebook notebooks/experiments.py
"""

# %% [markdown]
# # Graph-Based Recommendation Engine — Experiments
# 
# This notebook explores the recommendation engine, compares graph-based
# and collaborative filtering methods, and generates visualizations.

# %% Imports
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend

# %% [markdown]
# ## 1. Explore the Preprocessed Data

# %% Load data
DATA_DIR = PROJECT_ROOT / "data" / "processed"

try:
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    users = pd.read_csv(DATA_DIR / "users.csv")
    items = pd.read_csv(DATA_DIR / "items.csv")
    user_sim = pd.read_csv(DATA_DIR / "user_similarity.csv")

    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Users:              {len(users):,}")
    print(f"Items:              {len(items):,}")
    print(f"Ratings:            {len(ratings):,}")
    print(f"Similarity edges:   {len(user_sim):,}")
    print(f"Rating range:       {ratings['rating'].min()} – {ratings['rating'].max()}")
    print(f"Avg rating:         {ratings['rating'].mean():.2f}")
    print(f"Ratings per user:   {ratings.groupby('userId').size().mean():.1f} avg")
    print(f"Ratings per item:   {ratings.groupby('itemId').size().mean():.1f} avg")
    print()

    # %% Rating distribution
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("MovieLens 100K — Data Distribution", fontsize=16, fontweight="bold")

    # Rating distribution
    ratings["rating"].hist(bins=5, ax=axes[0], color="#4A90D9", edgecolor="white", alpha=0.9)
    axes[0].set_title("Rating Distribution")
    axes[0].set_xlabel("Rating")
    axes[0].set_ylabel("Count")

    # Ratings per user
    user_counts = ratings.groupby("userId").size()
    user_counts.hist(bins=50, ax=axes[1], color="#2ECC71", edgecolor="white", alpha=0.9)
    axes[1].set_title("Ratings per User")
    axes[1].set_xlabel("Number of Ratings")
    axes[1].set_ylabel("Number of Users")

    # User similarity distribution
    user_sim["similarity"].hist(bins=50, ax=axes[2], color="#9B59B6", edgecolor="white", alpha=0.9)
    axes[2].set_title("User Similarity Distribution")
    axes[2].set_xlabel("Cosine Similarity")
    axes[2].set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(str(PROJECT_ROOT / "data" / "data_distributions.png"), dpi=150, bbox_inches="tight")
    print("Saved: data/data_distributions.png")
    plt.close()

    # %% Genre analysis
    all_genres = []
    for g in items["genres"].dropna():
        all_genres.extend(g.split("|"))

    genre_counts = pd.Series(all_genres).value_counts()
    fig, ax = plt.subplots(figsize=(12, 6))
    genre_counts.plot(kind="barh", ax=ax, color="#F39C12", edgecolor="white")
    ax.set_title("Genre Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Movies")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(str(PROJECT_ROOT / "data" / "genre_distribution.png"), dpi=150, bbox_inches="tight")
    print("Saved: data/genre_distribution.png")
    plt.close()

except FileNotFoundError as e:
    print(f"Data not found: {e}")
    print("Run the pipeline first: python run_pipeline.py")

# %% [markdown]
# ## 2. Graph-Based Recommendations

# %% Graph recommendations
print("\n" + "=" * 60)
print("GRAPH-BASED RECOMMENDATIONS")
print("=" * 60)

try:
    from recommender.graph_recommender import GraphRecommender

    graph_rec = GraphRecommender()
    
    test_user = 1
    print(f"\nRecommendations for User {test_user}:")
    print("-" * 50)

    # Path count
    print("\n📊 Method: Path Count Scoring")
    recs = graph_rec.path_count_recommendations(test_user, top_n=5)
    for i, r in enumerate(recs, 1):
        print(f"  {i}. {r.title:<40} Score: {r.score:.0f}")
        print(f"     💡 {r.explanation_text}")

    # PageRank
    print("\n📊 Method: Personalized PageRank")
    recs = graph_rec.pagerank_recommendations(test_user, top_n=5)
    for i, r in enumerate(recs, 1):
        print(f"  {i}. {r.title:<40} Score: {r.score:.2f}")
        print(f"     💡 {r.explanation_text}")

    # Jaccard
    print("\n📊 Method: Jaccard Similarity")
    recs = graph_rec.jaccard_recommendations(test_user, top_n=5)
    for i, r in enumerate(recs, 1):
        print(f"  {i}. {r.title:<40} Score: {r.score:.4f}")
        print(f"     💡 {r.explanation_text}")

    # Composite
    print("\n📊 Method: Composite (All Methods Merged)")
    recs = graph_rec.recommend(test_user, top_n=10)
    for i, r in enumerate(recs, 1):
        print(f"  {i}. {r.title:<40} Score: {r.score:.4f}  [{r.method}]")

    graph_rec.close()

except Exception as e:
    print(f"Graph recommender error (Neo4j may not be running): {e}")

# %% [markdown]
# ## 3. Collaborative Filtering Baseline

# %% CF recommendations
print("\n" + "=" * 60)
print("COLLABORATIVE FILTERING BASELINE")
print("=" * 60)

try:
    from recommender.collaborative_filtering import CollaborativeFilteringRecommender

    cf = CollaborativeFilteringRecommender()
    cf.fit()

    test_user = 1
    print(f"\nALS Recommendations for User {test_user}:")
    print("-" * 50)

    recs = cf.recommend(test_user, top_n=10)
    for i, r in enumerate(recs, 1):
        print(f"  {i}. {r.title:<40} Score: {r.score:.4f}")

except Exception as e:
    print(f"CF error: {e}")

# %% [markdown]
# ## 4. Comparison: Graph vs. CF

# %% Comparison
print("\n" + "=" * 60)
print("METHOD COMPARISON")
print("=" * 60)

try:
    import time

    graph_rec = GraphRecommender()
    cf = CollaborativeFilteringRecommender()
    cf.fit()

    sample_users = list(range(1, 21))  # first 20 users

    # Measure graph recommendation time
    graph_times = []
    for uid in sample_users:
        t0 = time.perf_counter()
        graph_rec.recommend(uid, top_n=10)
        graph_times.append((time.perf_counter() - t0) * 1000)

    # Measure CF recommendation time
    cf_times = []
    for uid in sample_users:
        t0 = time.perf_counter()
        cf.recommend(uid, top_n=10)
        cf_times.append((time.perf_counter() - t0) * 1000)

    print(f"\n{'Metric':<25} {'Graph-Based':>15} {'Collab. Filter':>15}")
    print("-" * 55)
    print(f"{'Avg Latency (ms)':<25} {np.mean(graph_times):>15.2f} {np.mean(cf_times):>15.2f}")
    print(f"{'Median Latency (ms)':<25} {np.median(graph_times):>15.2f} {np.median(cf_times):>15.2f}")
    print(f"{'P95 Latency (ms)':<25} {np.percentile(graph_times, 95):>15.2f} {np.percentile(cf_times, 95):>15.2f}")

    # Overlap analysis
    overlap_counts = []
    for uid in sample_users:
        g_recs = {r.item_id for r in graph_rec.recommend(uid, top_n=10)}
        c_recs = {r.item_id for r in cf.recommend(uid, top_n=10)}
        if g_recs and c_recs:
            overlap_counts.append(len(g_recs & c_recs))

    if overlap_counts:
        print(f"\n{'Avg Overlap (10 recs)':<25} {np.mean(overlap_counts):>15.1f}")
        print(f"{'Min Overlap':<25} {min(overlap_counts):>15}")
        print(f"{'Max Overlap':<25} {max(overlap_counts):>15}")

    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([graph_times, cf_times], labels=["Graph-Based", "Collaborative Filtering"])
    ax.set_title("Recommendation Latency Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Latency (ms)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PROJECT_ROOT / "data" / "latency_comparison.png"), dpi=150, bbox_inches="tight")
    print("\nSaved: data/latency_comparison.png")
    plt.close()

    graph_rec.close()

except Exception as e:
    print(f"Comparison error: {e}")

# %% [markdown]
# ## 5. Explainability Demo

# %% Explainability
print("\n" + "=" * 60)
print("EXPLAINABILITY DEMO")
print("=" * 60)

try:
    from recommender.explainability import ExplainabilityEngine

    engine = ExplainabilityEngine()

    # Get a recommended item for user 1
    graph_rec = GraphRecommender()
    recs = graph_rec.recommend(1, top_n=3)
    graph_rec.close()

    if recs:
        target_item = recs[0].item_id
        print(f"\nExplanation paths: User 1 → Item {target_item} ({recs[0].title})")
        print("-" * 60)

        paths = engine.explain(1, target_item, max_paths=5)
        for i, p in enumerate(paths, 1):
            print(f"\n  Path {i} ({p.path_type}):")
            print(f"    Nodes: {' → '.join(p.nodes)}")
            print(f"    Rels:  {' → '.join(p.relationships)}")
            print(f"    📝 {p.description}")
            print(f"    Strength: {p.strength:.2f}")

    engine.close()

except Exception as e:
    print(f"Explainability error: {e}")

print("\n" + "=" * 60)
print("EXPERIMENTS COMPLETE")
print("=" * 60)
