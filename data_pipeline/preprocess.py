"""
preprocess.py
=============
Reads raw MovieLens 100K files, cleans them, computes user-similarity edges,
and writes tidy CSVs to ``data/processed/``.

Outputs
-------
- users.csv          — userId, age, gender, occupation, zip_code
- items.csv          — itemId, title, release_date, genres (pipe-separated)
- ratings.csv        — userId, itemId, rating, timestamp
- user_similarity.csv — user_a, user_b, similarity (cosine on rating vectors)

Usage:
    python -m data_pipeline.preprocess
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

# ---------------------------------------------------------------------------
# MovieLens 100K column specs
# ---------------------------------------------------------------------------
GENRE_NAMES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def _load_ratings(raw_dir: Path) -> pd.DataFrame:
    """Load u.data — tab-separated: user_id, item_id, rating, timestamp."""
    df = pd.read_csv(
        raw_dir / "u.data",
        sep="\t",
        names=["userId", "itemId", "rating", "timestamp"],
        engine="python",
    )
    logger.info("Loaded %d ratings.", len(df))
    return df


def _load_users(raw_dir: Path) -> pd.DataFrame:
    """Load u.user — pipe-separated: user_id, age, gender, occupation, zip."""
    df = pd.read_csv(
        raw_dir / "u.user",
        sep="|",
        names=["userId", "age", "gender", "occupation", "zip_code"],
        engine="python",
        encoding="latin-1",
    )
    logger.info("Loaded %d users.", len(df))
    return df


def _load_items(raw_dir: Path) -> pd.DataFrame:
    """Load u.item — pipe-separated: item fields + 19 binary genre columns."""
    cols = [
        "itemId", "title", "release_date", "video_release_date", "imdb_url",
    ] + GENRE_NAMES

    df = pd.read_csv(
        raw_dir / "u.item",
        sep="|",
        names=cols,
        engine="python",
        encoding="latin-1",
    )

    # Collapse genre binary columns into a single pipe-separated string
    def _genres_str(row):
        return "|".join(g for g in GENRE_NAMES if row[g] == 1)

    df["genres"] = df.apply(_genres_str, axis=1)
    df = df[["itemId", "title", "release_date", "genres"]]
    logger.info("Loaded %d items.", len(df))
    return df


def compute_user_similarity(
    ratings_df: pd.DataFrame,
    top_k: int = 20,
    min_similarity: float = 0.3,
) -> pd.DataFrame:
    """
    Compute pairwise cosine similarity between users based on their
    rating vectors, and keep the top-k most similar pairs per user.

    Parameters
    ----------
    ratings_df : pd.DataFrame
        Must contain userId, itemId, rating columns.
    top_k : int
        Keep at most this many similar users per user.
    min_similarity : float
        Minimum cosine similarity to retain an edge.

    Returns
    -------
    pd.DataFrame
        Columns: user_a, user_b, similarity
    """
    logger.info("Computing user–user cosine similarity (top %d, min %.2f) …", top_k, min_similarity)

    # Build sparse user × item matrix
    user_ids = ratings_df["userId"].unique()
    item_ids = ratings_df["itemId"].unique()
    user_idx = {uid: i for i, uid in enumerate(sorted(user_ids))}
    item_idx = {iid: i for i, iid in enumerate(sorted(item_ids))}

    rows = ratings_df["userId"].map(user_idx).values
    cols = ratings_df["itemId"].map(item_idx).values
    vals = ratings_df["rating"].values.astype(np.float32)

    mat = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(item_ids)))
    sim_matrix = cosine_similarity(mat)

    # Zero out diagonal (self-similarity)
    np.fill_diagonal(sim_matrix, 0.0)

    # For each user, keep top-k similar users above threshold
    idx_to_user = {i: uid for uid, i in user_idx.items()}
    edges = []

    for i in range(sim_matrix.shape[0]):
        row = sim_matrix[i]
        top_indices = np.argsort(row)[-top_k:][::-1]
        for j in top_indices:
            score = float(row[j])
            if score >= min_similarity:
                edges.append((idx_to_user[i], idx_to_user[j], round(score, 4)))

    df = pd.DataFrame(edges, columns=["user_a", "user_b", "similarity"])
    # Deduplicate symmetric pairs — keep (min, max) form
    df["pair"] = df.apply(lambda r: (min(r.user_a, r.user_b), max(r.user_a, r.user_b)), axis=1)
    df = df.drop_duplicates(subset="pair").drop(columns="pair").reset_index(drop=True)
    logger.info("Generated %d user-similarity edges.", len(df))
    return df


def preprocess(raw_dir: Path | None = None, out_dir: Path | None = None) -> dict[str, Path]:
    """
    Full preprocessing pipeline.  Returns dict mapping name → output path.
    """
    raw_dir = raw_dir or RAW_DATA_DIR / "ml-100k"
    out_dir = out_dir or PROCESSED_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    ratings = _load_ratings(raw_dir)
    users = _load_users(raw_dir)
    items = _load_items(raw_dir)
    user_sim = compute_user_similarity(ratings)

    outputs = {}
    for name, df in [
        ("users", users),
        ("items", items),
        ("ratings", ratings),
        ("user_similarity", user_sim),
    ]:
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        outputs[name] = path
        logger.info("Wrote %s (%d rows)", path, len(df))

    return outputs


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    preprocess()
