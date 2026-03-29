"""
collaborative_filtering.py
===========================
Baseline collaborative filtering recommender using Alternating Least Squares
(ALS) matrix factorisation via the ``implicit`` library.

This serves as a traditional baseline to compare against the graph-based
recommender.

Usage:
    from recommender.collaborative_filtering import CollaborativeFilteringRecommender
    cf = CollaborativeFilteringRecommender()
    cf.fit()
    recs = cf.recommend(user_id=1)
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DATA_DIR, DEFAULT_TOP_N

logger = logging.getLogger(__name__)


@dataclass
class CFRecommendation:
    """Single collaborative-filtering recommendation."""
    item_id: int
    title: str
    score: float
    method: str = "als_collaborative_filtering"
    explanation_text: str = ""


class CollaborativeFilteringRecommender:
    """
    ALS-based collaborative filtering recommender.

    Workflow:
        1. Load ratings CSV
        2. Build sparse user–item interaction matrix
        3. Fit ALS model
        4. Generate top-N recommendations for any user
    """

    def __init__(self, data_dir: Path = PROCESSED_DATA_DIR, factors: int = 64, iterations: int = 15):
        self.data_dir = data_dir
        self.factors = factors
        self.iterations = iterations
        self.model = None
        self.user_item_matrix = None
        self.user_idx: dict[int, int] = {}
        self.item_idx: dict[int, int] = {}
        self.idx_to_item: dict[int, int] = {}
        self.item_titles: dict[int, str] = {}

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def _load_data(self):
        """Load ratings and item metadata."""
        ratings_df = pd.read_csv(self.data_dir / "ratings.csv")
        items_df = pd.read_csv(self.data_dir / "items.csv")

        # Build lookup tables
        user_ids = sorted(ratings_df["userId"].unique())
        item_ids = sorted(ratings_df["itemId"].unique())
        self.user_idx = {uid: i for i, uid in enumerate(user_ids)}
        self.item_idx = {iid: i for i, iid in enumerate(item_ids)}
        self.idx_to_item = {i: iid for iid, i in self.item_idx.items()}

        # Item title lookup
        self.item_titles = dict(zip(items_df["itemId"], items_df["title"].fillna("")))

        # Build sparse matrix (users × items), using ratings as confidence weights
        rows = ratings_df["userId"].map(self.user_idx).values
        cols = ratings_df["itemId"].map(self.item_idx).values
        vals = ratings_df["rating"].values.astype(np.float32)

        self.user_item_matrix = csr_matrix(
            (vals, (rows, cols)),
            shape=(len(user_ids), len(item_ids)),
        )
        logger.info(
            "User–item matrix: %d users × %d items, %d interactions.",
            len(user_ids), len(item_ids), len(ratings_df),
        )

    # ------------------------------------------------------------------
    # Model fitting
    # ------------------------------------------------------------------
    def fit(self):
        """Load data and train the ALS model."""
        self._load_data()

        try:
            from implicit.als import AlternatingLeastSquares
        except ImportError:
            logger.warning("'implicit' library not installed — using sklearn NMF fallback.")
            self._fit_nmf_fallback()
            return

        self.model = AlternatingLeastSquares(
            factors=self.factors,
            iterations=self.iterations,
            regularization=0.1,
            random_state=42,
        )

        start = time.perf_counter()
        # implicit expects item–user orientation
        self.model.fit(self.user_item_matrix.T.tocsr())
        elapsed = time.perf_counter() - start
        logger.info("ALS model trained in %.2f seconds.", elapsed)

    def _fit_nmf_fallback(self):
        """Fallback using sklearn NMF when implicit is not available."""
        from sklearn.decomposition import NMF

        dense = self.user_item_matrix.toarray()
        n_samples, n_features = dense.shape
        n_components = min(self.factors, n_samples, n_features)
        # Use 'random' init when matrix is very small to avoid SVD constraints
        init_method = "nndsvda" if n_components <= min(n_samples, n_features) else "random"
        nmf = NMF(n_components=n_components, init=init_method, max_iter=200, random_state=42)
        start = time.perf_counter()
        self._W = nmf.fit_transform(dense)
        self._H = nmf.components_
        elapsed = time.perf_counter() - start
        logger.info("NMF fallback trained in %.2f seconds.", elapsed)
        self.model = "nmf_fallback"

    # ------------------------------------------------------------------
    # Recommendation
    # ------------------------------------------------------------------
    def recommend(self, user_id: int, top_n: int = DEFAULT_TOP_N) -> list[CFRecommendation]:
        """
        Generate top-N recommendations for a user.

        Returns
        -------
        list[CFRecommendation]
        """
        if user_id not in self.user_idx:
            logger.warning("User %d not found in training data.", user_id)
            return []

        uidx = self.user_idx[user_id]

        if self.model == "nmf_fallback":
            return self._recommend_nmf(uidx, user_id, top_n)

        # Use implicit's built-in recommend
        ids, scores = self.model.recommend(
            uidx,
            self.user_item_matrix[uidx],
            N=top_n,
            filter_already_liked_items=True,
        )

        recs = []
        for item_idx, score in zip(ids, scores):
            iid = self.idx_to_item[item_idx]
            recs.append(
                CFRecommendation(
                    item_id=iid,
                    title=self.item_titles.get(iid, ""),
                    score=float(score),
                    explanation_text=(
                        f"Recommended by collaborative filtering (ALS). "
                        f"Latent-factor score: {score:.4f}"
                    ),
                )
            )
        return recs

    def _recommend_nmf(self, uidx: int, user_id: int, top_n: int) -> list[CFRecommendation]:
        """NMF fallback recommend."""
        scores = np.array(self._W[uidx] @ self._H, dtype=np.float64)  # writable copy
        # Mask already-rated items with -inf so they never appear
        rated = self.user_item_matrix[uidx].toarray().flatten()
        scores[rated > 0] = -np.inf

        top_indices = np.argsort(scores)[::-1][:top_n]
        recs = []
        for idx in top_indices:
            if np.isinf(scores[idx]):
                continue  # skip masked items
            iid = self.idx_to_item[idx]
            recs.append(
                CFRecommendation(
                    item_id=iid,
                    title=self.item_titles.get(iid, ""),
                    score=float(scores[idx]),
                    explanation_text=(
                        f"Recommended by collaborative filtering (NMF fallback). "
                        f"Predicted score: {scores[idx]:.4f}"
                    ),
                )
            )
        return recs

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------
    def evaluate_precision_at_k(self, test_ratings: pd.DataFrame, k: int = 10) -> float:
        """
        Compute Precision@K on a held-out test set.
        test_ratings must have columns: userId, itemId, rating.
        """
        hits = 0
        total = 0
        for uid in test_ratings["userId"].unique():
            if uid not in self.user_idx:
                continue
            recs = self.recommend(uid, top_n=k)
            rec_items = {r.item_id for r in recs}
            relevant = set(
                test_ratings[(test_ratings["userId"] == uid) & (test_ratings["rating"] >= 4)]["itemId"]
            )
            hits += len(rec_items & relevant)
            total += k
        return hits / total if total > 0 else 0.0
