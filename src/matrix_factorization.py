"""
Matrix Factorization — SVD & NMF
CodTech Internship Task-4: Recommendation System
"""

import logging
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from typing import List

logger = logging.getLogger(__name__)

try:
    from surprise import SVD, Dataset, Reader
    from surprise.model_selection import cross_validate, GridSearchCV
    SURPRISE_AVAILABLE = True
except ImportError:
    SURPRISE_AVAILABLE = False
    logger.warning("scikit-surprise not installed. SVDRecommender unavailable.")


class SVDRecommender:
    """
    SVD-based Recommendation using scikit-surprise.

    Learns latent factors for users and items to predict ratings.
    """

    def __init__(self, n_factors: int = 50, n_epochs: int = 20, lr_all: float = 0.005,
                 reg_all: float = 0.02):
        if not SURPRISE_AVAILABLE:
            raise ImportError("Install scikit-surprise: pip install scikit-surprise")
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.model = SVD(n_factors=n_factors, n_epochs=n_epochs,
                         lr_all=lr_all, reg_all=reg_all, verbose=False)
        self.trainset = None
        self.all_movie_ids: List = []
        self.user_rated: dict = {}

    def train(self, ratings_df: pd.DataFrame) -> "SVDRecommender":
        """
        Train the SVD model.

        Args:
            ratings_df: DataFrame with [user_id, movie_id, rating]
        Returns:
            self
        """
        logger.info("Training SVDRecommender...")
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(ratings_df[["user_id", "movie_id", "rating"]], reader)
        self.trainset = data.build_full_trainset()
        self.model.fit(self.trainset)
        self.all_movie_ids = ratings_df["movie_id"].unique().tolist()
        self.user_rated = ratings_df.groupby("user_id")["movie_id"].apply(set).to_dict()
        logger.info("SVDRecommender training complete.")
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict rating for a single user-movie pair."""
        pred = self.model.predict(uid=user_id, iid=movie_id)
        return round(pred.est, 2)

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Recommend top-N unseen movies for a user.

        Args:
            user_id: target user ID
            n: number of recommendations
        Returns:
            DataFrame with [movie_id, predicted_rating]
        """
        rated = self.user_rated.get(user_id, set())
        candidates = [m for m in self.all_movie_ids if m not in rated]

        preds = [(mid, self.model.predict(uid=user_id, iid=mid).est) for mid in candidates]
        preds.sort(key=lambda x: x[1], reverse=True)

        return pd.DataFrame(preds[:n], columns=["movie_id", "predicted_rating"]).assign(
            predicted_rating=lambda df: df["predicted_rating"].round(2)
        )

    def get_latent_factors(self) -> dict:
        """Return the user and item latent factor matrices."""
        return {
            "user_factors": self.model.pu,
            "item_factors": self.model.qi,
        }


class NMFRecommender:
    """
    Non-negative Matrix Factorization Recommender.

    Factorizes the user-item matrix into two non-negative matrices.
    """

    def __init__(self, n_components: int = 20, max_iter: int = 200):
        self.n_components = n_components
        self.model = NMF(n_components=n_components, max_iter=max_iter, random_state=42)
        self.user_item_matrix: pd.DataFrame = None
        self.W: np.ndarray = None   # user factors
        self.H: np.ndarray = None   # item factors
        self.reconstructed: np.ndarray = None

    def train(self, ratings_df: pd.DataFrame) -> "NMFRecommender":
        """
        Fit NMF on the user-item matrix.

        Args:
            ratings_df: DataFrame with [user_id, movie_id, rating]
        Returns:
            self
        """
        logger.info("Training NMFRecommender...")
        self.user_item_matrix = ratings_df.pivot_table(
            index="user_id", columns="movie_id", values="rating"
        ).fillna(0)

        self.W = self.model.fit_transform(self.user_item_matrix.values)
        self.H = self.model.components_
        self.reconstructed = np.dot(self.W, self.H)
        logger.info("NMFRecommender training complete.")
        return self

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Recommend top-N unseen movies for a user.

        Args:
            user_id: target user ID
            n: number of recommendations
        Returns:
            DataFrame with [movie_id, predicted_rating]
        """
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f"User {user_id} not found.")

        row_idx = list(self.user_item_matrix.index).index(user_id)
        user_ratings = self.user_item_matrix.iloc[row_idx].values
        predicted = self.reconstructed[row_idx].copy()
        predicted[user_ratings > 0] = -1  # exclude already rated

        top_idx = np.argsort(predicted)[::-1][:n]
        movies = list(self.user_item_matrix.columns)

        return pd.DataFrame({
            "movie_id": [movies[i] for i in top_idx],
            "predicted_rating": [round(float(predicted[i]), 2) for i in top_idx],
        })
