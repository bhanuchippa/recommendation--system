"""
Collaborative Filtering — User-Based & Item-Based
CodTech Internship Task-4: Recommendation System
"""

import logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UserBasedCF:
    """
    User-Based Collaborative Filtering.

    Finds users similar to the target user and recommends
    movies those similar users liked but the target hasn't seen.
    """

    def __init__(self, n_neighbors: int = 20):
        self.n_neighbors = n_neighbors
        self.user_item_matrix: pd.DataFrame = None
        self.user_similarity: np.ndarray = None
        self.user_index: dict = {}
        self.movie_index: dict = {}

    def fit(self, ratings_df: pd.DataFrame) -> "UserBasedCF":
        """
        Build the user-item matrix and precompute similarities.

        Args:
            ratings_df: DataFrame with columns [user_id, movie_id, rating]
        Returns:
            self
        """
        logger.info("Fitting UserBasedCF...")
        self.user_item_matrix = ratings_df.pivot_table(
            index="user_id", columns="movie_id", values="rating"
        ).fillna(0)

        self.user_index = {uid: i for i, uid in enumerate(self.user_item_matrix.index)}
        self.movie_index = {mid: i for i, mid in enumerate(self.user_item_matrix.columns)}

        sparse = csr_matrix(self.user_item_matrix.values)
        self.user_similarity = cosine_similarity(sparse)
        logger.info(f"UserBasedCF fitted: {self.user_item_matrix.shape[0]} users, "
                    f"{self.user_item_matrix.shape[1]} movies")
        return self

    def get_similar_users(self, user_id: int) -> List[Tuple[int, float]]:
        """
        Return top-N most similar users for a given user.

        Args:
            user_id: target user ID
        Returns:
            List of (user_id, similarity_score) sorted by score desc
        """
        if user_id not in self.user_index:
            raise ValueError(f"User {user_id} not found in training data.")

        idx = self.user_index[user_id]
        sims = self.user_similarity[idx]
        top_indices = np.argsort(sims)[::-1][1: self.n_neighbors + 1]
        users = list(self.user_item_matrix.index)
        return [(users[i], float(sims[i])) for i in top_indices]

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Recommend top-N unseen movies for a user.

        Args:
            user_id: target user ID
            n: number of recommendations
        Returns:
            DataFrame with [movie_id, predicted_rating] sorted desc
        """
        if user_id not in self.user_index:
            raise ValueError(f"User {user_id} not found.")

        idx = self.user_index[user_id]
        sims = self.user_similarity[idx]
        top_neighbor_idx = np.argsort(sims)[::-1][1: self.n_neighbors + 1]
        neighbor_sims = sims[top_neighbor_idx]

        user_ratings = self.user_item_matrix.iloc[idx].values
        seen_mask = user_ratings > 0

        # Weighted average of neighbor ratings
        neighbor_ratings = self.user_item_matrix.values[top_neighbor_idx]  # (k, movies)
        sim_weights = neighbor_sims[:, np.newaxis]
        weighted_sum = (neighbor_ratings * sim_weights).sum(axis=0)
        sim_total = np.abs(sim_weights).sum(axis=0) + 1e-9
        predicted = weighted_sum / sim_total

        predicted[seen_mask] = -1  # exclude already-seen movies
        top_movie_idx = np.argsort(predicted)[::-1][:n]

        movies = list(self.user_item_matrix.columns)
        return pd.DataFrame({
            "movie_id": [movies[i] for i in top_movie_idx],
            "predicted_rating": [round(predicted[i], 2) for i in top_movie_idx],
        })


class ItemBasedCF:
    """
    Item-Based Collaborative Filtering.

    Recommends movies similar to what the user has already rated highly.
    """

    def __init__(self):
        self.user_item_matrix: pd.DataFrame = None
        self.item_similarity: np.ndarray = None
        self.movie_index: dict = {}

    def fit(self, ratings_df: pd.DataFrame) -> "ItemBasedCF":
        """
        Build the item-item similarity matrix.

        Args:
            ratings_df: DataFrame with columns [user_id, movie_id, rating]
        Returns:
            self
        """
        logger.info("Fitting ItemBasedCF...")
        self.user_item_matrix = ratings_df.pivot_table(
            index="user_id", columns="movie_id", values="rating"
        ).fillna(0)

        self.movie_index = {mid: i for i, mid in enumerate(self.user_item_matrix.columns)}

        sparse = csr_matrix(self.user_item_matrix.T.values)
        self.item_similarity = cosine_similarity(sparse)
        logger.info(f"ItemBasedCF fitted: {self.item_similarity.shape[0]} items")
        return self

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Recommend top-N unseen movies based on item similarity.

        Args:
            user_id: target user ID
            n: number of recommendations
        Returns:
            DataFrame with [movie_id, predicted_rating]
        """
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f"User {user_id} not found.")

        user_ratings = self.user_item_matrix.loc[user_id].values
        rated_mask = user_ratings > 0
        unseen_mask = ~rated_mask

        scores = np.zeros(len(user_ratings))
        weight_sums = np.zeros(len(user_ratings))

        for item_idx in np.where(rated_mask)[0]:
            rating = user_ratings[item_idx]
            sims = self.item_similarity[item_idx]
            scores += sims * rating
            weight_sums += np.abs(sims)

        with np.errstate(invalid="ignore", divide="ignore"):
            predicted = np.where(weight_sums > 0, scores / weight_sums, 0)

        predicted[rated_mask] = -1
        top_idx = np.argsort(predicted)[::-1][:n]
        movies = list(self.user_item_matrix.columns)

        return pd.DataFrame({
            "movie_id": [movies[i] for i in top_idx],
            "predicted_rating": [round(predicted[i], 2) for i in top_idx],
        })
