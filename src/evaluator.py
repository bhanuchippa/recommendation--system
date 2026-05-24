"""
Evaluation Metrics — RMSE, MAE, Precision@K, Recall@K, NDCG@K
CodTech Internship Task-4: Recommendation System
"""

import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split as sk_split
from typing import List, Dict

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluation suite for recommendation system models."""

    @staticmethod
    def split(ratings_df: pd.DataFrame, test_size: float = 0.2,
              random_state: int = 42) -> tuple:
        """
        Split ratings into train and test sets.

        Args:
            ratings_df: full ratings DataFrame
            test_size: fraction for test set
            random_state: reproducibility seed
        Returns:
            (train_df, test_df)
        """
        return sk_split(ratings_df, test_size=test_size, random_state=random_state)

    @staticmethod
    def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
        """Root Mean Squared Error."""
        return float(np.sqrt(np.mean((actual - predicted) ** 2)))

    @staticmethod
    def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
        """Mean Absolute Error."""
        return float(np.mean(np.abs(actual - predicted)))

    @staticmethod
    def precision_at_k(recommended: List, relevant: set, k: int = 10) -> float:
        """
        Precision@K: fraction of top-K recommendations that are relevant.

        Args:
            recommended: ordered list of recommended item IDs
            relevant: set of actually relevant (liked) item IDs
            k: cutoff
        Returns:
            precision score in [0, 1]
        """
        top_k = recommended[:k]
        hits = sum(1 for item in top_k if item in relevant)
        return hits / k if k > 0 else 0.0

    @staticmethod
    def recall_at_k(recommended: List, relevant: set, k: int = 10) -> float:
        """
        Recall@K: fraction of relevant items found in top-K.

        Args:
            recommended: ordered list of recommended item IDs
            relevant: set of actually relevant item IDs
            k: cutoff
        Returns:
            recall score in [0, 1]
        """
        if not relevant:
            return 0.0
        top_k = recommended[:k]
        hits = sum(1 for item in top_k if item in relevant)
        return hits / len(relevant)

    @staticmethod
    def ndcg_at_k(recommended: List, relevant: set, k: int = 10) -> float:
        """
        Normalized Discounted Cumulative Gain @K.

        Args:
            recommended: ordered list of recommended item IDs
            relevant: set of relevant item IDs
            k: cutoff
        Returns:
            NDCG score in [0, 1]
        """
        def dcg(items, rel, k):
            score = 0.0
            for i, item in enumerate(items[:k], start=1):
                if item in rel:
                    score += 1.0 / np.log2(i + 1)
            return score

        actual_dcg = dcg(recommended, relevant, k)
        # Ideal: all relevant items at the top
        ideal_dcg = dcg(list(relevant)[:k], relevant, k)
        return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0

    def compare_models(self, models: Dict, test_df: pd.DataFrame,
                       k: int = 10, rating_threshold: float = 4.0) -> pd.DataFrame:
        """
        Compare multiple recommender models on the test set.

        Args:
            models: dict of {name: fitted_model_object}
            test_df: test DataFrame with [user_id, movie_id, rating]
            k: cutoff for ranking metrics
            rating_threshold: minimum rating to count as "relevant"
        Returns:
            DataFrame with model comparison results
        """
        results = []
        test_users = test_df["user_id"].unique()[:50]  # sample for speed

        for model_name, model in models.items():
            logger.info(f"Evaluating {model_name}...")
            p_list, r_list, ndcg_list = [], [], []

            for uid in test_users:
                user_test = test_df[test_df["user_id"] == uid]
                relevant = set(user_test[user_test["rating"] >= rating_threshold]["movie_id"])
                if not relevant:
                    continue
                try:
                    recs_df = model.recommend(user_id=uid, n=k)
                    recs = recs_df["movie_id"].tolist()
                    p_list.append(self.precision_at_k(recs, relevant, k))
                    r_list.append(self.recall_at_k(recs, relevant, k))
                    ndcg_list.append(self.ndcg_at_k(recs, relevant, k))
                except Exception:
                    continue

            results.append({
                "Model": model_name,
                f"Precision@{k}": round(np.mean(p_list), 4) if p_list else 0,
                f"Recall@{k}": round(np.mean(r_list), 4) if r_list else 0,
                f"NDCG@{k}": round(np.mean(ndcg_list), 4) if ndcg_list else 0,
            })

        return pd.DataFrame(results)
