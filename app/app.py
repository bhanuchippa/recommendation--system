"""
Flask Web App — Recommendation System Demo
CodTech Internship Task-4
"""

import os
import sys
import json
import logging
import pandas as pd

from flask import Flask, render_template, request, jsonify

# Allow imports from parent directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.collaborative_filtering import UserBasedCF, ItemBasedCF
from src.matrix_factorization import NMFRecommender

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ─── Load data & train models once at startup ───────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "movies.csv")

logger.info("Loading dataset...")
df = pd.read_csv(DATA_PATH)
movie_meta = df[["movie_id", "movie_title", "genre"]].drop_duplicates()

logger.info("Training models...")
user_cf = UserBasedCF(n_neighbors=20).fit(df)
item_cf = ItemBasedCF().fit(df)
nmf_rec = NMFRecommender(n_components=20).train(df)

MODELS = {"User-CF": user_cf, "Item-CF": item_cf, "NMF": nmf_rec}

ALL_USERS = sorted(df["user_id"].unique().tolist())
logger.info("App ready!")


# ─── Routes ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", users=ALL_USERS[:100])


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    user_id = int(data.get("user_id", ALL_USERS[0]))
    algorithm = data.get("algorithm", "User-CF")
    n = int(data.get("n", 10))

    model = MODELS.get(algorithm)
    if model is None:
        return jsonify({"error": f"Unknown algorithm: {algorithm}"}), 400

    try:
        recs_df = model.recommend(user_id=user_id, n=n)
        recs_df = recs_df.merge(movie_meta, on="movie_id", how="left")
        recs_df["predicted_rating"] = recs_df["predicted_rating"].clip(1, 5).round(2)

        # History: what this user has already rated
        history = (
            df[df["user_id"] == user_id]
            .sort_values("rating", ascending=False)
            .head(5)[["movie_title", "genre", "rating"]]
            .to_dict(orient="records")
        )

        return jsonify({
            "recommendations": recs_df.to_dict(orient="records"),
            "history": history,
            "user_id": user_id,
            "algorithm": algorithm,
        })
    except Exception as e:
        logger.exception(e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/users")
def api_users():
    return jsonify(ALL_USERS[:100])


@app.route("/api/movies")
def api_movies():
    return jsonify(movie_meta.to_dict(orient="records"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
