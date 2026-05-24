"""
Synthetic Movie Ratings Dataset Generator
CodTech Internship Task-4: Recommendation System
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

# --- Config ---
NUM_USERS = 500
NUM_MOVIES = 200
TARGET_RATINGS = 50000
DATA_DIR = os.path.dirname(os.path.abspath(__file__))

GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance", "Thriller", "Horror", "Animation"]

MOVIE_NAMES = {
    "Action": ["Iron Storm", "Steel Fist", "Blazing Thunder", "Shadow Strike", "Code Red"],
    "Comedy": ["Laugh Factory", "The Mix-Up", "Silly Season", "Funny Business", "Prank Wars"],
    "Drama": ["Broken Silence", "Last Letter", "Hidden Truth", "The Reckoning", "Fallen Grace"],
    "Sci-Fi": ["Galaxy Zero", "Neon Horizon", "Cyber Mind", "Quantum Drift", "Star Exile"],
    "Romance": ["Forever After", "Second Chance", "Heartstrings", "Sweet Lies", "Love Rain"],
    "Thriller": ["Dark Web", "The Mole", "Cold Trail", "False Flags", "Unseen"],
    "Horror": ["Night Crawl", "The Abyss", "Red Room", "Pale Light", "The Watcher"],
    "Animation": ["Pixel World", "Toon Galaxy", "Magic Brush", "Color Quest", "Dream Land"],
}


def generate_movies() -> pd.DataFrame:
    """Generate a list of movies with genres."""
    movies = []
    movie_id = 1
    per_genre = NUM_MOVIES // len(GENRES)

    for genre, names in MOVIE_NAMES.items():
        for i in range(per_genre):
            title = names[i % len(names)] + (f" {i // len(names) + 1}" if i >= len(names) else "")
            movies.append({
                "movie_id": movie_id,
                "movie_title": title,
                "genre": genre,
                "avg_popularity": round(np.random.uniform(2.5, 4.8), 2),
            })
            movie_id += 1

    return pd.DataFrame(movies)


def generate_ratings(movies_df: pd.DataFrame) -> pd.DataFrame:
    """Generate sparse user-movie ratings matrix."""
    movies_arr = movies_df["movie_id"].values
    genre_bias = {g: np.random.uniform(-0.3, 0.3) for g in GENRES}
    genre_map = dict(zip(movies_df["movie_id"], movies_df["genre"]))
    pop_map = dict(zip(movies_df["movie_id"], movies_df["avg_popularity"]))

    ratings = []
    start_date = datetime(2020, 1, 1)

    for user_id in range(1, NUM_USERS + 1):
        # Each user rates between 50 and 200 movies
        n_ratings = np.random.randint(50, 201)
        rated_movies = np.random.choice(movies_arr, size=min(n_ratings, len(movies_arr)), replace=False)
        user_bias = np.random.uniform(-0.5, 0.5)

        for movie_id in rated_movies:
            genre = genre_map[movie_id]
            base = pop_map[movie_id] + user_bias + genre_bias[genre]
            noise = np.random.normal(0, 0.5)
            raw_rating = base + noise
            rating = float(np.clip(round(raw_rating * 2) / 2, 1.0, 5.0))  # round to 0.5 steps

            timestamp = start_date + timedelta(days=random.randint(0, 1460))

            ratings.append({
                "user_id": user_id,
                "movie_id": int(movie_id),
                "rating": rating,
                "timestamp": timestamp.strftime("%Y-%m-%d"),
            })

    return pd.DataFrame(ratings)


def main():
    print("Generating movies...")
    movies_df = generate_movies()

    print(f"Generating ratings for {NUM_USERS} users and {NUM_MOVIES} movies...")
    ratings_df = generate_ratings(movies_df)

    # Merge movie info into ratings
    full_df = ratings_df.merge(movies_df[["movie_id", "movie_title", "genre"]], on="movie_id")
    full_df = full_df[["user_id", "movie_id", "movie_title", "genre", "rating", "timestamp"]]

    out_path = os.path.join(DATA_DIR, "movies.csv")
    full_df.to_csv(out_path, index=False)

    print(f"\n✅ Dataset saved to: {out_path}")
    print(f"   Total ratings : {len(full_df):,}")
    print(f"   Unique users  : {full_df['user_id'].nunique()}")
    print(f"   Unique movies : {full_df['movie_id'].nunique()}")
    print(f"   Rating range  : {full_df['rating'].min()} – {full_df['rating'].max()}")
    print(f"   Sparsity      : {1 - len(full_df) / (NUM_USERS * NUM_MOVIES):.1%}")


if __name__ == "__main__":
    main()
