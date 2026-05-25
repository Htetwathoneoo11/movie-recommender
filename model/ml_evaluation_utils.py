import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def parse_args(model_name):
    parser = argparse.ArgumentParser(description=f"Evaluate {model_name} on MovieLens ratings.")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=80000,
        help="Number of ratings to sample from data/ratings.csv.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of sampled ratings used for testing.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for sampling and train/test split.",
    )
    return parser.parse_args()


def load_movielens_features(sample_size=80000, random_state=42):
    ratings = pd.read_csv("data/ratings.csv")
    movies = pd.read_csv("data/movies.csv")

    if sample_size and sample_size < len(ratings):
        ratings = ratings.sample(sample_size, random_state=random_state)

    movies["genres"] = movies["genres"].fillna("")
    movies["title"] = movies["title"].str.strip()

    data = pd.merge(ratings, movies, on="movieId", how="left")
    data["date"] = pd.to_datetime(data["timestamp"], unit="s")
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["day_of_week"] = data["date"].dt.dayofweek
    data["movie_year"] = data["title"].str.extract(r"\((\d{4})\)").astype(float)
    data["movie_year"] = data["movie_year"].fillna(data["movie_year"].median())

    genre_features = data["genres"].str.get_dummies(sep="|")
    genre_features = genre_features.drop(columns=["(no genres listed)"], errors="ignore")

    numeric_features = data[["userId", "movieId", "year", "month", "day_of_week", "movie_year"]]
    x = pd.concat([numeric_features, genre_features], axis=1)
    y = data["rating"]

    return x, y


def split_features(x, y, test_size=0.2, random_state=42):
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def evaluate_predictions(y_test, predictions):
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }


def print_metrics(model_name, metrics, sample_size, test_size):
    print(f"{model_name} evaluation")
    print("-" * 32)
    print(f"Sample size: {sample_size:,}")
    print(f"Test size: {test_size:.0%}")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(f"MAE:  {metrics['MAE']:.4f}")
    print(f"R2:   {metrics['R2']:.4f}")
