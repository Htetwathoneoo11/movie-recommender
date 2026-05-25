import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from model.cf import build_cf_model
from model.content import build_content_model
from model.hybrid import hybrid_recommend


MODEL_CONFIGS = {
    "Content-only": {"content": 1.0, "collaborative": 0.0, "trending": 0.0},
    "Collaborative-only": {"content": 0.0, "collaborative": 1.0, "trending": 0.0},
    "Trending-only": {"content": 0.0, "collaborative": 0.0, "trending": 1.0},

    # Default PickFlick hybrid setting
    "Hybrid 40-40-20": {"content": 0.4, "collaborative": 0.4, "trending": 0.2},

    # Extra hybrid weight tests
    "Hybrid 20-60-20": {"content": 0.2, "collaborative": 0.6, "trending": 0.2},
    "Hybrid 20-40-40": {"content": 0.2, "collaborative": 0.4, "trending": 0.4},
    "Hybrid 10-50-40": {"content": 0.1, "collaborative": 0.5, "trending": 0.4},
    "Hybrid 0-60-40": {"content": 0.0, "collaborative": 0.6, "trending": 0.4},

    # Additional tuned hybrid weight tests
    "Hybrid 5-55-40": {"content": 0.05, "collaborative": 0.55, "trending": 0.40},
    "Hybrid 10-70-20": {"content": 0.10, "collaborative": 0.70, "trending": 0.20},
    "Hybrid 15-60-25": {"content": 0.15, "collaborative": 0.60, "trending": 0.25},
    "Hybrid 20-50-30": {"content": 0.20, "collaborative": 0.50, "trending": 0.30},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate PickFlick content-only, collaborative-only, trending-only, and hybrid recommenders."
    )
    parser.add_argument("--sample-size", type=int, default=80000)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-users", type=int, default=200)
    parser.add_argument("--candidate-size", type=int, default=500)
    parser.add_argument("--relevant-rating", type=float, default=4.0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", type=str, default="evaluation_results.csv")
    return parser.parse_args()


def load_sample(sample_size, random_state):
    ratings = pd.read_csv("data/ratings.csv")
    movies = pd.read_csv("data/movies.csv")

    if sample_size and sample_size < len(ratings):
        ratings = ratings.sample(sample_size, random_state=random_state)

    movies["title"] = movies["title"].str.strip()
    movies["genres"] = movies["genres"].fillna("")

    ratings = pd.merge(ratings, movies, on="movieId", how="left")
    ratings["date"] = pd.to_datetime(ratings["timestamp"], unit="s")

    return ratings, movies


def choose_seed_movie(user_train, relevant_rating):
    liked_movies = user_train[user_train["rating"] >= relevant_rating]

    if not liked_movies.empty:
        return liked_movies.sort_values("rating", ascending=False).iloc[0]["title"]

    return user_train.sort_values("rating", ascending=False).iloc[0]["title"]


def build_candidate_movies(movies, user_train, relevant_movies, candidate_size, random_state):
    rated_movies = set(user_train["movieId"])
    available_negatives = movies[
        ~movies["movieId"].isin(rated_movies | relevant_movies)
    ]

    negative_count = max(candidate_size - len(relevant_movies), 0)
    negative_count = min(negative_count, len(available_negatives))

    if negative_count > 0:
        sampled_negatives = available_negatives.sample(
            negative_count,
            random_state=random_state,
        )
        candidate_movies = pd.concat(
            [
                movies[movies["movieId"].isin(relevant_movies)],
                sampled_negatives,
            ]
        )
    else:
        candidate_movies = movies[movies["movieId"].isin(relevant_movies)]

    return candidate_movies.drop_duplicates("movieId").reset_index(drop=True)


def evaluate_user(
    user_id,
    train_df,
    test_df,
    movies,
    user_movie_matrix,
    latent_matrix,
    top_k,
    relevant_rating,
    candidate_size,
    random_state,
    weights,
):
    user_train = train_df[train_df["userId"] == user_id]
    user_test = test_df[test_df["userId"] == user_id]
    relevant_movies = set(user_test[user_test["rating"] >= relevant_rating]["movieId"])

    if user_train.empty or not relevant_movies:
        return None

    seed_movie = choose_seed_movie(user_train, relevant_rating)
    candidate_movies = build_candidate_movies(
        movies,
        user_train,
        relevant_movies,
        candidate_size,
        random_state,
    )

    if seed_movie not in set(candidate_movies["title"]):
        seed_movie_row = movies[movies["title"] == seed_movie]
        candidate_movies = pd.concat(
            [candidate_movies, seed_movie_row]
        ).drop_duplicates("movieId")

    candidate_movies = candidate_movies.reset_index(drop=True)

    # Build the content matrix only for the candidate pool.
    candidate_tfidf_matrix = build_content_model(candidate_movies)

    recommendations = hybrid_recommend(
        user_id,
        seed_movie,
        candidate_movies,
        train_df,
        candidate_tfidf_matrix,
        user_movie_matrix,
        latent_matrix,
        top_n=top_k,
        weights=weights,
        hide_rated=True,
    )

    recommended_movies = [item["movieId"] for item in recommendations]
    hits = len(set(recommended_movies) & relevant_movies)

    return {
        "precision": hits / top_k,
        "recall": hits / len(relevant_movies),
        "hit": 1 if hits > 0 else 0,
        "relevant_count": len(relevant_movies),
        "candidate_count": len(candidate_movies),
    }


def summarize_metrics(metrics):
    if not metrics:
        return {
            "users_evaluated": 0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "hit_rate_at_k": 0.0,
            "avg_relevant_movies_per_user": 0.0,
            "avg_candidate_movies_per_user": 0.0,
        }

    return {
        "users_evaluated": len(metrics),
        "precision_at_k": float(np.mean([item["precision"] for item in metrics])),
        "recall_at_k": float(np.mean([item["recall"] for item in metrics])),
        "hit_rate_at_k": float(np.mean([item["hit"] for item in metrics])),
        "avg_relevant_movies_per_user": float(np.mean([item["relevant_count"] for item in metrics])),
        "avg_candidate_movies_per_user": float(np.mean([item["candidate_count"] for item in metrics])),
    }


def main():
    args = parse_args()

    ratings, movies = load_sample(args.sample_size, args.random_state)

    train_df, test_df = train_test_split(
        ratings,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    user_movie_matrix, latent_matrix, _ = build_cf_model(train_df)

    candidate_users = sorted(set(train_df["userId"]) & set(test_df["userId"]))
    rng = np.random.default_rng(args.random_state)
    candidate_users = list(rng.permutation(candidate_users))[: args.max_users]

    all_results = []

    print("PickFlick model comparison evaluation")
    print("-" * 40)
    print(f"Sample size: {args.sample_size:,}")
    print(f"Test size: {args.test_size:.0%}")
    print(f"Top K: {args.top_k}")
    print(f"Max users: {args.max_users}")
    print(f"Candidate size: {args.candidate_size}")
    print(f"Relevant rating: >= {args.relevant_rating}")
    print()

    for model_name, weights in MODEL_CONFIGS.items():
        metrics = []

        for user_id in candidate_users:
            result = evaluate_user(
                user_id=user_id,
                train_df=train_df,
                test_df=test_df,
                movies=movies,
                user_movie_matrix=user_movie_matrix,
                latent_matrix=latent_matrix,
                top_k=args.top_k,
                relevant_rating=args.relevant_rating,
                candidate_size=args.candidate_size,
                random_state=args.random_state + int(user_id),
                weights=weights,
            )

            if result is not None:
                metrics.append(result)

        summary = summarize_metrics(metrics)
        row = {
            "model": model_name,
            "content_weight": weights["content"],
            "collaborative_weight": weights["collaborative"],
            "trending_weight": weights["trending"],
            "top_k": args.top_k,
            **summary,
        }
        all_results.append(row)

        print(model_name)
        print(f"  Users evaluated: {summary['users_evaluated']}")
        print(f"  Precision@{args.top_k}: {summary['precision_at_k']:.4f}")
        print(f"  Recall@{args.top_k}: {summary['recall_at_k']:.4f}")
        print(f"  Hit Rate@{args.top_k}: {summary['hit_rate_at_k']:.4f}")
        print()

    output_path = Path(args.output)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "model",
            "content_weight",
            "collaborative_weight",
            "trending_weight",
            "top_k",
            "users_evaluated",
            "precision_at_k",
            "recall_at_k",
            "hit_rate_at_k",
            "avg_relevant_movies_per_user",
            "avg_candidate_movies_per_user",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"Saved results to: {output_path}")


if __name__ == "__main__":
    main()
