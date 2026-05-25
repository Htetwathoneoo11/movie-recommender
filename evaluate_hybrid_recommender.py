import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from model.cf import build_cf_model
from model.content import build_content_model
from model.hybrid import hybrid_recommend


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the hybrid recommender with ranking metrics.")
    parser.add_argument("--sample-size", type=int, default=80000)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-users", type=int, default=200)
    parser.add_argument("--candidate-size", type=int, default=500)
    parser.add_argument("--relevant-rating", type=float, default=4.0)
    parser.add_argument("--random-state", type=int, default=42)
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
        sampled_negatives = available_negatives.sample(negative_count, random_state=random_state)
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
        candidate_movies = pd.concat([candidate_movies, seed_movie_row]).drop_duplicates("movieId")

    candidate_movies = candidate_movies.reset_index(drop=True)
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

    metrics = []

    for user_id in candidate_users:
        result = evaluate_user(
            user_id,
            train_df,
            test_df,
            movies,
            user_movie_matrix,
            latent_matrix,
            args.top_k,
            args.relevant_rating,
            args.candidate_size,
            args.random_state + int(user_id),
        )

        if result is not None:
            metrics.append(result)

    if not metrics:
        print("No users had enough train/test ratings for evaluation.")
        return

    precision = np.mean([item["precision"] for item in metrics])
    recall = np.mean([item["recall"] for item in metrics])
    hit_rate = np.mean([item["hit"] for item in metrics])
    avg_relevant = np.mean([item["relevant_count"] for item in metrics])
    avg_candidates = np.mean([item["candidate_count"] for item in metrics])

    print("Hybrid recommender evaluation")
    print("-" * 32)
    print(f"Sample size: {args.sample_size:,}")
    print(f"Test size: {args.test_size:.0%}")
    print(f"Users evaluated: {len(metrics):,}")
    print(f"Top K: {args.top_k}")
    print(f"Candidate size: {args.candidate_size:,}")
    print(f"Relevant rating: >= {args.relevant_rating}")
    print(f"Avg relevant movies/user: {avg_relevant:.2f}")
    print(f"Avg candidate movies/user: {avg_candidates:.2f}")
    print(f"Precision@{args.top_k}: {precision:.4f}")
    print(f"Recall@{args.top_k}:    {recall:.4f}")
    print(f"Hit Rate@{args.top_k}:  {hit_rate:.4f}")


if __name__ == "__main__":
    main()
