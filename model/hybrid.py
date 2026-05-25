def hybrid_recommend(
    user_id,
    movie_title,
    movies,
    df,
    tfidf_matrix,
    user_movie_matrix,
    latent_matrix,
    top_n=10,
    weights=None,
    genre_filter="All",
    hide_rated=True,
):

    from model.content import get_content_scores
    from model.cf import get_cf_scores
    from model.trending import get_trending_scores

    if weights is None:
        weights = {"content": 0.4, "collaborative": 0.4, "trending": 0.2}

    content_scores = get_content_scores(movie_title, movies, tfidf_matrix)
    cf_scores = get_cf_scores(user_id, user_movie_matrix, latent_matrix)
    trending_scores = get_trending_scores(df)
    content_scores = normalize_scores(content_scores)
    cf_scores = normalize_scores(cf_scores)
    trending_scores = normalize_scores(trending_scores)

    selected_movie_id = movies[movies["title"] == movie_title]["movieId"].iloc[0]
    rated_movie_ids = set()

    if hide_rated and user_id in user_movie_matrix.index:
        user_ratings = user_movie_matrix.loc[user_id]
        rated_movie_ids = set(user_ratings[user_ratings > 0].index)

    recommendations = []

    for _, movie in movies.iterrows():
        movie_id = movie["movieId"]

        if movie_id == selected_movie_id or movie_id in rated_movie_ids:
            continue

        if genre_filter != "All" and genre_filter not in movie["genres"].split("|"):
            continue

        c = content_scores.get(movie_id, 0)
        cf = cf_scores.get(movie_id, 0)
        t = trending_scores.get(movie_id, 0)

        weighted_content = weights["content"] * c
        weighted_cf = weights["collaborative"] * cf
        weighted_trending = weights["trending"] * t
        score = weighted_content + weighted_cf + weighted_trending

        signals = {
            "Similar genre": weighted_content,
            "Liked by similar users": weighted_cf,
            "Trending this week": weighted_trending,
        }
        reasons = [
            reason
            for reason, value in sorted(signals.items(), key=lambda item: item[1], reverse=True)
            if value > 0
        ][:2]

        recommendations.append(
            {
                "movieId": movie_id,
                "score": score,
                "content_score": c,
                "cf_score": cf,
                "trending_score": t,
                "reasons": reasons or ["Best available match"],
            }
        )

    recommendations = sorted(recommendations, key=lambda item: item["score"], reverse=True)

    return recommendations[:top_n]

def normalize_scores(scores):
    if not scores:
        return {}

    positive_scores = {movie_id: score for movie_id, score in scores.items() if score > 0}

    if not positive_scores:
        return {}

    max_score = max(positive_scores.values())

    if max_score == 0:
        return {}

    return {movie_id: score / max_score for movie_id, score in positive_scores.items()}
