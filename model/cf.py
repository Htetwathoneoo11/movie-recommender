import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

def build_cf_model(df):
    user_movie_matrix = df.pivot_table(index='userId', columns='movieId', values='rating').fillna(0)

    n_features = user_movie_matrix.shape[1]
    n_components = min(20, n_features - 1)
    
    svd = TruncatedSVD(n_components=n_components)
    latent_matrix = svd.fit_transform(user_movie_matrix)
    metrics = evaluate_cf_model(user_movie_matrix, latent_matrix, svd)
    
    return user_movie_matrix, latent_matrix, metrics

def evaluate_cf_model(user_movie_matrix, latent_matrix, svd):
    actual = user_movie_matrix.values
    rated_mask = actual > 0

    if not rated_mask.any():
        return {'rmse': None, 'mae': None}

    user_indices, movie_indices = np.where(rated_mask)
    predicted = np.sum(latent_matrix[user_indices] * svd.components_[:, movie_indices].T, axis=1)
    errors = actual[rated_mask] - predicted
    rmse = np.sqrt(np.mean(errors ** 2))
    mae = np.mean(np.abs(errors))

    return {'rmse': rmse, 'mae': mae}

def get_cf_scores(user_id, user_movie_matrix, latent_matrix):
    if user_id not in user_movie_matrix.index:
        return{}
    
    user_index = user_movie_matrix.index.get_loc(user_id)

    sim_scores = cosine_similarity(latent_matrix[user_index].reshape(1, -1), latent_matrix).flatten()

    similar_users = [
        idx
        for idx in sim_scores.argsort()[::-1]
        if idx != user_index and sim_scores[idx] > 0
    ][:20]

    movie_scores = {}

    for sim_user_idx in similar_users:
        sim_user_id = user_movie_matrix.index[sim_user_idx]
        user_ratings = user_movie_matrix.loc[sim_user_id]

        for movie_id, rating in user_ratings.items():
            if rating > 0 :
                movie_scores[movie_id] = movie_scores.get(movie_id, 0) + rating * sim_scores[sim_user_idx]

    return movie_scores
