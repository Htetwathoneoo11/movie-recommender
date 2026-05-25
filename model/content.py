from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_content_model(movies):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['genres'])
    return tfidf_matrix

def get_content_scores(movie_title, movies, tfidf_matrix):
    idx = movies[movies['title'] == movie_title].index

    if len(idx) == 0:
        return{}
    
    idx = idx[0]
    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()

    scores = {}

    for i in range(len(sim_scores)):
        movie_id = movies.iloc[i]['movieId']
        scores[movie_id] = sim_scores[i]

    return scores