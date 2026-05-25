import pandas as pd

def load_data():
    movies = pd.read_csv("data/movies.csv")
    ratings = pd.read_csv("data/ratings.csv")
    
    ratings = ratings.sample(80000, random_state=42)

    movies['title'] = movies["title"].str.strip()
    movies['genres'] = movies["genres"].fillna('')

    df = pd.merge(ratings, movies, on="movieId")

    df['date'] = pd.to_datetime(df['timestamp'], unit='s')
    return df, movies