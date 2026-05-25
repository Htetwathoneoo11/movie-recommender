import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import pandas as pd


TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w342"


def load_movie_links():
    try:
        links = pd.read_csv("ml-32m/links.csv")
    except FileNotFoundError:
        return {}

    links = links.dropna(subset=["tmdbId"])
    links["tmdbId"] = links["tmdbId"].astype(int)
    return links.set_index("movieId")["tmdbId"].to_dict()


def get_tmdb_api_key(st_secrets=None):
    if st_secrets is not None:
        try:
            api_key = st_secrets.get("TMDB_API_KEY")
            if api_key:
                return api_key
        except Exception:
            pass

    return os.getenv("TMDB_API_KEY")


def fetch_poster_url(tmdb_id, api_key):
    if not api_key or pd.isna(tmdb_id):
        return None

    url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}?api_key={api_key}"

    try:
        with urlopen(url, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, ValueError):
        return None

    poster_path = data.get("poster_path")
    if not poster_path:
        return None

    return f"{TMDB_IMAGE_BASE_URL}{poster_path}"
