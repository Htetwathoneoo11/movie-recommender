from html import escape

import pandas as pd
import streamlit as st

from model.cf import build_cf_model
from model.content import build_content_model
from model.hybrid import hybrid_recommend
from model.posters import fetch_poster_url, get_tmdb_api_key, load_movie_links
from model.trending import get_popular_this_week
from model.utils import load_data


st.set_page_config(
    page_title="Weekly Movie Recommender",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }

    .hero {
        background: linear-gradient(135deg, #101820 0%, #263d42 48%, #c7502f 100%);
        border-radius: 8px;
        padding: 30px 34px;
        color: white;
        margin-bottom: 22px;
    }

    .hero h1 {
        font-size: 2.35rem;
        line-height: 1.15;
        margin: 0 0 8px 0;
        letter-spacing: 0;
    }

    .hero p {
        font-size: 1rem;
        margin: 0;
        color: #f4e7df;
        max-width: 760px;
    }

    .stat-row {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 20px;
    }

    .stat-box {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 14px 16px;
        background: #ffffff;
    }

    .stat-label {
        color: #64748b;
        font-size: 0.82rem;
        margin-bottom: 4px;
    }

    .stat-value {
        color: #0f172a;
        font-size: 1.3rem;
        font-weight: 700;
    }

    .result-card {
        display: grid;
        grid-template-columns: 92px minmax(0, 1fr);
        gap: 14px;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #c7502f;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 10px;
        background: #ffffff;
    }

    .poster-img {
        width: 92px;
        height: 138px;
        object-fit: cover;
        border-radius: 6px;
        background: #e2e8f0;
    }

    .poster-placeholder {
        width: 92px;
        height: 138px;
        border-radius: 6px;
        background: #e2e8f0;
        color: #64748b;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 8px;
    }

    .result-rank {
        color: #c7502f;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .result-title {
        color: #0f172a;
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .result-meta {
        color: #475569;
        font-size: 0.9rem;
    }

    .reason-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 8px;
    }

    .reason-chip {
        display: inline-block;
        border: 1px solid #d7c2b8;
        border-radius: 999px;
        padding: 3px 9px;
        color: #7c2d12;
        background: #fff7ed;
        font-size: 0.78rem;
        font-weight: 600;
    }

    @media (max-width: 760px) {
        .hero {
            padding: 24px 22px;
        }

        .hero h1 {
            font-size: 1.8rem;
        }

        .stat-row {
            grid-template-columns: 1fr;
        }

        .result-card {
            grid-template-columns: 72px minmax(0, 1fr);
        }

        .poster-img,
        .poster-placeholder {
            width: 72px;
            height: 108px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading MovieLens data...")
def get_data():
    return load_data()


@st.cache_data(show_spinner="Building recommendation models...")
def load_models(df, movies):
    tfidf_matrix = build_content_model(movies)
    user_movie_matrix, latent_matrix, cf_metrics = build_cf_model(df)
    return tfidf_matrix, user_movie_matrix, latent_matrix, cf_metrics


@st.cache_data(show_spinner=False)
def get_poster_url(movie_id, tmdb_id, api_key):
    return fetch_poster_url(tmdb_id, api_key)


def show_poster_debug(movie_id, tmdb_id, poster_url):
    if not st.session_state.get("poster_debug_shown"):
        st.session_state["poster_debug_shown"] = True
        st.caption(
            f"Poster debug: api_key={'yes' if tmdb_api_key else 'no'}, "
            f"tmdb_id={tmdb_id if tmdb_id else 'missing'}, "
            f"poster_url={'yes' if poster_url else 'no'}"
        )


df, movies = get_data()
tfidf_matrix, user_movie_matrix, latent_matrix, cf_metrics = load_models(df, movies)

movie_lookup = movies.set_index("movieId")[["title", "genres"]].to_dict("index")
movie_links = load_movie_links()
tmdb_api_key = get_tmdb_api_key(st.secrets)
available_user_ids = sorted(user_movie_matrix.index.tolist())
default_user_id = int(available_user_ids[0]) if available_user_ids else 1
all_genres = sorted(
    genre
    for genre in set("|".join(movies["genres"].dropna()).split("|"))
    if genre and genre != "(no genres listed)"
)

st.markdown(
    """
    <div class="hero">
        <h1>PickFlick<br>Weekly Movie Recommender</h1>
        <p>Personalised recommendations using genre similarity, collaborative filtering, and weekly rating trends from MovieLens.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="stat-row">
        <div class="stat-box">
            <div class="stat-label">Movies</div>
            <div class="stat-value">{len(movies):,}</div>
        </div>
        <div class="stat-box">
            <div class="stat-label">Sampled Ratings</div>
            <div class="stat-value">{len(df):,}</div>
        </div>
        <div class="stat-box">
            <div class="stat-label">Active Users</div>
            <div class="stat-value">{len(available_user_ids):,}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("Recommendation Settings")
user_query = st.sidebar.text_input("Search sampled User ID", value=str(default_user_id))
matching_user_ids = [
    user
    for user in available_user_ids
    if str(user).startswith(user_query.strip())
][:50]

if not matching_user_ids:
    st.sidebar.warning("No sampled user matched your search. Showing the default user.")
    matching_user_ids = [default_user_id]

user_id = st.sidebar.selectbox("Choose sampled User ID", matching_user_ids)
movie_query = st.sidebar.text_input("Search movie you like", value="Toy Story")
matched_movies = movies[
    movies["title"].str.contains(movie_query, case=False, na=False, regex=False)
].head(25)

if matched_movies.empty:
    st.sidebar.warning("No movie matched your search. Showing the first available movie.")
    movie_options = movies["title"].head(1).tolist()
else:
    movie_options = matched_movies["title"].tolist()

movie_title = st.sidebar.selectbox("Choose from search results", movie_options)
top_n = st.sidebar.slider("Number of recommendations", 5, 30, 10)
genre_filter = st.sidebar.selectbox(
    "Genre filter",
    ["All"] + all_genres,
)

st.sidebar.header("Hybrid Weights")
content_weight = st.sidebar.slider("Content", 0, 100, 40)
cf_weight = st.sidebar.slider("Collaborative", 0, 100, 40)
trending_weight = st.sidebar.slider("Trending", 0, 100, 20)
weight_total = content_weight + cf_weight + trending_weight

if weight_total == 0:
    st.sidebar.warning("At least one model weight must be above 0. Using default weights.")
    weights = {"content": 0.4, "collaborative": 0.4, "trending": 0.2}
else:
    weights = {
        "content": content_weight / weight_total,
        "collaborative": cf_weight / weight_total,
        "trending": trending_weight / weight_total,
    }

st.sidebar.header("Model Evaluation")
if cf_metrics["rmse"] is not None and cf_metrics["mae"] is not None:
    st.sidebar.metric("CF RMSE", round(cf_metrics["rmse"], 3))
    st.sidebar.metric("CF MAE", round(cf_metrics["mae"], 3))
else:
    st.sidebar.write("Not enough ratings to evaluate the CF model.")

selected_movie = movies[movies["title"] == movie_title].iloc[0]

left_col, right_col = st.columns([1.1, 1])
with left_col:
    st.subheader("Selected Profile")
    st.write(f"User **{int(user_id)}**")
    st.write(f"Liked movie: **{selected_movie['title']}**")
    st.caption(f"Genres: {selected_movie['genres']}")

with right_col:
    st.subheader("Model Blend")
    st.write(f"Content: **{weights['content']:.0%}**")
    st.progress(weights["content"])
    st.write(f"Collaborative: **{weights['collaborative']:.0%}**")
    st.progress(weights["collaborative"])
    st.write(f"Trending: **{weights['trending']:.0%}**")
    st.progress(weights["trending"])

popular_col, action_col = st.columns([1, 1])

with popular_col:
    st.subheader("Popular This Week")
    popular_movies = get_popular_this_week(df, top_n=8)

    if popular_movies:
        poster_cols = st.columns(4)

    for index, (movie_id, score) in enumerate(popular_movies):
        movie = movie_lookup.get(movie_id, {"title": "Unknown", "genres": ""})
        tmdb_id = movie_links.get(movie_id)
        poster_url = get_poster_url(movie_id, tmdb_id, tmdb_api_key)

        with poster_cols[index % 4]:
            if poster_url:
                st.image(poster_url, use_container_width=True)
            show_poster_debug(movie_id, tmdb_id, poster_url)
            st.caption(f"{index + 1}. {movie['title']}")
            st.caption(f"Score {score:.3f}")

    if not popular_movies:
        st.info("No weekly popularity data is available.")

with action_col:
    st.subheader("Ready")
    st.write("Use the sidebar settings, then generate personalised recommendations.")

if st.button("Recommend for this week", type="primary", use_container_width=True):
    with st.spinner("Finding your recommendations..."):
        results = hybrid_recommend(
            int(user_id),
            movie_title,
            movies,
            df,
            tfidf_matrix,
            user_movie_matrix,
            latent_matrix,
            top_n=top_n,
            weights=weights,
            genre_filter=genre_filter,
        )

    st.subheader("Recommended Movies")

    rows = []
    if not results:
        st.info("No recommendations matched the current filters. Try using All genres.")

    for rank, result in enumerate(results, start=1):
        movie_id = result["movieId"]
        score = result["score"]
        movie = movie_lookup.get(movie_id, {"title": "Unknown", "genres": ""})
        title = escape(str(movie["title"]))
        genres = escape(str(movie["genres"]))
        reasons = [escape(reason) for reason in result["reasons"]]
        reason_html = "".join(f'<span class="reason-chip">{reason}</span>' for reason in reasons)
        tmdb_id = movie_links.get(movie_id)
        poster_url = get_poster_url(movie_id, tmdb_id, tmdb_api_key)

        if poster_url:
            poster_html = f'<img class="poster-img" src="{escape(poster_url)}" alt="{title} poster">'
        else:
            poster_html = '<div class="poster-placeholder">No poster</div>'

        rows.append(
            {
                "Rank": rank,
                "Title": movie["title"],
                "Genres": movie["genres"],
                "Score": round(score, 3),
                "Why": ", ".join(result["reasons"]),
            }
        )

        st.markdown(
            f"""
            <div class="result-card">
                <div>{poster_html}</div>
                <div>
                    <div class="result-rank">#{rank}</div>
                    <div class="result-title">{title}</div>
                    <div class="result-meta">{genres} | score {score:.3f}</div>
                    <div class="reason-row">{reason_html}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
