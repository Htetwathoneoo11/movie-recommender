# PickFlick Weekly Movie Recommender Implementation

## Overview

PickFlick is a Streamlit movie recommendation app built on MovieLens data. The app combines three recommendation signals:

- Content-based similarity from movie genres.
- Collaborative filtering from similar user rating behavior.
- Weekly popularity trends from recent MovieLens ratings.

The final ranking is produced by a weighted hybrid recommender. Users can choose a sampled MovieLens user, select a movie they like, adjust model weights, apply an optional genre filter, and generate weekly recommendations.

## Project Structure

```text
movie-recommender/
|-- app.py
|-- data/
|   |-- movies.csv
|   `-- ratings.csv
|-- ml-32m/
|   `-- links.csv
|-- model/
|   |-- cf.py
|   |-- content.py
|   |-- hybrid.py
|   |-- ml_evaluation_utils.py
|   |-- posters.py
|   |-- trending.py
|   `-- utils.py
|-- evaluate_hybrid_recommender.py
|-- evaluate_random_forest.py
|-- evaluate_xgboost.py
`-- requirements.txt
```

## Runtime Flow

1. `app.py` configures the Streamlit page and injects custom CSS for the dashboard layout.
2. `model.utils.load_data()` loads MovieLens movies and ratings from `data/`.
3. Ratings are sampled to 80,000 rows with `random_state=42` to keep runtime manageable.
4. Ratings are merged with movie metadata and converted from Unix timestamps to dates.
5. Streamlit caches the loaded data and model artifacts with `st.cache_data`.
6. The app builds:
   - a TF-IDF genre matrix for content similarity,
   - a user-movie rating matrix for collaborative filtering,
   - a latent user matrix using truncated SVD,
   - collaborative filtering RMSE and MAE metrics.
7. The user selects a MovieLens user, liked movie, top-N count, genre filter, and hybrid weights.
8. `model.hybrid.hybrid_recommend()` calculates normalized component scores, blends them, removes already-rated movies, and returns ranked recommendations.
9. The UI renders weekly popular movies, recommendation cards, optional posters, reason chips, and a tabular result view.

## Data Preparation

Data loading is handled in `model/utils.py`.

The implementation expects:

- `data/movies.csv` with `movieId`, `title`, and `genres`.
- `data/ratings.csv` with `userId`, `movieId`, `rating`, and `timestamp`.
- Optional `ml-32m/links.csv` with `movieId` and `tmdbId` for poster lookup.

Important preprocessing steps:

- Movie titles are stripped of surrounding whitespace.
- Missing genres are replaced with empty strings.
- Ratings are sampled to 80,000 rows.
- Ratings are merged with movie metadata on `movieId`.
- Unix timestamps are converted to pandas datetime values in a `date` column.

## Recommendation Components

### Content-Based Model

Implemented in `model/content.py`.

The content model uses `TfidfVectorizer` on the `genres` column. For a selected movie, cosine similarity compares that movie's TF-IDF genre vector against every other movie.

Output:

```text
{movieId: similarity_score}
```

This signal favors movies with similar genre labels to the selected movie.

### Collaborative Filtering Model

Implemented in `model/cf.py`.

The collaborative model creates a user-movie matrix:

```text
rows = userId
columns = movieId
values = rating
missing ratings = 0
```

`TruncatedSVD` reduces the matrix into latent user features. For recommendation scoring, the selected user is compared with other users using cosine similarity in latent space. The top 20 positively similar users contribute weighted movie scores:

```text
movie_score += similar_user_rating * user_similarity
```

This signal favors movies liked by users with similar rating behavior.

### Trending Model

Implemented in `model/trending.py`.

The trending model identifies the latest ISO week available in the sampled ratings data. For movies rated during that week, it computes a Bayesian-style weighted rating:

```text
weighted_score =
    (movie_rating_count / (movie_rating_count + m) * movie_mean_rating)
    + (m / (movie_rating_count + m) * global_weekly_mean)
```

Where `m` is the 75th percentile of weekly movie rating counts. This avoids over-promoting movies with only a very small number of high ratings.

This signal favors movies that are both highly rated and active in the most recent week represented by the dataset.

## Hybrid Ranking

Implemented in `model/hybrid.py`.

The hybrid recommender collects scores from all three models:

- `content_scores`
- `cf_scores`
- `trending_scores`

Each score dictionary is normalized by dividing positive scores by the maximum positive score in that dictionary. The final score is:

```text
final_score =
    content_weight * normalized_content_score
    + collaborative_weight * normalized_cf_score
    + trending_weight * normalized_trending_score
```

The app defaults to:

```text
Content: 40%
Collaborative: 40%
Trending: 20%
```

Sidebar sliders allow users to change the blend. The app normalizes slider values so they always sum to 1.0 unless all sliders are zero, in which case the default weights are restored.

The recommender excludes:

- the currently selected movie,
- movies already rated by the selected user,
- movies outside the selected genre filter.

Each recommendation also includes up to two reason labels based on the strongest weighted signals:

- `Similar genre`
- `Liked by similar users`
- `Trending this week`

## Streamlit Interface

Implemented in `app.py`.

The interface contains:

- A hero section with the app name and purpose.
- Summary stats for movies, sampled ratings, and active users.
- Sidebar controls for user search, movie search, top-N count, genre filter, and model weights.
- Sidebar collaborative filtering metrics.
- A selected profile panel.
- A model blend panel with progress bars.
- A weekly popular movies section.
- A primary recommendation button.
- Recommendation cards with title, genres, score, poster, and reason chips.
- A dataframe view of the same results.

Search fields limit options to manageable lists:

- User search returns the first 50 sampled user IDs that start with the typed query.
- Movie search returns the first 25 titles containing the typed query.

## Poster Integration

Implemented in `model/posters.py`.

Poster support is optional. The app reads TMDB IDs from `ml-32m/links.csv`, then uses the TMDB movie API to fetch poster paths.

The API key is loaded from:

1. Streamlit secrets: `st.secrets["TMDB_API_KEY"]`
2. Environment variable: `TMDB_API_KEY`

If there is no API key, missing TMDB ID, network error, or missing poster path, the app falls back to a `No poster` placeholder.

Expected Streamlit secrets format:

```toml
TMDB_API_KEY = "your_api_key_here"
```

## Evaluation Scripts

### Hybrid Recommender Evaluation

Run:

```bash
python evaluate_hybrid_recommender.py
```

This script evaluates recommendation quality with ranking metrics:

- `Precision@K`
- `Recall@K`
- `Hit Rate@K`

It splits sampled ratings into train and test sets, chooses users with both train and test data, selects relevant test movies with rating `>= 4.0`, builds candidate sets, and checks whether the recommender retrieves relevant movies in the top K.

Useful arguments:

```bash
python evaluate_hybrid_recommender.py --sample-size 80000 --test-size 0.2 --top-k 10 --max-users 200
```

### Random Forest Rating Prediction

Run:

```bash
python evaluate_random_forest.py
```

This trains a `RandomForestRegressor` on MovieLens-derived features and reports:

- RMSE
- MAE
- R2

### XGBoost Rating Prediction

Run:

```bash
python evaluate_xgboost.py
```

This trains an `XGBRegressor` on the same feature set and reports RMSE, MAE, and R2.

## Feature Engineering for ML Evaluation

Shared utilities live in `model/ml_evaluation_utils.py`.

The rating prediction scripts use:

- `userId`
- `movieId`
- rating year
- rating month
- rating day of week
- extracted movie release year from title
- one-hot genre features

The target variable is the MovieLens `rating`.

## Setup and Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

Required Python packages:

- `streamlit`
- `pandas`
- `numpy`
- `scikit-learn`
- `xgboost`

## Key Design Decisions

- Streamlit caching is used because TF-IDF, SVD, and MovieLens loading are expensive enough to slow down repeated UI interactions.
- Ratings are sampled to 80,000 rows to balance responsiveness with enough data for recommendations.
- The hybrid model keeps the three signals separate until final scoring, making the model blend easy to inspect and adjust.
- Score normalization prevents one model's raw scale from dominating the final ranking.
- Bayesian-style trending scores reduce the effect of movies with very few ratings.
- Already-rated movies are hidden so recommendations focus on unseen titles.
- Poster fetching is treated as optional enrichment, not a dependency for recommendation quality.

## Current Limitations

- Collaborative filtering is trained on a sampled subset, so some MovieLens users and ratings are not represented.
- The CF evaluation shown in the app reconstructs known ratings from SVD rather than using a held-out validation split.
- Content similarity only uses genres, so movies with the same genre labels may receive similar content scores even if their themes differ.
- Trending is based on the latest week available in the dataset, not the current calendar week.
- Poster fetching depends on an external TMDB API key and network availability.
- The hybrid recommender is not persisted to disk; models are rebuilt when Streamlit cache is cold.

## Main Files

- `app.py`: Streamlit application and user interface.
- `model/utils.py`: MovieLens loading and preprocessing.
- `model/content.py`: TF-IDF genre model and content scores.
- `model/cf.py`: SVD collaborative filtering model and CF metrics.
- `model/trending.py`: Weekly popularity scoring.
- `model/hybrid.py`: Final weighted recommendation ranking.
- `model/posters.py`: TMDB poster lookup.
- `evaluate_hybrid_recommender.py`: Ranking-metric evaluation.
- `evaluate_random_forest.py`: Random Forest rating prediction baseline.
- `evaluate_xgboost.py`: XGBoost rating prediction baseline.
