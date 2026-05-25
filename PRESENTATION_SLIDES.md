# PickFlick: Weekly Movie Recommender

## Slide 1: Title

**PickFlick**  
**Weekly Movie Recommender**

Movie recommendation system using MovieLens ratings, genre similarity, collaborative filtering, and weekly trend signals.

Presenter: [Your Name]  
Course: Data Science and Data Mining

Speaker notes:  
Introduce the project as a practical recommender system that helps users discover movies based on personal preference and recent popularity.

---

## Slide 2: Project Motivation

Movie platforms contain thousands of titles, making it difficult for users to decide what to watch.

This project solves that problem by recommending movies using:

- A movie the user already likes
- Ratings from similar users
- Recently popular movies
- Optional genre filtering

Speaker notes:  
Explain that recommendation systems reduce search effort and improve discovery. PickFlick combines personalization with weekly trends.

---

## Slide 3: Dataset

The project uses the MovieLens dataset.

Main files:

- `data/movies.csv`
- `data/ratings.csv`
- `ml-32m/links.csv`

Key fields:

- `movieId`
- `title`
- `genres`
- `userId`
- `rating`
- `timestamp`

Speaker notes:  
Mention that ratings are sampled to 80,000 rows for faster app performance. The timestamp is converted into a date for weekly trend calculation.

---

## Slide 4: System Architecture

PickFlick is built as a Streamlit web app.

Main components:

- `app.py`: User interface and app flow
- `model/content.py`: Content-based recommendation
- `model/cf.py`: Collaborative filtering
- `model/trending.py`: Weekly popularity scoring
- `model/hybrid.py`: Combines all recommendation signals
- `model/posters.py`: Fetches TMDB poster images

Speaker notes:  
Walk through how the app loads data, builds models, accepts user input, generates recommendations, and displays results.

---

## Slide 5: Content-Based Filtering

Content-based filtering recommends movies similar to a selected movie.

Method:

- Uses movie genres as text features
- Converts genres using TF-IDF
- Calculates cosine similarity between movies

Example:

If the user likes *Toy Story*, the system may recommend movies with similar genres such as Adventure, Animation, Children, Comedy, or Fantasy.

Speaker notes:  
Explain that this model focuses on item similarity, not user behavior. It is useful even when there is limited user rating history.

---

## Slide 6: Collaborative Filtering

Collaborative filtering recommends movies based on similar users.

Method:

- Creates a user-movie rating matrix
- Applies Truncated SVD for dimensionality reduction
- Finds users with similar latent preferences
- Scores movies liked by similar users

Speaker notes:  
Explain that this captures patterns that genres alone cannot. For example, two users may like similar movies even across different genres.

---

## Slide 7: Trending Recommendation Signal

The trending model identifies movies popular in the most recent rating week.

Method:

- Finds the latest week in the rating data
- Groups ratings by movie
- Calculates a weighted score using rating average and rating count

Why this matters:

- Avoids recommending only old personal favorites
- Adds freshness to the recommendation list
- Highlights movies currently receiving strong ratings

Speaker notes:  
Mention that the weighted score helps balance highly rated movies with enough rating volume.

---

## Slide 8: Hybrid Recommendation Model

PickFlick combines three signals:

- Content similarity
- Collaborative filtering
- Weekly trending score

Default weights:

- Content: 40%
- Collaborative: 40%
- Trending: 20%

Users can adjust the weights in the sidebar.

Speaker notes:  
Explain that the hybrid approach is stronger than relying on only one method. It balances similarity, personalization, and popularity.

---

## Slide 9: User Interface and Features

The Streamlit UI includes:

- User ID search
- Movie search
- Number of recommendations slider
- Genre filter
- Adjustable hybrid weights
- Weekly popular movies section
- Recommendation cards with reasons
- Optional poster images from TMDB

Speaker notes:  
Demonstrate how a user selects a profile, chooses a liked movie, adjusts weights, and generates recommendations.

---

## Slide 10: Evaluation and Results

Evaluation scripts include:

- Hybrid recommender ranking evaluation
- Random Forest rating prediction
- XGBoost rating prediction

Metrics used:

- Precision@K
- Recall@K
- Hit Rate@K
- RMSE
- MAE
- R2

Speaker notes:  
Explain that the hybrid recommender is evaluated as a ranking system, while Random Forest and XGBoost are evaluated as rating prediction models.

---

## Slide 11: Limitations

Current limitations:

- Content model only uses genres
- Ratings are sampled for performance
- TMDB posters require an API key
- Collaborative filtering metrics in the app are based on reconstruction, not a full held-out test
- Cold-start users still need a selected movie or sampled user ID

Speaker notes:  
Be honest about limitations. This shows understanding and gives a natural bridge to future improvements.

---

## Slide 12: Future Improvements

Possible improvements:

- Add movie tags and descriptions to improve content similarity
- Use a stronger train/test evaluation pipeline
- Normalize collaborative scores by similarity strength
- Add user login or custom rating input
- Store poster URLs locally to reduce API calls
- Deploy the app online

Speaker notes:  
Close by explaining that the current system is a working prototype, and these improvements could make it more accurate and production-ready.

---

## Suggested 10-Minute Timing

- Slide 1: 30 seconds
- Slide 2: 45 seconds
- Slide 3: 45 seconds
- Slide 4: 1 minute
- Slide 5: 1 minute
- Slide 6: 1 minute
- Slide 7: 1 minute
- Slide 8: 1 minute
- Slide 9: 1 minute
- Slide 10: 1 minute
- Slide 11: 45 seconds
- Slide 12: 45 seconds

