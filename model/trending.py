def get_trending_scores(df):
    latest_date = df['date'].max()
    latest_year = latest_date.isocalendar().year
    latest_week = latest_date.isocalendar().week

    dates = df['date'].dt.isocalendar()
    weekly = df[(dates.year == latest_year) & (dates.week == latest_week)]

    if weekly.empty:
        return {}

    c = weekly['rating'].mean()
    movie_stats = weekly.groupby('movieId')['rating'].agg(['mean', 'count'])
    m = movie_stats['count'].quantile(0.75)

    if m == 0:
        return movie_stats['mean'].to_dict()

    weighted_scores = (
        (movie_stats['count'] / (movie_stats['count'] + m) * movie_stats['mean'])
        + (m / (movie_stats['count'] + m) * c)
    )

    return weighted_scores.to_dict()

def get_popular_this_week(df, top_n=10):
    trending_scores = get_trending_scores(df)

    if not trending_scores:
        return []

    return sorted(trending_scores.items(), key=lambda item: item[1], reverse=True)[:top_n]
