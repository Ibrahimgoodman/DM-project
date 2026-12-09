"""Data loading, exploration, cleaning, and transaction building for the
Association Rules module ("Movie Recommendation Patterns").

Uses the MovieLens Latest Small dataset (movies.csv + ratings.csv).
"""

from __future__ import annotations

import pandas as pd


def load_data(movies_path: str, ratings_path: str) -> pd.DataFrame:
    """Load `movies.csv` and `ratings.csv` and merge them on ``movieId``.

    Parameters
    ----------
    movies_path : str
        Path to the MovieLens ``movies.csv`` file.
    ratings_path : str
        Path to the MovieLens ``ratings.csv`` file.

    Returns
    -------
    pd.DataFrame
        Merged dataframe with columns
        ``userId, movieId, rating, timestamp, title, genres``.
    """
    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    df = ratings.merge(movies, on="movieId", how="inner")
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print a quick exploratory summary of the merged dataframe.

    Prints total users, total movies, total ratings, the rating
    distribution, and the top 10 most-rated movies.

    Parameters
    ----------
    df : pd.DataFrame
        Merged dataframe produced by :func:`load_data`.
    """
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    n_users = df["userId"].nunique()
    n_movies = df["movieId"].nunique()
    n_ratings = len(df)

    print(f"Total users   : {n_users:,}")
    print(f"Total movies  : {n_movies:,}")
    print(f"Total ratings : {n_ratings:,}")

    print("\n--- Rating Distribution ---")
    print(df["rating"].describe().to_string())

    print("\n--- Rating Counts per Rating Value ---")
    print(df["rating"].value_counts().sort_index().to_string())

    print("\n--- Top 10 Most Rated Movies ---")
    top10 = (
        df.groupby("title")["rating"]
        .count()
        .sort_values(ascending=False)
        .head(10)
        .rename("num_ratings")
    )
    print(top10.to_string())
    print("=" * 60, "\n")


def clean_data(
    df: pd.DataFrame, min_rating: float = 4.0, min_movie_ratings: int = 30
) -> pd.DataFrame:
    """Clean the merged dataframe and keep only "positive" preferences.

    * Drops nulls and exact duplicate rows.
    * Keeps only ratings ``>= min_rating`` (positive preference).
    * Drops rare movies with fewer than ``min_movie_ratings`` ratings
      (keeps the basket matrix small enough for Apriori).

    Parameters
    ----------
    df : pd.DataFrame
        Merged dataframe produced by :func:`load_data`.
    min_rating : float, optional
        Minimum rating considered a positive preference (default 4.0).
    min_movie_ratings : int, optional
        Minimum number of ratings a movie needs to be kept
        (default 30; tune between 20-50 for rule count/memory).

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe restricted to positive ratings of popular movies.
    """
    cleaned = df.dropna().drop_duplicates().copy()

    cleaned = cleaned[cleaned["rating"] >= min_rating]

    movie_counts = cleaned["movieId"].value_counts()
    popular = movie_counts[movie_counts >= min_movie_ratings].index
    cleaned = cleaned[cleaned["movieId"].isin(popular)]

    cleaned = cleaned.reset_index(drop=True)
    return cleaned


def create_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot cleaned ratings into a user-by-movie boolean basket matrix.

    Rows are users, columns are movie titles, and cells are ``True`` when
    the user gave the movie a positive rating. Values are real booleans
    (not 0/1 ints) to avoid ``mlxtend`` deprecation/performance warnings.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe produced by :func:`clean_data`.

    Returns
    -------
    pd.DataFrame
        Boolean dataframe (``userId`` index, movie ``title`` columns).
    """
    basket = pd.crosstab(df["userId"], df["title"])
    basket = basket.astype(bool)
    return basket
