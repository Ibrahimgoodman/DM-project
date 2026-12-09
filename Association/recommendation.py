"""Rule-based movie recommendations built from association rules."""

from __future__ import annotations

import pandas as pd


def recommend_movies(
    movie_title: str, rules_df: pd.DataFrame, top_n: int = 5
) -> pd.DataFrame:
    """Recommend movies that frequently appear with ``movie_title``.

    Searches ``rules_df`` for rules whose ``antecedents`` contain
    ``movie_title`` (case-insensitive partial match supported), sorts by
    ``lift`` then ``confidence``, and returns the top ``top_n`` unique
    recommended movies from the ``consequents``.

    Parameters
    ----------
    movie_title : str
        Title (or partial title) of the movie to base recommendations on.
    rules_df : pd.DataFrame
        Rules dataframe produced by
        :func:`association_rules.generate_rules`.
    top_n : int, optional
        Maximum number of unique movies to recommend (default 5).

    Returns
    -------
    pd.DataFrame
        Columns ``recommended_movie, support, confidence, lift`` sorted by
        lift then confidence. Empty dataframe if no rules match.
    """
    empty = pd.DataFrame(
        columns=["recommended_movie", "support", "confidence", "lift"]
    )

    if rules_df is None or rules_df.empty or not str(movie_title).strip():
        print(f"\nNo rules available -> cannot recommend for '{movie_title}'.")
        return empty

    needle = str(movie_title).strip().lower()

    def _matches(itemset) -> bool:
        """True when any movie title in the itemset contains the needle."""
        return any(needle in str(title).lower() for title in itemset)

    mask = rules_df["antecedents"].apply(_matches)
    matched = rules_df[mask]

    if matched.empty:
        print(
            f"\nNo association rules match '{movie_title}' "
            "(try a different/partial title)."
        )
        return empty

    rows = []
    seen: set[str] = set()
    for _, rule in matched.sort_values(
        ["lift", "confidence"], ascending=[False, False]
    ).iterrows():
        for movie in rule["consequents"]:
            title = str(movie)
            if title.lower() in seen:
                continue
            seen.add(title.lower())
            rows.append(
                {
                    "recommended_movie": title,
                    "support": round(float(rule["support"]), 4),
                    "confidence": round(float(rule["confidence"]), 4),
                    "lift": round(float(rule["lift"]), 4),
                }
            )
            if len(rows) >= top_n:
                break
        if len(rows) >= top_n:
            break

    return pd.DataFrame(rows, columns=empty.columns)
