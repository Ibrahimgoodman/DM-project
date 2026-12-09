"""End-to-end pipeline for the Association Rules module.

Usage
-----
    python Association/run_pipeline.py

Steps: load -> explore -> clean -> transactions -> Apriori -> rules ->
evaluate -> visualize -> test recommendations.
"""

from __future__ import annotations

import os
import sys
import time

# Make the Association/ directory importable when run from anywhere.
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from association_rules import generate_frequent_itemsets, generate_rules
from evaluation import evaluate_rules
from preprocessing import create_transactions, clean_data, explore_data, load_data
from recommendation import recommend_movies
from visualizations import visualize_rules

# --- Tunable parameters (adjust if rule count is too low / memory blows up) ---
MIN_RATING = 4.0        # positive preference threshold
MIN_MOVIE_RATINGS = 30  # tune 20-50
MIN_SUPPORT = 0.05      # tune 0.03-0.08
MIN_LIFT = 1.0
TOP_N_RULES = 10

DATASET_DIR = os.path.join(MODULE_DIR, "dataset")
MOVIES_PATH = os.path.join(DATASET_DIR, "movies.csv")
RATINGS_PATH = os.path.join(DATASET_DIR, "ratings.csv")
PLOTS_DIR = os.path.join(MODULE_DIR, "plots")

TEST_MOVIES = ["Matrix", "Inception", "Toy Story"]


def run() -> None:
    """Execute the full association-rules pipeline end-to-end."""
    start = time.time()

    print("#" * 60)
    print("# MOVIE RECOMMENDATION PATTERNS - ASSOCIATION RULES PIPELINE")
    print("#" * 60)

    # 1. Load ------------------------------------------------------------
    print("\n[1/7] Loading data...")
    df_raw = load_data(MOVIES_PATH, RATINGS_PATH)
    print(f"  Merged dataframe: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} cols")

    # 2. Explore ---------------------------------------------------------
    print("\n[2/7] Exploring data...")
    explore_data(df_raw)

    # 3. Clean -----------------------------------------------------------
    print("[3/7] Cleaning data "
          f"(min_rating={MIN_RATING}, min_movie_ratings={MIN_MOVIE_RATINGS})...")
    df_clean = clean_data(
        df_raw, min_rating=MIN_RATING, min_movie_ratings=MIN_MOVIE_RATINGS
    )
    print(f"  Positive ratings kept: {len(df_clean):,} "
          f"({df_clean['userId'].nunique()} users, "
          f"{df_clean['movieId'].nunique()} movies)")

    # 4. Transactions ----------------------------------------------------
    print("\n[4/7] Creating user-movie transaction basket...")
    basket = create_transactions(df_clean)
    print(f"  Basket matrix: {basket.shape[0]} users x {basket.shape[1]} movies "
          f"({basket.values.sum():,} positive cells, dtype={basket.dtypes.iloc[0]})")

    # 5. Frequent itemsets ----------------------------------------------
    print(f"\n[5/7] Mining frequent itemsets (min_support={MIN_SUPPORT})...")
    t0 = time.time()
    frequent = generate_frequent_itemsets(basket, min_support=MIN_SUPPORT)
    print(f"  Found {len(frequent):,} frequent itemsets "
          f"in {time.time() - t0:.2f}s "
          f"(max length={frequent['length'].max() if not frequent.empty else 0})")

    # 6. Rules + evaluation ---------------------------------------------
    print(f"\n[6/7] Generating rules (metric=lift, min_threshold={MIN_LIFT})...")
    rules = generate_rules(frequent, metric="lift", min_threshold=MIN_LIFT)
    print(f"  Generated {len(rules):,} association rules.")

    if len(rules) < 20:
        print("  WARNING: fewer than 20 rules found. Consider lowering "
              "MIN_SUPPORT (e.g. 0.03) or MIN_MOVIE_RATINGS (e.g. 20).")

    evaluate_rules(rules, top_n=TOP_N_RULES)

    # 7. Visualizations --------------------------------------------------
    print("[7/7] Generating visualizations...")
    visualize_rules(df_raw, rules, frequent, output_dir=PLOTS_DIR)

    expected_plots = [
        "top_10_movies.png",
        "frequent_pairs.png",
        "support_vs_confidence.png",
        "top_rules.png",
        "recommendation_network.png",
    ]
    missing = [p for p in expected_plots if not os.path.exists(os.path.join(PLOTS_DIR, p))]
    if missing:
        print(f"  WARNING: missing plots -> {missing}")
    else:
        print(f"  All {len(expected_plots)} plots verified in {PLOTS_DIR}")

    # 8. Recommendation demo --------------------------------------------
    print("\n" + "=" * 60)
    print("RECOMMENDATION DEMO")
    print("=" * 60)
    for title in TEST_MOVIES:
        print(f"\n>>> Recommendations for: '{title}'")
        recs = recommend_movies(title, rules, top_n=5)
        if recs.empty:
            print("    (no matching rules)")
        else:
            with pd_option_context():
                print(recs.to_string(index=False))

    print("\n" + "=" * 60)
    print(f"Pipeline finished in {time.time() - start:.2f}s")
    print("=" * 60)


def pd_option_context():
    """Small helper so long titles wrap nicely in the console table."""
    import pandas as pd

    return pd.option_context(
        "display.max_colwidth", 70, "display.width", 200
    )


if __name__ == "__main__":
    run()
