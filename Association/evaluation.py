"""Evaluation and reporting for generated association rules."""

from __future__ import annotations

import pandas as pd


def evaluate_rules(rules_df: pd.DataFrame, top_n: int = 10) -> None:
    """Print a summary evaluation of the association rules.

    Reports the total number of rules, descriptive statistics for
    Support / Confidence / Lift, and the top ``top_n`` rules sorted by
    Lift (then Confidence).

    Parameters
    ----------
    rules_df : pd.DataFrame
        Rules dataframe produced by
        :func:`association_rules.generate_rules`.
    top_n : int, optional
        Number of top rules to display (default 10).
    """
    print("=" * 60)
    print("ASSOCIATION RULE EVALUATION")
    print("=" * 60)

    if rules_df is None or rules_df.empty:
        print("No rules to evaluate.")
        print("=" * 60, "\n")
        return

    print(f"Total rules found: {len(rules_df)}")

    stats = rules_df[["support", "confidence", "lift"]].agg(
        ["mean", "max", "min", "median"]
    )
    print("\n--- Summary Statistics ---")
    print(stats.to_string())

    display_cols = [
        "antecedents",
        "consequents",
        "support",
        "confidence",
        "lift",
    ]
    top = rules_df.sort_values(
        ["lift", "confidence"], ascending=[False, False]
    ).head(top_n)

    print(f"\n--- Top {min(top_n, len(top))} Rules (by Lift, then Confidence) ---")
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(top[display_cols].to_string(index=False))
    print("=" * 60, "\n")
