"""Frequent itemset mining and association rule generation (Apriori)."""

from __future__ import annotations

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules


def generate_frequent_itemsets(
    basket_df: pd.DataFrame, min_support: float = 0.05
) -> pd.DataFrame:
    """Mine frequent itemsets with the Apriori algorithm.

    Parameters
    ----------
    basket_df : pd.DataFrame
        Boolean user-by-movie basket matrix from
        :func:`preprocessing.create_transactions`.
    min_support : float, optional
        Minimum support threshold for an itemset (default 0.05;
        tune between 0.03-0.08 depending on rule count).

    Returns
    -------
    pd.DataFrame
        Frequent itemsets with columns ``support`` and ``itemsets``
        (``use_colnames=True``, so items are movie titles).
    """
    frequent = apriori(
        basket_df,
        min_support=min_support,
        use_colnames=True,
        low_memory=True,
    )
    frequent["length"] = frequent["itemsets"].apply(len)
    return frequent


def generate_rules(
    frequent_itemsets: pd.DataFrame,
    metric: str = "lift",
    min_threshold: float = 1.0,
) -> pd.DataFrame:
    """Derive association rules from frequent itemsets.

    Parameters
    ----------
    frequent_itemsets : pd.DataFrame
        Output of :func:`generate_frequent_itemsets`.
    metric : str, optional
        Metric used to filter rules (default ``"lift"``).
    min_threshold : float, optional
        Minimum value of ``metric`` for a rule to be kept
        (default 1.0, i.e. no negative correlation).

    Returns
    -------
    pd.DataFrame
        Rules with ``antecedents``, ``consequents``, ``support``,
        ``confidence``, ``lift``, etc. Empty dataframe if no rules pass.
    """
    if frequent_itemsets.empty:
        return pd.DataFrame(
            columns=[
                "antecedents",
                "consequents",
                "antecedent support",
                "consequent support",
                "support",
                "confidence",
                "lift",
                "leverage",
                "conviction",
            ]
        )

    rules = association_rules(
        frequent_itemsets, metric=metric, min_threshold=min_threshold
    )
    return rules
