"""Chart generation for the Association Rules module.

All charts are rendered with matplotlib / seaborn / networkx and saved as
PNG files inside ``Association/plots/`` (configurable via ``output_dir``).
"""

from __future__ import annotations

import os
import textwrap

import matplotlib

matplotlib.use("Agg")  # headless backend, safe for batch runs

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="viridis")


def _save(fig: plt.Figure, output_dir: str, filename: str, dpi: int = 150) -> str:
    """Create ``output_dir`` if needed, save ``fig`` at ``dpi``, and close it."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved {path}")
    return path


def _rule_label(itemset, max_len: int = 2) -> str:
    """Render an itemset as a readable comma-separated string."""
    items = sorted(str(m) for m in itemset)
    if len(items) > max_len:
        items = items[:max_len] + ["..."]
    return ", ".join(items)


def visualize_rules(
    df_raw: pd.DataFrame,
    rules_df: pd.DataFrame,
    frequent_itemsets: pd.DataFrame,
    output_dir: str = "Association/plots",
) -> None:
    """Generate and save the 5 standard charts of this module.

    Charts produced
    ---------------
    1. ``top_10_movies.png``            - Top 10 most rated movies.
    2. ``frequent_pairs.png``           - Top 10 frequent movie pairs.
    3. ``support_vs_confidence.png``    - Support vs Confidence, colored by Lift.
    4. ``top_rules.png``                - Top 10 rules by Lift (horizontal bars).
    5. ``recommendation_network.png``   - Network of single-movie rules.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Original merged dataframe from :func:`preprocessing.load_data`.
    rules_df : pd.DataFrame
        Rules from :func:`association_rules.generate_rules`.
    frequent_itemsets : pd.DataFrame
        Frequent itemsets from
        :func:`association_rules.generate_frequent_itemsets`.
    output_dir : str, optional
        Folder where PNGs are written (default ``"Association/plots"``).
    """
    print("\nGenerating visualizations...")
    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Top 10 most rated movies
    # ------------------------------------------------------------------
    top10 = (
        df_raw.groupby("title")["rating"]
        .count()
        .sort_values(ascending=False)
        .head(10)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        x=top10.values, y=top10.index, hue=top10.index,
        ax=ax, palette="viridis", legend=False,
    )
    fig.suptitle(
        "Top 10 Most Rated Movies", fontsize=14, fontweight="bold", y=0.98
    )
    ax.set_xlabel("Number of Ratings")
    ax.set_ylabel("Movie Title")
    for i, v in enumerate(top10.values):
        ax.text(v + top10.values.max() * 0.01, i, str(v), va="center", fontsize=9)
    _save(fig, output_dir, "top_10_movies.png")

    # ------------------------------------------------------------------
    # 2. Top 10 most frequent movie pairs (itemsets of length 2)
    # ------------------------------------------------------------------
    pairs = (
        frequent_itemsets[frequent_itemsets["length"] == 2]
        .sort_values("support", ascending=False)
        .head(10)
        .copy()
    )
    if pairs.empty:
        print("  [plot] no itemsets of length 2 -> skipping frequent_pairs.png")
    else:
        pairs["pair"] = pairs["itemsets"].apply(lambda s: _rule_label(s))
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            x=pairs["support"], y=pairs["pair"], hue=pairs["pair"],
            ax=ax, palette="magma", legend=False,
        )
        fig.suptitle(
            "Top 10 Most Frequent Movie Pairs",
            fontsize=14, fontweight="bold", y=0.98,
        )
        ax.set_xlabel("Support")
        ax.set_ylabel("Movie Pair")
        _save(fig, output_dir, "frequent_pairs.png")

    # ------------------------------------------------------------------
    # 3. Support vs Confidence, colored by Lift
    # ------------------------------------------------------------------
    if rules_df is None or rules_df.empty:
        print("  [plot] no rules -> skipping support_vs_confidence.png")
    else:
        # Sort by lift ascending so the highest-Lift (yellow/green) points
        # are drawn last, i.e. on top of the dense low-Lift cloud.
        ordered = rules_df.sort_values("lift", ascending=True)
        fig, ax = plt.subplots(figsize=(9, 6))
        scatter = ax.scatter(
            ordered["support"],
            ordered["confidence"],
            c=ordered["lift"],
            cmap="viridis",
            s=18,
            alpha=0.7,
            edgecolors="none",
        )
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Lift")
        ax.set_title(
            "Support vs Confidence (colored by Lift)",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_xlabel("Support")
        ax.set_ylabel("Confidence")
        _save(fig, output_dir, "support_vs_confidence.png")

    # ------------------------------------------------------------------
    # 4. Top 10 association rules by Lift (horizontal bars)
    # ------------------------------------------------------------------
    if rules_df is None or rules_df.empty:
        print("  [plot] no rules -> skipping top_rules.png")
    else:
        top_rules = rules_df.sort_values(
            ["lift", "confidence"], ascending=[False, False]
        ).head(10).copy()
        top_rules["rule"] = top_rules.apply(
            lambda r: f"{{{ _rule_label(r['antecedents']) }}}"
            f"  ->  {{{ _rule_label(r['consequents']) }}}"
            f"  (L={r['lift']:.2f})",
            axis=1,
        )
        # seaborn plots the first row at the top, and rows are already
        # sorted by lift descending -> highest lift appears on top.

        fig, ax = plt.subplots(figsize=(11, 7))
        sns.barplot(
            x=top_rules["lift"],
            y=top_rules["rule"],
            hue=top_rules["rule"],
            ax=ax,
            palette="viridis",
            legend=False,
        )
        fig.suptitle(
            "Top 10 Association Rules by Lift",
            fontsize=14, fontweight="bold", y=0.98,
        )
        ax.set_xlabel("Lift")
        ax.set_ylabel("Rule  (antecedent {->} consequent)")
        _save(fig, output_dir, "top_rules.png")

    # ------------------------------------------------------------------
    # 5. Network of top single-movie -> single-movie rules
    # ------------------------------------------------------------------
    if rules_df is None or rules_df.empty:
        print("  [plot] no rules -> skipping recommendation_network.png")
    else:
        single = rules_df[
            (rules_df["antecedents"].apply(len) == 1)
            & (rules_df["consequents"].apply(len) == 1)
        ].sort_values(["lift", "confidence"], ascending=[False, False])

        # Drop reciprocal duplicates (A->B and B->A) to keep the graph clean.
        seen_pairs: set[frozenset] = set()
        deduped = []
        for _, r in single.iterrows():
            pair = frozenset((next(iter(r["antecedents"])), next(iter(r["consequents"]))))
            if len(pair) < 2 or pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            deduped.append(r)
        single = pd.DataFrame(deduped)

        single = single.head(20)
        if single.empty:
            print("  [plot] no 1->1 rules -> skipping recommendation_network.png")
        else:
            G = nx.DiGraph()
            for _, r in single.iterrows():
                a = next(iter(r["antecedents"]))
                c = next(iter(r["consequents"]))
                G.add_edge(
                    str(a),
                    str(c),
                    weight=float(r["lift"]),
                    confidence=float(r["confidence"]),
                )
            # Wrap long titles (no truncation) for readable node labels.
            display_labels = {n: textwrap.fill(n, width=16) for n in G.nodes()}

            # --- Grid layout: one connected component per grid cell ------
            components = sorted(
                nx.weakly_connected_components(G), key=len, reverse=True
            )
            n_comp = len(components)
            ncols = 4 if n_comp >= 4 else max(n_comp, 1)
            nrows = -(-n_comp // ncols)  # ceil division

            # Cells are sized so nodes and their wrapped labels stay
            # inside their own cell (no bleed into neighbouring cells).
            cell_w, cell_h = 1.35, 1.35
            content_w, content_h = 0.62, 0.58  # fraction of cell per component
            pos: dict = {}
            for idx, comp in enumerate(components):
                row, col = divmod(idx, ncols)
                cx = (col - (ncols - 1) / 2) * cell_w
                cy = -((row - (nrows - 1) / 2) * cell_h)
                sub = G.subgraph(comp)
                if len(sub) == 1:
                    local = {next(iter(sub.nodes)): (0.0, 0.0)}
                else:
                    local = nx.spring_layout(
                        sub, k=1.4, seed=42, iterations=100
                    )
                # Normalise the local layout into the cell box and bias it
                # upward so the wrapped label fits below the lowest node.
                xs = [p[0] for p in local.values()]
                ys = [p[1] for p in local.values()]
                min_x, span_x = min(xs), (max(xs) - min(xs)) or 1.0
                min_y, span_y = min(ys), (max(ys) - min(ys)) or 1.0
                for node, (lx, ly) in local.items():
                    pos[node] = (
                        cx + ((lx - min_x) / span_x - 0.5) * cell_w * content_w,
                        cy
                        + 0.12 * cell_h
                        + ((ly - min_y) / span_y - 0.5) * cell_h * content_h,
                    )

            fig, ax = plt.subplots(figsize=(16, 12))
            # Tighter figure frame: less dead space above the top row.
            fig.subplots_adjust(left=0.05, right=0.88, top=0.93, bottom=0.05)

            edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
            min_w, max_w = min(edge_weights), max(edge_weights)

            nx.draw_networkx_nodes(
                G, pos, ax=ax, node_size=800,
                node_color="#4c72b0", edgecolors="white", linewidths=2,
            )
            nx.draw_networkx_edges(
                G, pos, ax=ax,
                edge_color=edge_weights, edge_cmap=plt.cm.viridis,
                edge_vmin=min_w, edge_vmax=max_w,
                width=[1.5 + 3.0 * (w / max_w) for w in edge_weights],
                alpha=0.9, arrows=True, arrowsize=16,
                min_source_margin=16, min_target_margin=16,
                connectionstyle="arc3,rad=0.15",
            )
            # Wrapped labels hang just below each node on a translucent
            # white box so they stay readable over edges.
            label_pos = {
                n: (x, y - 0.055 * cell_h) for n, (x, y) in pos.items()
            }
            nx.draw_networkx_labels(
                G, label_pos, labels=display_labels, ax=ax,
                font_size=7.5, font_color="black", font_weight="bold",
                verticalalignment="top", clip_on=False,
                bbox=dict(
                    facecolor="white", alpha=0.85, edgecolor="none", pad=1.5
                ),
            )
            plt.margins(0.15)

            sm = plt.cm.ScalarMappable(
                cmap="viridis", norm=plt.Normalize(min_w, max_w)
            )
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, shrink=0.7)
            cbar.set_label("Edge = Lift")

            fig.suptitle(
                "Movie Recommendation Network (top 1->1 rules by Lift)",
                fontsize=14, fontweight="bold", y=0.98,
            )
            ax.axis("off")
            _save(fig, output_dir, "recommendation_network.png", dpi=300)

    print("Visualization generation complete.\n")
