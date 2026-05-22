#!/usr/bin/env python3
"""
Read umpire_sentiment.csv and print summary statistics plus Mann-Whitney U
tests. Saves overlaid compound-score histograms for pre vs. post windows.

Run after collect_umpire_sentiment.py has produced the raw CSV.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import mannwhitneyu

# Should match OUTPUT_CSV in collect_umpire_sentiment.py
INPUT_CSV = "umpire_sentiment.csv"
HISTOGRAM_PNG = "compound_score_distributions.png"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"window", "type", "mentions_abs", "compound"}
    missing = required - set(df.columns)
    if missing:
        print(f"ERROR: CSV missing columns: {sorted(missing)}", file=sys.stderr)
        sys.exit(1)
    df["mentions_abs"] = df["mentions_abs"].astype(bool)
    return df


def print_section(title: str) -> None:
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def summarize_counts_by_window_and_type(df: pd.DataFrame) -> None:
    print_section("Sample sizes (n) by window and type")
    counts = df.groupby(["window", "type"]).size().unstack(fill_value=0)
    print(counts.to_string())
    print(f"\nTotal items: {len(df)}")


def summarize_compound_by_window_and_type(df: pd.DataFrame) -> None:
    print_section("Compound score: mean and median by window and type")
    stats = (
        df.groupby(["window", "type"])["compound"]
        .agg(["mean", "median", "count"])
        .round(4)
    )
    print(stats.to_string())


def summarize_abs_mentions(df: pd.DataFrame) -> None:
    print_section("ABS mentions (n) by window")
    abs_counts = df.groupby("window")["mentions_abs"].sum()
    print(abs_counts.to_string())
    print("\n(Counts are number of items with mentions_abs=True)")


def summarize_post_abs_sentiment(df: pd.DataFrame) -> None:
    print_section("Post-ABS window: compound score by ABS mention")
    post = df[df["window"] == "post"]
    if post.empty:
        print("No post-window items in dataset.")
        return
    for label, mask in [("mentions ABS", post["mentions_abs"]), ("no ABS mention", ~post["mentions_abs"])]:
        subset = post[mask]
        n = len(subset)
        if n == 0:
            print(f"  {label}: n=0")
            continue
        print(
            f"  {label}: n={n}, "
            f"mean compound={subset['compound'].mean():.4f}, "
            f"median={subset['compound'].median():.4f}"
        )


def run_mann_whitney_tests(df: pd.DataFrame) -> None:
    """
    Non-parametric comparison of pre vs. post compound scores.

    Runs overall and separately by type (submission vs. comment).
    """
    print_section("Mann-Whitney U tests (pre vs. post compound scores)")
    pre = df[df["window"] == "pre"]["compound"]
    post = df[df["window"] == "post"]["compound"]

    def report(name: str, a: pd.Series, b: pd.Series) -> None:
        if len(a) < 1 or len(b) < 1:
            print(f"  {name}: skipped (empty group)")
            return
        stat, p = mannwhitneyu(a, b, alternative="two-sided")
        print(
            f"  {name}: n_pre={len(a)}, n_post={len(b)}, "
            f"U={stat:.1f}, p={p:.4g}"
        )

    report("All items", pre, post)
    for item_type in ("submission", "comment"):
        pre_t = df[(df["window"] == "pre") & (df["type"] == item_type)]["compound"]
        post_t = df[(df["window"] == "post") & (df["type"] == item_type)]["compound"]
        report(f"Type: {item_type}", pre_t, post_t)


def save_histograms(df: pd.DataFrame, path: str) -> None:
    """
    Overlaid histograms of compound scores for pre and post windows.

    Mean lines are drawn for each distribution on the same axes.
    """
    pre = df[df["window"] == "pre"]["compound"]
    post = df[df["window"] == "post"]["compound"]

    fig, ax = plt.subplots(figsize=(8, 5))

    bins = 30
    ax.hist(
        pre,
        bins=bins,
        alpha=0.5,
        label=f"Pre-ABS (n={len(pre)})",
        color="steelblue",
        density=True,
    )
    ax.hist(
        post,
        bins=bins,
        alpha=0.5,
        label=f"Post-ABS (n={len(post)})",
        color="coral",
        density=True,
    )

    if len(pre) > 0:
        ax.axvline(pre.mean(), color="steelblue", linestyle="--", linewidth=2, label="Pre mean")
    if len(post) > 0:
        ax.axvline(post.mean(), color="coral", linestyle="--", linewidth=2, label="Post mean")

    ax.set_xlabel("VADER compound score")
    ax.set_ylabel("Density")
    ax.set_title("Umpire-related r/baseball text: compound sentiment by window")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved histogram: {path}")


def main() -> None:
    csv_path = Path(INPUT_CSV)
    if not csv_path.exists():
        print(f"ERROR: {INPUT_CSV} not found. Run collect_umpire_sentiment.py first.", file=sys.stderr)
        sys.exit(1)

    df = load_data(str(csv_path))

    print_section("Dataset")
    print(f"Source: {csv_path.resolve()}")
    print(f"Rows: {len(df)}")

    summarize_counts_by_window_and_type(df)
    summarize_compound_by_window_and_type(df)
    summarize_abs_mentions(df)
    summarize_post_abs_sentiment(df)
    run_mann_whitney_tests(df)
    save_histograms(df, HISTOGRAM_PNG)

    print()


if __name__ == "__main__":
    main()
