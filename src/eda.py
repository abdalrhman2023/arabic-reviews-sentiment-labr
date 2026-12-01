"""Exploratory data analysis, leak-free deduplication, stratified splitting, and plots for LABR."""

import os
from typing import Tuple

os.environ.setdefault("PYTHONUTF8", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import DatasetDict, load_dataset
from sklearn.model_selection import train_test_split

from src.config import (
    CLASS_DIST_PLOT_PATH,
    CONFIG,
    DATA_DIR,
    LENGTH_DIST_PLOT_PATH,
    RESULTS_DIR,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)
from src.preprocessing import clean_arabic_text, map_ratings_series


def _detect_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """Dynamically detect text and rating/label columns from the loaded dataset."""
    cols = list(df.columns)
    text_candidates = ["text", "review", "content", "sentence", "comment", "body"]
    rating_candidates = ["label", "rating", "stars", "score", "sentiment"]

    text_col = next((c for c in text_candidates if c in cols), None)
    rating_col = next((c for c in rating_candidates if c in cols), None)

    if text_col is None:
        object_cols = [c for c in cols if df[c].dtype == object]
        if object_cols:
            text_col = object_cols[0]
    if rating_col is None:
        int_cols = [c for c in cols if pd.api.types.is_integer_dtype(df[c])]
        if int_cols:
            rating_col = int_cols[0]

    if text_col is None or rating_col is None:
        raise KeyError(
            f"Could not dynamically detect text and rating columns from {cols}."
        )
    return text_col, rating_col


def inspect_raw_dataset(dataset: DatasetDict) -> pd.DataFrame:
    """Print exact HF schema, splits, column names, and raw rating distributions."""
    print("=" * 72)
    print(f"Dataset: {CONFIG.dataset_name}")
    print(f"HF Splits: {list(dataset.keys())}")

    frames = []
    for split_name, split_ds in dataset.items():
        print(f"\n--- HF Split: '{split_name}' (rows={len(split_ds)}) ---")
        print(f"Columns: {split_ds.column_names}")
        print(f"Features: {split_ds.features}")
        split_df = split_ds.to_pandas()
        split_df["hf_split"] = split_name
        frames.append(split_df)

    combined = pd.concat(frames, ignore_index=True)
    text_col, rating_col = _detect_columns(combined)
    print("\n--- Combined Raw Schema ---")
    print(f"Total raw rows across all HF splits: {len(combined)}")
    print(f"Detected text column: '{text_col}'")
    print(f"Detected rating column: '{rating_col}'")
    print("Raw rating value counts (sorted by raw value):")
    print(combined[rating_col].value_counts(dropna=False).sort_index().to_string())
    print("Sample raw rows (first 3):")
    for idx, row in combined.head(3).iterrows():
        preview = str(row[text_col])[:80].replace("\n", " ")
        print(f"  [{idx}] {rating_col}={row[rating_col]} | {text_col}='{preview}...'")
    print("=" * 72)
    return combined


def plot_class_distribution(df: pd.DataFrame) -> None:
    """Save high-DPI class distribution bar chart with English labels."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    label_order = [CONFIG.label_names[i] for i in range(CONFIG.num_classes)]
    palette = ["#d95f02", "#7570b3", "#1b9e77"] if CONFIG.num_classes == 3 else "viridis"

    # Left: Overall cleaned & deduplicated dataset class distribution
    counts = df["label_name"].value_counts().reindex(label_order, fill_value=0)
    total = len(df)
    bars = axes[0].bar(counts.index, counts.values, color=palette, edgecolor="black", alpha=0.9)
    axes[0].set_title(f"Overall Cleaned LABR Class Distribution (N={total:,})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Sentiment Class", fontsize=11)
    axes[0].set_ylabel("Number of Reviews", fontsize=11)
    axes[0].set_ylim(0, counts.max() * 1.18)

    for bar, count in zip(bars, counts.values):
        pct = 100.0 * count / total
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + counts.max() * 0.02,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="semibold",
        )

    # Right: Split proportions verification (Train / Validation / Test)
    split_order = ["train", "val", "test"]
    split_counts = (
        df.groupby(["split", "label_name"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=split_order, columns=label_order, fill_value=0)
    )
    split_pcts = split_counts.div(split_counts.sum(axis=1), axis=0) * 100.0
    split_pcts.plot(
        kind="bar",
        stacked=False,
        ax=axes[1],
        color=palette,
        edgecolor="black",
        alpha=0.9,
    )
    axes[1].set_title("Stratified Split Class Proportions (%)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Dataset Split", fontsize=11)
    axes[1].set_ylabel("Percentage within Split (%)", fontsize=11)
    axes[1].set_xticklabels(["Train (80%)", "Validation (10%)", "Test (10%)"], rotation=0)
    axes[1].set_ylim(0, split_pcts.values.max() * 1.30)
    axes[1].legend(title="Class", loc="upper center", ncol=3, frameon=True)

    plt.tight_layout()
    fig.savefig(CLASS_DIST_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_length_distribution(word_counts: pd.Series) -> dict:
    """Save high-DPI word-count distribution with 90th/95th percentiles and max_length=128."""
    stats = {
        "min": int(word_counts.min()),
        "median": float(np.percentile(word_counts, 50)),
        "mean": float(word_counts.mean()),
        "p90": float(np.percentile(word_counts, 90)),
        "p95": float(np.percentile(word_counts, 95)),
        "p99": float(np.percentile(word_counts, 99)),
        "max": int(word_counts.max()),
        "pct_le_max_length": float((word_counts <= CONFIG.max_length).mean() * 100.0),
    }

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)

    x_cap = max(int(np.ceil(stats["p99"] / 10.0) * 10), CONFIG.max_length + 40)
    clipped = word_counts[word_counts <= x_cap]

    sns.histplot(
        clipped,
        bins=50,
        kde=True,
        color="#2b8cbe",
        edgecolor="white",
        alpha=0.75,
        ax=ax,
    )

    ax.axvline(
        stats["p90"],
        color="#ff7f00",
        linestyle="--",
        linewidth=2.0,
        label=f"90th Percentile = {stats['p90']:.1f} words",
    )
    ax.axvline(
        stats["p95"],
        color="#e41a1c",
        linestyle="-.",
        linewidth=2.0,
        label=f"95th Percentile = {stats['p95']:.1f} words",
    )
    ax.axvline(
        CONFIG.max_length,
        color="#1b9e77",
        linestyle="-",
        linewidth=2.2,
        label=f"max_length = {CONFIG.max_length} tokens/words ({stats['pct_le_max_length']:.1f}% <= {CONFIG.max_length} words)",
    )

    ax.set_title(
        f"Cleaned Review Word-Count Distribution (Displayed <= {x_cap} words; Full Max = {stats['max']:,})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Review Length (Word Count)", fontsize=11)
    ax.set_ylabel("Number of Reviews", fontsize=11)
    ax.legend(loc="upper right", frameon=True)

    summary_text = (
        f"N = {len(word_counts):,}\n"
        f"Mean = {stats['mean']:.1f} | Median = {stats['median']:.1f}\n"
        f"P90 = {stats['p90']:.1f} | P95 = {stats['p95']:.1f}\n"
        f"<= {CONFIG.max_length} words: {stats['pct_le_max_length']:.2f}%"
    )
    ax.text(
        0.97,
        0.68,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.95},
    )

    plt.tight_layout()
    fig.savefig(LENGTH_DIST_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stats


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(CONFIG.dataset_name)
    raw_df = inspect_raw_dataset(dataset)
    text_col, rating_col = _detect_columns(raw_df)

    # 1. Drop nulls on text or rating BEFORE cleaning/mapping
    before_null_drop = len(raw_df)
    clean_df = raw_df.dropna(subset=[text_col, rating_col]).copy()
    after_null_drop = len(clean_df)

    # 2. Map raw ratings dynamically (0..4 vs 1..5)
    stars, labels, scale_desc = map_ratings_series(
        clean_df[rating_col], num_classes=CONFIG.num_classes
    )
    clean_df["raw_rating"] = pd.to_numeric(clean_df[rating_col]).astype(int)
    clean_df["stars"] = stars
    clean_df["label"] = labels
    clean_df["label_name"] = clean_df["label"].map(CONFIG.label_names)

    # 3. Clean Arabic text (light normalization only) and drop empty texts
    clean_df["raw_text"] = clean_df[text_col].astype(str)
    clean_df["clean_text"] = clean_df["raw_text"].apply(clean_arabic_text)
    clean_df = clean_df[clean_df["clean_text"].str.len() > 0].copy()
    after_empty_drop = len(clean_df)

    # 4. Deduplicate strictly on cleaned text BEFORE splitting to prevent leakage
    clean_df = clean_df.drop_duplicates(subset=["clean_text"], keep="first").reset_index(
        drop=True
    )
    after_dedup = len(clean_df)

    print("\n--- Cleaning & Deduplication Summary ---")
    print(f"Rating scale detected: {scale_desc}")
    print(f"Num classes configured: {CONFIG.num_classes}")
    print(f"Raw total rows:         {before_null_drop:,}")
    print(f"After dropping nulls:   {after_null_drop:,}")
    print(f"After dropping empty:   {after_empty_drop:,}")
    print(f"After deduplication:    {after_dedup:,} (removed {after_empty_drop - after_dedup:,} duplicate cleaned texts)")

    # 5. Stratified 80% Train / 10% Validation / 10% Test split (seed=42)
    temp_ratio = CONFIG.val_ratio + CONFIG.test_ratio
    train_df, temp_df = train_test_split(
        clean_df,
        test_size=temp_ratio,
        stratify=clean_df["label"],
        random_state=CONFIG.seed,
    )
    test_share_of_temp = CONFIG.test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_share_of_temp,
        stratify=temp_df["label"],
        random_state=CONFIG.seed,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    # Explicit leakage assertion across splits
    train_texts = set(train_df["clean_text"])
    val_texts = set(val_df["clean_text"])
    test_texts = set(test_df["clean_text"])
    assert train_texts.isdisjoint(val_texts), "Data leakage detected between train and val!"
    assert train_texts.isdisjoint(test_texts), "Data leakage detected between train and test!"
    assert val_texts.isdisjoint(test_texts), "Data leakage detected between val and test!"

    cols_to_save = ["raw_text", "clean_text", "raw_rating", "stars", "label", "label_name"]
    train_df[cols_to_save].to_csv(TRAIN_SPLIT_PATH, index=False, encoding="utf-8-sig")
    val_df[cols_to_save].to_csv(VAL_SPLIT_PATH, index=False, encoding="utf-8-sig")
    test_df[cols_to_save].to_csv(TEST_SPLIT_PATH, index=False, encoding="utf-8-sig")

    print("\n--- Persisted Stratified Splits (utf-8-sig) ---")
    print(f"Train: {len(train_df):,} -> {TRAIN_SPLIT_PATH}")
    print(f"Val:   {len(val_df):,} -> {VAL_SPLIT_PATH}")
    print(f"Test:  {len(test_df):,} -> {TEST_SPLIT_PATH}")

    all_with_split = pd.concat([train_df, val_df, test_df], ignore_index=True)
    print("\nClass distribution across cleaned dataset:")
    dist = all_with_split["label_name"].value_counts().reindex(CONFIG.target_names, fill_value=0)
    for name, count in dist.items():
        print(f"  {name:10s}: {count:6,d} ({100.0 * count / len(all_with_split):.2f}%)")

    # 6. Word-count stats & plots
    word_counts = all_with_split["clean_text"].str.split().str.len()
    plot_class_distribution(all_with_split)
    length_stats = plot_length_distribution(word_counts)

    print("\n--- Word Length Statistics (Cleaned Text) ---")
    for k, v in length_stats.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"\nSaved plots:\n  - {CLASS_DIST_PLOT_PATH}\n  - {LENGTH_DIST_PLOT_PATH}")


if __name__ == "__main__":
    main()
