"""Exploratory data analysis helpers for Set A: Breast Cancer Classification.

Provides functions to load scikit-learn's built-in breast cancer dataset,
inspect data quality, compute informative features and observations, and render
the required EDA figures and tables.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class EDAResults:
    """Container holding explored data and summary artifacts for persistence."""

    dataframe: pd.DataFrame
    feature_names: list[str]
    target_names: dict[int, str]
    first_10_rows: pd.DataFrame
    summary_stats: pd.DataFrame
    class_counts: pd.Series


# TASK 1 — DATA EXPLORATION
# Subtasks:
# [x] Load the dataset into a DataFrame.
# [x] Display all 10 rows (all 30 features + target), dimensions, summary stats, and target labels.
# [x] Check missing values and duplicate rows, and document duplicate handling.
# [x] Compute five informative features, two data-supported observations, and required plots.
#
# Implementation:


def load_breast_cancer_dataframe() -> tuple[pd.DataFrame, list[str], dict[int, str]]:
    """Load scikit-learn's breast cancer dataset into a Pandas DataFrame."""
    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame.copy()
    feature_names = list(dataset.feature_names)
    target_names = {idx: str(name) for idx, name in enumerate(dataset.target_names)}
    return df, feature_names, target_names


def check_and_handle_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Report missing values and duplicates, removing any duplicates before splitting."""
    total_missing = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    print(f"\nMissing values across all columns: {total_missing}")
    print(f"Duplicate rows detected: {duplicate_count}")

    if duplicate_count > 0:
        cleaned_df = df.drop_duplicates().reset_index(drop=True)
        print(
            f"Duplicate handling: dropped {duplicate_count} duplicate row(s) before splitting "
            "to prevent identical records from leaking across train/test splits."
        )
        return cleaned_df

    print(
        "Duplicate handling: 0 duplicate rows found, so no rows were dropped. "
        "(Deduplication runs prior to splitting so identical records cannot leak across folds.)"
    )
    return df


def display_dataset_overview(
    df: pd.DataFrame,
    feature_names: list[str],
    target_names: dict[int, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Print dimensions, target labels, first 10 rows (all columns), and summary stats."""
    print("=" * 72)
    print("TASK 1 — DATA EXPLORATION")
    print("=" * 72)
    print(
        f"Dataset dimensions: {df.shape[0]} rows x {df.shape[1]} columns "
        f"({len(feature_names)} numeric features + 1 target column)"
    )
    print(f"Target labels: {target_names}  (0 = malignant, 1 = benign)")

    # Print all 30 features + target for the first 10 rows without eliding columns.
    first_10 = df.head(10).copy()
    print("\nFirst 10 rows (all 30 features + target; also saved to metrics/first_10_rows.csv):")
    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        120,
        "display.precision",
        4,
    ):
        print(first_10.to_string())

    summary_stats = df[feature_names].describe().T
    print(
        "\nSummary statistics for all 30 features "
        "(also saved to metrics/summary_statistics.csv):"
    )
    with pd.option_context(
        "display.max_rows",
        None,
        "display.max_columns",
        None,
        "display.width",
        120,
    ):
        print(summary_stats.round(4).to_string())

    class_counts = df["target"].value_counts().sort_index()
    class_pcts = (class_counts / len(df) * 100.0).round(2)
    print("\nTarget class distribution:")
    for label, count in class_counts.items():
        print(f"  Label {label} ({target_names[label]}): {count} samples ({class_pcts[label]:.2f}%)")

    return first_10, summary_stats, class_counts


def report_informative_features_and_observations(
    df: pd.DataFrame,
    feature_names: list[str],
    class_counts: pd.Series,
) -> None:
    """Identify the five features most correlated with target and log two observations."""
    abs_corr = df[feature_names].corrwith(df["target"]).abs().sort_values(ascending=False)
    top5_features = list(abs_corr.head(5).index)
    class_means = df.groupby("target")[top5_features].mean()

    print("\nFive informative features (highest |Pearson correlation| with target):")
    for rank, feat in enumerate(top5_features, start=1):
        print(
            f"  {rank}. {feat:22s} | |r| = {abs_corr[feat]:.4f} | "
            f"mean(malignant=0) = {class_means.loc[0, feat]:.4f}, "
            f"mean(benign=1) = {class_means.loc[1, feat]:.4f}"
        )

    corr_matrix = df[feature_names].corr()
    r_radius_perim = corr_matrix.loc["mean radius", "mean perimeter"]
    r_radius_area = corr_matrix.loc["mean radius", "mean area"]
    r_worst_radius_perim = corr_matrix.loc["worst radius", "worst perimeter"]
    class_pcts = (class_counts / len(df) * 100.0).round(2)

    print("\nTwo data-supported observations:")
    print(
        f"  1. Malignant tumors exhibit substantially larger and more irregular worst-case "
        f"cell nuclei: mean 'worst perimeter' is {class_means.loc[0, 'worst perimeter']:.2f} "
        f"for malignant (0) vs {class_means.loc[1, 'worst perimeter']:.2f} for benign (1), and "
        f"mean 'worst concave points' is {class_means.loc[0, 'worst concave points']:.4f} vs "
        f"{class_means.loc[1, 'worst concave points']:.4f}."
    )
    print(
        f"  2. Geometric size features are strongly collinear (e.g., mean radius vs mean "
        f"perimeter r={r_radius_perim:.4f}, mean radius vs mean area r={r_radius_area:.4f}, "
        f"worst radius vs worst perimeter r={r_worst_radius_perim:.4f}), and the classes are "
        f"moderately imbalanced ({class_pcts[0]:.2f}% malignant vs {class_pcts[1]:.2f}% benign), "
        f"supporting L2-regularized linear modeling and class-specific recall reporting."
    )


def run_eda() -> EDAResults:
    """Execute all Task 1 data loading, quality checks, and exploratory analysis."""
    df, feature_names, target_names = load_breast_cancer_dataframe()
    first_10, summary_stats, class_counts = display_dataset_overview(df, feature_names, target_names)
    df = check_and_handle_duplicates(df)
    report_informative_features_and_observations(df, feature_names, class_counts)
    return EDAResults(
        dataframe=df,
        feature_names=feature_names,
        target_names=target_names,
        first_10_rows=first_10,
        summary_stats=summary_stats,
        class_counts=class_counts,
    )


def save_eda_outputs(eda: EDAResults, figures_dir: Path, metrics_dir: Path) -> None:
    """Save EDA CSV tables and generate class-distribution and correlation plots."""
    eda.first_10_rows.to_csv(metrics_dir / "first_10_rows.csv", index=False)
    eda.summary_stats.to_csv(metrics_dir / "summary_statistics.csv")
    _plot_class_distribution(eda.class_counts, eda.target_names, figures_dir / "class_distribution.png")
    _plot_correlation_heatmap(eda.dataframe[eda.feature_names], figures_dir / "correlation_heatmap.png")


def _plot_class_distribution(
    class_counts: pd.Series,
    target_names: dict[int, str],
    output_path: Path,
) -> None:
    """Save a bar chart showing class counts and percentages."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    labels = [f"{idx}: {target_names[idx].capitalize()}" for idx in class_counts.index]
    bars = ax.bar(labels, class_counts.values, color=["#c0392b", "#2980b9"], width=0.55, edgecolor="#2c3e50")

    total = class_counts.sum()
    for bar, count in zip(bars, class_counts.values):
        pct = count / total * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 6,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Breast Cancer Dataset Class Distribution (n = 569)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Sample Count")
    ax.set_ylim(0, max(class_counts.values) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_correlation_heatmap(features_df: pd.DataFrame, output_path: Path) -> None:
    """Save a 30x30 Pearson correlation heatmap across all numeric features."""
    corr = features_df.corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.25,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (30 Numeric Features)", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    ax.tick_params(axis="y", labelsize=7, rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

