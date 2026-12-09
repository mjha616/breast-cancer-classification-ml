"""Splitting, pipeline construction, cross-validation, and selection helpers.

Implements Task 2 (stratified split and leakage-safe pipelines) and Task 3
(dummy baseline + two classifiers evaluated with 5-fold StratifiedKFold).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# TASK 2 — PREPROCESSING AND SPLIT
# Subtasks:
# [x] Create a stratified 80/20 train/test split with random_state=42.
# [x] Keep StandardScaler inside Pipeline for scale-sensitive models only.
# [x] Keep the held-out test set untouched until final evaluation.
#
# Implementation:


def split_stratified_data(
    df: pd.DataFrame,
    feature_names: list[str],
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible stratified 80/20 split and log class counts."""
    print("\n" + "=" * 72)
    print("TASK 2 — PREPROCESSING AND SPLIT")
    print("=" * 72)

    X = df[feature_names]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    print(
        f"Training set: {X_train.shape[0]} samples | "
        f"Malignant (0): {int((y_train == 0).sum())}, Benign (1): {int((y_train == 1).sum())}"
    )
    print(
        f"Held-out test set: {X_test.shape[0]} samples | "
        f"Malignant (0): {int((y_test == 0).sum())}, Benign (1): {int((y_test == 1).sum())}"
    )
    print(
        "Preprocessing note: StandardScaler is placed inside scikit-learn Pipelines for models "
        "requiring scaling so CV fold statistics and held-out test data never leak."
    )
    return X_train, X_test, y_train, y_test


def build_candidate_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Build Pipelines for the dummy baseline and two justified ML classifiers.

    - DummyBaseline: majority-class sanity check (no scaling needed).
    - LogisticRegression: linear model sensitive to feature scale -> uses StandardScaler.
    - RandomForest: tree ensemble invariant to monotonic scaling -> no scaler needed.
    """
    return {
        "DummyBaseline": Pipeline(
            steps=[("classifier", DummyClassifier(strategy="most_frequent"))]
        ),
        "LogisticRegression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[("classifier", RandomForestClassifier(n_estimators=200, random_state=random_state))]
        ),
    }


# TASK 3 — MODEL DEVELOPMENT AND CROSS-VALIDATION
# Subtasks:
# [x] Train a dummy baseline and two suitable ML classifiers.
# [x] Evaluate with 5-fold StratifiedKFold(shuffle=True, random_state=42) on training data.
# [x] Compare mean CV scores and select a model prioritizing malignant recall and balanced F1.
#
# Implementation:


def run_cross_validation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    pipelines: dict[str, Pipeline],
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare candidate pipelines using 5-fold StratifiedKFold on training data only."""
    print("\n" + "=" * 72)
    print("TASK 3 — MODEL DEVELOPMENT AND CROSS-VALIDATION")
    print("=" * 72)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    # Score both overall accuracy/macro-F1 and malignant-class (label 0) metrics explicitly
    # so clinical false-negative risk is visible during model comparison.
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "precision_malignant": make_scorer(precision_score, pos_label=0, zero_division=0),
        "recall_malignant": make_scorer(recall_score, pos_label=0, zero_division=0),
        "f1_malignant": make_scorer(f1_score, pos_label=0, zero_division=0),
        "precision_benign": make_scorer(precision_score, pos_label=1, zero_division=0),
        "recall_benign": make_scorer(recall_score, pos_label=1, zero_division=0),
        "f1_benign": make_scorer(f1_score, pos_label=1, zero_division=0),
    }

    rows = []
    for model_name, pipeline in pipelines.items():
        cv_out = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
        row: dict[str, str | float] = {"model": model_name}
        for metric_name in scoring:
            scores = cv_out[f"test_{metric_name}"]
            row[f"{metric_name}_mean"] = float(np.mean(scores))
            row[f"{metric_name}_std"] = float(np.std(scores))
        rows.append(row)

    cv_df = pd.DataFrame(rows)
    display_cols = [
        "model",
        "accuracy_mean",
        "recall_malignant_mean",
        "precision_malignant_mean",
        "f1_malignant_mean",
        "f1_macro_mean",
    ]
    print("5-Fold Stratified CV Results (mean across folds):")
    print(cv_df[display_cols].round(4).to_string(index=False))
    return cv_df


def select_and_fit_model(
    cv_df: pd.DataFrame,
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[str, Pipeline]:
    """Select the best ML pipeline using malignant recall first, then fit on full X_train."""
    ml_candidates = cv_df[cv_df["model"] != "DummyBaseline"]
    best_row = ml_candidates.sort_values(
        by=["recall_malignant_mean", "f1_macro_mean", "accuracy_mean"],
        ascending=False,
    ).iloc[0]
    selected_name = str(best_row["model"])

    print(
        f"\nSelection logic: Selected '{selected_name}' because it achieves the highest "
        f"mean malignant recall ({best_row['recall_malignant_mean']:.4f}), highest macro F1 "
        f"({best_row['f1_macro_mean']:.4f}), and highest accuracy ({best_row['accuracy_mean']:.4f}), "
        "minimizing missed malignant cases while keeping false alarms low."
    )

    final_pipeline = pipelines[selected_name]
    final_pipeline.fit(X_train, y_train)
    return selected_name, final_pipeline

