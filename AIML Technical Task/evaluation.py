"""Held-out test evaluation, error analysis, and artifact persistence helpers.

Implements Task 4 (held-out evaluation, labeled confusion matrix, and explicit
malignant error counts) and Task 5 serialization (joblib pipeline and example input).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# TASK 4 — EVALUATION AND ERROR ANALYSIS
# Subtasks:
# [x] Report held-out accuracy, precision, recall, F1, and a labeled confusion matrix.
# [x] Explicitly report malignant-class (label 0) recall and malignant cases predicted benign.
# [x] Save confusion matrix visualization and structured evaluation metrics.
#
# Implementation:


def evaluate_on_test_set(
    pipeline: Pipeline,
    model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_names: dict[int, str],
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate the already-fitted pipeline once on the held-out test set."""
    print("\n" + "=" * 72)
    print("TASK 4 — EVALUATION AND ERROR ANALYSIS")
    print("=" * 72)

    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    # Explicit confusion matrix entries for label 0 = malignant, label 1 = benign
    tp_malignant = int(cm[0, 0])
    fn_malignant = int(cm[0, 1])  # Missed malignant (predicted benign)
    fp_malignant = int(cm[1, 0])  # Benign false alarm (predicted malignant)
    tn_malignant = int(cm[1, 1])

    acc = float(accuracy_score(y_test, y_pred))
    precision_mal = float(precision_score(y_test, y_pred, pos_label=0))
    recall_mal = float(recall_score(y_test, y_pred, pos_label=0))
    f1_mal = float(f1_score(y_test, y_pred, pos_label=0))

    precision_ben = float(precision_score(y_test, y_pred, pos_label=1))
    recall_ben = float(recall_score(y_test, y_pred, pos_label=1))
    f1_ben = float(f1_score(y_test, y_pred, pos_label=1))
    f1_macro = float(f1_score(y_test, y_pred, average="macro"))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted"))

    print(f"Final selected model: {model_name}")
    print(f"Held-out test accuracy: {acc:.4f} ({int((y_pred == y_test).sum())}/{len(y_test)} correct)")
    print(f"Macro F1: {f1_macro:.4f} | Weighted F1: {f1_weighted:.4f}")
    print("\nPer-class test metrics:")
    print(
        f"  Malignant (label 0): Precision={precision_mal:.4f}, "
        f"Recall={recall_mal:.4f}, F1={f1_mal:.4f}"
    )
    print(
        f"  Benign    (label 1): Precision={precision_ben:.4f}, "
        f"Recall={recall_ben:.4f}, F1={f1_ben:.4f}"
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=[f"{target_names[0]} (0)", f"{target_names[1]} (1)"],
            digits=4,
        )
    )

    cm_df = pd.DataFrame(
        cm,
        index=["True Malignant (0)", "True Benign (1)"],
        columns=["Pred Malignant (0)", "Pred Benign (1)"],
    )
    print("Labeled Confusion Matrix (rows = True, cols = Predicted):")
    print(cm_df.to_string())

    print(
        f"\nExplicit malignant error summary:\n"
        f"  - Recall for malignant class (label 0): {recall_mal:.4f} "
        f"({tp_malignant}/{tp_malignant + fn_malignant})\n"
        f"  - Malignant cases predicted benign (false negatives for malignancy): {fn_malignant}\n"
        f"  - Benign cases predicted malignant (false alarms): {fp_malignant}"
    )

    evaluation = {
        "selected_model": model_name,
        "test_samples": int(len(y_test)),
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "malignant_label_0": {
            "precision": precision_mal,
            "recall": recall_mal,
            "f1": f1_mal,
            "true_malignant_predicted_malignant": tp_malignant,
            "malignant_predicted_benign": fn_malignant,
        },
        "benign_label_1": {
            "precision": precision_ben,
            "recall": recall_ben,
            "f1": f1_ben,
            "true_benign_predicted_malignant_false_alarm": fp_malignant,
            "true_benign_predicted_benign": tn_malignant,
        },
        "confusion_matrix_labels": ["malignant (0)", "benign (1)"],
        "confusion_matrix": cm.tolist(),
    }
    return evaluation, cm


def plot_confusion_matrix(
    cm: np.ndarray,
    target_names: dict[int, str],
    model_name: str,
    output_path: Path,
) -> None:
    """Save a clearly labeled confusion matrix heatmap for the held-out test set."""
    labels = [f"{target_names[0].capitalize()} (0)", f"{target_names[1].capitalize()} (1)"]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(f"Held-Out Test Confusion Matrix ({model_name})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# TASK 5 — MODEL SERIALIZATION (ARTIFACT EXPORT)
# Subtasks:
# [x] Save the complete fitted preprocessing + classifier pipeline with joblib.
# [x] Save model metadata and a valid 30-feature example input JSON.
#
# Implementation:


def save_model_and_metrics(
    pipeline: Pipeline,
    model_name: str,
    feature_names: list[str],
    target_names: dict[int, str],
    cv_df: pd.DataFrame,
    test_evaluation: dict[str, Any],
    cm: np.ndarray,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    base_dir: Path,
    artifacts_dir: Path,
    figures_dir: Path,
    metrics_dir: Path,
) -> None:
    """Persist the fitted pipeline, metadata, example input, metrics, and confusion matrix."""
    print("\n" + "=" * 72)
    print("TASK 5 — MODEL SERIALIZATION AND ARTIFACT EXPORT")
    print("=" * 72)

    cv_df.to_csv(metrics_dir / "cv_comparison.csv", index=False)
    with open(metrics_dir / "test_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(test_evaluation, f, indent=2)

    plot_confusion_matrix(cm, target_names, model_name, figures_dir / "confusion_matrix.png")

    model_path = artifacts_dir / "model.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Saved full preprocessing + classifier pipeline to: {model_path.relative_to(base_dir)}")

    metadata = {
        "model_name": model_name,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "target_names": {str(k): v for k, v in target_names.items()},
        "disclaimer": "Educational exercise only; not a clinically validated diagnostic tool.",
    }
    with open(artifacts_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    sample_values = [float(v) for v in X_test.iloc[0].tolist()]
    example_payload = {
        "description": "Valid 30-feature example from the held-out test set (index 0)",
        "true_label": int(y_test.iloc[0]),
        "true_class_name": target_names[int(y_test.iloc[0])],
        "feature_names": feature_names,
        "features": sample_values,
    }
    example_path = base_dir / "example_input.json"
    with open(example_path, "w", encoding="utf-8") as f:
        json.dump(example_payload, f, indent=2)
    print(f"Saved valid 30-feature example input to: {example_path.relative_to(base_dir)}")

