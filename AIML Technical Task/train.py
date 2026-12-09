"""Training pipeline orchestrator for Set A: Breast Cancer Classification.

Coordinates the eight workflow stages across focused helper modules:
1. Create output directories
2. Load data and perform EDA (eda.py)
3. Split the data into stratified train/test sets (modeling.py)
4. Build leakage-safe preprocessing/model pipelines (modeling.py)
5. Run 5-fold stratified cross-validation and compare models (modeling.py)
6. Select and fit the final model on training data (modeling.py)
7. Evaluate once on the held-out test set (evaluation.py)
8. Save the fitted pipeline, metrics, example input, and figures (eda.py, evaluation.py)

Educational exercise only; not a clinically validated diagnostic tool.
"""

from __future__ import annotations

from pathlib import Path

from eda import run_eda, save_eda_outputs
from evaluation import evaluate_on_test_set, save_model_and_metrics
from modeling import (
    build_candidate_pipelines,
    run_cross_validation,
    select_and_fit_model,
    split_stratified_data,
)


RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
FIGURES_DIR = BASE_DIR / "figures"
METRICS_DIR = BASE_DIR / "metrics"


def ensure_directories(directories: tuple[Path, ...]) -> None:
    """Create output directories if they do not already exist."""
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def main() -> None:
    """Execute the end-to-end training, validation, evaluation, and export workflow."""
    # 1. Create output directories.
    ensure_directories((ARTIFACTS_DIR, FIGURES_DIR, METRICS_DIR))

    # 2. Load data and perform EDA (Task 1).
    eda_results = run_eda()

    # 3. Split the data with an 80/20 stratified split (Task 2).
    X_train, X_test, y_train, y_test = split_stratified_data(
        eda_results.dataframe,
        eda_results.feature_names,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # 4. Build preprocessing and model pipelines (Task 2 & Task 3).
    pipelines = build_candidate_pipelines(random_state=RANDOM_STATE)

    # 5. Run 5-fold stratified cross-validation on training data only (Task 3).
    cv_df = run_cross_validation(
        X_train,
        y_train,
        pipelines,
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE,
    )

    # 6. Select the final model by clinical error cost and fit on X_train (Task 3 & Task 4).
    selected_name, final_pipeline = select_and_fit_model(cv_df, pipelines, X_train, y_train)

    # 7. Evaluate the fitted pipeline once on the held-out test set (Task 4).
    test_evaluation, cm = evaluate_on_test_set(
        final_pipeline,
        selected_name,
        X_test,
        y_test,
        eda_results.target_names,
    )

    # 8. Save all EDA outputs, pipeline, metrics, figures, and example input (Task 1 & Task 5).
    save_eda_outputs(eda_results, FIGURES_DIR, METRICS_DIR)
    save_model_and_metrics(
        pipeline=final_pipeline,
        model_name=selected_name,
        feature_names=eda_results.feature_names,
        target_names=eda_results.target_names,
        cv_df=cv_df,
        test_evaluation=test_evaluation,
        cm=cm,
        X_test=X_test,
        y_test=y_test,
        base_dir=BASE_DIR,
        artifacts_dir=ARTIFACTS_DIR,
        figures_dir=FIGURES_DIR,
        metrics_dir=METRICS_DIR,
    )
    print("\nTraining workflow completed successfully.")


if __name__ == "__main__":
    main()
