# Task 1: Data Exploration (15 Marks)

## 1. What the Assignment PDF Requires

From [Set_A_Breast_Cancer_Candidate_Assignment.pdf](../../Set_A_Breast_Cancer_Candidate_Assignment.pdf) (Pages 1–2):

- Load `sklearn.datasets.load_breast_cancer()` into a Pandas `DataFrame`.
- Display **10 rows**, **dimensions**, **summary statistics**, and **target labels** (`0 = malignant`, `1 = benign`).
- Report **missing values** and **duplicate rows**, and explain how any duplicates were handled.
- Visualize **class distribution** and a **feature-correlation heatmap**.
- Identify **five informative features** and write **two observations** supported by the data.

## 2. How the Project Implements It

1. `load_breast_cancer_dataframe()` loads `load_breast_cancer(as_frame=True)` (`569` rows × `31` columns: `30` numeric features + `target`).
2. `display_dataset_overview()` prints dimensions, target labels (`{0: 'malignant', 1: 'benign'}`), **all 10 first rows with all 30 features + target** (using `pd.option_context("display.max_columns", None, "display.width", 120, "display.precision", 4)`), **all 30 features' summary statistics** (`describe().T` with all 8 columns), and class counts/percentages (`212` / `37.26%` malignant, `357` / `62.74%` benign).
3. `check_and_handle_duplicates()` reports total missing values (`0`) and duplicate rows (`0`), dropping any duplicates prior to splitting so identical records cannot leak across train/test splits.
4. `report_informative_features_and_observations()` ranks features by `|Pearson r|` with `target`, prints the top 5 with class means, and prints two data-supported observations (worst-case nuclear size/concavity separation and geometric collinearity + moderate imbalance).
5. `save_eda_outputs()` exports `metrics/first_10_rows.csv` (complete 10×31 table), `metrics/summary_statistics.csv`, `figures/class_distribution.png`, and `figures/correlation_heatmap.png`.

## 3. Where It Is Implemented

- [eda.py](../../eda.py#L34-L244) — `# TASK 1 — DATA EXPLORATION`:
  - `EDAResults`: [eda.py](../../eda.py#L23-L31)
  - `load_breast_cancer_dataframe()`: [eda.py](../../eda.py#L44-L50)
  - `check_and_handle_duplicates()`: [eda.py](../../eda.py#L53-L72)
  - `display_dataset_overview()`: [eda.py](../../eda.py#L75-L124)
  - `report_informative_features_and_observations()`: [eda.py](../../eda.py#L127-L165)
  - `run_eda()`: [eda.py](../../eda.py#L168-L181)
  - `save_eda_outputs()`, `_plot_class_distribution()`, `_plot_correlation_heatmap()`: [eda.py](../../eda.py#L184-L244)
- Orchestrated in [train.py](../../train.py#L51-L88) (Step 2 `run_eda()` and Step 8 `save_eda_outputs()`)
- Summarized in [README.md](../../README.md#L111-L140)

## 4. Inputs and Outputs

- **Input:** Built-in `sklearn.datasets.load_breast_cancer(as_frame=True)` (`569` samples, `30` features, `0` missing, `0` duplicates).
- **Outputs:**
  - [metrics/first_10_rows.csv](../../metrics/first_10_rows.csv) — complete 10-row × 31-column table (all 30 features + `target`).
  - [metrics/summary_statistics.csv](../../metrics/summary_statistics.csv) — full 30-feature summary table (`count`, `mean`, `std`, `min`, `25%`, `50%`, `75%`, `max`).
  - [figures/class_distribution.png](../../figures/class_distribution.png) — class bar chart (`212 (37.3%)` malignant vs. `357 (62.7%)` benign).
  - [figures/correlation_heatmap.png](../../figures/correlation_heatmap.png) — 30×30 Pearson correlation heatmap.
  - **Top 5 informative features (`|r|` with `target`):**
    1. `worst concave points`: `0.7936` (mean malignant `0.1822` vs. benign `0.0744`)
    2. `worst perimeter`: `0.7829` (mean malignant `141.3703` vs. benign `87.0059`)
    3. `mean concave points`: `0.7766` (mean malignant `0.0880` vs. benign `0.0257`)
    4. `worst radius`: `0.7765` (mean malignant `21.1348` vs. benign `13.3798`)
    5. `mean perimeter`: `0.7426` (mean malignant `115.3654` vs. benign `78.0754`)

## 5. How to Verify It

Run the training script (verified on the refactored codebase with exit code `0`):

```bash
python train.py
```

Observed results:
- Stdout prints dimensions (`569 rows x 31 columns`), target labels, all 30 features + target for the first 10 rows, all 30 features' summary statistics, missing/duplicate counts (`0`/`0`), top 5 features, and two observations.
- [metrics/first_10_rows.csv](../../metrics/first_10_rows.csv) (`11` lines including header), [metrics/summary_statistics.csv](../../metrics/summary_statistics.csv), [figures/class_distribution.png](../../figures/class_distribution.png), and [figures/correlation_heatmap.png](../../figures/correlation_heatmap.png) are generated.

## 6. Completion Status

**Status:** `Verified complete`

- **Evidence:** Both stdout (via `display_dataset_overview()` in [eda.py](../../eda.py#L75-L124)) and saved artifacts ([metrics/first_10_rows.csv](../../metrics/first_10_rows.csv) and [metrics/summary_statistics.csv](../../metrics/summary_statistics.csv)) display all 30 features + target for the first 10 rows and full summary statistics, alongside missing/duplicate handling, plots, top 5 features, and two quantitative observations. (Note: Task 1 EDA correlations are computed on the full 569-row dataset strictly for descriptive exploration and are not used in feature selection or model fitting.)
