# Breast Cancer Classification (Set A)

> **Disclaimer:** This project is an **educational machine learning exercise** using scikit-learn's built-in Wisconsin Breast Cancer dataset. **It is not a clinically validated diagnostic tool** and must not be used for medical decision-making.

A complete, reproducible, leakage-safe binary classification pipeline (`0 = malignant`, `1 = benign`) built with Python and scikit-learn.

---

## Project Structure

```text
.
├── train.py                  # 8-step orchestrator for EDA, split, CV, evaluation, and export
├── eda.py                    # Task 1: dataset loading, quality checks, EDA outputs, and plots
├── modeling.py               # Tasks 2 & 3: stratified split, pipelines, 5-fold CV, selection
├── evaluation.py             # Tasks 4 & 5: held-out test evaluation, confusion matrix, joblib export
├── predict.py                # Task 5: CLI inference script with strict 30-feature validation
├── app.py                    # Task 5 bonus: FastAPI service exposing /health and POST /predict
├── example_input.json        # Valid 30-feature sample input for predict.py and /predict
├── requirements.txt          # Python dependencies
├── README.md                 # Documentation, results, decisions, and limitations
├── docs/
│   └── assignment_tasks/     # Task-wise Markdown documentation (Tasks 1–6)
├── artifacts/
│   ├── model.joblib          # Serialized preprocessing + classifier scikit-learn Pipeline
│   └── model_metadata.json   # Ordered feature names and target label mapping
├── figures/
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   └── confusion_matrix.png
└── metrics/
    ├── first_10_rows.csv
    ├── summary_statistics.csv
    ├── cv_comparison.csv
    └── test_evaluation.json
```

---

## System Requirements & Setup

- **Python:** 3.10 or later (verified on Python 3.12.10; no GPU required)
- **Dependencies:** listed in `requirements.txt` (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`)

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Exact Run Commands

### 1. Train, Cross-Validate, Evaluate, and Save Artifacts

```bash
python train.py
```

This runs exploratory data analysis, creates the stratified 80/20 split (`random_state=42`), runs 5-fold `StratifiedKFold(shuffle=True, random_state=42)` cross-validation on the training set, evaluates the selected model once on the held-out test set, and saves figures, metrics, `artifacts/model.joblib`, and `example_input.json`.

### 2. Run a Prediction (`predict.py`)

Using the provided valid 30-feature example JSON file:

```bash
python predict.py --input-file example_input.json
```

Or passing all 30 ordered numeric values directly on the command line:

```bash
python predict.py 19.55 28.77 133.6 1207.0 0.0926 0.2063 0.1784 0.1144 0.1893 0.06232 0.8426 1.199 7.158 106.4 0.006356 0.04765 0.03863 0.01519 0.01936 0.005252 25.05 36.27 178.6 1926.0 0.1281 0.5329 0.4251 0.1941 0.2818 0.1005
```

Add `--json` to print structured JSON output:

```bash
python predict.py --input-file example_input.json --json
```

`predict.py` strictly validates that exactly 30 finite numeric values are provided and rejects missing values (`None`, `NaN`, `inf`, empty/NA tokens) or non-numeric strings with a descriptive error and non-zero exit code.

### 3. Optional Bonus: Run the FastAPI `/predict` Service (`app.py`)

Start the API server:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Check health:

```bash
curl http://127.0.0.1:8000/health
```

Send a prediction request using `example_input.json`:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @example_input.json
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`. Invalid inputs (wrong feature count, `null`/`NaN`/missing values, or non-numeric values) return HTTP `422` with a clear validation detail.

---

## Dataset Source & Exploratory Summary

- **Source:** `sklearn.datasets.load_breast_cancer()` ([scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html))
- **Dimensions:** 569 samples, 30 numeric features, 1 binary target column
- **Target Labels:**
  - `0 = malignant`: 212 samples (`37.26%`)
  - `1 = benign`: 357 samples (`62.74%`)
- **Data Quality Checks:**
  - Missing values: `0`
  - Duplicate rows: `0` (deduplication is checked before splitting so identical records cannot leak between training and test sets; since 0 duplicates exist, no rows were dropped)
- **Tables & Visualizations:**
  - First 10 rows (all 30 features + target): `metrics/first_10_rows.csv` (also printed in full by `train.py`)
  - Summary statistics table (all 30 features): `metrics/summary_statistics.csv`
  - Class distribution: `figures/class_distribution.png`
  - Feature correlation heatmap: `figures/correlation_heatmap.png`

### Five Informative Features (Highest `|Pearson r|` with Target)

| Rank | Feature | `|r|` with Target | Mean (`malignant = 0`) | Mean (`benign = 1`) |
| --- | --- | ---: | ---: | ---: |
| 1 | `worst concave points` | 0.7936 | 0.1822 | 0.0744 |
| 2 | `worst perimeter` | 0.7829 | 141.3703 | 87.0059 |
| 3 | `mean concave points` | 0.7766 | 0.0880 | 0.0257 |
| 4 | `worst radius` | 0.7765 | 21.1348 | 13.3798 |
| 5 | `mean perimeter` | 0.7426 | 115.3654 | 78.0754 |

### Two Data-Supported Observations

1. **Larger, more irregular worst-case nuclei in malignant samples:** Across the strongest features, malignant tumors (`0`) have markedly higher averages than benign tumors (`1`), such as `worst perimeter` (`141.37` vs `87.01`) and `worst concave points` (`0.1822` vs `0.0744`).
2. **Strong geometric collinearity and moderate class imbalance:** Size-related measurements are highly correlated (e.g., `mean radius` vs `mean perimeter` $r = 0.9979$, `mean radius` vs `mean area` $r = 0.9874$, `worst radius` vs `worst perimeter` $r = 0.9937$), and the dataset has a 37.26% / 62.74% class split. This supports L2-regularized linear modeling (which handles correlated features stably once standardized) and tracking class-specific recall rather than accuracy alone.

---

## Preprocessing, Pipeline & Modeling Decisions

- **Train/Test Split:** Stratified 80/20 split with `random_state=42` (`455` training samples: 170 malignant, 285 benign; `114` held-out test samples: 42 malignant, 72 benign). The test set is used strictly once for final evaluation.
- **Leakage-Safe Preprocessing:** `StandardScaler()` is placed inside scikit-learn `Pipeline` objects for scale-sensitive models (`LogisticRegression`) so scaling parameters are fit only on training folds during cross-validation and never touch validation folds or the test set.
- **Model Choices:**
  - `DummyClassifier(strategy="most_frequent")`: sanity baseline predicting the majority class (`benign`).
  - `LogisticRegression(max_iter=1000, random_state=42)` with `StandardScaler`: interpretable linear classifier with calibrated probabilities, well suited to linearly separable/correlated continuous measurements when standardized and L2-regularized.
  - `RandomForestClassifier(n_estimators=200, random_state=42)` (no scaling required): non-linear tree ensemble included to test whether non-linear interactions improve over a linear boundary.

---

## Cross-Validation Results (5-Fold StratifiedKFold on Training Set)

Using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 455 training samples (full details in `metrics/cv_comparison.csv`):

| Model | Accuracy (Mean ± Std) | Malignant Recall (`0`) | Malignant Precision (`0`) | Malignant F1 (`0`) | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DummyBaseline` | 0.6264 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.3851 |
| `LogisticRegression` | **0.9780 ± 0.0098** | **0.9647 ± 0.0288** | **0.9770 ± 0.0214** | **0.9703 ± 0.0135** | **0.9764** |
| `RandomForest` | 0.9626 ± 0.0179 | 0.9529 ± 0.0300 | 0.9493 ± 0.0405 | 0.9503 ± 0.0229 | 0.9602 |

**Selection Logic:** `LogisticRegression` was selected because it outperforms `RandomForest` on the primary clinical-safety metric (**malignant recall:** `0.9647` vs `0.9529`), achieves higher **macro F1** (`0.9764` vs `0.9602`) and **accuracy** (`0.9780` vs `0.9626`), and exhibits lower cross-fold variance.

---

## Final Held-Out Test Evaluation & Error Analysis

Evaluated once on the 114 held-out test samples (`metrics/test_evaluation.json`):

- **Accuracy:** `0.9825` (`112 / 114`)
- **Macro F1:** `0.9812` | **Weighted F1:** `0.9825`
- **Malignant (`label 0`):** Precision = `0.9762`, **Recall = `0.9762` (`41 / 42`)**, F1 = `0.9762`
- **Benign (`label 1`):** Precision = `0.9861`, Recall = `0.9861` (`71 / 72`), F1 = `0.9861`

### Labeled Confusion Matrix (`figures/confusion_matrix.png`)

| | Predicted Malignant (`0`) | Predicted Benign (`1`) |
| --- | ---: | ---: |
| **True Malignant (`0`)** | 41 | 1 |
| **True Benign (`1`)** | 1 | 71 |

- **Malignant recall (`label 0`):** `0.9762` (`41 / 42`)
- **Malignant cases predicted benign (missed malignancies):** `1`
- **Benign cases predicted malignant (false alarms):** `1`

### Why High Overall Accuracy Can Still Be Unsafe for Clinical Screening

Overall accuracy weights every error equally and is dominated by the majority class. For example, `DummyBaseline` achieves `62.64%` accuracy while missing **100% of malignant tumors** (`malignant recall = 0.0000`). Even at `98%` overall accuracy, if errors are concentrated as false negatives on the minority malignant class, patients with cancer receive false reassurance and delayed treatment. Therefore, model selection must prioritize **malignant recall** and explicit error-cost analysis over headline accuracy alone.

---

## Special Reasoning: Malignant Recall vs. Benign False Alarms

**Does optimizing for malignant recall increase benign false alarms?**
Generally, **yes**. When you lower the malignant probability threshold (e.g., flagging `malignant` whenever $P(\text{malignant}) \ge 0.30$ instead of $0.50$) or increase class weight for malignant cases (`label 0`), the model flags more borderline cases as malignant. This catches more true malignancies (increasing malignant recall and reducing missed cancers), while simultaneously classifying more borderline benign cases as malignant (increasing benign false alarms and lowering malignant precision / benign specificity).

**How to monitor this trade-off:**
1. **Threshold & Curve Analysis (Validation Only):** Inspect the Precision-Recall curve for `label 0` and plot malignant recall vs. benign false-alarm rate across probability thresholds to choose an operating point aligned with clinical follow-up capacity.
2. **Cost-Weighted & Recall-Focused Metrics:** Track malignant recall (`label 0`), benign false-alarm rate (`FP_malignant / total_benign`), malignant precision, and $F_\beta$ (such as $F_2$, which weights recall higher than precision) together—never accuracy in isolation.
3. **Post-Deployment Calibration & Audit:** Monitor probability calibration, drift in input feature distributions, and downstream biopsy confirmation rates vs. interval-cancer (missed malignancy) audits under clinician oversight.

---

## Known Limitations

1. **Not clinically validated:** Trained on a static historical benchmark dataset (`n = 569`) from digitized fine-needle aspirate (FNA) images; it is strictly for educational demonstration.
2. **Small sample size & cohort scope:** Performance on 114 test samples may not generalize across different imaging equipment, clinical sites, staining protocols, or patient demographics.
3. **No probability threshold tuning or subgroup audit:** Uses the default `0.50` decision boundary and lacks patient-level metadata to audit subgroup fairness.

---

## AI Assistance Disclosure

Substantive AI assistance (Antigravity / Gemini) was used to structure, refactor, implement, and verify the Python modules (`train.py`, `eda.py`, `modeling.py`, `evaluation.py`, `predict.py`, `app.py`), `README.md`, and `docs/assignment_tasks/`. All generated code, pipeline logic, metrics, figures, CLI predictions, and API responses were executed and verified directly against the workspace outputs.

