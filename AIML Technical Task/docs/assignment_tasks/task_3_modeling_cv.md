# Task 3: Model Development and Cross-Validation (15 Marks)

## 1. What the Assignment PDF Requires

From [Set_A_Breast_Cancer_Candidate_Assignment.pdf](../../Set_A_Breast_Cancer_Candidate_Assignment.pdf) (Pages 1–2):

- Train a **dummy baseline** and **two ML classifiers**.
- Use **5-fold `StratifiedKFold(shuffle=True, random_state=42)`** on training data only, keeping preprocessing inside CV.
- Compare the **mean cross-validation score** of each model and state the **selection logic**.

## 2. How the Project Implements It

1. `build_candidate_pipelines()` constructs three pipelines:
   - `DummyBaseline`: `DummyClassifier(strategy="most_frequent")`
   - `LogisticRegression`: `StandardScaler()` + `LogisticRegression(max_iter=1000, random_state=42)`
   - `RandomForest`: `RandomForestClassifier(n_estimators=200, random_state=42)`
2. `run_cross_validation()` evaluates all three pipelines on `X_train, y_train` (`455` samples) using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` across `accuracy`, `f1_macro`, and per-class precision/recall/F1 (`pos_label=0` malignant and `pos_label=1` benign).
3. `select_and_fit_model()` excludes `DummyBaseline`, ranks ML candidates by `recall_malignant_mean` first, then `f1_macro_mean` and `accuracy_mean`, logs the selection rationale, and fits the selected `Pipeline` on full `X_train, y_train`.

## 3. Where It Is Implemented

- [train.py](../../train.py#L33) — `N_SPLITS = 5`
- [train.py](../../train.py#L62-L76) — Steps 4–6 in `main()`
- [modeling.py](../../modeling.py#L65-L170):
  - `build_candidate_pipelines()`: [modeling.py](../../modeling.py#L65-L85)
  - `# TASK 3 — MODEL DEVELOPMENT AND CROSS-VALIDATION`: [modeling.py](../../modeling.py#L88-L170)
  - `run_cross_validation()`: [modeling.py](../../modeling.py#L97-L144)
  - `select_and_fit_model()`: [modeling.py](../../modeling.py#L147-L170)
- Documented in [README.md](../../README.md#L148-L165)

## 4. Inputs and Outputs

- **Input:** `X_train` (`455 × 30`), `y_train` (`455` labels: `170` malignant, `285` benign).
- **Output:** [metrics/cv_comparison.csv](../../metrics/cv_comparison.csv) with observed 5-fold CV results:

| Model | Accuracy (Mean ± Std) | Malignant Recall (`0`) | Malignant Precision (`0`) | Malignant F1 (`0`) | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DummyBaseline` | `0.6264 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.3851` |
| `LogisticRegression` | `0.9780 ± 0.0098` | `0.9647 ± 0.0288` | `0.9770 ± 0.0214` | `0.9703 ± 0.0135` | `0.9764` |
| `RandomForest` | `0.9626 ± 0.0179` | `0.9529 ± 0.0300` | `0.9493 ± 0.0405` | `0.9503 ± 0.0229` | `0.9602` |

- **Selected model:** `LogisticRegression` (highest malignant recall `0.9647`, macro F1 `0.9764`, and accuracy `0.9780`, with lower fold-to-fold variance).

## 5. How to Verify It

Run `python train.py` and inspect [metrics/cv_comparison.csv](../../metrics/cv_comparison.csv):

```bash
python train.py
```

Expected output prints the 3-model CV table and selection statement matching [metrics/cv_comparison.csv](../../metrics/cv_comparison.csv).

## 6. Completion Status

**Status:** `Verified complete`

- **Evidence:** [modeling.py](../../modeling.py#L65-L170) and [metrics/cv_comparison.csv](../../metrics/cv_comparison.csv) confirm the dummy baseline, two justified classifiers, exact `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` execution on training data only, and explicit malignant-recall-first selection logic.
