# Task 2: Preprocessing and Split (10 Marks)

## 1. What the Assignment PDF Requires

From [Set_A_Breast_Cancer_Candidate_Assignment.pdf](../../Set_A_Breast_Cancer_Candidate_Assignment.pdf) (Pages 1–2):

- Create an **80/20 stratified train/test split** with `random_state=42`.
- Use the held-out test set **only for final evaluation**.
- **Scale numerical features** for algorithms requiring standardization.
- Fit transformations **using training data only**, preferably inside scikit-learn `Pipeline` objects so cross-validation and test evaluation do not leak information.

## 2. How the Project Implements It

1. `split_stratified_data()` separates `X = df[feature_names]` and `y = df["target"]`, then calls `train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)` (`455` train / `114` test).
2. `build_candidate_pipelines()` wraps preprocessing inside scikit-learn `Pipeline` objects:
   - `LogisticRegression` includes `("scaler", StandardScaler())` before `("classifier", LogisticRegression(...))` because linear models with L2 regularization depend on feature scale.
   - `RandomForest` and `DummyBaseline` omit `StandardScaler` because tree splits and majority-class counting are scale-invariant.
3. During CV and final training, `StandardScaler` fits strictly on training folds / `X_train` and never sees validation folds or `X_test`.

## 3. Where It Is Implemented

- [train.py](../../train.py#L31-L32) — `RANDOM_STATE = 42`, `TEST_SIZE = 0.20`
- [train.py](../../train.py#L54-L64) — Steps 3 & 4 in `main()`
- [modeling.py](../../modeling.py#L20-L85) — `# TASK 2 — PREPROCESSING AND SPLIT`:
  - `split_stratified_data()`: [modeling.py](../../modeling.py#L29-L62)
  - `build_candidate_pipelines()`: [modeling.py](../../modeling.py#L65-L85)
- Documented in [README.md](../../README.md#L144-L152)

## 4. Inputs and Outputs

- **Input:** Explored `DataFrame` (`569` samples, `30` features + `target`).
- **Outputs:**
  - `X_train`, `y_train`: `455` samples (`170` malignant `0`, `285` benign `1`).
  - `X_test`, `y_test`: `114` samples (`42` malignant `0`, `72` benign `1`).
  - Serialized `Pipeline` in [artifacts/model.joblib](../../artifacts/model.joblib) with steps `[('scaler', StandardScaler()), ('classifier', LogisticRegression(max_iter=1000, random_state=42))]`.

## 5. How to Verify It

Run `python train.py` and verify the split counts and serialized pipeline steps:

```bash
python train.py
python -c "import joblib; p = joblib.load('artifacts/model.joblib'); print(p.steps)"
```

Observed results:
- `Training set: 455 samples | Malignant (0): 170, Benign (1): 285`
- `Held-out test set: 114 samples | Malignant (0): 42, Benign (1): 72`
- `p.steps` matches `[('scaler', StandardScaler()), ('classifier', LogisticRegression(max_iter=1000, random_state=42))]`.

## 6. Completion Status

**Status:** `Verified complete`

- **Evidence:** [modeling.py](../../modeling.py#L29-L85) enforces the exact 80/20 stratified split with `random_state=42`, encapsulates `StandardScaler` inside the `LogisticRegression` `Pipeline`, and keeps `X_test`/`y_test` untouched until Step 7 (`evaluate_on_test_set()` in [train.py](../../train.py#L79-L85)).
