# Task 5: Model Serialization and Inference (10 Marks + 5 Bonus Marks)

## 1. What the Assignment PDF Requires

From [Set_A_Breast_Cancer_Candidate_Assignment.pdf](../../Set_A_Breast_Cancer_Candidate_Assignment.pdf) (Pages 2–3):

- Save the **complete preprocessing + classifier pipeline** using `joblib`.
- Implement `predict.py` to accept **exactly 30 ordered numerical values** and return the **predicted class and class probabilities**.
- Validate **incorrect feature count**, **missing values**, and **non-numeric inputs**.
- Include at least one **valid example input**.
- **Optional bonus (+5 marks):** Working FastAPI `/predict` endpoint.

## 2. How the Project Implements It

1. **Artifact Export (`evaluation.py`):** `save_model_and_metrics()` serializes the fitted `Pipeline` to `artifacts/model.joblib` via `joblib.dump()`, writes `artifacts/model_metadata.json`, and saves `example_input.json` (the 30 features from `X_test.iloc[0]`).
2. **CLI Inference & Validation (`predict.py`):**
   - `extract_cli_raw_values()` reads 30 inputs from positional CLI values, `--values "v1,v2,..."`, or `--input-file <path.json>` (`[...]` or `{"features": [...]}`).
   - `validate_features()` checks exact length (`== 30`).
   - `parse_single_numeric_value()` rejects `None`, booleans (`bool`), empty/missing tokens (`""`, `"na"`, `"n/a"`, `"nan"`, `"none"`, `"null"`), unparseable strings, and non-finite floats (`NaN`, `inf`, `-inf`).
   - `predict_sample()` loads the pipeline through `load_pipeline_cached()` (`@lru_cache`), preserves column ordering with `pd.DataFrame` when `feature_names_in_` is available, and returns predicted class + class probabilities.
3. **Optional FastAPI `/predict` Bonus (`app.py`):**
   - Preloads the cached pipeline at startup and exposes `GET /health` and `POST /predict`.
   - Delegates validation and prediction to `predict.py`'s `predict_sample()`, returning HTTP `422` on `InputValidationError` and HTTP `503` if the model artifact is missing.

## 3. Where It Is Implemented

- [train.py](../../train.py#L87-L102) — Step 8 calls `save_model_and_metrics()`
- [evaluation.py](../../evaluation.py#L167-L226) — `# TASK 5 — MODEL SERIALIZATION (ARTIFACT EXPORT)`: `save_model_and_metrics()`
- [predict.py](../../predict.py#L36-L285) — `# TASK 5 — MODEL SERIALIZATION AND INFERENCE`:
  - `parse_single_numeric_value()` & `validate_features()`: [predict.py](../../predict.py#L45-L96)
  - `load_raw_values_from_file()`, `parse_cli_values()`, `load_feature_names()`: [predict.py](../../predict.py#L99-L144)
  - `load_pipeline_cached()` & `predict_sample()`: [predict.py](../../predict.py#L148-L190)
  - `extract_cli_raw_values()`, `format_prediction_output()`, `build_arg_parser()`, `main()`: [predict.py](../../predict.py#L193-L285)
- [app.py](../../app.py#L34-L106) — `# TASK 5 (OPTIONAL BONUS) — FASTAPI /predict ENDPOINT`:
  - `PredictRequest`, `PredictResponse`: [app.py](../../app.py#L42-L67)
  - `health_check()` (`GET /health`) & `predict()` (`POST /predict`): [app.py](../../app.py#L85-L106)

## 4. Inputs and Outputs

- **Artifacts & Example Input:**
  - [artifacts/model.joblib](../../artifacts/model.joblib)
  - [artifacts/model_metadata.json](../../artifacts/model_metadata.json)
  - [example_input.json](../../example_input.json) (`true_label: 0`, `true_class_name: "malignant"`)
- **Observed CLI Output (`python predict.py --input-file example_input.json`):**
  - `Predicted class : 0 (malignant)`
  - `malignant : 1.000000 (100.00%)`
  - `benign    : 0.000000 (0.00%)`
- **Observed FastAPI `POST /predict` Output (HTTP `200`):**
  - `{"predicted_class":0,"predicted_label":"malignant","class_probabilities":{"malignant":0.9999999411175814,"benign":5.8882418607059194e-8},"probabilities_by_index":{"0":0.9999999411175814,"1":5.8882418607059194e-8},"disclaimer":"Educational exercise only; not a clinically validated diagnostic tool."}`

## 5. How to Verify It

Run CLI predictions (verified with exit code `0`):

```bash
python predict.py --input-file example_input.json
python predict.py --input-file example_input.json --json
```

Verified CLI validation rejections (all exited with code `1`):
- `29` values -> `Invalid feature count: expected exactly 30 ordered numeric values, but received 29.`
- `31` values -> `Invalid feature count: expected exactly 30 ordered numeric values, but received 31.`
- `nan` -> `Missing value at feature position 30 (1-based): 'nan'.`
- Empty token in `--values` -> `Missing value at feature position 11 (1-based): ''.`
- `'abc'` -> `Non-numeric value at feature position 30 (1-based): 'abc'.`

Verified live `uvicorn app:app --host 127.0.0.1 --port 8012` HTTP probes:
- `GET /health` -> HTTP `200`
- `POST /predict` with `example_input.json` -> HTTP `200` (`predicted_class: 0`)
- `POST /predict` with `29` values, `null`, `true`, and `'abc'` -> HTTP `422`

## 6. Completion Status

**Status:** `Verified complete`

- **Evidence:** Serialized `Pipeline` ([artifacts/model.joblib](../../artifacts/model.joblib)), CLI validation/prediction ([predict.py](../../predict.py)), and live FastAPI `/predict` + `/health` ([app.py](../../app.py)) all executed and passed valid and invalid input checks after refactoring. (CLI note: `argparse` interprets leading `-` args as flags, so hypothetical negative numbers on CLI would use `--values` or `--input-file`; all 30 dataset features are non-negative.)
