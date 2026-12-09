# Task 4: Evaluation and Error Analysis (15 Marks)

## 1. What the Assignment PDF Requires

From [Set_A_Breast_Cancer_Candidate_Assignment.pdf](../../Set_A_Breast_Cancer_Candidate_Assignment.pdf) (Pages 2–3):

- Report **held-out test accuracy, precision, recall, and F1**; include a **labeled confusion matrix**.
- Explicitly calculate **recall for the malignant class (`label 0`)** and the **number of malignant cases predicted benign**.
- Explain **why a high overall accuracy may still be unsafe** for a clinical screening use case.
- **Choose a model using the relevant error costs**, not accuracy alone.
- Answer the **Special Reasoning Question**: explain whether optimizing for malignant recall increases benign false alarms and how to monitor that trade-off.

## 2. How the Project Implements It

1. `evaluate_on_test_set()` runs `pipeline.predict(X_test)` once on the held-out test set (`114` samples) using the pipeline fitted on `X_train` in Step 6.
2. Computes `confusion_matrix(y_test, y_pred, labels=[0, 1])` and explicitly extracts:
   - `tp_malignant = cm[0, 0]` (`41`): True Malignant (`0`) predicted Malignant (`0`)
   - `fn_malignant = cm[0, 1]` (`1`): True Malignant (`0`) predicted Benign (`1`) — missed malignancy
   - `fp_malignant = cm[1, 0]` (`1`): True Benign (`1`) predicted Malignant (`0`) — benign false alarm
   - `tn_malignant = cm[1, 1]` (`71`): True Benign (`1`) predicted Benign (`1`)
3. Prints overall accuracy, macro/weighted F1, per-class precision/recall/F1, `classification_report`, labeled `2x2` confusion matrix, and explicit malignant recall + missed-malignant count.
4. `save_model_and_metrics()` saves `figures/confusion_matrix.png` (via `plot_confusion_matrix()`) and `metrics/test_evaluation.json`.
5. [README.md](../../README.md) explains why overall accuracy alone is unsafe (contrasting `DummyBaseline`'s `62.64%` accuracy with `0.0000` malignant recall) and answers the special reasoning question on threshold/class-weight trade-offs and PR/ROC/$F_\beta$/calibration monitoring.

## 3. Where It Is Implemented

- [train.py](../../train.py#L78-L102) — Steps 7 & 8 in `main()`
- [evaluation.py](../../evaluation.py#L32-L164) — `# TASK 4 — EVALUATION AND ERROR ANALYSIS`:
  - `evaluate_on_test_set()`: [evaluation.py](../../evaluation.py#L41-L136)
  - `plot_confusion_matrix()`: [evaluation.py](../../evaluation.py#L139-L164)
- Error-cost selection logic: `select_and_fit_model()` in [modeling.py](../../modeling.py#L147-L170)
- Analysis & special reasoning question: [README.md](../../README.md#L169-L205)

## 4. Inputs and Outputs

- **Input:** Fitted `LogisticRegression` `Pipeline` and held-out `X_test`/`y_test` (`114` samples: `42` malignant, `72` benign).
- **Outputs:**
  - [figures/confusion_matrix.png](../../figures/confusion_matrix.png)
  - [metrics/test_evaluation.json](../../metrics/test_evaluation.json) with exact observed metrics:
    - **Accuracy:** `0.9825` (`0.9824561403508771`, `112/114` correct)
    - **Macro F1:** `0.9812` (`0.9811507936507937`) | **Weighted F1:** `0.9825` (`0.9824561403508771`)
    - **Malignant (`label 0`):** Precision `0.9762`, **Recall `0.9762` (`41/42`)**, F1 `0.9762`
    - **Benign (`label 1`):** Precision `0.9861`, Recall `0.9861` (`71/72`), F1 `0.9861`
    - **Malignant cases predicted benign:** `1`
    - **Benign cases predicted malignant (false alarms):** `1`
    - **Confusion matrix (`[malignant (0), benign (1)]`):** `[[41, 1], [1, 71]]`

## 5. How to Verify It

Run `python train.py` and inspect [metrics/test_evaluation.json](../../metrics/test_evaluation.json) and [figures/confusion_matrix.png](../../figures/confusion_matrix.png):

```bash
python train.py
```

Observed stdout prints per-class metrics, `classification_report`, labeled confusion matrix, `Recall for malignant class (label 0): 0.9762 (41/42)`, and `Malignant cases predicted benign (false negatives for malignancy): 1`.

## 6. Completion Status

**Status:** `Verified complete`

- **Evidence:** All held-out metrics, labeled confusion matrix outputs, explicit malignant recall (`0.9762`), missed malignant count (`1`), error-cost selection rationale, unsafe-accuracy discussion, and recall-vs-false-alarm reasoning are verified in [evaluation.py](../../evaluation.py#L41-L164), [modeling.py](../../modeling.py#L147-L170), [metrics/test_evaluation.json](../../metrics/test_evaluation.json), [figures/confusion_matrix.png](../../figures/confusion_matrix.png), and [README.md](../../README.md#L169-L205).
