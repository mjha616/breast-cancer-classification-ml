# Task 6: README and Reproducibility (5 Marks)

## 1. What the Assignment PDF Requires

From [Set_A_Breast_Cancer_Candidate_Assignment.pdf](../../Set_A_Breast_Cancer_Candidate_Assignment.pdf) (Pages 1–3):

- Include **system requirements** and **dependency installation instructions** (`requirements.txt`).
- Include the **exact commands** to run training and make a new prediction (plus valid example input).
- Document **dataset source**, **cross-validation results**, **final metrics**, **decisions**, and **known limitations**.
- Disclose **substantive AI assistance** and ensure the solution is easy for a candidate to explain.

## 2. How the Project Implements It

1. Lists dependencies in `requirements.txt` (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `fastapi`, `uvicorn`).
2. Documents Python 3.10+ requirement (verified on Python 3.12.10, no GPU required) and `pip install -r requirements.txt`.
3. Provides exact copy-pasteable commands for `python train.py`, `python predict.py --input-file example_input.json`, 30-argument positional `python predict.py ...`, `--json`, and `uvicorn app:app --host 127.0.0.1 --port 8000` with `curl` commands for `/health` and `/predict`.
4. Documents the `load_breast_cancer()` source URL, dataset dimensions, top 5 features, two observations, preprocessing/modeling choices, 5-fold CV table, held-out test metrics, confusion matrix, unsafe-accuracy discussion, special reasoning question, three known limitations (educational disclaimer, small cohort scope, default threshold/no subgroup audit), and AI assistance disclosure.

## 3. Where It Is Implemented

- [README.md](../../README.md#L1-L218):
  - Disclaimer & project structure: [README.md](../../README.md#L3-L36)
  - System requirements & setup: [README.md](../../README.md#L40-L49)
  - Exact run commands (train, CLI predict, FastAPI): [README.md](../../README.md#L53-L107)
  - Dataset source & EDA summary: [README.md](../../README.md#L111-L140)
  - Preprocessing, modeling decisions & CV table: [README.md](../../README.md#L144-L165)
  - Held-out test evaluation & clinical reasoning: [README.md](../../README.md#L169-L203)
  - Known limitations & AI disclosure: [README.md](../../README.md#L207-L217)
- [requirements.txt](../../requirements.txt#L1-L9)
- [example_input.json](../../example_input.json#L1-L69)

## 4. Inputs and Outputs

- **Inputs:** Refactored Python modules (`train.py`, `eda.py`, `modeling.py`, `evaluation.py`, `predict.py`, `app.py`) and generated metrics/artifacts.
- **Outputs:** [README.md](../../README.md), [requirements.txt](../../requirements.txt), and [example_input.json](../../example_input.json) matching actual behavior and metrics.

## 5. How to Verify It

Run the documented commands from [README.md](../../README.md#L53-L107):

```bash
python train.py
python predict.py --input-file example_input.json
python predict.py 19.55 28.77 133.6 1207.0 0.0926 0.2063 0.1784 0.1144 0.1893 0.06232 0.8426 1.199 7.158 106.4 0.006356 0.04765 0.03863 0.01519 0.01936 0.005252 25.05 36.27 178.6 1926.0 0.1281 0.5329 0.4251 0.1941 0.2818 0.1005
```

Verified:
- `python train.py` exited with code `0` and produced metrics matching [README.md](../../README.md#L159-L187).
- `python predict.py --input-file example_input.json`, `--json`, and the 30-value positional command exited with code `0` and predicted `0 (malignant)`.
- Live `uvicorn app:app` `/health` and `/predict` matched the documented FastAPI endpoints.
- Note: `pip install -r requirements.txt` was not re-run from scratch because all packages in `requirements.txt` were already installed in the Python 3.12.10 environment.

## 6. Completion Status

**Status:** `Verified complete`

- **Evidence:** [README.md](../../README.md), [requirements.txt](../../requirements.txt), and [example_input.json](../../example_input.json) match the refactored modules, documented commands, CV/test numbers, limitations, and AI disclosure.
