# Set A: Breast Cancer Classification — Task-Wise Documentation

This directory documents how each technical requirement in [Set_A_Breast_Cancer_Candidate_Assignment.pdf](../../Set_A_Breast_Cancer_Candidate_Assignment.pdf) is implemented and verified in this repository.

> **Scope & Timing Note:** The assignment PDF specifies a **180-minute** time limit (70 core marks + up to 5 optional FastAPI bonus marks), while the candidate session time limit was **90 minutes**. All core tasks and the optional FastAPI `/predict` bonus are implemented and verified.
>
> **Educational Disclaimer:** This project uses `sklearn.datasets.load_breast_cancer()` as an educational ML exercise and is **not a clinically validated diagnostic tool**.

## Task Documents

| Task | Topic | Marks | Status | Document |
| --- | --- | ---: | --- | --- |
| Task 1 | Data Exploration | 15 | `Verified complete` | [task_1_eda.md](./task_1_eda.md) |
| Task 2 | Preprocessing and Split | 10 | `Verified complete` | [task_2_preprocessing_split.md](./task_2_preprocessing_split.md) |
| Task 3 | Model Development and Cross-Validation | 15 | `Verified complete` | [task_3_modeling_cv.md](./task_3_modeling_cv.md) |
| Task 4 | Evaluation and Error Analysis | 15 | `Verified complete` | [task_4_evaluation.md](./task_4_evaluation.md) |
| Task 5 | Model Serialization and Inference (+ FastAPI bonus) | 10 (+5) | `Verified complete` | [task_5_serialization_inference.md](./task_5_serialization_inference.md) |
| Task 6 | README and Reproducibility | 5 | `Verified complete` | [task_6_reproducibility.md](./task_6_reproducibility.md) |

## Key Project Files

- 8-step training orchestrator: [train.py](../../train.py)
- Task 1 EDA module: [eda.py](../../eda.py)
- Tasks 2 & 3 splitting, pipelines, CV, and model selection: [modeling.py](../../modeling.py)
- Tasks 4 & 5 test evaluation and artifact serialization: [evaluation.py](../../evaluation.py)
- Task 5 CLI inference & validation: [predict.py](../../predict.py)
- Task 5 optional FastAPI inference server: [app.py](../../app.py)
- Project README: [README.md](../../README.md)
- Dependencies: [requirements.txt](../../requirements.txt)
- Valid 30-feature example input: [example_input.json](../../example_input.json)
- Serialized pipeline & metadata: [artifacts/model.joblib](../../artifacts/model.joblib), [artifacts/model_metadata.json](../../artifacts/model_metadata.json)
- Figures: [figures/class_distribution.png](../../figures/class_distribution.png), [figures/correlation_heatmap.png](../../figures/correlation_heatmap.png), [figures/confusion_matrix.png](../../figures/confusion_matrix.png)
- Metrics & tables: [metrics/first_10_rows.csv](../../metrics/first_10_rows.csv), [metrics/summary_statistics.csv](../../metrics/summary_statistics.csv), [metrics/cv_comparison.csv](../../metrics/cv_comparison.csv), [metrics/test_evaluation.json](../../metrics/test_evaluation.json)
