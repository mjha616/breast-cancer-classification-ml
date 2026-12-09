"""FastAPI inference service for Set A: Breast Cancer Classification (optional bonus).

Exposes GET /health and POST /predict while delegating validation, pipeline
caching, and inference directly to predict.py. Educational exercise only; not a
clinically validated diagnostic tool.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from predict import (
    DEFAULT_MODEL_PATH,
    EXPECTED_FEATURE_COUNT,
    TARGET_LABELS,
    InputValidationError,
    load_pipeline_cached,
    predict_sample,
)


DISCLAIMER = "Educational exercise only; not a clinically validated diagnostic tool."

EXAMPLE_FEATURES = [
    19.55, 28.77, 133.6, 1207.0, 0.0926, 0.2063, 0.1784, 0.1144, 0.1893, 0.06232,
    0.8426, 1.199, 7.158, 106.4, 0.006356, 0.04765, 0.03863, 0.01519, 0.01936, 0.005252,
    25.05, 36.27, 178.6, 1926.0, 0.1281, 0.5329, 0.4251, 0.1941, 0.2818, 0.1005,
]


# TASK 5 (OPTIONAL BONUS) — FASTAPI /predict ENDPOINT
# Subtasks:
# [x] Expose a working FastAPI POST /predict endpoint (+ GET /health).
# [x] Reuse shared 30-feature validation and return HTTP 422 on invalid inputs.
#
# Implementation:


class PredictRequest(BaseModel):
    """Request payload expecting 30 ordered numeric feature values."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "features": EXAMPLE_FEATURES,
            }
        }
    )

    # Keep list[Any] so predict.py rejects booleans, NaN, and empty strings uniformly.
    features: list[Any] = Field(
        ...,
        description=f"Exactly {EXPECTED_FEATURE_COUNT} ordered numeric breast tissue feature values.",
    )


class PredictResponse(BaseModel):
    """Prediction response containing predicted class and class probabilities."""

    predicted_class: int
    predicted_label: str
    class_probabilities: dict[str, float]
    probabilities_by_index: dict[str, float]
    disclaimer: str = DISCLAIMER


app = FastAPI(
    title="Breast Cancer Classification API (Set A)",
    description=(
        "Educational ML inference API for binary breast tissue classification "
        "(0 = malignant, 1 = benign). Not a clinically validated diagnostic tool."
    ),
    version="1.0.0",
)

# Preload and cache the serialized pipeline at startup to avoid cold-start latency on /predict.
if DEFAULT_MODEL_PATH.exists():
    load_pipeline_cached(str(DEFAULT_MODEL_PATH.resolve()))


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service status, serialized model availability, and label schema."""
    return {
        "status": "ok",
        "model_exists": DEFAULT_MODEL_PATH.exists(),
        "expected_feature_count": EXPECTED_FEATURE_COUNT,
        "target_labels": TARGET_LABELS,
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Validate 30 ordered numeric features and return predicted class and probabilities."""
    try:
        result = predict_sample(request.features)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return PredictResponse(**result, disclaimer=DISCLAIMER)
