"""CLI inference script for Set A: Breast Cancer Classification.

Validates exactly 30 ordered numeric feature values, loads the serialized
scikit-learn Pipeline (preprocessing + classifier), and outputs the predicted
class and class probabilities. Educational exercise only; not a clinically
validated diagnostic tool.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


EXPECTED_FEATURE_COUNT = 30
TARGET_LABELS = {0: "malignant", 1: "benign"}
MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null"}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "artifacts" / "model.joblib"
DEFAULT_METADATA_PATH = BASE_DIR / "artifacts" / "model_metadata.json"


class InputValidationError(ValueError):
    """Raised when prediction inputs fail count, missing-value, or numeric checks."""


# TASK 5 — MODEL SERIALIZATION AND INFERENCE
# Subtasks:
# [x] Load the serialized preprocessing + classifier pipeline with joblib.
# [x] Accept exactly 30 ordered numeric feature values and return class + probabilities.
# [x] Reject incorrect feature count, missing values, and non-numeric inputs clearly.
#
# Implementation:


def parse_single_numeric_value(raw_value: Any, index: int) -> float:
    """Validate and convert one raw input value into a finite float."""
    if raw_value is None:
        raise InputValidationError(
            f"Missing value at feature position {index} (1-based): received None/null."
        )

    # Reject booleans explicitly because bool is a subclass of int in Python.
    if isinstance(raw_value, bool):
        raise InputValidationError(
            f"Non-numeric boolean value at feature position {index} (1-based): {raw_value!r}."
        )

    if isinstance(raw_value, (int, float)):
        numeric_val = float(raw_value)
    elif isinstance(raw_value, str):
        stripped = raw_value.strip()
        if stripped.lower() in MISSING_TOKENS:
            raise InputValidationError(
                f"Missing value at feature position {index} (1-based): {raw_value!r}."
            )
        try:
            numeric_val = float(stripped)
        except ValueError as exc:
            raise InputValidationError(
                f"Non-numeric value at feature position {index} (1-based): {raw_value!r}."
            ) from exc
    else:
        raise InputValidationError(
            f"Non-numeric value of type {type(raw_value).__name__} at feature position "
            f"{index} (1-based): {raw_value!r}."
        )

    # Reject NaN, +inf, and -inf even when passed directly as float literals.
    if not math.isfinite(numeric_val):
        raise InputValidationError(
            f"Missing or non-finite numeric value at feature position {index} (1-based): "
            f"{raw_value!r}."
        )

    return numeric_val


def validate_features(raw_values: list[Any], expected_count: int = EXPECTED_FEATURE_COUNT) -> list[float]:
    """Validate exact feature count, absence of missing values, and numeric types."""
    if len(raw_values) != expected_count:
        raise InputValidationError(
            f"Invalid feature count: expected exactly {expected_count} ordered numeric values, "
            f"but received {len(raw_values)}."
        )

    return [parse_single_numeric_value(val, idx) for idx, val in enumerate(raw_values, start=1)]


def load_raw_values_from_file(file_path: Path) -> list[Any]:
    """Load raw feature list from a JSON file ([...] or {'features': [...]})."""
    if not file_path.exists():
        raise InputValidationError(f"Input file not found: {file_path}")

    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InputValidationError(f"Invalid JSON in input file {file_path}: {exc}") from exc

    if isinstance(payload, dict):
        if "features" not in payload:
            raise InputValidationError(
                f"JSON object in {file_path} must contain a 'features' list."
            )
        raw_values = payload["features"]
    elif isinstance(payload, list):
        raw_values = payload
    else:
        raise InputValidationError(
            f"JSON in {file_path} must be a list of 30 numbers or an object with a 'features' list."
        )

    if not isinstance(raw_values, list):
        raise InputValidationError("'features' in JSON input must be a list of 30 values.")

    return raw_values


def parse_cli_values(raw_args: list[str]) -> list[Any]:
    """Parse positional CLI arguments or a single comma-separated string."""
    if len(raw_args) == 1 and "," in raw_args[0]:
        return [token.strip() for token in raw_args[0].split(",")]
    return list(raw_args)


def load_feature_names(pipeline: Any, metadata_path: Path) -> list[str] | None:
    """Resolve ordered feature names so inference preserves the training column schema."""
    if hasattr(pipeline, "feature_names_in_"):
        return [str(name) for name in pipeline.feature_names_in_]
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        names = metadata.get("feature_names")
        if isinstance(names, list) and len(names) == EXPECTED_FEATURE_COUNT:
            return [str(name) for name in names]
    return None


@lru_cache(maxsize=4)
def load_pipeline_cached(resolved_model_path: str) -> Any:
    """Load and cache the serialized scikit-learn Pipeline by resolved path."""
    return joblib.load(resolved_model_path)


def predict_sample(
    values: list[Any],
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> dict[str, Any]:
    """Validate 30 ordered values and return predicted class and probabilities."""
    validated = validate_features(values, expected_count=EXPECTED_FEATURE_COUNT)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Serialized pipeline not found at '{model_path}'. Run 'python train.py' first."
        )

    pipeline = load_pipeline_cached(str(model_path.resolve()))
    feature_names = load_feature_names(pipeline, metadata_path)

    # Pass a named DataFrame when feature names exist to match training-time schema.
    model_input: pd.DataFrame | list[list[float]]
    if feature_names is not None:
        model_input = pd.DataFrame([validated], columns=feature_names)
    else:
        model_input = [validated]

    pred_class = int(pipeline.predict(model_input)[0])
    probs = pipeline.predict_proba(model_input)[0]

    classes = [int(c) for c in pipeline.classes_]
    prob_by_label = {
        TARGET_LABELS.get(cls_idx, f"class_{cls_idx}"): float(prob)
        for cls_idx, prob in zip(classes, probs)
    }

    return {
        "predicted_class": pred_class,
        "predicted_label": TARGET_LABELS.get(pred_class, str(pred_class)),
        "class_probabilities": prob_by_label,
        "probabilities_by_index": {str(cls_idx): float(prob) for cls_idx, prob in zip(classes, probs)},
    }


def extract_cli_raw_values(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[Any]:
    """Extract raw feature tokens from exactly one CLI input source."""
    source_count = int(args.input_file is not None) + int(args.values is not None) + int(bool(args.features))
    if source_count == 0:
        parser.print_help()
        raise InputValidationError(
            "Provide exactly 30 numeric values via positional arguments, --values, or --input-file."
        )
    if source_count > 1:
        raise InputValidationError(
            "Provide inputs using only one source (positional arguments, --values, or --input-file)."
        )

    if args.input_file is not None:
        return load_raw_values_from_file(args.input_file)
    if args.values is not None:
        return [token.strip() for token in args.values.split(",")]
    return parse_cli_values(args.features)


def format_prediction_output(result: dict[str, Any], as_json: bool) -> str:
    """Format prediction result as JSON or human-readable summary text."""
    if as_json:
        return json.dumps(result, indent=2)

    lines = [
        "Prediction Result (Educational ML Demo - Not for Clinical Diagnosis)",
        f"  Predicted class : {result['predicted_class']} ({result['predicted_label']})",
        "  Class probabilities:",
    ]
    for label_name, prob in result["class_probabilities"].items():
        lines.append(f"    - {label_name:10s}: {prob:.6f} ({prob * 100:.2f}%)")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for 30-feature inference."""
    parser = argparse.ArgumentParser(
        description=(
            "Predict breast tissue classification (0=malignant, 1=benign) from "
            "exactly 30 ordered numeric feature values."
        )
    )
    parser.add_argument(
        "features",
        nargs="*",
        help=(
            "30 ordered numeric feature values as space-separated arguments or a "
            "single comma-separated string."
        ),
    )
    parser.add_argument(
        "--values",
        type=str,
        default=None,
        help="Comma-separated string of 30 ordered numeric feature values.",
    )
    parser.add_argument(
        "--input-file",
        "--file",
        dest="input_file",
        type=Path,
        default=None,
        help="Path to a JSON file containing a list of 30 values or {'features': [...]}.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to serialized joblib pipeline (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output prediction result as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 on success or 1 on validation/file errors."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        raw_values = extract_cli_raw_values(args, parser)
        result = predict_sample(raw_values, model_path=args.model)
    except (InputValidationError, FileNotFoundError) as exc:
        print(f"Validation/Input Error: {exc}", file=sys.stderr)
        return 1

    print(format_prediction_output(result, as_json=args.json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
