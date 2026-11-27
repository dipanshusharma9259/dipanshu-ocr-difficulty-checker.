"""Local supervised feedback storage and a small NumPy logistic classifier."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


FEATURE_KEYS = (
    "resolution",
    "sharpness",
    "contrast",
    "lighting",
    "skew",
    "text_evidence",
)
MIN_EXAMPLES = 8
MIN_PER_CLASS = 4
_DATA_DIR = Path(__file__).resolve().parent / "data"
_EXAMPLES_PATH = _DATA_DIR / "ocr_feedback.json"
_MODEL_PATH = _DATA_DIR / "ocr_model.json"


def _read_examples() -> list[dict[str, Any]]:
    if not _EXAMPLES_PATH.exists():
        return []
    with _EXAMPLES_PATH.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError("The saved OCR feedback file has an invalid format.")
    examples = payload.get("examples", [])
    if not isinstance(examples, list):
        raise ValueError("The saved OCR feedback file has an invalid format.")
    if any(not isinstance(example, dict) for example in examples):
        raise ValueError("The saved OCR feedback contains an invalid example.")
    return examples


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
    os.replace(temporary_path, path)


def _class_counts(examples: list[dict[str, Any]]) -> dict[str, int]:
    return {
        label: sum(1 for example in examples if example.get("label") == label)
        for label in ("Easy", "Difficult")
    }


def _train_model(examples: list[dict[str, Any]]) -> dict[str, Any] | None:
    counts = _class_counts(examples)
    if len(examples) < MIN_EXAMPLES or min(counts.values()) < MIN_PER_CLASS:
        return None

    try:
        features = np.asarray(
            [
                [float(example["features"][key]) for key in FEATURE_KEYS]
                for example in examples
            ],
            dtype=np.float64,
        )
        labels = np.asarray(
            [1.0 if example["label"] == "Easy" else 0.0 for example in examples],
            dtype=np.float64,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The saved OCR feedback contains an invalid example.") from exc

    if not np.isfinite(features).all():
        raise ValueError("The saved OCR feedback contains non-finite values.")

    means = features.mean(axis=0)
    scales = features.std(axis=0)
    scales[scales < 1.0] = 1.0
    standardized = (features - means) / scales

    # Full-batch logistic regression is intentionally small and runs only when
    # the user submits feedback, so it adds no cost to ordinary OCR requests.
    weights = np.zeros(len(FEATURE_KEYS), dtype=np.float64)
    bias = 0.0
    for _ in range(1000):
        logits = np.clip(standardized @ weights + bias, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        errors = probabilities - labels
        weights -= 0.1 * (standardized.T @ errors / len(labels) + 0.05 * weights)
        bias -= 0.1 * float(errors.mean())

    return {
        "schema_version": 1,
        "feature_keys": list(FEATURE_KEYS),
        "means": means.tolist(),
        "scales": scales.tolist(),
        "weights": weights.tolist(),
        "bias": bias,
        "examples_count": len(examples),
        "class_counts": counts,
    }


def load_trained_model() -> dict[str, Any] | None:
    """Load a valid feedback-trained model, if enough labels exist."""
    if not _MODEL_PATH.exists():
        return None
    try:
        with _MODEL_PATH.open("r", encoding="utf-8") as file:
            model = json.load(file)
        if not isinstance(model, dict):
            return None
        class_counts = model.get("class_counts", {})
        if (
            model.get("schema_version") != 1
            or model.get("feature_keys") != list(FEATURE_KEYS)
            or int(model.get("examples_count", 0)) < MIN_EXAMPLES
            or not isinstance(class_counts, dict)
            or any(class_counts.get(label, 0) < MIN_PER_CLASS for label in ("Easy", "Difficult"))
        ):
            return None
        for name in ("means", "scales", "weights"):
            values = np.asarray(model[name], dtype=np.float64)
            if values.shape != (len(FEATURE_KEYS),) or not np.isfinite(values).all():
                return None
        if not np.isfinite(float(model["bias"])):
            return None
        return model
    except (OSError, ValueError, TypeError, KeyError, AttributeError, json.JSONDecodeError):
        return None


def predict_easy_probability(
    feature_scores: dict[str, float], model: dict[str, Any]
) -> float:
    """Return the learned model's estimated probability that an image is Easy."""
    values = np.asarray([float(feature_scores[key]) for key in FEATURE_KEYS])
    means = np.asarray(model["means"], dtype=np.float64)
    scales = np.asarray(model["scales"], dtype=np.float64)
    weights = np.asarray(model["weights"], dtype=np.float64)
    logit = float(((values - means) / scales) @ weights + float(model["bias"]))
    return float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))


def save_labeled_example(
    image_id: str,
    feature_scores: dict[str, float],
    label: str,
    predicted_label: str,
) -> dict[str, Any]:
    """Save or correct an image label, then retrain when enough examples exist."""
    if label not in {"Easy", "Difficult"}:
        raise ValueError("Choose Easy or Difficult as the correct label.")
    if predicted_label not in {"Easy", "Difficult"}:
        raise ValueError("The classifier prediction is invalid.")
    if not image_id:
        raise ValueError("This image could not be identified for feedback.")

    try:
        features = {key: float(feature_scores[key]) for key in FEATURE_KEYS}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The image quality measurements are incomplete.") from exc
    if not np.isfinite(list(features.values())).all():
        raise ValueError("The image quality measurements are invalid.")

    examples = _read_examples()
    example = {
        "image_id": image_id,
        "features": features,
        "label": label,
        "previous_prediction": predicted_label,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    for index, existing in enumerate(examples):
        if existing.get("image_id") == image_id:
            examples[index] = example
            break
    else:
        examples.append(example)

    _atomic_write_json(
        _EXAMPLES_PATH,
        {"schema_version": 1, "examples": examples},
    )
    model = _train_model(examples)
    if model is not None:
        _atomic_write_json(_MODEL_PATH, model)
    elif _MODEL_PATH.exists():
        _MODEL_PATH.unlink()

    counts = _class_counts(examples)
    return {
        "examples_count": len(examples),
        "class_counts": counts,
        "model_active": model is not None or load_trained_model() is not None,
        "model_updated": model is not None,
        "minimum_examples": MIN_EXAMPLES,
        "minimum_per_class": MIN_PER_CLASS,
    }


def get_learning_summary() -> dict[str, Any]:
    """Return the locally saved label count and whether learning is active."""
    try:
        examples = _read_examples()
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return {
            "examples_count": 0,
            "class_counts": {"Easy": 0, "Difficult": 0},
            "model_active": load_trained_model() is not None,
            "storage_error": str(exc),
        }
    model = load_trained_model()
    return {
        "examples_count": len(examples),
        "class_counts": _class_counts(examples),
        "model_active": model is not None,
        "minimum_examples": MIN_EXAMPLES,
        "minimum_per_class": MIN_PER_CLASS,
    }
