"""Disease prediction package using Decision Tree classification."""

from .disease_predictor import (
    PredictionResult,
    TrainingResult,
    load_dataset,
    load_model,
    normalize_symptoms,
    predict_disease,
    train_and_evaluate,
)

__all__ = [
    "PredictionResult",
    "TrainingResult",
    "load_dataset",
    "load_model",
    "normalize_symptoms",
    "predict_disease",
    "train_and_evaluate",
]
