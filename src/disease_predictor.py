"""Core training, evaluation, and inference logic for disease prediction."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "symptoms_dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "disease_tree.pkl"
TARGET_COLUMN = "disease"


@dataclass(frozen=True)
class TrainingResult:
    """Summary of model training and test-set evaluation."""

    model_path: Path
    accuracy: float
    train_samples: int
    test_samples: int
    feature_names: list[str]
    classes: list[str]
    report: str
    tree_rules: str
    feature_importances: dict[str, float]


@dataclass(frozen=True)
class PredictionResult:
    """Predicted disease and class probability breakdown for a patient."""

    disease: str
    confidence: float
    probabilities: dict[str, float]
    active_symptoms: list[str]


def _canonicalize_symptom(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def load_dataset(csv_path: Path | str = DEFAULT_DATASET_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load the symptom dataset CSV and split into feature matrix X and target y."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset must contain a '{TARGET_COLUMN}' column.")

    feature_cols = [col for col in df.columns if col != TARGET_COLUMN]
    if not feature_cols:
        raise ValueError("Dataset must contain at least one symptom feature column.")

    X = df[feature_cols].astype(int)
    y = df[TARGET_COLUMN].astype(str)
    return X, y


def train_and_evaluate(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    test_size: float = 0.2,
    max_depth: int | None = 5,
    random_state: int = 42,
) -> TrainingResult:
    """Train a Decision Tree classifier, evaluate it, and persist the model artifact."""
    X, y = load_dataset(dataset_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    classifier = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        random_state=random_state,
    )
    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    report = str(classification_report(y_test, y_pred, zero_division=0))
    feature_names = list(X.columns)
    tree_rules = export_text(classifier, feature_names=feature_names)
    importances = {
        name: round(float(score), 4)
        for name, score in sorted(
            zip(feature_names, classifier.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": classifier,
        "feature_names": feature_names,
        "classes": [str(c) for c in classifier.classes_],
    }
    with output_path.open("wb") as fh:
        pickle.dump(artifact, fh)

    return TrainingResult(
        model_path=output_path,
        accuracy=accuracy,
        train_samples=len(X_train),
        test_samples=len(X_test),
        feature_names=feature_names,
        classes=artifact["classes"],
        report=report,
        tree_rules=tree_rules,
        feature_importances=importances,
    )


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict:
    """Load the saved Decision Tree model artifact from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run 'python train.py' first."
        )
    with path.open("rb") as fh:
        return pickle.load(fh)


def normalize_symptoms(
    symptoms: Mapping[str, int | bool] | Iterable[str],
    feature_names: list[str],
) -> pd.DataFrame:
    """Convert a symptom mapping or list of active symptom names into a model input row."""
    valid_set = set(feature_names)
    row = {feature: 0 for feature in feature_names}

    if isinstance(symptoms, Mapping):
        for raw_key, raw_val in symptoms.items():
            key = _canonicalize_symptom(str(raw_key))
            if key not in valid_set:
                raise ValueError(
                    f"Unknown symptom '{raw_key}'. Valid symptoms: {', '.join(feature_names)}"
                )
            row[key] = int(bool(raw_val))
    elif isinstance(symptoms, str):
        raise TypeError("Pass a mapping of symptom flags or a list of symptom names, not a raw string.")
    else:
        for raw_item in symptoms:
            key = _canonicalize_symptom(str(raw_item))
            if key not in valid_set:
                raise ValueError(
                    f"Unknown symptom '{raw_item}'. Valid symptoms: {', '.join(feature_names)}"
                )
            row[key] = 1

    return pd.DataFrame([row], columns=feature_names)


def predict_disease(
    symptoms: Mapping[str, int | bool] | Iterable[str],
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> PredictionResult:
    """Predict the most likely disease and probabilities for a patient's symptoms."""
    artifact = load_model(model_path)
    classifier: DecisionTreeClassifier = artifact["model"]
    feature_names: list[str] = artifact["feature_names"]

    input_df = normalize_symptoms(symptoms, feature_names)
    predicted_disease = str(classifier.predict(input_df)[0])
    proba_values = classifier.predict_proba(input_df)[0]
    probabilities = {
        str(label): round(float(prob), 4)
        for label, prob in sorted(
            zip(classifier.classes_, proba_values),
            key=lambda item: item[1],
            reverse=True,
        )
    }
    active_symptoms = [col for col in feature_names if int(input_df.iloc[0][col]) == 1]

    return PredictionResult(
        disease=predicted_disease,
        confidence=probabilities[predicted_disease],
        probabilities=probabilities,
        active_symptoms=active_symptoms,
    )
