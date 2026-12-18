"""CLI script to predict a disease from a new patient's symptoms."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.disease_predictor import (
    DEFAULT_MODEL_PATH,
    load_model,
    predict_disease,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict a disease from patient symptoms using a trained Decision Tree."
    )
    parser.add_argument(
        "--symptoms",
        nargs="*",
        default=None,
        help="List of active symptoms (e.g., --symptoms fever cough fatigue headache).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the trained model pickle.",
    )
    parser.add_argument(
        "--list-symptoms",
        action="store_true",
        help="Print all supported symptom names and exit.",
    )
    return parser.parse_args()


def prompt_interactive_symptoms(feature_names: list[str]) -> dict[str, int]:
    """Prompt the user interactively for each symptom (y/n)."""
    print("Enter patient symptoms (y/n):")
    symptoms: dict[str, int] = {}
    for feature in feature_names:
        label = feature.replace("_", " ").title()
        while True:
            answer = input(f"  {label}? [y/N]: ").strip().lower()
            if answer in ("", "n", "no", "0"):
                symptoms[feature] = 0
                break
            if answer in ("y", "yes", "1"):
                symptoms[feature] = 1
                break
            print("    Please answer 'y' or 'n'.")
    return symptoms


def main() -> None:
    args = parse_args()
    artifact = load_model(args.model)
    feature_names: list[str] = artifact["feature_names"]

    if args.list_symptoms:
        print("Supported symptoms:")
        for name in feature_names:
            print(f"  - {name}")
        return

    if args.symptoms is not None:
        patient_input: dict[str, int] | list[str] = args.symptoms
    else:
        patient_input = prompt_interactive_symptoms(feature_names)

    result = predict_disease(patient_input, model_path=args.model)

    print("\n--- Prediction Result ---")
    active = ", ".join(result.active_symptoms) if result.active_symptoms else "None"
    print(f"Active symptoms   : {active}")
    print(f"Predicted disease : {result.disease} ({result.confidence:.1%} confidence)")
    print("\nClass probabilities:")
    for disease, prob in result.probabilities.items():
        if prob > 0:
            print(f"  - {disease}: {prob:.1%}")
    print("\nNote: This model is for educational/prototyping use only, not medical advice.")


if __name__ == "__main__":
    main()
