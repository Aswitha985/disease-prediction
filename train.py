"""CLI script to train and evaluate the Disease Prediction Decision Tree model."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.disease_predictor import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    train_and_evaluate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Decision Tree classifier for symptom-based disease prediction."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the CSV symptom dataset.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path where the trained model pickle will be saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of samples reserved for testing (default: 0.2).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=5,
        help="Maximum depth of the Decision Tree (default: 5).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_and_evaluate(
        dataset_path=args.dataset,
        model_path=args.model_out,
        test_size=args.test_size,
        max_depth=args.max_depth,
    )

    print(f"Model trained and saved to: {result.model_path}")
    print(f"Train samples: {result.train_samples} | Test samples: {result.test_samples}")
    print(f"Test Accuracy: {result.accuracy:.2%}\n")
    print("Classification Report:")
    print(result.report)
    print("Top Symptom Importances:")
    for symptom, score in result.feature_importances.items():
        print(f"  - {symptom}: {score:.4f}")
    print("\nLearned Decision Tree Rules:")
    print(result.tree_rules)


if __name__ == "__main__":
    main()
