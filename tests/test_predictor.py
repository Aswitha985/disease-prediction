"""Unit tests for the symptom-based disease prediction model."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.disease_predictor import (
    DEFAULT_DATASET_PATH,
    load_dataset,
    normalize_symptoms,
    predict_disease,
    train_and_evaluate,
)


class TestDiseasePredictor(unittest.TestCase):
    def test_load_dataset_has_expected_columns_and_classes(self) -> None:
        X, y = load_dataset(DEFAULT_DATASET_PATH)
        self.assertGreaterEqual(len(X), 50)
        for col in ("fever", "cough", "fatigue", "headache"):
            self.assertIn(col, X.columns)
        self.assertEqual(set(y.unique()), {"Flu", "Cold", "Migraine", "Allergy", "Sinusitis"})

    def test_normalize_symptoms_accepts_list_and_mapping(self) -> None:
        features = ["fever", "cough", "fatigue", "headache", "sensitivity_to_light"]
        df_list = normalize_symptoms(["Fever", "Sensitivity to Light"], features)
        self.assertEqual(df_list.iloc[0]["fever"], 1)
        self.assertEqual(df_list.iloc[0]["sensitivity_to_light"], 1)
        self.assertEqual(df_list.iloc[0]["cough"], 0)

        df_map = normalize_symptoms({"cough": True, "headache": 1}, features)
        self.assertEqual(df_map.iloc[0]["cough"], 1)
        self.assertEqual(df_map.iloc[0]["headache"], 1)
        self.assertEqual(df_map.iloc[0]["fever"], 0)

    def test_normalize_symptoms_rejects_unknown_symptom(self) -> None:
        features = ["fever", "cough"]
        with self.assertRaises(ValueError):
            normalize_symptoms(["fever", "unknown_symptom"], features)

    def test_train_and_predict_expected_diseases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "disease_tree.pkl"
            training = train_and_evaluate(
                dataset_path=DEFAULT_DATASET_PATH,
                model_path=model_path,
                test_size=0.2,
                max_depth=5,
                random_state=42,
            )
            self.assertTrue(model_path.exists())
            self.assertGreaterEqual(training.accuracy, 0.8)

            flu_pred = predict_disease(
                ["fever", "cough", "fatigue", "headache", "body_aches"],
                model_path=model_path,
            )
            self.assertEqual(flu_pred.disease, "Flu")

            cold_pred = predict_disease(
                ["cough", "sore_throat", "runny_nose", "sneezing"],
                model_path=model_path,
            )
            self.assertEqual(cold_pred.disease, "Cold")

            migraine_pred = predict_disease(
                ["headache", "nausea", "sensitivity_to_light", "fatigue"],
                model_path=model_path,
            )
            self.assertEqual(migraine_pred.disease, "Migraine")


if __name__ == "__main__":
    unittest.main()
