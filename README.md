# Disease Prediction using Symptoms

A Python classification project built with **Pandas** and **Scikit-learn (`DecisionTreeClassifier`)** to predict likely diseases (such as **Flu**, **Cold**, **Migraine**, **Allergy**, and **Sinusitis**) from patient symptoms (such as **Fever**, **Cough**, **Fatigue**, and **Headache**).

> **Disclaimer:** This project is intended for educational and prototyping purposes only (e.g., basic medical support tool or chatbot demos) and is not a substitute for professional medical diagnosis.

## Project Structure

```text
disease-prediction/
├── data/
│   └── symptoms_dataset.csv   # 100 labeled symptom records across 5 diseases
├── src/
│   ├── __init__.py
│   └── disease_predictor.py   # Dataset loading, training, evaluation, prediction
├── tests/
│   └── test_predictor.py      # Unit tests for dataset, training, and inference
├── train.py                   # CLI script to train and save the Decision Tree model
├── predict.py                 # CLI script (flags or interactive) for new patients
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Usage

### 1. Train the Decision Tree Model

```powershell
python train.py
```

This loads `data/symptoms_dataset.csv`, trains a `DecisionTreeClassifier` using an 80/20 stratified train/test split, prints test accuracy, classification report, feature importances, and learned tree rules, and saves the trained model to `models/disease_tree.pkl`.

### 2. Predict Disease for a New Patient

**Option A: Pass symptoms as command-line arguments**
```powershell
python predict.py --symptoms fever cough fatigue headache body_aches
```

**Option B: Interactive prompt mode**
```powershell
python predict.py
```

**Option C: List supported symptoms**
```powershell
python predict.py --list-symptoms
```

**Option D: Use directly from Python (e.g., in a chatbot)**
```python
from src.disease_predictor import predict_disease

result = predict_disease(["fever", "cough", "fatigue", "headache", "body_aches"])
print(result.disease, result.confidence, result.probabilities)
```

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
