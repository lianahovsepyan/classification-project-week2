
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from preprocessing import FEATURE_COLUMNS


# Project directories
ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def load_model():
    """Load the model and threshold from the latest run."""

    run_directories = sorted(
        [
            folder
            for folder in RESULTS.glob("run_*")
            if folder.is_dir()
        ],
        key=lambda folder: folder.name
    )

    if not run_directories:
        raise FileNotFoundError(
            "No previous runs found. Run main.py first."
        )

    latest_run = run_directories[-1]
    run_id = latest_run.name

    model_path = MODELS / run_id / "best_model.joblib"
    comparison_path = latest_run / "model_comparison.csv"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    if not comparison_path.exists():
        raise FileNotFoundError(
            f"Model comparison file not found: {comparison_path}"
        )

    model = joblib.load(model_path)
    comparison = pd.read_csv(comparison_path)

    threshold = float(
        comparison.loc[0, "selected_threshold"]
    )

    return model, threshold


def get_user_input():
    """Collect feature values from the user."""

    values = {}

    print("\nEnter the feature values:")

    for feature in FEATURE_COLUMNS:

        user_value = input(f"{feature}: ").strip()

        if user_value == "":
            values[feature] = np.nan
        else:
            values[feature] = float(user_value)

    return pd.DataFrame([values], columns=FEATURE_COLUMNS)


def predict():
    """Predict the class and probability for user input."""

    model, threshold = load_model()

    input_data = get_user_input()

    probability = model.predict_proba(input_data)[0, 1]

    predicted_class = int(probability >= threshold)

    print("\nPrediction Results")
    print("------------------")

    print(f"Predicted class: {predicted_class}")
    print(f"Probability of class 1: {probability:.4%}")
    print(f"Selected threshold: {threshold:.2f}")

    if predicted_class == 1:
        print("Result: Class 1")
    else:
        print("Result: Class 0")


if __name__ == "__main__":
    predict()
