
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import argparse
from snapshots import load_snapshot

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



def predict_features(feature_values):
    """
    Accept feature values and return the predicted class,
    probability, confidence, and selected threshold.
    """

    if not isinstance(feature_values, dict):
        raise TypeError(
            "Input must be a dictionary of feature names and values."
        )

    # Reject an empty dictionary.
    if not feature_values:
        raise ValueError(
            "At least one feature value must be provided."
        )

    extra_features = set(feature_values) - set(FEATURE_COLUMNS)

    if extra_features:
        raise ValueError(
            f"Unexpected features: {sorted(extra_features)}"
        )

    input_data = pd.DataFrame(
        [feature_values],
        columns=FEATURE_COLUMNS
    )

    for feature in FEATURE_COLUMNS:
        input_data[feature] = pd.to_numeric(
            input_data[feature],
            errors="raise"
        )

    model, threshold = load_model()

    probability = float(
        model.predict_proba(input_data)[0, 1]
    )

    predicted_class = int(probability >= threshold)

    # Confidence is the probability of the predicted class.
    confidence = (
        probability
        if predicted_class == 1
        else 1.0 - probability
    )

    return {
        "predicted_class": predicted_class,
        "probability_class_1": probability,
        "confidence": confidence,
        "threshold": threshold
    }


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

    return values


def predict():
    """Interactive command-line prediction."""

    input_data = get_user_input()

    result = predict_features(input_data)

    print("\nPrediction Results")
    print("------------------")

    print(f"Predicted class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.4%}")
    print(
        f"Probability of class 1: "
        f"{result['probability_class_1']:.4%}"
    )
    print(f"Selected threshold: {result['threshold']:.2f}")

    if result["predicted_class"] == 1:
        print("Result: Class 1")
    else:
        print("Result: Class 0")

def batch_predict(input_path, output_path, snapshot_name):
    """
    Generate predictions for all rows in a CSV file
    using a selected saved model snapshot.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    # Load the selected snapshot.
    snapshot = load_snapshot(snapshot_name)

    model = snapshot["pipeline"]
    threshold = snapshot["threshold"]

    # Read input data.
    input_data = pd.read_csv(input_path)

    # Check required features.
    missing_features = [
        feature for feature in FEATURE_COLUMNS
        if feature not in input_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Prepare feature data.
    X = input_data[FEATURE_COLUMNS].copy()

    for feature in FEATURE_COLUMNS:
        converted = pd.to_numeric(
            X[feature],
            errors="coerce"
        )

        invalid_values = (
            X[feature].notna() & converted.isna()
        )

        if invalid_values.any():
            raise ValueError(
                f"Invalid values found in {feature}."
            )

        X[feature] = converted

    # Generate probabilities and predictions.
    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Calculate confidence of the predicted class.
    confidence = np.where(
        predictions == 1,
        probabilities,
        1 - probabilities
    )

    # Preserve original input columns.
    output_data = input_data.copy()

    output_data["predicted_class"] = predictions
    output_data["probability_class_1"] = probabilities
    output_data["confidence"] = confidence
    output_data["threshold"] = threshold
    output_data["snapshot_name"] = snapshot_name

    # Save predictions.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_data.to_csv(
        output_path,
        index=False
    )

    print("\nBatch Prediction Completed")
    print("=" * 50)
    print(f"Snapshot: {snapshot_name}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Input rows: {len(input_data)}")
    print(f"Class 1 predictions: {(predictions == 1).sum()}")
    print(f"Class 0 predictions: {(predictions == 0).sum()}")
    print(f"Output saved to: {output_path}")

    return output_data

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Classification prediction tool"
    )

    parser.add_argument(
        "--batch",
        action="store_true",
        help="Enable batch prediction mode"
    )

    parser.add_argument(
        "--snapshot",
        type=str,
        help="Name of the saved model snapshot"
    )

    parser.add_argument(
        "--input",
        type=str,
        help="Path to input CSV file"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="results/batch_predictions.csv",
        help="Path to output CSV file"
    )

    args = parser.parse_args()

    if args.batch:
        if not args.snapshot or not args.input:
            parser.error(
                "--batch requires both --snapshot and --input"
            )

        batch_predict(
            input_path=args.input,
            output_path=args.output,
            snapshot_name=args.snapshot
        )

    else:
        predict()

