"""Run the complete, reproducible tabular classification workflow."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.pipeline import Pipeline
from preprocessing import (FEATURE_COLUMNS, TARGET_COLUMN, RANDOM_STATE,
                           load_datasets, clean_training_data,
                           clean_validation_data, build_preprocessor)

ROOT = Path(__file__).resolve().parent
DATA, ARTIFACTS = ROOT / "data", ROOT / "artifacts"
MODELS, RESULTS, FIGURES = ROOT / "models", ROOT / "results", ROOT / "figures"
for folder in (ARTIFACTS, MODELS, RESULTS, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)


def count_outliers(frame):
    counts = {}
    for c in FEATURE_COLUMNS:
        q1, q3 = frame[c].quantile(0.25), frame[c].quantile(0.75)
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        counts[c] = int(((frame[c] < low) | (frame[c] > high)).sum())
    return counts


def inspect_data(train_raw, val_raw, train, val):
    report = {
        "training_rows_original": int(len(train_raw)),
        "validation_rows_original": int(len(val_raw)),
        "training_rows_after_cleaning": int(len(train)),
        "validation_rows_after_cleaning": int(len(val)),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "training_missing_values": train[FEATURE_COLUMNS].isna().sum().astype(int).to_dict(),
        "validation_missing_values": val[FEATURE_COLUMNS].isna().sum().astype(int).to_dict(),
        "training_duplicate_rows_original": int(train_raw.duplicated().sum()),
        "validation_duplicate_rows_original": int(val_raw.duplicated().sum()),
        "training_class_counts": train[TARGET_COLUMN].value_counts().sort_index().astype(int).to_dict(),
        "validation_class_counts": val[TARGET_COLUMN].value_counts().sort_index().astype(int).to_dict(),
        "training_outliers_by_iqr_rule": count_outliers(train_raw),
        "train_validation_overlapping_rows": int(len(train.merge(val, on=FEATURE_COLUMNS + [TARGET_COLUMN]))),
        "training_feature_summary": train[FEATURE_COLUMNS].describe().to_dict(),
        "validation_feature_summary": val[FEATURE_COLUMNS].describe().to_dict(),
    }
    (RESULTS / "data_inspection.json").write_text(json.dumps(report, indent=2, default=str))
    train[TARGET_COLUMN].value_counts().sort_index().plot(kind="bar", figsize=(6, 4))
    plt.title("Training target distribution")
    plt.xlabel("Target class")
    plt.ylabel("Row count")
    plt.tight_layout()
    plt.savefig(FIGURES / "class_balance.png", dpi=150)
    plt.close()


def fit_evaluate(name, estimator, X_train, y_train, X_val, y_val):
    pipeline = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("classifier", estimator),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_val)
    probabilities = pipeline.predict_proba(X_val)[:, 1]
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(y_val, predictions, zero_division=0),
        "recall": recall_score(y_val, predictions, zero_division=0),
        "f1": f1_score(y_val, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "confusion_matrix": confusion_matrix(y_val, predictions).tolist(),
    }
    joblib.dump(pipeline, MODELS / f"{name.lower().replace(' ', '_')}.joblib")
    return pipeline, predictions, probabilities, metrics


def main():
    train_raw, val_raw = load_datasets(DATA / "dataset_A_train.csv", DATA / "dataset_A_val.csv")
    train, val = clean_training_data(train_raw), clean_validation_data(val_raw)
    # Keep auditable copies of the cleaned input datasets.
    train.to_csv(ARTIFACTS / "train_clean.csv", index=False)
    val.to_csv(ARTIFACTS / "val_clean.csv", index=False)
    (ARTIFACTS / "preprocessing_metadata.json").write_text(json.dumps({
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "numeric_imputation": "median",
        "outlier_treatment": "IQR clipping (bounds learned from training data)",
        "scaling": "standardization",
        "fit_scope": "training data only; validation data is transform-only",
    }, indent=2))
    if train.empty or val.empty or train[TARGET_COLUMN].nunique() != 2 or val[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Training and validation data must contain usable rows and both target classes.")
    inspect_data(train_raw, val_raw, train, val)
    X_train, y_train = train[FEATURE_COLUMNS], train[TARGET_COLUMN]
    X_val, y_val = val[FEATURE_COLUMNS], val[TARGET_COLUMN]

    candidates = [
        ("Logistic Regression", LogisticRegression(random_state=RANDOM_STATE, max_iter=2000)),
        ("Random Forest", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
    ]
    fitted, rows, details = {}, [], {}
    for name, estimator in candidates:
        pipeline, predictions, probabilities, metrics = fit_evaluate(name, estimator, X_train, y_train, X_val, y_val)
        fitted[name] = pipeline
        rows.append({key: value for key, value in metrics.items() if key != "confusion_matrix"})
        details[name] = metrics

    comparison = pd.DataFrame(rows).sort_values(["f1", "roc_auc", "accuracy"], ascending=False).reset_index(drop=True)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    (RESULTS / "evaluation_details.json").write_text(json.dumps(details, indent=2))
    best_name = comparison.loc[0, "model"]
    best_pipeline = fitted[best_name]
    joblib.dump(best_pipeline, MODELS / "best_model.joblib")
    # Export the selected fitted transformer separately for inspection/reuse.
    joblib.dump(best_pipeline.named_steps["preprocessing"], ARTIFACTS / "preprocessor.joblib")

    reloaded = joblib.load(MODELS / "best_model.joblib")
    original_predictions = best_pipeline.predict(X_val)
    reloaded_predictions = reloaded.predict(X_val)
    if not np.array_equal(original_predictions, reloaded_predictions):
        raise AssertionError("Reloaded model predictions differ from the original predictions.")
    best_probabilities = reloaded.predict_proba(X_val)[:, 1]
    pd.DataFrame({"actual": y_val.to_numpy(), "predicted": reloaded_predictions,
                  "probability_class_1": best_probabilities}).to_csv(RESULTS / "validation_predictions.csv", index=False)

    # Three rows made up by hand (not taken from either dataset).
    # example_3 has a missing feature_2 to show the saved imputer works.
    synthetic = pd.DataFrame([
        {"feature_1": 1.2, "feature_2": 2.5, "feature_3": 0.6, "feature_4": 8},
        {"feature_1": -0.8, "feature_2": 6.5, "feature_3": 0.3, "feature_4": 1},
        {"feature_1": 0.4, "feature_2": np.nan, "feature_3": 0.5, "feature_4": 6},
    ], columns=FEATURE_COLUMNS)
    synthetic.insert(0, "example_id", ["example_1", "example_2", "example_3"])
    synthetic["predicted_class"] = reloaded.predict(synthetic[FEATURE_COLUMNS])
    synthetic["probability_class_1"] = reloaded.predict_proba(synthetic[FEATURE_COLUMNS])[:, 1]
    synthetic.to_csv(RESULTS / "three_example_predictions.csv", index=False)

    print("Validation comparison:\n", comparison.to_string(index=False))
    runner = comparison.loc[1]
    print(f"Selected model: {best_name} (F1 {comparison.loc[0, 'f1']:.3f} vs {runner['f1']:.3f} for {runner['model']}; "
          f"ROC-AUC {comparison.loc[0, 'roc_auc']:.3f} vs {runner['roc_auc']:.3f}). Rule: highest F1, then ROC-AUC, then accuracy.")
    print("Reload verification: passed")
    print("Synthetic example predictions:\n", synthetic.to_string(index=False))


if __name__ == "__main__":
    main()
