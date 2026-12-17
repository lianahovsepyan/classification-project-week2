
"""Run the complete, reproducible tabular classification workflow."""

from pathlib import Path
from datetime import datetime
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from snapshots import (
    save_snapshot,
    load_snapshot,
    list_snapshots,
    validate_snapshot_name,
    SNAPSHOTS_DIR,
)
from preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_datasets,
    clean_training_data,
    clean_validation_data,
    build_preprocessor,
)
from snapshot_comparison import (
    compare_snapshots,
    analyze_prediction_disagreements,
    bootstrap_robustness_evaluation,
    calibration_analysis,
    export_structured_report,
)

ROOT = Path(__file__).resolve().parent
DATA, ARTIFACTS = ROOT / "data", ROOT / "artifacts"
MODELS, RESULTS, FIGURES = ROOT / "models", ROOT / "results", ROOT / "figures"

CONFIG_PATH = ROOT / "config.json"


def load_config():
    """Load project settings from the JSON configuration file."""
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    return config
def validate_model_configurations(config):
    """Ensure that all model configuration names are unique."""

    names = []

    for model_type in ("logistic_regression", "random_forest"):
        model_settings = config["models"].get(model_type, {})

        for model_config in model_settings.get("configurations", []):
            names.append(model_config["name"])

    duplicates = sorted({
        name for name in names
        if names.count(name) > 1
    })

    if duplicates:
        raise ValueError(
            f"Model configuration names must be unique. "
            f"Duplicates found: {duplicates}"
        )

for folder in (ARTIFACTS, MODELS, RESULTS, FIGURES):

    folder.mkdir(parents=True, exist_ok=True)




def save_run_history(config, comparison, best_name, best_threshold):
    """Append the current experiment and preserve previous history."""

    import csv

    history_path = RESULTS / "run_history.csv"

    run_record = {
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "selected_model": best_name,
        "selected_threshold": best_threshold,
        "config": json.dumps(config, sort_keys=True),
    }

    for _, row in comparison.iterrows():

        full_model_name = row["model"]
        algorithm, configuration = full_model_name.split(" - ", 1)

        algorithm_key = algorithm.lower().replace(" ", "_")

        configuration_key = (
            configuration.lower()
            .replace(".", "_")
            .replace("-", "_")
            .replace(" ", "_")
        )

        model_key = f"{algorithm_key}_{configuration_key}"

        for metric in [
            "selected_threshold",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]:
            if metric == "selected_threshold":
                run_record[f"{model_key}_{metric}"] = row[metric]
            else:
                run_record[f"{model_key}_{metric}"] = row[metric]

    # Read the existing file as raw text to preserve old records
    if history_path.exists() and history_path.stat().st_size > 0:
        with history_path.open("r", encoding="utf-8-sig", newline="") as file:
            old_lines = file.readlines()

        old_header = next(csv.reader([old_lines[0].strip()]))

        # Keep all old columns and add new columns
        all_columns = list(old_header)

        for column in run_record:
            if column not in all_columns:
                all_columns.append(column)

        # Preserve the old rows and append the new row
        with history_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(all_columns)

            for line in old_lines[1:]:
                old_row = next(csv.reader([line.strip()]))
                writer.writerow(old_row + [""] * (len(all_columns) - len(old_row)))

            writer.writerow([
                run_record.get(column, "")
                for column in all_columns
            ])

    else:
        with history_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(run_record.keys()))
            writer.writeheader()
            writer.writerow(run_record)




def count_outliers(frame):
    counts = {}
    for c in FEATURE_COLUMNS:
        q1, q3 = frame[c].quantile(0.25), frame[c].quantile(0.75)
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        counts[c] = int(((frame[c] < low) | (frame[c] > high)).sum())
    return counts



def get_outlier_diagnostics(train_raw, val_raw, preprocessing_config):
    diagnostics = {}

    for feature in FEATURE_COLUMNS:
        # 1. Determine the imputation value using training data only
        strategy = preprocessing_config["imputation_strategy"]

        if strategy == "median":
            fill_value = train_raw[feature].median()

        elif strategy == "mean":
            fill_value = train_raw[feature].mean()

        elif strategy == "most_frequent":
            fill_value = train_raw[feature].mode().iloc[0]

        elif strategy == "constant":
            fill_value = preprocessing_config.get(
                "imputation_fill_value", 0
            )

        else:
            raise ValueError(
                f"Unsupported imputation strategy: {strategy}"
            )

        # 2. Impute missing values in both datasets
        train_values = train_raw[feature].fillna(fill_value)
        val_values = val_raw[feature].fillna(fill_value)

        # 3. Calculate IQR bounds using imputed training data
        q1 = train_values.quantile(0.25)
        q3 = train_values.quantile(0.75)

        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        # 4. Count outliers in training and validation data
        training_outliers = (
            (train_values < lower_bound) |
            (train_values > upper_bound)
        ).sum()

        validation_outliers = (
            (val_values < lower_bound) |
            (val_values > upper_bound)
        ).sum()

        # 5. Save diagnostics for this feature
        diagnostics[feature] = {
            "imputation_strategy": strategy,
            "imputation_value": float(fill_value),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "training_outliers": int(training_outliers),
            "validation_outliers": int(validation_outliers)
        }

    return diagnostics



def inspect_data(train_raw, val_raw, train, val, results_dir, figures_dir, preprocessing_config):


    feature_diagnostics = {}


    if preprocessing_config["outlier_clipping"]:
        outlier_diagnostics = get_outlier_diagnostics(
            train_raw,
            val_raw,
            preprocessing_config
        )
    else:
        outlier_diagnostics = {}


    for feature in FEATURE_COLUMNS:
        training_missing = int(train_raw[feature].isna().sum())
        validation_missing = int(val_raw[feature].isna().sum())

        feature_diagnostics[feature] = {
            "training_missing_values": training_missing,
            "validation_missing_values": validation_missing,
            "training_values_to_impute": training_missing,
            "validation_values_to_impute": validation_missing,
            "imputation_strategy": preprocessing_config["imputation_strategy"],
            "outlier_clipping_enabled": preprocessing_config["outlier_clipping"],
            "scaling_enabled": preprocessing_config["scaling"]
        }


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
        "outlier_preprocessing_diagnostics": outlier_diagnostics,
        "train_validation_overlapping_rows": int(len(train.merge(val, on=FEATURE_COLUMNS + [TARGET_COLUMN]))),
        "training_feature_summary": train[FEATURE_COLUMNS].describe().to_dict(),
        "validation_feature_summary": val[FEATURE_COLUMNS].describe().to_dict(),
        "feature_preprocessing_diagnostics": feature_diagnostics
    }

    (results_dir / "data_inspection.json").write_text(json.dumps(report, indent=2, default=str))
    train[TARGET_COLUMN].value_counts().sort_index().plot(kind="bar", figsize=(6, 4))
    plt.title("Training target distribution")
    plt.xlabel("Target class")
    plt.ylabel("Row count")
    plt.tight_layout()
    plt.savefig(figures_dir / "class_balance.png", dpi=150)
    plt.close()
def tune_threshold(y_true, probabilities, threshold_config):
    if not threshold_config["enabled"]:
        threshold = 0.5
        predictions = (probabilities >= threshold).astype(int)
        return threshold, predictions

    start = threshold_config["start"]
    stop = threshold_config["stop"]
    step = threshold_config["step"]
    metric_name = threshold_config["metric"]

    if step <= 0 or start < 0 or stop > 1 or start > stop:
        raise ValueError("Invalid threshold range or step.")

    metric_functions = {
        "f1": f1_score,
        "precision": precision_score,
        "recall": recall_score,
        "accuracy": accuracy_score,
    }

    if metric_name not in metric_functions:
        raise ValueError(f"Unsupported threshold metric: {metric_name}")

    metric_function = metric_functions[metric_name]

    thresholds = np.arange(start, stop + step / 2, step)
    thresholds = thresholds[thresholds <= stop + 1e-9]

    best_threshold = None
    best_score = -1
    best_predictions = None

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        if metric_name == "accuracy":
            score = metric_function(y_true, predictions)
        else:
            score = metric_function(
                y_true, predictions, zero_division=0
            )

        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_predictions = predictions

    return best_threshold, best_predictions
def review_errors(X_val, y_val, predictions, probabilities):
    error_review = X_val.copy()

    error_review["actual"] = y_val.to_numpy()
    error_review["predicted"] = predictions
    error_review["probability_class_1"] = probabilities

    false_positives = error_review[
        (error_review["actual"] == 0) &
        (error_review["predicted"] == 1)
    ].copy()

    false_negatives = error_review[
        (error_review["actual"] == 1) &
        (error_review["predicted"] == 0)
    ].copy()

    return false_positives, false_negatives

def fit_evaluate(
    name,
    estimator,
    X_train,
    y_train,
    X_val,
    y_val,
    preprocessing_config,
    threshold_config,
    models_dir
):
    pipeline = Pipeline([
        ("preprocessing", build_preprocessor(
            feature_columns=FEATURE_COLUMNS,
            preprocessing_config=preprocessing_config
        )),
        ("classifier", estimator),
    ])
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    best_threshold, predictions = tune_threshold(
        y_val,
        probabilities,
        threshold_config
    )
    metrics = {

        "model": name,
        "selected_threshold": best_threshold,
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(y_val, predictions, zero_division=0),
        "recall": recall_score(y_val, predictions, zero_division=0),
        "f1": f1_score(y_val, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "confusion_matrix": confusion_matrix(y_val, predictions).tolist(),
    }
    joblib.dump(
    pipeline,
    models_dir / f"{name.lower().replace(' ', '_')}.joblib"
)
    return pipeline, predictions, probabilities, metrics


def build_argument_parser():
    """Create command-line options for reproducible, non-interactive runs."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the configurable classification pipeline."
    )
    parser.add_argument(
        "--snapshot-name",
        help="Optional name for saving the selected best model snapshot.",
    )
    parser.add_argument(
        "--additional-snapshot-model",
        help=(
            "Exact model label to save as a second snapshot, for example "
            "'Random Forest - rf_200_trees_depth_10'."
        ),
    )
    parser.add_argument(
        "--additional-snapshot-name",
        help="Name for the additional model snapshot.",
    )
    return parser


def validate_snapshot_options(args, config):
    """Validate all requested snapshot names before model training starts."""
    requested_names = []

    for argument_name in ("snapshot_name", "additional_snapshot_name"):
        name = getattr(args, argument_name)
        if name:
            validated_name = validate_snapshot_name(name)
            if validated_name != name:
                raise ValueError(
                    f"{argument_name.replace('_', ' ')} must not contain "
                    "leading or trailing spaces."
                )
            requested_names.append(validated_name)
            destination = SNAPSHOTS_DIR / validated_name
            if destination.exists():
                raise FileExistsError(
                    f"Snapshot '{validated_name}' already exists. "
                    "Choose a different name before starting the run."
                )

    if len(requested_names) != len(set(requested_names)):
        raise ValueError("The two requested snapshot names must be different.")

    has_additional_model = bool(args.additional_snapshot_model)
    has_additional_name = bool(args.additional_snapshot_name)
    if has_additional_model != has_additional_name:
        raise ValueError(
            "Use --additional-snapshot-model and "
            "--additional-snapshot-name together."
        )

    if has_additional_model:
        available_models = []
        model_settings = config["models"]

        if model_settings["logistic_regression"].get("enabled", False):
            available_models.extend(
                f"Logistic Regression - {item['name']}"
                for item in model_settings["logistic_regression"].get(
                    "configurations", []
                )
            )

        if model_settings["random_forest"].get("enabled", False):
            available_models.extend(
                f"Random Forest - {item['name']}"
                for item in model_settings["random_forest"].get(
                    "configurations", []
                )
            )

        if args.additional_snapshot_model not in available_models:
            raise ValueError(
                "Unknown additional snapshot model. Choose one of: "
                + "; ".join(available_models)
            )


def main(argv=None):
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    config = load_config()

    # Validate all user-supplied snapshot options before creating run folders,
    # loading data, or spending time fitting models.
    try:
        validate_model_configurations(config)
        validate_snapshot_options(args, config)
    except (TypeError, ValueError, FileExistsError) as error:
        parser.error(str(error))

    # Create a unique ID for this execution
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    # Create separate output directories for this run
    run_results = RESULTS / f"run_{run_id}"
    run_models = MODELS / f"run_{run_id}"
    run_artifacts = ARTIFACTS / f"run_{run_id}"
    run_figures = FIGURES / f"run_{run_id}"

    for folder in (
        run_results,
        run_models,
        run_artifacts,
        run_figures
    ):
        folder.mkdir(parents=True, exist_ok=False)

    train_raw, val_raw = load_datasets(
        DATA / "dataset_A_train.csv",
        DATA / "dataset_A_val.csv"
    )
    train, val = clean_training_data(train_raw), clean_validation_data(val_raw)
    # Keep auditable copies of the cleaned input datasets.
    train.to_csv(run_artifacts / "train_clean.csv", index=False)
    val.to_csv(run_artifacts / "val_clean.csv", index=False)

    preprocessing_config = config["preprocessing"]

    preprocessing_metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "numeric_imputation": {
            "strategy": preprocessing_config["imputation_strategy"],
            "fill_value": (
                preprocessing_config.get("imputation_fill_value", 0)
                if preprocessing_config["imputation_strategy"] == "constant"
                else None
            )
        },
        "outlier_treatment": (
            "IQR clipping (bounds learned from training data)"
            if preprocessing_config["outlier_clipping"]
            else "disabled"
        ),
        "scaling": (
            "StandardScaler"
            if preprocessing_config["scaling"]
            else "disabled"
        ),
        "fit_scope": "training data only; validation data is transform-only"
    }

    (run_artifacts / "preprocessing_metadata.json").write_text(
        json.dumps(preprocessing_metadata, indent=2)
    )

    if train.empty or val.empty or train[TARGET_COLUMN].nunique() != 2 or val[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Training and validation data must contain usable rows and both target classes.")
    inspect_data(
    train_raw,
    val_raw,
    train,
    val,
    run_results,
    run_figures,
    config["preprocessing"]
)
    X_train, y_train = train[FEATURE_COLUMNS], train[TARGET_COLUMN]
    X_val, y_val = val[FEATURE_COLUMNS], val[TARGET_COLUMN]

    random_state = config["project"]["random_state"]
    model_configs = config["models"]



    candidates = []

    # Logistic Regression configurations
    if model_configs["logistic_regression"]["enabled"]:
        for lr_config in model_configs["logistic_regression"]["configurations"]:
            model_name = f"Logistic Regression - {lr_config['name']}"

            estimator = LogisticRegression(
                C=lr_config["C"],
                max_iter=lr_config["max_iter"],
                class_weight=lr_config["class_weight"],
                random_state=random_state
            )

            candidates.append((model_name, estimator))


    # Random Forest configurations
    if model_configs["random_forest"]["enabled"]:
        for rf_config in model_configs["random_forest"]["configurations"]:
            model_name = f"Random Forest - {rf_config['name']}"

            estimator = RandomForestClassifier(
                n_estimators=rf_config["n_estimators"],
                max_depth=rf_config["max_depth"],
                min_samples_split=rf_config["min_samples_split"],
                min_samples_leaf=rf_config["min_samples_leaf"],
                class_weight=rf_config["class_weight"],
                random_state=random_state,
                n_jobs=-1
            )

            candidates.append((model_name, estimator))


    if not candidates:
        raise ValueError("At least one model must be enabled in config.json.")

    fitted, rows, details = {}, [], {}
    for name, estimator in candidates:
        pipeline, predictions, probabilities, metrics = fit_evaluate(
    name,
    estimator,
    X_train,
    y_train,
    X_val,
    y_val,
    config["preprocessing"],
    config["threshold_tuning"],
    run_models
)
        false_positives, false_negatives = review_errors(
    X_val,
    y_val,
    predictions,
    probabilities
)

        false_positives.to_csv(
    run_results / f"{name.lower().replace(' ', '_')}_false_positives.csv",
    index=False
)

        false_negatives.to_csv(
    run_results / f"{name.lower().replace(' ', '_')}_false_negatives.csv",
    index=False
)
        fitted[name] = pipeline
        rows.append({key: value for key, value in metrics.items() if key != "confusion_matrix"})
        details[name] = metrics

    comparison = pd.DataFrame(rows).sort_values(["f1", "roc_auc", "accuracy"], ascending=False).reset_index(drop=True)
    comparison.to_csv(run_results / "model_comparison.csv", index=False)
    (run_results / "evaluation_details.json").write_text(json.dumps(details, indent=2))
    best_name = comparison.loc[0, "model"]
    best_pipeline = fitted[best_name]
    # Extract feature coefficients from the selected model
    classifier = best_pipeline.named_steps["classifier"]

    feature_names = best_pipeline.named_steps[
    "preprocessing"
    ].get_feature_names_out()

    if hasattr(classifier, "coef_"):
      importance_values = classifier.coef_[0]

    elif hasattr(classifier, "feature_importances_"):
      importance_values = classifier.feature_importances_

    else:
     raise ValueError(
        "The selected model does not provide feature importance."
    )

    feature_importance = pd.DataFrame({
      "feature": feature_names,
      "importance": importance_values
    })

    feature_importance["absolute_importance"] = (
    feature_importance["importance"].abs()
    )

    feature_importance = feature_importance.sort_values(
    by="absolute_importance",
    ascending=False
    )

    feature_importance.to_csv(
    run_results  / "feature_importance.csv",
    index=False
     )

    print("\nFeature Importance:")
    print(feature_importance.to_string(index=False))
    joblib.dump(best_pipeline, run_models / "best_model.joblib")
    # Export the selected fitted transformer separately for inspection/reuse.
    joblib.dump(best_pipeline.named_steps["preprocessing"], run_artifacts/ "preprocessor.joblib")

    reloaded = joblib.load(run_models / "best_model.joblib")

    best_threshold = float(comparison.loc[0, "selected_threshold"])
    save_run_history(
        config,
        comparison,
        best_name,
        best_threshold
    )
    snapshot_metadata = {
        "run_id": str(run_id),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "config": config,
        "preprocessing_metadata": preprocessing_metadata,
    }

    if args.snapshot_name:
        best_metrics = comparison.loc[
            comparison["model"] == best_name
        ].iloc[0].to_dict()
        snapshot_path = save_snapshot(
            name=args.snapshot_name,
            pipeline=best_pipeline,
            threshold=best_threshold,
            metadata={
                **snapshot_metadata,
                "model_name": best_name,
                "metrics": best_metrics,
            },
        )
        print(f"Snapshot saved successfully: {snapshot_path}")

    if args.additional_snapshot_model:
        selected_name = args.additional_snapshot_model
        selected_pipeline = fitted[selected_name]
        selected_row = comparison.loc[
            comparison["model"] == selected_name
        ].iloc[0]
        selected_threshold = float(selected_row["selected_threshold"])
        additional_snapshot_path = save_snapshot(
            name=args.additional_snapshot_name,
            pipeline=selected_pipeline,
            threshold=selected_threshold,
            metadata={
                **snapshot_metadata,
                "model_name": selected_name,
                "metrics": selected_row.to_dict(),
            },
        )
        print(
            f"Additional snapshot saved successfully: "
            f"{additional_snapshot_path}"
        )
     # Run Week 3 evaluation when both snapshots are saved.
    if args.snapshot_name and args.additional_snapshot_name:
        week3_artifacts = ARTIFACTS / "week3_evaluation"
        week3_artifacts.mkdir(parents=True, exist_ok=True)

        print("\nRunning Week 3 snapshot evaluation...")

        comparison_result = compare_snapshots(
            args.snapshot_name,
            args.additional_snapshot_name,
            X_val,
            y_val,
        )

        comparison_result["comparison"].to_csv(
            week3_artifacts / "snapshot_comparison.csv",
            index=True,
        )

        disagreements = analyze_prediction_disagreements(
            comparison_result,
            X_val,
            y_val,
            output_path=(
                week3_artifacts / "prediction_disagreements.csv"
            ),
        )

        robustness_report = bootstrap_robustness_evaluation(
            comparison_result,
            y_val,
            n_iterations=1000,
            random_state=42,
            output_path=(
                week3_artifacts / "robustness_report.csv"
            ),
        )

        calibration_result = calibration_analysis(
            comparison_result,
            y_val,
            n_bins=10,
            output_path=(
                week3_artifacts / "calibration_bins.csv"
            ),
        )

        report_result = export_structured_report(
            comparison_result,
            disagreements=disagreements,
            robustness_report=robustness_report,
            calibration_result=calibration_result,
            output_dir=week3_artifacts / "structured_report",
        )

        print("\nWeek 3 evaluation completed.")
        print("Structured report files:")
        print(report_result["json_path"])
        print(report_result["markdown_path"])

    original_probabilities = best_pipeline.predict_proba(X_val)[:, 1]
    reloaded_probabilities = reloaded.predict_proba(X_val)[:, 1]

    original_predictions = (
    original_probabilities >= best_threshold
    ).astype(int)

    reloaded_predictions = (
    reloaded_probabilities >= best_threshold
    ).astype(int)

    if not np.array_equal(original_predictions, reloaded_predictions):
       raise AssertionError(
        "Reloaded model predictions differ from the original predictions."
    )

    best_probabilities = reloaded_probabilities
    pd.DataFrame({"actual": y_val.to_numpy(), "predicted": reloaded_predictions,
                  "probability_class_1": best_probabilities}).to_csv(run_results / "validation_predictions.csv", index=False)

    # Three rows made up by hand (not taken from either dataset).
    # example_3 has a missing feature_2 to show the saved imputer works.
    synthetic = pd.DataFrame([
        {"feature_1": 1.2, "feature_2": 2.5, "feature_3": 0.6, "feature_4": 8},
        {"feature_1": -0.8, "feature_2": 6.5, "feature_3": 0.3, "feature_4": 1},
        {"feature_1": 0.4, "feature_2": np.nan, "feature_3": 0.5, "feature_4": 6},
    ], columns=FEATURE_COLUMNS)
    synthetic.insert(0, "example_id", ["example_1", "example_2", "example_3"])
    synthetic_probabilities = reloaded.predict_proba(
        synthetic[FEATURE_COLUMNS]
    )[:, 1]

    synthetic["predicted_class"] = (
        synthetic_probabilities >= best_threshold
    ).astype(int)

    synthetic["probability_class_1"] = synthetic_probabilities

    synthetic["confidence"] = np.where(
        synthetic["predicted_class"] == 1,
        synthetic_probabilities,
        1.0 - synthetic_probabilities,
    )
    synthetic.to_csv(run_results / "three_example_predictions.csv", index=False)


    print("Validation comparison:\n", comparison.to_string(index=False))

    if len(comparison) > 1:
        runner = comparison.loc[1]

        print(
            f"Selected model: {best_name} "
            f"(F1 {comparison.loc[0, 'f1']:.3f} vs "
            f"{runner['f1']:.3f} for {runner['model']}; "
            f"ROC-AUC {comparison.loc[0, 'roc_auc']:.3f} vs "
            f"{runner['roc_auc']:.3f}). "
            "Rule: highest F1, then ROC-AUC, then accuracy."
        )
    else:
        print(
            f"Selected model: {best_name} "
            f"(F1 {comparison.loc[0, 'f1']:.3f}, "
            f"ROC-AUC {comparison.loc[0, 'roc_auc']:.3f})."
        )

    print("Reload verification: passed")

    print("Synthetic example predictions:\n", synthetic.to_string(index=False))

    # Load external data without target labels
    external_data = pd.read_csv(DATA / "external_input.csv")

    # Validate the required feature columns
    missing_columns = [
        column for column in FEATURE_COLUMNS
        if column not in external_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"External data is missing columns: {missing_columns}"
        )

    # Keep only the required features in the correct order
    external_data = external_data[FEATURE_COLUMNS].copy()

    # Convert feature values to numeric
    for column in FEATURE_COLUMNS:
        external_data[column] = pd.to_numeric(
            external_data[column],
            errors="coerce"
        )

    # Generate predictions and probabilities
    external_probabilities = best_pipeline.predict_proba(
        external_data
    )[:, 1]

    external_predictions = (
        external_probabilities >= best_threshold
    ).astype(int)

    # Save prediction results
    external_results = external_data.copy()

    external_results["predicted_class"] = external_predictions
    external_results["probability_class_1"] = external_probabilities

    external_results.to_csv(
        run_results / "external_predictions.csv",
        index=False
    )

    print("\nExternal data predictions:")
    print(external_results.to_string(index=False))



if __name__ == "__main__":
    main()
