from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from snapshots import load_snapshot
from sklearn.metrics import brier_score_loss, log_loss
def calibration_analysis(
    comparison_result,
    y_val,
    n_bins=10,
    output_path=None,
):
    """
    Evaluate probability calibration for saved snapshots.

    Lower Brier Score and Log Loss indicate better
    probabilistic predictions.
    """

    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")

    y_true = np.asarray(y_val)

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            "Calibration analysis requires both target classes."
        )

    snapshots = [
        comparison_result["snapshot_a"],
        comparison_result["snapshot_b"],
    ]

    summary_rows = []
    calibration_rows = []

    bin_edges = np.linspace(0, 1, n_bins + 1)

    for snapshot in snapshots:
        name = snapshot["snapshot_name"]
        probabilities = np.clip(
            snapshot["probabilities"],
            1e-15,
            1 - 1e-15,
        )

        brier = brier_score_loss(y_true, probabilities)
        loss = log_loss(y_true, probabilities, labels=[0, 1])

        summary_rows.append({
            "snapshot": name,
            "brier_score": brier,
            "log_loss": loss,
        })

        bin_indices = np.digitize(
            probabilities,
            bin_edges[1:-1],
        )

        for bin_number in range(n_bins):
            mask = bin_indices == bin_number

            if not mask.any():
                continue

            calibration_rows.append({
                "snapshot": name,
                "bin": bin_number + 1,
                "sample_count": int(mask.sum()),
                "mean_predicted_probability": probabilities[mask].mean(),
                "observed_positive_rate": y_true[mask].mean(),
            })

    summary = pd.DataFrame(summary_rows)
    calibration = pd.DataFrame(calibration_rows)

    print("\nCalibration Analysis")
    print("=" * 75)

    print("\nSummary Metrics:")
    print(summary.round(4).to_string(index=False))

    print("\nCalibration Bins:")
    print(calibration.round(4).to_string(index=False))

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        summary.to_csv(
            output_path.parent / "calibration_summary.csv",
            index=False,
        )

        calibration.to_csv(
            output_path,
            index=False,
        )

        print("\nCalibration reports saved:")
        print(output_path)
        print(output_path.parent / "calibration_summary.csv")

    return {
        "summary": summary,
        "calibration": calibration,
    }


PROJECT_ROOT = Path(__file__).resolve().parent
SNAPSHOTS_DIR = PROJECT_ROOT / "snapshots"


METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]


def evaluate_snapshot(snapshot, X_val, y_val):
    """
    Evaluate one saved snapshot on a validation dataset.

    The snapshot's own decision threshold is used
    to convert probabilities into class predictions.
    """

    pipeline = snapshot["pipeline"]
    threshold = snapshot["threshold"]

    y_true = np.asarray(y_val)

    if len(X_val) != len(y_true):
        raise ValueError(
            "X_val and y_val must contain the same number of samples."
        )

    if len(y_true) == 0:
        raise ValueError("Validation dataset cannot be empty.")

    if not hasattr(pipeline, "predict_proba"):
        raise TypeError(
            "The saved pipeline must support predict_proba()."
        )

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(
            y_true,
            probabilities,
        )
    else:
        metrics["roc_auc"] = np.nan

    return {
        "snapshot_name": snapshot["name"],
        "threshold": threshold,
        "predictions": predictions,
        "probabilities": probabilities,
        "metrics": metrics,
    }


def compare_snapshots(
    snapshot_a_name,
    snapshot_b_name,
    X_val,
    y_val,
    snapshots_dir=SNAPSHOTS_DIR,
):
    """
    Compare two saved snapshots on the same validation dataset.

    Returns:
        A dictionary containing:
        - metrics comparison
        - predictions from both snapshots
        - probabilities from both snapshots
        - threshold information
    """

    snapshot_a = load_snapshot(
        snapshot_a_name,
        snapshots_dir=snapshots_dir,
    )

    snapshot_b = load_snapshot(
        snapshot_b_name,
        snapshots_dir=snapshots_dir,
    )

    result_a = evaluate_snapshot(
        snapshot_a,
        X_val,
        y_val,
    )

    result_b = evaluate_snapshot(
        snapshot_b,
        X_val,
        y_val,
    )

    comparison = pd.DataFrame({
        snapshot_a_name: result_a["metrics"],
        snapshot_b_name: result_b["metrics"],
    })

    comparison["difference_B_minus_A"] = (
        comparison[snapshot_b_name]
        - comparison[snapshot_a_name]
    )

    print("\nSnapshot Comparison")
    print("=" * 75)

    print(f"Snapshot A: {snapshot_a_name}")
    print(f"Threshold A: {result_a['threshold']:.4f}")

    print(f"\nSnapshot B: {snapshot_b_name}")
    print(f"Threshold B: {result_b['threshold']:.4f}")

    print("\nMetric Comparison:")
    print(comparison.round(4).to_string())

    return {
        "comparison": comparison,
        "snapshot_a": result_a,
        "snapshot_b": result_b,
    }
def analyze_prediction_disagreements(
    comparison_result,
    X_val,
    y_val,
    output_path=None,
):
    """
    Analyze cases where two saved snapshots make
    different predictions on the same validation dataset.

    Returns a DataFrame containing disagreement cases.
    """

    result_a = comparison_result["snapshot_a"]
    result_b = comparison_result["snapshot_b"]

    name_a = result_a["snapshot_name"]
    name_b = result_b["snapshot_name"]

    y_true = np.asarray(y_val)
    predictions_a = result_a["predictions"]
    predictions_b = result_b["predictions"]

    if not (
        len(y_true)
        == len(predictions_a)
        == len(predictions_b)
        == len(X_val)
    ):
        raise ValueError("All inputs must have the same number of samples.")

    # Create a table containing original features.
    analysis = pd.DataFrame(X_val).reset_index(drop=True)

    analysis["true_label"] = y_true
    analysis[f"{name_a}_prediction"] = predictions_a
    analysis[f"{name_b}_prediction"] = predictions_b

    analysis[f"{name_a}_probability"] = result_a["probabilities"]
    analysis[f"{name_b}_probability"] = result_b["probabilities"]

    # Determine whether each model predicted correctly.
    correct_a = predictions_a == y_true
    correct_b = predictions_b == y_true

    analysis["comparison_result"] = np.select(
        [
            correct_a & correct_b,
            ~correct_a & ~correct_b,
            correct_a & ~correct_b,
            ~correct_a & correct_b,
        ],
        [
            "Both correct",
            "Both incorrect",
            f"{name_a} correct, {name_b} incorrect",
            f"{name_a} incorrect, {name_b} correct",
        ],
        default="Unknown",
    )

    # Keep only cases where predictions are different.
    disagreements = analysis[
        predictions_a != predictions_b
    ].copy()

    print("\nPrediction Disagreement Analysis")
    print("=" * 75)

    print(f"Total validation samples: {len(analysis)}")
    print(f"Agreements: {(predictions_a == predictions_b).sum()}")
    print(f"Disagreements: {len(disagreements)}")

    print("\nDisagreement breakdown:")
    print(
        disagreements["comparison_result"]
        .value_counts()
        .to_string()
    )

    print("\nDisagreement Examples:")
    if disagreements.empty:
        print("The two models made identical predictions.")
    else:
        print(disagreements.to_string(index=False))

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        disagreements.to_csv(output_path, index=False)
        print(f"\nDisagreement report saved to: {output_path}")

    return disagreements
def bootstrap_robustness_evaluation(
    comparison_result,
    y_val,
    n_iterations=1000,
    random_state=42,
    output_path=None,
):
    """
    Evaluate metric stability using bootstrap resampling.

    The saved models remain fixed. Validation observations
    are repeatedly sampled with replacement.
    """

    if n_iterations < 1:
        raise ValueError("n_iterations must be at least 1.")

    y_true = np.asarray(y_val)
    rng = np.random.default_rng(random_state)

    results = []

    snapshots = [
        comparison_result["snapshot_a"],
        comparison_result["snapshot_b"],
    ]

    for snapshot in snapshots:
        name = snapshot["snapshot_name"]
        predictions = snapshot["predictions"]
        probabilities = snapshot["probabilities"]

        if len(y_true) != len(predictions):
            raise ValueError("Prediction and label lengths must match.")

        iteration_metrics = []

        for _ in range(n_iterations):
            indices = rng.choice(
                len(y_true),
                size=len(y_true),
                replace=True,
            )

            y_sample = y_true[indices]
            pred_sample = predictions[indices]
            prob_sample = probabilities[indices]

            metrics = {
                "accuracy": accuracy_score(
                    y_sample, pred_sample
                ),
                "precision": precision_score(
                    y_sample, pred_sample, zero_division=0
                ),
                "recall": recall_score(
                    y_sample, pred_sample, zero_division=0
                ),
                "f1": f1_score(
                    y_sample, pred_sample, zero_division=0
                ),
                "roc_auc": (
                    roc_auc_score(y_sample, prob_sample)
                    if len(np.unique(y_sample)) == 2
                    else np.nan
                ),
            }

            iteration_metrics.append(metrics)

        frame = pd.DataFrame(iteration_metrics)

        for metric in METRICS:
            results.append({
                "snapshot": name,
                "metric": metric,
                "mean": frame[metric].mean(),
                "std": frame[metric].std(),
                "lower_95": frame[metric].quantile(0.025),
                "upper_95": frame[metric].quantile(0.975),
            })

    report = pd.DataFrame(results)

    print("\nBootstrap Robustness Evaluation")
    print("=" * 75)
    print(f"Bootstrap iterations: {n_iterations}")
    print(report.round(4).to_string(index=False))

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(output_path, index=False)
        print(f"\nRobustness report saved to: {output_path}")

    return report
def export_structured_report(
    comparison_result,
    disagreements=None,
    robustness_report=None,
    calibration_result=None,
    output_dir="artifacts/structured_report",
):
    """
    Export a structured model evaluation report
    in Markdown and JSON formats.
    """

    import json
    from datetime import datetime

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshot_a = comparison_result["snapshot_a"]
    snapshot_b = comparison_result["snapshot_b"]

    snapshots = [snapshot_a, snapshot_b]

    # Prepare snapshot comparison.
    comparison_rows = []

    for snapshot in snapshots:
        comparison_rows.append({
            "snapshot": snapshot["snapshot_name"],
            "threshold": snapshot["threshold"],
            **snapshot["metrics"],
        })

    comparison_table = pd.DataFrame(comparison_rows)

    # Analyze prediction disagreements.
    disagreement_summary = {}

    if disagreements is not None:
        if "comparison_result" in disagreements.columns:
            disagreement_summary = {
                str(key): int(value)
                for key, value in
                disagreements["comparison_result"]
                .value_counts()
                .items()
            }

        disagreement_count = len(disagreements)
    else:
        disagreement_count = 0

    # Prepare robustness results.
    robustness_data = []

    if robustness_report is not None:
        robustness_data = robustness_report.to_dict(
            orient="records"
        )

    # Prepare calibration results.
    calibration_data = {}

    if calibration_result is not None:
        calibration_data = {
            "summary": calibration_result["summary"].to_dict(
                orient="records"
            ),
            "calibration_bins": calibration_result[
                "calibration"
            ].to_dict(orient="records"),
        }

    # Build complete report.
    report = {
        "report_title": "Classification Model Evaluation Report",
        "generated_at": datetime.now().isoformat(),
        "snapshots": comparison_table.to_dict(
            orient="records"
        ),
        "prediction_disagreement": {
            "total_disagreements": disagreement_count,
            "breakdown": disagreement_summary,
        },
        "robustness_evaluation": robustness_data,
        "calibration_analysis": calibration_data,
        "interpretation": {
            "validation_comparison": (
                "The models were evaluated on the same validation dataset."
            ),
            "robustness_method": (
                "Bootstrap resampling was applied to fixed model "
                "predictions. Models were not retrained."
            ),
            "calibration_method": (
                "Brier Score and Log Loss were used to evaluate "
                "probability calibration."
            ),
        },
    }

    # Export JSON.
    json_path = output_dir / "evaluation_report.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=lambda value: (
                value.item()
                if hasattr(value, "item")
                else str(value)
            ),
        )

    # Build Markdown report.
    markdown = [
        "# Classification Model Evaluation Report",
        "",
        f"Generated at: {report['generated_at']}",
        "",
        "## 1. Snapshot Comparison",
        "",
        comparison_table.to_markdown(index=False),
        "",
        "## 2. Prediction Disagreement Analysis",
        "",
        f"Total disagreements: {disagreement_count}",
        "",
        "### Disagreement Breakdown",
        "",
    ]

    if disagreement_summary:
        for category, count in disagreement_summary.items():
            markdown.append(f"- {category}: {count}")
    else:
        markdown.append("No disagreement details provided.")

    markdown.extend([
        "",
        "## 3. Robustness Evaluation",
        "",
    ])

    if robustness_report is not None:
        markdown.append(
            robustness_report.to_markdown(index=False)
        )
    else:
        markdown.append("Robustness results were not provided.")

    markdown.extend([
        "",
        "## 4. Calibration Analysis",
        "",
    ])

    if calibration_result is not None:
        markdown.append(
            calibration_result["summary"].to_markdown(
                index=False
            )
        )
    else:
        markdown.append("Calibration results were not provided.")

    markdown.extend([
        "",
        "## 5. Interpretation and Limitations",
        "",
        "- Both snapshots were evaluated on the same validation dataset.",
        "- Different thresholds affect class predictions and threshold-dependent metrics.",
        "- Bootstrap evaluation measures validation-sample variability; it does not measure retraining variability.",
        "- Calibration bins with small sample counts should be interpreted cautiously.",
        "- Results describe this validation dataset and do not guarantee performance on unseen data.",
        "",
    ])

    markdown_path = output_dir / "evaluation_report.md"

    markdown_path.write_text(
        "\n".join(markdown),
        encoding="utf-8",
    )

    print("\nStructured Report Export Completed")
    print("=" * 55)
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")

    return {
        "json_path": json_path,
        "markdown_path": markdown_path,
        "report": report,
    }