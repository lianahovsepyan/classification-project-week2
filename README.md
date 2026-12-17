# Configurable Binary Classification Pipeline

## Overview

A reproducible and configurable machine learning project for binary classification on tabular data.

The project provides an end-to-end classification workflow, including data inspection, configurable preprocessing, multiple model configurations, threshold optimization, validation-based model selection, error analysis, feature importance analysis, model persistence, and predictions on external datasets.

The pipeline is designed to support repeatable experiments while preserving the outputs of individual runs.
## Project Vision

I see this project as more than a basic binary classification model. My goal is to build a reproducible and configurable machine learning system that demonstrates the complete process of developing, evaluating, comparing, and improving classification models.

The project focuses on understanding not only how accurately a model predicts, but also how reliable its predictions are, how its performance changes across different validation samples, how confident it is in its decisions, and where different models disagree.

I want this project to demonstrate practical machine learning engineering principles, including experiment tracking, model versioning, threshold selection, robustness analysis, probability calibration, batch inference, and structured reporting.

My long-term vision is to extend this foundation into more advanced machine learning systems that are transparent, measurable, reproducible, and suitable for real-world data analysis.

The current implementation is an experimental classification framework, not a production-ready medical diagnostic system.

## Dataset

The `data/` directory contains the training and validation CSV files.

Each dataset contains:
- Four numerical input features: `feature_1`, `feature_2`, `feature_3`, and `feature_4`
- One binary target column: `label` (0 or 1)

The meanings of the features and target are intentionally left unspecified.

## Requirements

- Python 3.9 or newer
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

Install the dependencies using:

```bash
python -m pip install -r requirements.txt
```

## Setup and Execution

Clone the repository and navigate to the project directory.

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the complete classification workflow:

```bash
python main.py
```

The project configuration is defined in `config.json`.

To run predictions using the saved model through the command-line interface:

```bash
python predict.py
```

## Project Workflow

The pipeline performs the following steps:

1. **Data Loading and Validation**  
   Loads the training and validation datasets and checks required columns and target values.

2. **Data Inspection**  
   Analyzes feature distributions, missing values, duplicate rows, outliers, and target-class balance.

3. **Data Cleaning**  
   Removes invalid target rows and exact duplicate rows from the training dataset while retaining missing feature values for preprocessing.

4. **Configurable Preprocessing**  
   Applies the preprocessing settings defined in `config.json`, including:
   - Missing-value imputation
   - IQR-based outlier clipping
   - Feature scaling

   Preprocessing transformations are fitted on training data only.

5. **Multiple Model Configurations**  
   Supports multiple configurations of:
   - Logistic Regression
   - Random Forest

   Each enabled configuration is trained and evaluated during the same execution.

6. **Threshold Optimization**  
   Searches for an appropriate classification threshold using the configured metric and threshold range.

7. **Model Evaluation and Selection**  
   Evaluates each candidate using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - ROC-AUC

   The selected model is determined by the following priority:
   1. Highest F1-score
   2. Highest ROC-AUC in case of a tie
   3. Highest accuracy if the previous metrics are tied

8. **Error Analysis**  
   Generates separate reports for false positives and false negatives, including the corresponding feature values.

9. **Feature Importance Analysis**  
   Exports model coefficients or feature importance information to help examine the contribution of individual features.

10. **External Data Predictions**  
    Accepts external input data and generates predicted classes and class probabilities using the selected trained pipeline.

11. **Prediction Interface**  
    Provides two ways to make predictions using the saved model:
    - A command-line interface through `predict.py`.
    - A reusable Python function, `predict_features()`, that accepts a dictionary of feature values and returns the predicted class, class probability, confidence, and selected threshold.

    Example:

    ```python
    from predict import predict_features

    sample = {
        "feature_1": 1.2,
        "feature_2": 2.5,
        "feature_3": 0.6,
        "feature_4": 8
    }

    result = predict_features(sample)
    print(result)
    ```

12. **Experiment History and Reproducibility**  
    Records model configurations, selected thresholds, and evaluation metrics in a run history file.

13. **Model Persistence and Verification**  
    Saves fitted pipelines, reloads the selected model, and verifies that predictions remain consistent after reloading.

14. **Safe Experiment Reruns**  
    Creates separate timestamped output directories for each execution to prevent previous experiment results from being unintentionally overwritten.

15. **Named Model Snapshots**
    Saves named versions of trained pipelines, including the preprocessing component, classifier, selected threshold, and metadata. Existing snapshots are preserved to avoid accidental overwrites.

16. **Snapshot Comparison**
    Evaluates two saved snapshots on the same validation dataset and compares accuracy, precision, recall, F1-score, and ROC-AUC.

17. **Prediction Disagreement Analysis**
    Identifies validation samples where two snapshots produce different predictions and exports representative disagreement cases.

18. **Robustness Evaluation**
    Uses bootstrap resampling of fixed validation predictions to estimate metric variability and confidence intervals. This evaluates validation-sample variability without retraining the models.

19. **Calibration Analysis**
    Evaluates probability quality using Brier Score, Log Loss, and confidence bins that compare mean predicted confidence with observed prediction accuracy.

20. **Batch Inference**
    Supports CSV-based prediction using a selected named snapshot. Predictions, class probabilities, confidence values, threshold, and snapshot name are exported to an output CSV file.

21. **Structured Evaluation Reports**
    Exports model comparison and evaluation results in JSON and Markdown formats.

22. **Evidence Bundle**
    Collects generated evaluation outputs, snapshot metadata, and experiment artifacts into a ZIP archive.

23. **Automated Tests**
    Uses Python's built-in `unittest` framework to test snapshot saving and loading, batch prediction threshold behavior, structured report generation, and threshold optimization, including default threshold behavior and invalid configuration handling.


## Configuration

The `config.json` file controls the experiment settings.

It includes:

- Project name and random seed
- Enabled model families
- Multiple hyperparameter configurations for each model
- Missing-value imputation strategy
- Outlier clipping settings
- Feature scaling settings
- Threshold optimization settings and evaluation metric

This allows experiments to be modified without changing the main training code.

## Snapshot Management and Evaluation

The project supports saving and loading named model snapshots. Each snapshot stores:

- The complete fitted preprocessing and classification pipeline
- The classifier component
- The preprocessing component
- The selected decision threshold
- Metadata describing the model, configuration, and evaluation results

Two snapshots can be evaluated on the same validation dataset to compare their classification performance.

Additional evaluation tools include:

- Prediction disagreement analysis
- Bootstrap-based robustness evaluation
- Probability calibration analysis
- Structured JSON and Markdown report generation

### Batch Prediction

Batch inference can be performed using an existing named snapshot:

```bash
python predict.py --batch \
    --snapshot week3_baseline \
    --input data/external_input.csv \
    --output results/batch_predictions.csv
```

The input CSV must contain the required feature columns:

- `feature_1`
- `feature_2`
- `feature_3`
- `feature_4`

The output CSV includes the predicted class, probability, confidence, selected threshold, and snapshot name.

### Running Automated Tests

Run the project's automated tests with:

```bash
python -m unittest discover -s tests -v
```

The tests cover:
- Snapshot saving and loading.
- Batch prediction threshold behavior.
- Structured evaluation report generation.
- Threshold optimization using the F1-score.
- Default threshold behavior when optimization is disabled.
- Validation of invalid threshold configurations.


## Generated Outputs

Each execution creates timestamped directories under `results/`, `models/`, `artifacts/`, and `figures/`.

### Results

The results directory contains:

- `data_inspection.json` — dataset quality and preprocessing diagnostics
- `model_comparison.csv` — validation metrics and selected thresholds for all model configurations
- `evaluation_details.json` — detailed evaluation information and confusion matrices
- `validation_predictions.csv` — validation predictions and probabilities
- `three_example_predictions.csv` — predictions for synthetic example inputs
- `external_predictions.csv` — predictions for external input data
- `feature_importance.csv` — model coefficients or feature importance values
- False-positive and false-negative CSV reports for each model configuration

The `run_history.csv` file is maintained in the main `results/` directory and records experiment history.

### Models

The `models/` directory contains timestamped experiment folders with saved fitted model pipelines and the selected model.

### Artifacts

The `artifacts/` directory stores generated datasets, fitted preprocessing components, and preprocessing metadata.

### Figures

The `figures/` directory stores visual outputs generated during the workflow.

## Evaluation Results

In the current experiment, the selected configuration was:

**Logistic Regression — `lr_C_10`**

| Metric | Validation Result |
|---|---:|
| Accuracy | 98.77% |
| Precision | 100.00% |
| Recall | 95.83% |
| F1-score | 97.87% |
| ROC-AUC | 98.70% |
| Selected threshold | 0.65 |

These values are results from one execution and are not hard-coded. They may change when the dataset or configuration changes.
### Validation Results and Limitations

The model configurations and classification thresholds are selected using the validation dataset. Therefore, the reported validation metrics are used for model comparison and selection and should not be interpreted as an independent estimate of final test performance.

For an unbiased final performance assessment, the selected model should be evaluated on a separate, previously unseen test dataset that was not used during model or threshold selection.

## Reproducibility and Data Leakage Prevention

- A fixed random seed is used for reproducible experiments.
- Preprocessing is fitted on training data only.
- The validation dataset is reserved for model evaluation and selection.
- The saved prediction pipeline includes preprocessing and classification.
- Each execution stores its outputs in separate timestamped directories.
- Experiment history is preserved across executions.


## Project Structure

```text
classification-project/
│
├── data/
│
├── artifacts/
│   ├── week3_evaluation/
│   │   ├── prediction_disagreements.csv
│   │   ├── calibration_bins.csv
│   │   ├── calibration_summary.csv
│   │   ├── robustness_report.csv
│   │   ├── snapshot_comparison.csv
│   │   └── structured_report/
│   │       ├── evaluation_report.json
│   │       └── evaluation_report.md
│   │
│   └── evidence_bundle.zip
│
├── snapshots/
│   ├── week3_baseline/
│   ├── week3_rf_depth10/
│   ├── week3_pipeline_best/
│   └── week3_pipeline_rf200/
│
├── models/
├── results/
├── figures/
│
├── tests/
│   └── test_week3.py
│
├── main.py
├── predict.py
├── preprocessing.py
├── snapshots.py
├── snapshot_comparison.py
├── evidence_bundle.py
├── config.json
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- JSON Configuration
- Machine Learning Pipelines

## Keywords

**Machine Learning · Binary Classification · Logistic Regression · Random Forest · Data Preprocessing · Hyperparameter Configuration · Threshold Optimization · Model Evaluation · Feature Importance · Error Analysis · Model Snapshots · Snapshot Comparison · Bootstrap Robustness Evaluation · Probability Calibration · Batch Inference · Structured Evaluation Reports · Evidence Bundles · Reproducible Experiments**
