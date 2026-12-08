# Project

## Overview

A reproducible binary-classification workflow for a tabular dataset. The repository includes data inspection, preprocessing, two classification models, validation-based evaluation, model selection, persistence, and prediction verification.

## Dataset

The `data/` directory contains the training and validation CSV files. Each file has four numerical input columns (`feature_1` through `feature_4`) and one binary target column (`label`, values 0 and 1). The feature and target meanings are intentionally left unspecified.

## Requirements

Python 3.9 or newer.

Libraries: Pandas, NumPy, Scikit-learn, Matplotlib, Joblib.

## Setup and run

From the repository root:

```bash
python -m pip install -r requirements.txt
python main.py
```

The command runs the complete workflow and writes generated outputs to `artifacts/`, `models/`, `results/`, and `figures/`.

## Workflow

1. Load the training and validation datasets and validate their required columns and target values.
2. Inspect feature ranges, missing values, duplicate rows, and target-class balance.
3. Remove rows with invalid targets and remove exact duplicates from the training set. Missing feature values are retained for imputation.
4. Fit median imputation, IQR-based outlier clipping, and standardization inside each model pipeline. All preprocessing is fitted on training data only.
5. Train Logistic Regression and Random Forest using fixed random seeds.
6. Evaluate both models on the validation set using accuracy, precision, recall, F1-score, and ROC-AUC.
7. Select the model by highest F1-score, then ROC-AUC, then accuracy.
8. Save each fitted pipeline and the selected complete pipeline.
9. Reload the selected pipeline, verify that validation predictions are unchanged, and generate predictions for three hand-made feature rows.

## Outputs

- `artifacts/train_clean.csv` and `artifacts/val_clean.csv` — cleaned datasets.
- `artifacts/preprocessor.joblib` — fitted preprocessing transformer from the selected pipeline.
- `artifacts/preprocessing_metadata.json` — preprocessing configuration and fit-scope notes.
- `results/data_inspection.json` — dataset structure and quality summary.
- `results/model_comparison.csv` — validation metrics for both models.
- `results/evaluation_details.json` — metrics and confusion matrices.
- `results/validation_predictions.csv` — validation targets, predictions, and probabilities.
- `results/three_example_predictions.csv` — three hand-made test rows and predictions.
- `models/logistic_regression.joblib` — fitted baseline pipeline.
- `models/random_forest.joblib` — fitted second pipeline.
- `models/best_model.joblib` — selected preprocessing-and-classification pipeline.
- `figures/class_balance.png` — training target distribution.

## Notes

- The validation dataset is never used to fit preprocessing or train a classifier.
- The saved model includes preprocessing; supply the four feature columns in their original names when making predictions.
- The three example rows are made up by hand (one has a missing value) and have no true labels; they only show that the reloaded model returns valid predictions.
- Model scores are generated at run time and are not hard-coded.

## Project structure

```text
project/
├── data/
│   ├── dataset_A_train.csv
│   └── dataset_A_val.csv
├── artifacts/
│   ├── preprocessor.joblib
│   ├── preprocessing_metadata.json
│   ├── train_clean.csv
│   └── val_clean.csv
├── models/
│   ├── best_model.joblib
│   ├── logistic_regression.joblib
│   └── random_forest.joblib
├── results/
│   ├── data_inspection.json
│   ├── evaluation_details.json
│   ├── model_comparison.csv
│   ├── three_example_predictions.csv
│   └── validation_predictions.csv
├── figures/
│   └── class_balance.png
├── main.py
├── preprocessing.py
├── requirements.txt
└── README.md
```

## Keywords

**Binary Classification · Numeric Features · Model Selection**
