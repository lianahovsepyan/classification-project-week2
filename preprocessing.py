"""Reusable, leakage-safe preprocessing utilities for tabular classification."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURE_COLUMNS = ["feature_1", "feature_2", "feature_3", "feature_4"]
TARGET_COLUMN = "label"


def load_datasets(train_path, validation_path):
    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    frames = []
    for name, frame in (("training", train), ("validation", validation)):
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{name} data is missing required columns: {missing}")
        frame = frame[required].copy()
        for column in required:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frames.append(frame)
    return frames[0], frames[1]


def clean_training_data(frame):
    data = frame.copy()
    data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    data = data[data[TARGET_COLUMN].isin([0, 1])].copy()
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)
    return data.drop_duplicates().reset_index(drop=True)


def clean_validation_data(frame):
    data = frame.copy()
    data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    data = data[data[TARGET_COLUMN].isin([0, 1])].copy()
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)
    return data.reset_index(drop=True)



class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric values using bounds learned during fit."""

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)

        q1 = np.nanpercentile(values, 25, axis=0)
        q3 = np.nanpercentile(values, 75, axis=0)

        spread = q3 - q1

        self.lower_ = q1 - self.factor * spread
        self.upper_ = q3 + self.factor * spread

        return self

    def transform(self, X):
        return np.clip(
            np.asarray(X, dtype=float),
            self.lower_,
            self.upper_
        )

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray(
                [f"x{i}" for i in range(len(self.lower_))],
                dtype=object
            )

        return np.asarray(input_features, dtype=object)

def build_preprocessor(feature_columns=FEATURE_COLUMNS, preprocessing_config=None):
    if preprocessing_config is None:
        preprocessing_config = {
            "imputation_strategy": "median",
            "scaling": True,
            "outlier_clipping": True,
        }

    imputation_strategy = preprocessing_config["imputation_strategy"]

    allowed_strategies = ["mean", "median", "most_frequent", "constant"]

    if imputation_strategy not in allowed_strategies:
        raise ValueError(
            f"Unsupported imputation strategy: {imputation_strategy}"
        )

    numeric_steps = [
        (
    "imputer",
    SimpleImputer(
        strategy=imputation_strategy,
        fill_value=preprocessing_config.get("imputation_fill_value", 0)
    )
)
    ]

    if preprocessing_config["outlier_clipping"]:
        numeric_steps.append(
            ("outlier_clipper", IQRClipper())
        )

    if preprocessing_config["scaling"]:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    return ColumnTransformer(
        [("numeric", numeric_pipeline, list(feature_columns))],
        remainder="drop",
    )
