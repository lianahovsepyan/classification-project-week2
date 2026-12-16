
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from snapshot_comparison import export_structured_report
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from snapshots import save_snapshot, load_snapshot
from predict import batch_predict


class TestWeek3(unittest.TestCase):

    def test_snapshot_save_and_load(self):
        X = np.array([[0], [1], [2], [3]], dtype=float)
        y = np.array([0, 0, 1, 1])

        pipeline = Pipeline([
            ("preprocessing", SimpleImputer(strategy="median")),
            ("classifier", LogisticRegression())
        ])
        pipeline.fit(X, y)

        with tempfile.TemporaryDirectory() as temp_dir:
            save_snapshot(
                name="test_snapshot",
                pipeline=pipeline,
                threshold=0.55,
                snapshots_dir=temp_dir
            )

            loaded = load_snapshot(
                name="test_snapshot",
                snapshots_dir=temp_dir
            )

            self.assertAlmostEqual(loaded["threshold"], 0.55)

            original_predictions = pipeline.predict(X)
            loaded_predictions = loaded["pipeline"].predict(X)

            np.testing.assert_array_equal(
                original_predictions,
                loaded_predictions
            )

    def test_batch_prediction_threshold(self):
        class FakePipeline:
            def predict_proba(self, X):
                return np.array([
                    [0.30, 0.70],
                    [0.60, 0.40]
                ])

        feature_columns = [
            "feature_1",
            "feature_2",
            "feature_3",
            "feature_4"
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "input.csv"
            output_path = Path(temp_dir) / "output.csv"

            input_data = pd.DataFrame({
                "feature_1": [1, 2],
                "feature_2": [3, 4],
                "feature_3": [5, 6],
                "feature_4": [7, 8]
            })

            input_data.to_csv(input_path, index=False)

            fake_snapshot = {
                "pipeline": FakePipeline(),
                "threshold": 0.60
            }

            with patch(
                "predict.load_snapshot",
                return_value=fake_snapshot
            ):
                batch_predict(
                    input_path=str(input_path),
                    output_path=str(output_path),
                    snapshot_name="test_snapshot"
                )

            results = pd.read_csv(output_path)

            self.assertEqual(
    results["predicted_class"].tolist(),
    [1, 0]
)
    def test_structured_report_export(self):
        comparison_result = {
            "snapshot_a": {
                "snapshot_name": "model_a",
                "threshold": 0.5,
                "metrics": {
                    "accuracy": 0.90,
                    "precision": 0.88,
                    "recall": 0.92,
                    "f1": 0.90,
                    "roc_auc": 0.95
                }
            },
            "snapshot_b": {
                "snapshot_name": "model_b",
                "threshold": 0.6,
                "metrics": {
                    "accuracy": 0.85,
                    "precision": 0.83,
                    "recall": 0.87,
                    "f1": 0.85,
                    "roc_auc": 0.91
                }
            }
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            result = export_structured_report(
                comparison_result=comparison_result,
                output_dir=temp_dir
            )

            self.assertTrue(result["json_path"].exists())
            self.assertTrue(result["markdown_path"].exists())

            self.assertEqual(
                result["report"]["snapshots"][0]["snapshot"],
                "model_a"
            )


if __name__ == "__main__":
    unittest.main()
