"""Synthetic checks validate the pipeline, not happiness prediction accuracy."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from random_forest import FEATURES, evaluate, load_data


class RandomForestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "synthetic.csv"
        rng = np.random.default_rng(7)
        self.rows = []
        for i in range(60):
            features = rng.uniform(0, 1, 6)
            self.rows.append({"Country or region": f"Synthetic {i:02}",
                              "Score": 3 + 4 * features[0], **dict(zip(FEATURES, features))})
        self.write_rows()

    def write_rows(self):
        with self.path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["Country or region", "Score", *FEATURES])
            writer.writeheader()
            writer.writerows(self.rows)

    def test_reproducible_disjoint_split_and_training_only_baseline(self):
        result = evaluate(self.path)
        self.assertEqual(result, evaluate(self.path))
        self.assertFalse(set(result["train_countries"]) & set(result["test_countries"]))
        self.assertEqual(result["test_count"], 12)
        scores = {row["Country or region"]: row["Score"] for row in self.rows}
        expected = np.mean([scores[name] for name in result["train_countries"]])
        np.testing.assert_allclose(result["test_predictions"]["Mean baseline"], expected)
        self.assertEqual(len(result["test_predictions"]["Random forest"]), 12)
        self.assertTrue(all(np.isfinite(row[key]) for row in result["metrics"] for key in ("r2", "rmse", "mae")))

    def test_duplicate_countries_rejected(self):
        self.rows[1]["Country or region"] = self.rows[0]["Country or region"]
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "duplicate country"):
            load_data(self.path)

    def test_missing_and_nonfinite_features_rejected(self):
        for value in ("", "NaN", "inf"):
            with self.subTest(value=value):
                self.rows[0][FEATURES[0]] = value
                self.write_rows()
                with self.assertRaises(ValueError):
                    load_data(self.path)


if __name__ == "__main__":
    unittest.main()
