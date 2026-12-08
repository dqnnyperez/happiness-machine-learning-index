"""Synthetic checks validate the pipeline, not happiness prediction accuracy."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from linear_regression import FEATURES, evaluate, explain_prediction, load_data


class LinearRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "synthetic.csv"
        rng = np.random.default_rng(7)
        self.rows = []
        for i in range(60):
            features = rng.uniform(0, 1, 6)
            self.rows.append({"Country or region": f"Synthetic {i:02}",
                              "Score": 3 + 4 * features[0] - 1.5 * features[1],
                              **dict(zip(FEATURES, features))})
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
        training_mean = np.mean([scores[country] for country in result["train_countries"]])
        np.testing.assert_allclose(result["test_predictions"]["Mean baseline"], training_mean)

        model_names = {"Mean baseline", "OLS", "Ridge", "Lasso", "ElasticNet"}
        self.assertEqual(set(result["test_predictions"]), model_names)
        for model_name in model_names:
            self.assertEqual(len(result["test_predictions"][model_name]), 12)

        metric_models = {entry["model"] for entry in result["metrics"]}
        self.assertEqual(metric_models, model_names)
        self.assertEqual(len(result["metrics"]), len(model_names))
        metric_fields = ("r2", "rmse", "mae", "cv_r2", "cv_rmse")
        for entry in result["metrics"]:
            for field in metric_fields:
                self.assertTrue(np.isfinite(entry[field]), (entry["model"], field, entry[field]))

    def test_linear_models_recover_signal_and_standardized_weights(self):
        rng = np.random.default_rng(23)
        self.rows = []
        for i in range(80):
            features = rng.uniform(0, 1, 6)
            score = 2.0 + 5.0 * features[0] + rng.normal(0, 0.05)
            self.rows.append({"Country or region": f"Signal {i:02}",
                              "Score": score, **dict(zip(FEATURES, features))})
        self.write_rows()

        result = evaluate(self.path)
        metric_by_model = {entry["model"]: entry for entry in result["metrics"]}
        for model_name in ("OLS", "Ridge", "Lasso", "ElasticNet"):
            with self.subTest(model=model_name):
                self.assertGreater(metric_by_model[model_name]["r2"],
                                   metric_by_model["Mean baseline"]["r2"])
                self.assertGreater(metric_by_model[model_name]["cv_r2"], 0.5)

        details_by_model = result["model_details"]
        linear_models = ("OLS", "Ridge", "Lasso", "ElasticNet")
        self.assertTrue(set(linear_models).issubset(details_by_model))
        for model_name in linear_models:
            with self.subTest(model=model_name):
                details = details_by_model[model_name]
                self.assertIn("intercept", details)
                self.assertIn("coefficients", details)
                self.assertIn("standardized_weights", details)
                self.assertIn("hyperparameters", details)
                self.assertEqual(set(details["coefficients"]), set(FEATURES))
                self.assertEqual(set(details["standardized_weights"]), set(FEATURES))
                weights = details["standardized_weights"]
                other_weights = [abs(weights[feature]) for feature in FEATURES[1:]]
                self.assertGreater(abs(weights[FEATURES[0]]), max(other_weights))

    def test_explain_prediction_sums_to_predicted_score(self):
        result = evaluate(self.path)
        test_country = result["test_countries"][0]
        test_row = next(row for row in self.rows
                        if row["Country or region"] == test_country)
        row_features = {feature: test_row[feature] for feature in FEATURES}
        explanation = explain_prediction(row_features, result["model_details"]["OLS"])

        self.assertEqual(set(explanation["contributions"]), set(FEATURES))
        coefficients = result["model_details"]["OLS"]["coefficients"]
        for feature in FEATURES:
            self.assertAlmostEqual(
                explanation["contributions"][feature],
                coefficients[feature] * row_features[feature],
            )
        contribution_sum = explanation["intercept"] + sum(explanation["contributions"].values())
        self.assertAlmostEqual(explanation["predicted_score"], contribution_sum)
        self.assertAlmostEqual(explanation["predicted_score"],
                               result["test_predictions"]["OLS"][0])

    def test_holdout_scores_do_not_affect_training_or_cv(self):
        baseline_result = evaluate(self.path, seed=42)
        test_set = set(baseline_result["test_countries"])
        for row in self.rows:
            if row["Country or region"] in test_set:
                row["Score"] = row["Score"] + 50.0
        self.write_rows()

        mutated_result = evaluate(self.path, seed=42)
        self.assertEqual(baseline_result["train_countries"], mutated_result["train_countries"])
        self.assertEqual(baseline_result["test_countries"], mutated_result["test_countries"])
        self.assertEqual(baseline_result["model_details"], mutated_result["model_details"])
        self.assertEqual(baseline_result["test_predictions"], mutated_result["test_predictions"])
        baseline_cv = {m["model"]: (m["cv_r2"], m["cv_rmse"]) for m in baseline_result["metrics"]}
        mutated_cv = {m["model"]: (m["cv_r2"], m["cv_rmse"]) for m in mutated_result["metrics"]}
        self.assertEqual(baseline_cv, mutated_cv)

    def test_too_few_rows_for_nested_cv_rejected(self):
        self.rows = self.rows[:3]
        self.write_rows()
        with self.assertRaises(ValueError):
            evaluate(self.path)

    def test_duplicate_countries_rejected(self):
        self.rows[1]["Country or region"] = self.rows[0]["Country or region"]
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "duplicate country"):
            load_data(self.path)

    def test_missing_and_nonfinite_features_and_score_rejected(self):
        for column in (FEATURES[0], "Score"):
            valid_value = self.rows[0][column]
            for value in ("", "NaN", "inf"):
                with self.subTest(column=column, value=value):
                    self.rows[0][column] = value
                    self.write_rows()
                    with self.assertRaises(ValueError):
                        load_data(self.path)
            self.rows[0][column] = valid_value


if __name__ == "__main__":
    unittest.main()
