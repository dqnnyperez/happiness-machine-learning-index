"""Export all demo models on the same split as the random forest.

Run after export_random_forest.py. Linear models reuse the project's fitting
and training-only tuning functions; SVR uses the existing fixture settings.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import linear_regression as linear
from random_forest import SEED, create_model, load_data
from export_random_forest import KEYS


def main():
    countries, x, y = load_data(ROOT / "2019.csv")
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED)
    xt, yt = x[train], y[train]
    ridge_alpha = linear._tune_ridge(xt, yt, 5)
    lasso_alpha, _ = linear._tune_elasticnet(xt, yt, 5, (1.0,), linear.LASSO_ALPHAS)
    en_alpha, en_ratio = linear._tune_elasticnet(xt, yt, 5, linear.ELASTICNET_L1_RATIOS, linear.ELASTICNET_ALPHAS)
    fitted = [
        ("linear-regression", "Linear regression", linear._fit_ols(xt, yt)),
        ("ridge", "Ridge", linear._fit_ridge(xt, yt, ridge_alpha)),
        ("lasso", "Lasso", linear._fit_elasticnet(xt, yt, lasso_alpha, 1.0)),
        ("elastic-net", "ElasticNet", linear._fit_elasticnet(xt, yt, en_alpha, en_ratio)),
    ]
    models = []
    predictors = {}
    for key, name, (intercept, coef, _) in fitted:
        models.append({"id": key, "name": name, "kind": "linear", "intercept": float(intercept), "coefficients": coef.tolist()})
        predictors[key] = lambda values, b=intercept, w=coef: b + values @ w
    tree = DecisionTreeRegressor(max_depth=6, min_samples_leaf=3, random_state=SEED).fit(xt, yt)
    t = tree.tree_
    models.append({"id": "decision-tree", "name": "Decision tree", "kind": "tree",
                   "left": t.children_left.tolist(), "right": t.children_right.tolist(),
                   "feature": t.feature.tolist(), "threshold": t.threshold.tolist(), "value": t.value[:, 0, 0].tolist()})
    predictors["decision-tree"] = tree.predict
    pipeline = make_pipeline(StandardScaler(), SVR(kernel="rbf")).fit(xt, yt)
    scaler, svr = pipeline.steps[0][1], pipeline.steps[1][1]
    models.append({"id": "svr", "name": "SVR", "kind": "svr", "mean": scaler.mean_.tolist(),
                   "scale": scaler.scale_.tolist(), "support": svr.support_vectors_.tolist(),
                   "dual": svr.dual_coef_[0].tolist(), "intercept": float(svr.intercept_[0]), "gamma": float(svr._gamma)})
    predictors["svr"] = pipeline.predict
    models.append({"id": "mean-baseline", "name": "Mean baseline", "kind": "linear", "intercept": float(yt.mean()), "coefficients": [0.0] * 6})
    predictors["mean-baseline"] = lambda values: np.full(len(values), yt.mean())
    forest = create_model().fit(xt, yt)
    predictors["random-forest"] = forest.predict
    names = {m["id"]: m["name"] for m in models} | {"random-forest": "Random forest"}
    metrics = []
    for key, predict in predictors.items():
        predicted = predict(x[test])
        metrics.append({"id": key, "name": names[key], "rmse": float(np.sqrt(mean_squared_error(y[test], predicted))),
                        "mae": float(mean_absolute_error(y[test], predicted)), "r2": float(r2_score(y[test], predicted))})
    output = {"features": KEYS, "models": models, "metrics": sorted(metrics, key=lambda m: m["rmse"]),
              "training": {"seed": SEED, "trainCount": len(train), "testCount": len(test),
                           "testCountries": countries[test].tolist()},
              "parameters": {"ridgeAlpha": float(ridge_alpha), "lassoAlpha": float(lasso_alpha),
                             "elasticNetAlpha": float(en_alpha), "elasticNetRatio": float(en_ratio)}}
    (ROOT / "frontend/src/mocks/comparisonModels.json").write_text(json.dumps(output, separators=(",", ":")) + "\n")
    rng = np.random.default_rng(SEED)
    cases = np.vstack([x, rng.uniform(x.min(axis=0), x.max(axis=0), (100, 6))])
    references = [{"values": dict(zip(KEYS, row.tolist())),
                   "predictions": {key: float(np.clip(predict(row[None, :])[0], 0, 10)) for key, predict in predictors.items()}}
                  for row in cases]
    (ROOT / "frontend/src/api/comparison.reference.json").write_text(json.dumps(references, separators=(",", ":")) + "\n")
    print(f"Exported {len(predictors)} models on {len(train)}/{len(test)} shared split")


if __name__ == "__main__":
    main()
