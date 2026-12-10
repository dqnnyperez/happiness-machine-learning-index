import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

SEED = 42
FEATURES = [
    ("gdp_per_capita", "GDP per capita", "GDP per capita",
     "Contribution associated with economic output per person; not GDP in dollars."),
    ("social_support", "Social support", "Social support",
     "Contribution associated with having someone to count on."),
    ("healthy_life_expectancy", "Healthy life expectancy", "Healthy life expectancy",
     "Contribution associated with healthy lifespan; not a number of years."),
    ("freedom", "Freedom to make life choices", "Freedom to make life choices",
     "Contribution associated with freedom to choose how to live."),
    ("generosity", "Generosity", "Generosity",
     "Contribution associated with generosity."),
    ("perceptions_of_corruption", "Perceptions of corruption", "Perceptions of corruption",
     "Contribution associated with perceptions of corruption; not a corruption percentage."),
]


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: int(row["Overall rank"]))
    return rows


def metrics(name, actual, predicted):
    return {
        "model": name,
        "r2": round(float(r2_score(actual, predicted)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(actual, predicted))), 4),
        "mae": round(float(mean_absolute_error(actual, predicted)), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo
    out = repo / "frontend" / "src" / "mocks"
    rows = load(repo / "2019.csv")

    countries = [{
        "name": row["Country or region"],
        "year": 2019,
        "lifeLadder": float(row["Score"]),
        "indicators": {key: float(row[column]) for key, column, _, _ in FEATURES},
    } for row in rows]

    matrix = np.array([[float(row[column]) for _, column, _, _ in FEATURES] for row in rows])
    scores = np.array([float(row["Score"]) for row in rows])

    features = []
    for index, (key, _, label, definition) in enumerate(FEATURES):
        column = matrix[:, index]
        low, high = float(column.min()), float(column.max())
        features.append({
            "name": key,
            "label": label,
            "unit": "Score contribution",
            "definition": definition,
            "min": round(low, 3),
            "max": round(high, 3),
            "median": round(float(np.median(column)), 3),
            "mean": round(float(column.mean()), 3),
            "step": round((high - low) / 100, 5),
        })

    names = np.array([row["Country or region"] for row in rows])
    order = np.argsort(names)
    x_sorted, y_sorted = matrix[order], scores[order]
    train, test = train_test_split(np.arange(len(y_sorted)), test_size=0.2, random_state=SEED)

    forest = RandomForestRegressor(
        n_estimators=300, max_depth=6, min_samples_leaf=3,
        max_features=1.0, random_state=SEED, n_jobs=1,
    ).fit(x_sorted[train], y_sorted[train])
    linear = LinearRegression().fit(x_sorted[train], y_sorted[train])
    svr = make_pipeline(StandardScaler(), SVR(kernel="rbf")).fit(x_sorted[train], y_sorted[train])

    team_results = json.loads((repo / "results" / "random_forest.json").read_text())
    model_metrics = [
        {key: (round(value, 4) if isinstance(value, float) else value) for key, value in row.items()}
        for row in team_results["metrics"]
    ]
    model_metrics.append(metrics("Linear regression", y_sorted[test], linear.predict(x_sorted[test])))
    model_metrics.append(metrics("SVR", y_sorted[test], svr.predict(x_sorted[test])))
    model_metrics.sort(key=lambda row: row["rmse"])

    importance = []
    for name, model in (("Random forest", forest), ("Linear regression", linear), ("SVR", svr)):
        result = permutation_importance(
            model, x_sorted[test], y_sorted[test], n_repeats=30, random_state=SEED,
            scoring="neg_root_mean_squared_error",
        )
        for index, (key, _, _, _) in enumerate(FEATURES):
            importance.append({
                "model": name,
                "feature": key,
                "importance": round(float(result.importances_mean[index]), 4),
                "std": round(float(result.importances_std[index]), 4),
            })

    full_linear = LinearRegression().fit(matrix, scores)
    predict_model = {
        "model": "Linear regression",
        "intercept": round(float(full_linear.intercept_), 4),
        "coefficients": {key: round(float(coef), 4) for (key, _, _, _), coef in zip(FEATURES, full_linear.coef_)},
    }

    files = {
        "countries.json": countries,
        "features.json": features,
        "metrics.json": model_metrics,
        "importance.json": importance,
        "predictModel.json": predict_model,
    }
    for filename, data in files.items():
        (out / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {filename}")


if __name__ == "__main__":
    main()
