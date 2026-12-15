import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = [
    "GDP per capita", "Social support", "Healthy life expectancy",
    "Freedom to make life choices", "Generosity", "Perceptions of corruption",
]
SEED = 42


def load_data(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = ["Country or region", "Score", *FEATURES]
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if len(rows) < 20:
        raise ValueError("At least 20 country rows are required for this experiment.")
    countries, features, scores = [], [], []
    for line, row in enumerate(rows, start=2):
        name = row["Country or region"].strip()
        if not name or name.casefold() in {item.casefold() for item in countries}:
            raise ValueError(f"Empty or duplicate country at CSV line {line}.")
        try:
            values = [float(row[key]) for key in FEATURES]
            score = float(row["Score"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Missing or nonnumeric value at CSV line {line}.") from error
        if not np.isfinite([*values, score]).all() or not 0 <= score <= 10:
            raise ValueError(f"Nonfinite value or score outside 0–10 at CSV line {line}.")
        countries.append(name)
        features.append(values)
        scores.append(score)
    # Sorting makes the split stable even if the CSV's row order changes.
    order = np.argsort(countries)
    return np.array(countries)[order], np.array(features)[order], np.array(scores)[order]


def create_model():
    return RandomForestRegressor(
        n_estimators=300, max_depth=6, min_samples_leaf=3,
        max_features=1.0, random_state=SEED, n_jobs=1,
    )


def evaluate(path):
    countries, features, scores = load_data(path)
    train, test = train_test_split(np.arange(len(scores)), test_size=0.2, random_state=SEED)
    models = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Random forest": create_model(),
    }
    results = []
    predictions = {}
    for name, model in models.items():
        model.fit(features[train], scores[train])
        predicted = model.predict(features[test])
        predictions[name] = predicted.tolist()
        results.append({
            "model": name,
            "r2": float(r2_score(scores[test], predicted)),
            "rmse": float(np.sqrt(mean_squared_error(scores[test], predicted))),
            "mae": float(mean_absolute_error(scores[test], predicted)),
        })
    return {
        "dataset": str(Path(path)),
        "dataset_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "target": "Score", "features": FEATURES, "seed": SEED,
        "train_count": len(train), "test_count": len(test),
        "train_countries": countries[train].tolist(),
        "test_countries": countries[test].tolist(),
        "test_actual_scores": scores[test].tolist(),
        "test_predictions": predictions,
        "forest_settings": {
            "n_estimators": 300, "max_depth": 6, "min_samples_leaf": 3,
            "max_features": 1.0,
        },
        "metrics": sorted(results, key=lambda result: result["rmse"]),
        "limitations": [
            "One held-out split; settings are fixed, not tuned on the test set.",
            "The existing R scripts have not been evaluated on this split.",
            "These predictors are 2019 score contributions, not raw measurements or causal effects.",
            "Dataset provenance and completeness must be confirmed before treating results as final.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("2019.csv"))
    parser.add_argument("--output", type=Path, help="Optional JSON results file")
    args = parser.parse_args()
    try:
        result = evaluate(args.data)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot run the experiment: {error}\nSupply the full 2019 happiness CSV with --data.\n")
    print(f"Training countries: {result['train_count']}; held-out countries: {result['test_count']}")
    print(f"{'Model':20} {'R²':>9} {'RMSE':>9} {'MAE':>9}")
    for row in result["metrics"]:
        print(f"{row['model']:20} {row['r2']:9.4f} {row['rmse']:9.4f} {row['mae']:9.4f}")
    print("Evaluation uses a held-out split. Do not compare directly to in-sample R metrics.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
