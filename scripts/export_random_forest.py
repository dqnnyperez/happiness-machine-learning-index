"""Export the evaluated forest for browser inference, plus sklearn parity cases.

Run from the repository root: python scripts/export_random_forest.py
"""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from random_forest import SEED, create_model, load_data

KEYS = ["gdp_per_capita", "social_support", "healthy_life_expectancy",
        "freedom", "generosity", "perceptions_of_corruption"]


def main():
    _, x, y = load_data(ROOT / "2019.csv")
    train, _ = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED)
    model = create_model().fit(x[train], y[train])
    trees = []
    for estimator in model.estimators_:
        tree = estimator.tree_
        trees.append({
            "left": tree.children_left.tolist(), "right": tree.children_right.tolist(),
            "feature": tree.feature.tolist(), "threshold": tree.threshold.tolist(),
            "value": tree.value[:, 0, 0].tolist(),
        })
    output = {"model": "Random forest", "features": KEYS,
              "training": {"seed": SEED, "trainCount": len(train), "testCount": len(y) - len(train)},
              "trees": trees}
    (ROOT / "frontend/src/mocks/randomForest.json").write_text(json.dumps(output, separators=(",", ":")) + "\n")
    rng = np.random.default_rng(SEED)
    # Include countries, slider-like inputs, and both sides of every split.
    cases = list(x) + list(rng.uniform(x.min(axis=0), x.max(axis=0), (100, 6)))
    for tree in trees:
        for feature, threshold in zip(tree["feature"], tree["threshold"]):
            if feature >= 0:
                for value in (threshold, np.nextafter(np.float32(threshold), np.float32(-np.inf)),
                              np.nextafter(np.float32(threshold), np.float32(np.inf))):
                    row = x[0].copy()
                    row[feature] = value
                    cases.append(row)
    matrix = np.array(cases)
    expected = model.predict(matrix)
    references = [{"values": dict(zip(KEYS, row.tolist())), "expected": float(score)}
                  for row, score in zip(matrix, expected)]
    (ROOT / "frontend/src/api/randomForest.reference.json").write_text(json.dumps(references, separators=(",", ":")) + "\n")
    print(f"Exported {len(trees)} trees and {len(references)} sklearn parity cases")


if __name__ == "__main__":
    main()
