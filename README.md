# Happiness Machine Learning Index

CS222 team project: Happiness Machine Learning Index.

The React/TypeScript frontend explores 156 countries from `2019.csv` and
provides interactive happiness estimates. The model selector defaults to random
forest and also offers linear regression. Predictions run in the browser.

From `frontend/`, run `npm ci` and `npm run dev` for development, or
`npm run build` to produce `frontend/dist` for static hosting on Render.
Run `npm test` for frontend checks, including comparison with scikit-learn
random forest predictions.

To regenerate the browser forest, install NumPy and scikit-learn, then run
`python scripts/export_random_forest.py` from the repository root. This uses
the same model factory and seed-42 80/20 split as `random_forest.py`, exporting
all 300 trees and reference predictions. Rerun this export after changing the
forest or dataset. Browser inference averages the tree predictions and preserves
scikit-learn's float32 input conversion. Linear regression remains a separate
model; the selector does not combine the two models.

The forest uses 124 training countries and holds out 32 for evaluation. The
linear regression demo coefficients were fitted on all 156 countries, so their
displayed country predictions are not a fair held-out accuracy comparison.
The data is a local 2019 snapshot; indicator values are score contributions,
and estimates do not establish causation. The original dataset download source
still needs to be documented and verified.

## Team

- [dqnnyperez](https://github.com/dqnnyperez)
- [richiepeterson](https://github.com/richiepeterson)
- [Prappies](https://github.com/Prappies)
- [Aasa06](https://github.com/Aasa06)
