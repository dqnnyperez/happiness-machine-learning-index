# Happiness Machine Learning Index

CS 222 team project. We train and compare machine learning models that predict a country's happiness score from six indicators in the 2019 World Happiness Report, then let people explore those predictions in an interactive web app.

## What it does

- **Model pipelines (Python):** load and validate `2019.csv` (156 countries), split the data into training and test sets, and fit and evaluate several regression models against a mean baseline.
- **Country Explorer (React + TypeScript):** search for a country, see its reported score and six indicators, then move "What if?" sliders to see how each model's estimate changes. Every model runs directly in the browser, so the app needs no backend.
- **R scripts:** early exploratory work with ridge regression and ordinary least squares.

## Data

`2019.csv` holds the 2019 World Happiness Report table. The target is `Score` (0–10). The six features are:

| Feature | Meaning |
|---|---|
| GDP per capita | Contribution associated with economic output per person |
| Social support | Contribution associated with having someone to count on |
| Healthy life expectancy | Contribution associated with healthy lifespan |
| Freedom to make life choices | Contribution associated with freedom to choose how to live |
| Generosity | Contribution associated with generosity |
| Perceptions of corruption | Contribution associated with perceptions of corruption |

These columns are each factor's **contribution to the score**, not raw measurements (GDP per capita is not in dollars, and life expectancy is not in years). The models describe patterns in the data and do not show causes.

The `all_csv/` folder holds extra datasets (wages, GDP by year, Human Development Index) and an exploratory decision-tree script. These are still in progress and are not used by the main models.

## Models

| Model | Where it is implemented |
|---|---|
| Mean baseline | `linear_regression.py`, `random_forest.py` |
| OLS linear regression | `linear_regression.py` (written from scratch with NumPy) |
| Ridge, Lasso, ElasticNet | `linear_regression.py` (closed-form ridge and coordinate-descent ElasticNet; penalties tuned with 5-fold CV on the training set only) |
| Random forest | `random_forest.py` (scikit-learn, 300 trees, max depth 6, min 3 samples per leaf) |
| Decision tree, SVR (RBF kernel) | `scripts/export_comparison_models.py` (scikit-learn) |

### Results

All models below share the same split as the web app: seed 42, with 124 countries for training and 32 held out for testing.

| Model | Test RMSE ↓ | Test MAE ↓ | Test R² ↑ |
|---|---|---|---|
| SVR | 0.515 | 0.412 | 0.725 |
| Random forest | 0.530 | 0.437 | 0.709 |
| ElasticNet | 0.551 | 0.454 | 0.686 |
| Ridge | 0.558 | 0.458 | 0.678 |
| Lasso | 0.575 | 0.476 | 0.658 |
| Linear regression | 0.610 | 0.502 | 0.614 |
| Decision tree | 0.660 | 0.482 | 0.549 |
| Mean baseline | 1.058 | 0.882 | −0.159 |

Every model beats the baseline by a wide margin. These numbers come from one 32-country test set, so they don't prove which model would do best on new data.

`linear_regression.py` uses its own 80/20 split, so `results/linear_regression.json` reports different numbers from this table. It also reports nested cross-validation scores on the training set.

## Project structure

```
.
├── 2019.csv                      World Happiness Report 2019 data
├── linear_regression.py          OLS / Ridge / Lasso / ElasticNet pipeline + nested CV
├── random_forest.py              Random forest vs. mean baseline
├── ridge_regression.R            Ridge regression with glmnet (in-sample)
├── test_analysis.R               Baseline OLS in R
├── results/                      JSON outputs from the Python pipelines
├── scripts/
│   ├── export_random_forest.py       Exports the forest for in-browser inference
│   ├── export_comparison_models.py   Exports all other models + test metrics
│   └── build_frontend_fixtures.py    Builds the country/feature mock data
├── tests/                        Python unit tests
├── all_csv/                      Extra datasets and exploratory work
└── frontend/                     React + TypeScript + Vite web app
    └── src/
        ├── api/client.ts             Data access + in-browser model prediction
        ├── pages/ExplorerPage.tsx    Country search and indicator view
        ├── components/WhatIfPanel.tsx  Sliders and model comparison table
        └── mocks/                    Exported models and data (JSON)
```

## Getting started

### Python models

Requires Python 3.10+.

```bash
pip install numpy scikit-learn pandas

python linear_regression.py
python random_forest.py --output results/random_forest.json
```

`linear_regression.py` writes `results/linear_regression.json` by default. Both scripts accept `--data path/to/file.csv`, and `linear_regression.py` also accepts `--seed`.

### Run the tests

Python tests, from the repository root:

```bash
python -m pytest tests
```

or, without pytest:

```bash
python -m unittest discover -s tests
```

The tests use small synthetic datasets. They check that the pipeline works correctly: the split is reproducible, the baseline only sees training data, and bad input such as duplicate countries or missing values is rejected. They don't measure how accurate the happiness predictions are.

### Web app

Requires Node.js 18+.

```bash
cd frontend
npm install
npm run dev
```

Open the local address Vite prints (usually http://localhost:5173). To use the app:

1. Search for a country to see its reported score and six indicators.
2. In the What-if panel, choose a prediction model and move the sliders. The estimate updates as you go.
3. Press Reset to return to the country's real values. The table under the panel compares every model's test metrics.

Other commands: `npm test` runs the Vitest suite, `npm run build` makes a production build, and `npm run preview` serves that build.

### Re-export models to the frontend

After changing a model, regenerate the JSON files the app reads. Run these from the repository root, in this order:

```bash
python scripts/export_random_forest.py
python scripts/export_comparison_models.py
python scripts/build_frontend_fixtures.py --repo .
```

`export_random_forest.py` also writes sklearn reference predictions to `frontend/src/api/randomForest.reference.json`. The frontend tests use these to check that the browser and scikit-learn give the same predictions.

### R scripts

```r
install.packages("glmnet")
source("ridge_regression.R")
```

Run from the repository root so that `2019.csv` can be found. The R scripts report **in-sample** metrics, so don't compare them directly with the held-out results above.

## Current state

- All eight models (including the mean baseline) are exported to JSON and run in the browser. The What-if panel has a model selector and a table comparing every model's test metrics.
- There is no backend. The frontend reads its data and models from `frontend/src/mocks/`.
- At the end of the semester, all 10 Python tests and all 16 frontend tests pass.
- The extra datasets in `all_csv/` are not yet connected to the main models.

## Limitations

- The data covers a single year (2019) with 156 countries, which is a small dataset.
- All test results come from one held-out split.
- The features are score contributions, not raw indicators, so the models learn how the report builds its score, not what causes happiness.
- Linear models assume each feature adds to the score on its own and miss interactions between features.

## Team

| Member | GitHub | Main contributions |
|---|---|---|
| Danny Perez | [dqnnyperez](https://github.com/dqnnyperez) | Repository setup and team workflow; initial React/TypeScript frontend and Country Explorer; What-if panel (shared with Arnav); random forest pipeline and tests; model export scripts and browser integration; Python-to-browser prediction comparison tests |
| Richard Peterson | [richiepeterson](https://github.com/richiepeterson) | Early OLS and Ridge exploration in R; Python OLS, Ridge, Lasso, and ElasticNet pipeline; linear-model evaluation outputs and tests |
| Pratibaa Prabhakaran | [Prappies](https://github.com/Prappies) | Data collection and cleaning for the HDI, GDP, and wages datasets; exploratory data pipeline and decision-tree work in `all_csv/` |
| Arnav Bansal | [Aasa06](https://github.com/Aasa06) | SVR model; What-if panel (shared with Danny) |
