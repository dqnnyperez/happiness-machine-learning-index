"""Linear regression evaluation pipeline for World Happiness 2019 data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

FEATURES = (
    "GDP per capita",
    "Social support",
    "Healthy life expectancy",
    "Freedom to make life choices",
    "Generosity",
    "Perceptions of corruption",
)

RIDGE_ALPHAS = np.logspace(-3, 3, 25)
LASSO_ALPHAS = np.logspace(-4, 1, 25)
ELASTICNET_L1_RATIOS = (0.2, 0.5, 0.8)
ELASTICNET_ALPHAS = np.logspace(-4, 1, 15)


def _parse_finite_float(raw: object, label: str) -> float:
    if raw is None:
        raise ValueError(f"missing value for {label}")
    if isinstance(raw, bool):
        raise ValueError(f"non-numeric value for {label}: {raw!r}")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError(f"empty value for {label}")
        raw_value: object = text
    else:
        raw_value = raw
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"non-numeric value for {label}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite value for {label}: {raw!r}")
    return value


def load_data(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load and validate country names, feature matrix X, and Score vector y."""
    csv_path = Path(path)
    required_columns = ("Country or region", "Score", *FEATURES)

    countries: list[str] = []
    seen_countries: set[str] = set()
    feature_rows: list[list[float]] = []
    scores: list[float] = []

    with csv_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("CSV file is missing a header row")
        missing_cols = [col for col in required_columns if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"missing required columns: {', '.join(missing_cols)}")

        for row_idx, row in enumerate(reader, start=2):
            raw_country = row.get("Country or region")
            country = raw_country.strip() if isinstance(raw_country, str) else ""
            if not country:
                raise ValueError(f"empty country name at row {row_idx}")
            if country in seen_countries:
                raise ValueError(f"duplicate country: {country}")
            seen_countries.add(country)

            score = _parse_finite_float(row.get("Score"), f"Score (row {row_idx})")
            feats = [
                _parse_finite_float(row.get(feat), f"{feat} (row {row_idx})")
                for feat in FEATURES
            ]

            countries.append(country)
            scores.append(score)
            feature_rows.append(feats)

    if not countries:
        raise ValueError("dataset is empty")

    X = np.asarray(feature_rows, dtype=np.float64)
    y = np.asarray(scores, dtype=np.float64)
    return countries, X, y


def _standardize_train(
    X_train: np.ndarray, y_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    x_mean = np.mean(X_train, axis=0)
    x_std = np.std(X_train, axis=0)
    scale = np.where(x_std == 0, 1.0, x_std)
    Z = (X_train - x_mean) / scale
    y_mean = float(np.mean(y_train))
    y_centered = y_train - y_mean
    return Z, y_centered, x_mean, scale, y_mean


def _to_raw_params(
    w_std: np.ndarray, x_mean: np.ndarray, scale: np.ndarray, y_mean: float
) -> tuple[float, np.ndarray]:
    coef_raw = w_std / scale
    intercept_raw = y_mean - float(np.dot(x_mean, coef_raw))
    return float(intercept_raw), coef_raw


def _fit_ols(X_train: np.ndarray, y_train: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    Z, y_centered, x_mean, scale, y_mean = _standardize_train(X_train, y_train)
    w_std, _, _, _ = np.linalg.lstsq(Z, y_centered, rcond=None)
    intercept_raw, coef_raw = _to_raw_params(w_std, x_mean, scale, y_mean)
    return intercept_raw, coef_raw, w_std


def _solve_ridge_std(Z: np.ndarray, y_centered: np.ndarray, alpha: float) -> np.ndarray:
    n_samples, n_features = Z.shape
    gram = Z.T @ Z
    rhs = Z.T @ y_centered
    penalty = (n_samples * alpha) * np.eye(n_features, dtype=np.float64)
    return np.linalg.solve(gram + penalty, rhs)


def _soft_threshold(value: float, threshold: float) -> float:
    if value > threshold:
        return value - threshold
    if value < -threshold:
        return value + threshold
    return 0.0


def _solve_elasticnet_std(
    Z: np.ndarray,
    y_centered: np.ndarray,
    alpha: float,
    l1_ratio: float,
    w_init: np.ndarray | None = None,
    max_iter: int = 2000,
    tol: float = 1e-7,
) -> np.ndarray:
    n_samples, n_features = Z.shape
    w = np.zeros(n_features, dtype=np.float64) if w_init is None else w_init.copy()
    r = y_centered - Z @ w
    z_norm_sq = np.mean(Z * Z, axis=0)
    l1_penalty = alpha * l1_ratio
    l2_penalty = alpha * (1.0 - l1_ratio)

    for step in range(max_iter):
        max_change = 0.0
        for j in range(n_features):
            denom_base = float(z_norm_sq[j])
            if denom_base == 0.0:
                continue
            w_old = float(w[j])
            rho = float(np.dot(Z[:, j], r)) / n_samples + denom_base * w_old
            w_new = _soft_threshold(rho, l1_penalty) / (denom_base + l2_penalty)
            diff = w_new - w_old
            if diff != 0.0:
                r -= Z[:, j] * diff
                w[j] = w_new
                change = abs(diff)
                if change > max_change:
                    max_change = change
        if max_change < tol:
            break
        if (step + 1) % 100 == 0:
            r = y_centered - Z @ w
    return w


def _kfold_indices(n_samples: int, cv_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    n_folds = min(cv_folds, n_samples)
    if n_folds < 2:
        raise ValueError("at least 2 folds and 2 training samples are required for CV")
    fold_indices = np.array_split(np.arange(n_samples), n_folds)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_idx in range(n_folds):
        val_idx = fold_indices[fold_idx]
        tr_idx = np.concatenate([fold_indices[i] for i in range(n_folds) if i != fold_idx])
        splits.append((tr_idx, val_idx))
    return splits


def _tune_ridge(X_train: np.ndarray, y_train: np.ndarray, cv_folds: int) -> float:
    splits = _kfold_indices(len(y_train), cv_folds)
    prepared = []
    for tr_idx, val_idx in splits:
        Z_tr, y_c, x_mean, scale, y_mean = _standardize_train(X_train[tr_idx], y_train[tr_idx])
        Z_val = (X_train[val_idx] - x_mean) / scale
        prepared.append((Z_tr, y_c, Z_val, y_mean, y_train[val_idx]))

    best_alpha = float(RIDGE_ALPHAS[0])
    best_mse = float("inf")
    for alpha in RIDGE_ALPHAS:
        sq_errors = 0.0
        count = 0
        for Z_tr, y_c, Z_val, y_mean, y_val in prepared:
            w_std = _solve_ridge_std(Z_tr, y_c, float(alpha))
            preds = y_mean + Z_val @ w_std
            diff = y_val - preds
            sq_errors += float(np.dot(diff, diff))
            count += len(y_val)
        mse = sq_errors / count
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
    return best_alpha


def _tune_elasticnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int,
    l1_ratios: tuple[float, ...],
    alphas: np.ndarray,
) -> tuple[float, float]:
    splits = _kfold_indices(len(y_train), cv_folds)
    prepared = []
    for tr_idx, val_idx in splits:
        Z_tr, y_c, x_mean, scale, y_mean = _standardize_train(X_train[tr_idx], y_train[tr_idx])
        Z_val = (X_train[val_idx] - x_mean) / scale
        prepared.append((Z_tr, y_c, Z_val, y_mean, y_train[val_idx]))

    alphas_desc = np.sort(alphas)[::-1]
    best_l1 = float(l1_ratios[0])
    best_alpha = float(alphas_desc[0])
    best_mse = float("inf")

    for l1_ratio in l1_ratios:
        warm_weights = [np.zeros(X_train.shape[1], dtype=np.float64) for _ in prepared]
        for alpha in alphas_desc:
            sq_errors = 0.0
            count = 0
            for idx, (Z_tr, y_c, Z_val, y_mean, y_val) in enumerate(prepared):
                w_std = _solve_elasticnet_std(
                    Z_tr, y_c, float(alpha), float(l1_ratio), w_init=warm_weights[idx]
                )
                warm_weights[idx] = w_std
                preds = y_mean + Z_val @ w_std
                diff = y_val - preds
                sq_errors += float(np.dot(diff, diff))
                count += len(y_val)
            mse = sq_errors / count
            if mse < best_mse:
                best_mse = mse
                best_l1 = float(l1_ratio)
                best_alpha = float(alpha)

    return best_alpha, best_l1


def _fit_ridge(
    X_train: np.ndarray, y_train: np.ndarray, alpha: float
) -> tuple[float, np.ndarray, np.ndarray]:
    Z, y_centered, x_mean, scale, y_mean = _standardize_train(X_train, y_train)
    w_std = _solve_ridge_std(Z, y_centered, alpha)
    intercept_raw, coef_raw = _to_raw_params(w_std, x_mean, scale, y_mean)
    return intercept_raw, coef_raw, w_std


def _fit_elasticnet(
    X_train: np.ndarray, y_train: np.ndarray, alpha: float, l1_ratio: float
) -> tuple[float, np.ndarray, np.ndarray]:
    Z, y_centered, x_mean, scale, y_mean = _standardize_train(X_train, y_train)
    w_std = _solve_elasticnet_std(Z, y_centered, alpha, l1_ratio)
    intercept_raw, coef_raw = _to_raw_params(w_std, x_mean, scale, y_mean)
    return intercept_raw, coef_raw, w_std


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    diff = y_true - y_pred
    ss_res = float(np.dot(diff, diff))
    y_centered = y_true - np.mean(y_true)
    ss_tot = float(np.dot(y_centered, y_centered))
    if ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = 1.0 - (ss_res / ss_tot)
    rmse = float(np.sqrt(ss_res / len(y_true)))
    mae = float(np.mean(np.abs(diff)))
    return r2, rmse, mae


def _nested_cv_predictions(
    X_train: np.ndarray, y_train: np.ndarray, cv_folds: int
) -> dict[str, np.ndarray]:
    n_train = len(y_train)
    splits = _kfold_indices(n_train, cv_folds)
    oof: dict[str, np.ndarray] = {
        name: np.empty(n_train, dtype=np.float64)
        for name in ("Mean baseline", "OLS", "Ridge", "Lasso", "ElasticNet")
    }

    for tr_idx, val_idx in splits:
        X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
        X_val = X_train[val_idx]

        oof["Mean baseline"][val_idx] = float(np.mean(y_tr))

        ols_int, ols_coef, _ = _fit_ols(X_tr, y_tr)
        oof["OLS"][val_idx] = ols_int + X_val @ ols_coef

        ridge_alpha = _tune_ridge(X_tr, y_tr, cv_folds)
        ridge_int, ridge_coef, _ = _fit_ridge(X_tr, y_tr, ridge_alpha)
        oof["Ridge"][val_idx] = ridge_int + X_val @ ridge_coef

        lasso_alpha, _ = _tune_elasticnet(X_tr, y_tr, cv_folds, (1.0,), LASSO_ALPHAS)
        lasso_int, lasso_coef, _ = _fit_elasticnet(X_tr, y_tr, lasso_alpha, 1.0)
        oof["Lasso"][val_idx] = lasso_int + X_val @ lasso_coef

        en_alpha, en_l1 = _tune_elasticnet(
            X_tr, y_tr, cv_folds, ELASTICNET_L1_RATIOS, ELASTICNET_ALPHAS
        )
        en_int, en_coef, _ = _fit_elasticnet(X_tr, y_tr, en_alpha, en_l1)
        oof["ElasticNet"][val_idx] = en_int + X_val @ en_coef

    return oof


def evaluate(path: str | Path, seed: int = 42, cv_folds: int = 5) -> dict:
    """Evaluate baseline and linear models using an 80/20 split and training CV."""
    csv_path = Path(path)
    countries, X, y = load_data(csv_path)
    if len(countries) < 4:
        raise ValueError("at least 4 rows are required for train/test split and nested CV")

    dataset_sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    rng = np.random.default_rng(seed)
    test_count = max(1, int(np.ceil(len(countries) * 0.2)))
    perm = rng.permutation(len(countries))
    test_idx = perm[:test_count]
    train_idx = perm[test_count:]
    if len(train_idx) < 3:
        raise ValueError("at least 3 training rows are required for nested CV")

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    oof_preds = _nested_cv_predictions(X_train, y_train, cv_folds)

    baseline_pred = np.full(len(test_idx), float(np.mean(y_train)), dtype=np.float64)

    ols_int, ols_coef, ols_w_std = _fit_ols(X_train, y_train)

    ridge_alpha = _tune_ridge(X_train, y_train, cv_folds)
    ridge_int, ridge_coef, ridge_w_std = _fit_ridge(X_train, y_train, ridge_alpha)

    lasso_alpha, _ = _tune_elasticnet(X_train, y_train, cv_folds, (1.0,), LASSO_ALPHAS)
    lasso_int, lasso_coef, lasso_w_std = _fit_elasticnet(X_train, y_train, lasso_alpha, 1.0)

    en_alpha, en_l1 = _tune_elasticnet(
        X_train, y_train, cv_folds, ELASTICNET_L1_RATIOS, ELASTICNET_ALPHAS
    )
    en_int, en_coef, en_w_std = _fit_elasticnet(X_train, y_train, en_alpha, en_l1)

    fitted_linear = {
        "OLS": (ols_int, ols_coef, ols_w_std, {}),
        "Ridge": (ridge_int, ridge_coef, ridge_w_std, {"alpha": ridge_alpha}),
        "Lasso": (lasso_int, lasso_coef, lasso_w_std, {"alpha": lasso_alpha}),
        "ElasticNet": (
            en_int,
            en_coef,
            en_w_std,
            {"alpha": en_alpha, "l1_ratio": en_l1},
        ),
    }

    test_predictions: dict[str, list[float]] = {
        "Mean baseline": [float(v) for v in baseline_pred],
    }
    model_details: dict[str, dict] = {}
    linear_metrics: list[dict] = []

    for name, (intercept, coef_raw, w_std, hyperparams) in fitted_linear.items():
        preds = intercept + X_test @ coef_raw
        test_predictions[name] = [float(v) for v in preds]
        r2, rmse, mae = _compute_metrics(y_test, preds)
        cv_r2, cv_rmse, _ = _compute_metrics(y_train, oof_preds[name])
        linear_metrics.append(
            {
                "model": name,
                "r2": r2,
                "rmse": rmse,
                "mae": mae,
                "cv_r2": cv_r2,
                "cv_rmse": cv_rmse,
            }
        )
        model_details[name] = {
            "intercept": float(intercept),
            "coefficients": {feat: float(coef_raw[i]) for i, feat in enumerate(FEATURES)},
            "standardized_weights": {feat: float(w_std[i]) for i, feat in enumerate(FEATURES)},
            "hyperparameters": hyperparams,
        }

    linear_metrics.sort(key=lambda entry: entry["r2"], reverse=True)
    base_r2, base_rmse, base_mae = _compute_metrics(y_test, baseline_pred)
    base_cv_r2, base_cv_rmse, _ = _compute_metrics(y_train, oof_preds["Mean baseline"])
    metrics = [
        *linear_metrics,
        {
            "model": "Mean baseline",
            "r2": base_r2,
            "rmse": base_rmse,
            "mae": base_mae,
            "cv_r2": base_cv_r2,
            "cv_rmse": base_cv_rmse,
        },
    ]

    return {
        "dataset": csv_path.name,
        "dataset_sha256": dataset_sha256,
        "target": "Score",
        "features": list(FEATURES),
        "seed": int(seed),
        "cv_folds": int(cv_folds),
        "train_count": int(len(train_idx)),
        "test_count": int(len(test_idx)),
        "train_countries": [countries[i] for i in train_idx],
        "test_countries": [countries[i] for i in test_idx],
        "test_actual_scores": [float(y[i]) for i in test_idx],
        "test_predictions": test_predictions,
        "metrics": metrics,
        "model_details": model_details,
        "limitations": [
            "One held-out 80/20 split; nested CV evaluates variance on the training set only.",
            "These predictors are 2019 score contributions, not raw measurements or causal effects.",
            "Linear models assume additive relationships and do not capture feature interactions.",
        ],
    }


def explain_prediction(features_dict: dict[str, float], model_detail: dict) -> dict:
    """Break down a single prediction into intercept plus per-feature contributions."""
    missing = [feat for feat in FEATURES if feat not in features_dict]
    if missing:
        raise ValueError(f"missing feature values: {', '.join(missing)}")

    coefficients = model_detail.get("coefficients", {})
    missing_coefs = [feat for feat in FEATURES if feat not in coefficients]
    if missing_coefs:
        raise ValueError(f"missing model coefficients: {', '.join(missing_coefs)}")

    intercept = _parse_finite_float(model_detail.get("intercept"), "intercept")
    contributions: dict[str, float] = {}
    for feat in FEATURES:
        x_val = _parse_finite_float(features_dict[feat], feat)
        coef_val = _parse_finite_float(coefficients[feat], f"coefficient[{feat}]")
        contributions[feat] = coef_val * x_val

    predicted_score = intercept + sum(contributions.values())
    return {
        "predicted_score": predicted_score,
        "intercept": intercept,
        "contributions": contributions,
    }


def _default_data_path() -> Path:
    for candidate in (Path("2019.csv"), Path("CheckIn3/2019.csv"), Path("CheckIn2/2019.csv")):
        if candidate.exists():
            return candidate
    return Path("2019.csv")


def _print_summary(result: dict) -> None:
    print(
        f"Dataset: {result['dataset']} "
        f"(train={result['train_count']}, test={result['test_count']}, "
        f"seed={result['seed']}, cv_folds={result['cv_folds']})"
    )
    header = f"{'Model':<16} {'Test R2':>9} {'RMSE':>8} {'MAE':>8} {'CV R2':>9} {'CV RMSE':>9}"
    print(header)
    print("-" * len(header))
    for entry in result["metrics"]:
        print(
            f"{entry['model']:<16} "
            f"{entry['r2']:>9.4f} "
            f"{entry['rmse']:>8.4f} "
            f"{entry['mae']:>8.4f} "
            f"{entry['cv_r2']:>9.4f} "
            f"{entry['cv_rmse']:>9.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate OLS, Ridge, Lasso, ElasticNet, and Mean baseline on happiness scores."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=_default_data_path(),
        help="Path to input CSV (defaults to 2019.csv if present, else CheckIn2/2019.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/linear_regression.json"),
        help="Path to write JSON evaluation output (default: results/linear_regression.json).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the 80/20 train/test split (default: 42).",
    )
    args = parser.parse_args()

    result = evaluate(args.data, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _print_summary(result)


if __name__ == "__main__":
    main()
