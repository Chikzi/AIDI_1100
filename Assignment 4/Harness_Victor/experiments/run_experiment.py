"""Run one config-driven, chronological A4 experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import RandomizedSearchCV


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/processed/queens_2025_labeled.csv"
EXPECTED_FEATURES = {
    "zipcode", "bldgclass", "landuse", "log_lotarea", "building_age",
    "yearbuilt_missing", "floor_area_per_res_unit", "numfloors",
}
FORBIDDEN_FEATURES = {
    "sale_price", "comparison_median", "comparison_sale_count", "label",
    "sale_date", "comparison_window_start", "comparison_window_end",
}


def chronological_folds(data: pd.DataFrame) -> list[tuple[str, pd.Series, pd.Series]]:
    months = pd.to_datetime(data["sale_date"]).dt.month
    folds = []
    for validation_month in range(3, 7):
        train_mask = months < validation_month
        valid_mask = months == validation_month
        if train_mask.any() and valid_mask.any():
            folds.append((f"train_through_{validation_month - 1:02d}_validate_{validation_month:02d}", train_mask, valid_mask))
    if len(folds) != 4:
        raise ValueError(f"Expected all four expanding monthly folds (March–June); observed {len(folds)}")
    return folds


def _pipeline(config: dict[str, Any], numeric: list[str], categorical: list[str], params: dict[str, Any]) -> Pipeline:
    scale = bool(config.get("standardize_numeric", False))
    numeric_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("categorical", cat_pipe, categorical),
    ], remainder="drop")
    model_name = config["model"]
    if model_name == "logistic_regression":
        model = LogisticRegression(max_iter=3000, solver="liblinear", random_state=42, **params)
    elif model_name == "random_forest":
        model = RandomForestClassifier(n_estimators=250, n_jobs=-1, random_state=42, **params)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return Pipeline([("preprocess", prep), ("model", model)])


def run(config_path: Path, data_path: Path | None = None) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_path = data_path or (ROOT / config.get("data_path", "data/processed/queens_2025_labeled.csv"))
    if not data_path.is_file():
        raise FileNotFoundError(f"Labeled training table not found: {data_path}. Run the Part 2 data pipeline first.")
    data = pd.read_csv(data_path, parse_dates=["sale_date"])
    needed = {"label", "sale_date", *EXPECTED_FEATURES}
    absent = needed - set(data.columns)
    if absent:
        raise ValueError(f"Training table missing required fields: {sorted(absent)}")
    selected = config.get("features", sorted(EXPECTED_FEATURES))
    if set(selected) - EXPECTED_FEATURES or set(selected) & FORBIDDEN_FEATURES:
        raise ValueError("Config feature list contains unapproved or outcome/time fields")
    if not set(selected):
        raise ValueError("At least one feature is required")

    dates = data["sale_date"]
    dev = data.loc[(dates >= "2025-01-01") & (dates <= "2025-06-30")].copy()
    if dev.empty or not dev["sale_date"].between("2025-01-01", "2025-06-30").all():
        raise ValueError("Development data must contain January–June 2025 only")
    y = dev["label"].astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Label must be binary 0/1")
    numeric = [f for f in selected if f not in {"zipcode", "bldgclass", "landuse"}]
    categorical = [f for f in selected if f in {"zipcode", "bldgclass", "landuse"}]
    folds = chronological_folds(dev)
    results: list[dict[str, Any]] = []

    if config["model"] == "prevalence_benchmark":
        for name, train_mask, valid_mask in folds:
            prevalence = float(y.loc[train_mask].mean())
            truth = y.loc[valid_mask]
            prediction = np.full(int(valid_mask.sum()), prevalence)
            results.append({
                "fold": name,
                "train_rows": int(train_mask.sum()),
                "validation_rows": int(valid_mask.sum()),
                "train_positive_share": prevalence,
                "validation_positive_share": float(truth.mean()),
                "brier_score": float(brier_score_loss(truth, prediction)),
                "roc_auc": float(roc_auc_score(truth, prediction)) if truth.nunique() == 2 else None,
            })
        summary = {
            "mean_brier_score": float(np.mean([r["brier_score"] for r in results])),
            "mean_roc_auc": float(np.nanmean([r["roc_auc"] if r["roc_auc"] is not None else np.nan for r in results])),
            "folds": results,
        }
    else:
        cv_indices = [(np.flatnonzero(train.to_numpy()), np.flatnonzero(valid.to_numpy())) for _, train, valid in folds]
        distributions = {f"model__{name}": values for name, values in config["parameter_grid"].items()}
        search = RandomizedSearchCV(
            estimator=_pipeline(config, numeric, categorical, {}),
            param_distributions=distributions,
            n_iter=int(config.get("n_iter", 20)),
            scoring="neg_brier_score",
            cv=cv_indices,
            random_state=42,
            n_jobs=1,
            refit=False,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(dev[selected], y)
        best_params = {name.removeprefix("model__"): value for name, value in search.best_params_.items()}
        best_folds = []
        for name, train_mask, valid_mask in folds:
            model = _pipeline(config, numeric, categorical, best_params)
            model.fit(dev.loc[train_mask, selected], y.loc[train_mask])
            truth = y.loc[valid_mask]
            probability = model.predict_proba(dev.loc[valid_mask, selected])[:, 1]
            best_folds.append({
                "fold": name,
                "train_rows": int(train_mask.sum()),
                "validation_rows": int(valid_mask.sum()),
                "train_positive_share": float(y.loc[train_mask].mean()),
                "validation_positive_share": float(truth.mean()),
                "brier_score": float(brier_score_loss(truth, probability)),
                "roc_auc": float(roc_auc_score(truth, probability)) if truth.nunique() == 2 else None,
            })
        scored_candidates = [
            {"params": {key.removeprefix("model__"): value for key, value in params.items()}, "mean_brier_score": float(-score)}
            for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])
        ]
        summary = {
            "mean_brier_score": float(-search.best_score_),
            "mean_roc_auc": float(np.nanmean([x["roc_auc"] if x["roc_auc"] is not None else np.nan for x in best_folds])),
            "best_params": best_params,
            "folds": best_folds,
            "tuning_candidates": [{"params": x["params"], "mean_brier_score": x["mean_brier_score"]} for x in scored_candidates],
        }
    output = {
        "experiment": config["name"],
        "model": config["model"],
        "config_path": str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),
        "data_path": str(data_path),
        "primary_metric": "Brier score (lower is better)",
        "development_window": "2025-01-01 through 2025-06-30",
        "feature_order": selected,
        "pre_run_expectation": config.get("pre_run_expectation"),
        "comparison": config.get("comparison"),
        **summary,
    }
    result_path = config_path.with_name(config_path.stem + ".results.json")
    result_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"result": str(result_path), "mean_brier_score": output["mean_brier_score"], "mean_roc_auc": output["mean_roc_auc"]}, indent=2))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Saved JSON experiment config")
    parser.add_argument("--data", type=Path, default=None, help="Override labeled CSV path")
    args = parser.parse_args()
    run(args.config, args.data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
