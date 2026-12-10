"""Select the full-feature model and score the holdout exactly once."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .run_experiment import ROOT, _pipeline


CONFIG_DIR = ROOT / "experiments/configs"
RESULT_DIR = ROOT / "experiments/final_holdout"
DATA_PATH = ROOT / "data/processed/queens_2025_labeled.csv"
MODEL_CONFIGS = ["01_logistic_full", "02_random_forest_full"]
PSI_FEATURES = ["zipcode", "log_lotarea", "building_age"]


def _psi(train: pd.Series, holdout: pd.Series, numeric: bool) -> dict:
    left = train.copy()
    right = holdout.copy()
    if numeric:
        left_num = pd.to_numeric(left, errors="coerce")
        right_num = pd.to_numeric(right, errors="coerce")
        edges = np.unique(left_num.dropna().quantile([0, .2, .4, .6, .8, 1]).to_numpy(dtype=float))
        if not len(edges):
            edges = np.array([0.0])
        if len(edges) == 1:
            edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
        edges[0], edges[-1] = -np.inf, np.inf
        left_bins = pd.cut(left_num, bins=edges, include_lowest=True).astype(object).where(left_num.notna(), "MISSING").astype(str)
        right_bins = pd.cut(right_num, bins=edges, include_lowest=True).astype(object).where(right_num.notna(), "MISSING").astype(str)
    else:
        left_bins = left.fillna("MISSING").astype(str)
        right_bins = right.fillna("MISSING").astype(str)
    categories = sorted(set(left_bins) | set(right_bins))
    p = left_bins.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy(dtype=float)
    q = right_bins.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy(dtype=float)
    eps = 1e-6
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p, q = p / p.sum(), q / q.sum()
    return {"psi": float(np.sum((q - p) * np.log(q / p))), "bins": categories}


def finalize() -> dict:
    lock_path = RESULT_DIR / "holdout_consumed.json"
    if lock_path.exists():
        raise RuntimeError(f"Final holdout already marked as used: {lock_path}; do not score it again.")
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Missing labeled table: {DATA_PATH}; run the Part 2 pipeline first.")
    required = [CONFIG_DIR / f"{name}.json" for name in MODEL_CONFIGS]
    result_paths = [CONFIG_DIR / f"{name}.results.json" for name in MODEL_CONFIGS]
    missing = [str(path) for path in [*required, *result_paths] if not path.is_file()]
    if missing:
        raise FileNotFoundError("Run the two full-feature Part 3 model configs first; missing:\n  " + "\n  ".join(missing))
    if importlib.util.find_spec("shap") is None:
        raise RuntimeError("SHAP is required by A3 for Part 4 explainability but is not installed. Install/approve it before consuming the final holdout.")
    import shap

    config_results = []
    for config_path, result_path in zip(required, result_paths):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not result.get("best_params"):
            raise ValueError(f"Missing selected parameters in {result_path}")
        config_results.append((config, result))
    selected_config, selected_cv = min(config_results, key=lambda pair: pair[1]["mean_brier_score"])

    data = pd.read_csv(DATA_PATH, parse_dates=["sale_date"])
    dates = data["sale_date"]
    development = data.loc[(dates >= "2025-01-01") & (dates <= "2025-06-30")].copy()
    holdout = data.loc[(dates >= "2025-07-01") & (dates <= "2025-12-31")].copy()
    if development.empty or holdout.empty:
        raise ValueError("Both January–June development rows and July–December holdout rows are required.")
    if len(data) != len(development) + len(holdout):
        raise ValueError("Unexpected labeled rows outside the 2025 development and holdout windows.")
    features = selected_config["features"]
    X_train, y_train = development[features], development["label"].astype(int)
    X_holdout, y_holdout = holdout[features], holdout["label"].astype(int)

    model = _pipeline(selected_config, [f for f in features if f not in {"zipcode", "bldgclass", "landuse"}], [f for f in features if f in {"zipcode", "bldgclass", "landuse"}], selected_cv["best_params"])
    model.fit(X_train, y_train)

    # Explain a fixed development sample only; held-out outcomes are used only for final metrics.
    prep = model.named_steps["preprocess"]
    estimator = model.named_steps["model"]
    background_raw = X_train.sample(n=min(100, len(X_train)), random_state=42)
    explain_raw = X_train.sample(n=min(100, len(X_train)), random_state=2025)
    background = prep.transform(background_raw)
    explain = prep.transform(explain_raw)
    feature_names = prep.get_feature_names_out().tolist()
    if hasattr(background, "toarray"):
        background = background.toarray()
        explain = explain.toarray()
    if selected_config["model"] == "random_forest":
        explainer = shap.TreeExplainer(estimator, data=background, feature_perturbation="interventional", model_output="raw")
    else:
        explainer = shap.LinearExplainer(estimator, background)
    shap_values = explainer.shap_values(explain)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]
    shap_rank = sorted(
        [{"feature": name, "mean_absolute_shap": float(value)} for name, value in zip(feature_names, np.mean(np.abs(shap_values), axis=0))],
        key=lambda row: row["mean_absolute_shap"], reverse=True,
    )

    # Consume the reserved holdout only after selection, model fitting, and SHAP all succeed.
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps({
        "consumed_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_config": selected_config["name"],
        "reason": "Lock recorded immediately before the sole final holdout score.",
    }, indent=2), encoding="utf-8")
    probabilities = model.predict_proba(X_holdout)[:, 1]
    predicted = (probabilities >= 0.5).astype(int)
    prevalence = float(y_train.mean())
    benchmark_probabilities = np.full(len(y_holdout), prevalence)

    result = {
        "selected_model": selected_config["name"],
        "selection_rule": "Lower January–June expanding-fold mean Brier score between the two full-feature A3 model families.",
        "selected_cv_brier_score": float(selected_cv["mean_brier_score"]),
        "holdout_used_once": True,
        "holdout_rows": int(len(holdout)),
        "development_positive_share": float(y_train.mean()),
        "holdout_positive_share": float(y_holdout.mean()),
        "holdout_brier_score": float(brier_score_loss(y_holdout, probabilities)),
        "prevalence_benchmark_holdout_brier": float(brier_score_loss(y_holdout, benchmark_probabilities)),
        "holdout_roc_auc": float(roc_auc_score(y_holdout, probabilities)) if y_holdout.nunique() == 2 else None,
        "threshold": 0.5,
        "holdout_accuracy_at_0_5": float(np.mean(predicted == y_holdout.to_numpy())),
        "feature_psi": {
            name: _psi(development[name], holdout[name], name != "zipcode")
            for name in PSI_FEATURES
        },
        "shap_method": "TreeExplainer" if selected_config["model"] == "random_forest" else "LinearExplainer",
        "shap_development_sample_rows": int(len(explain_raw)),
        "top_mean_absolute_shap": shap_rank[:15],
    }
    (RESULT_DIR / "part4_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(finalize(), indent=2))
    except Exception as exc:
        print(f"Part 4 not completed: {exc}", file=sys.stderr)
        raise SystemExit(2)
