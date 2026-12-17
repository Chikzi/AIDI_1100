"""Fit the selected A4 pipeline on development data and write A5 artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import pandas as pd

from experiments.run_experiment import ROOT, _pipeline
from .features import FEATURE_ORDER, build_features


DATA_PATH = ROOT / "data/processed/queens_2025_labeled.csv"
PART4_PATH = ROOT / "experiments/final_holdout/part4_results.json"
OUTPUT_DIR = ROOT / "models"
RAW_FIELDS = {
    "address": "raw_pluto_address",
    "borocode": "raw_pluto_borocode",
    "block": "raw_pluto_block",
    "lot": "raw_pluto_lot",
    "zipcode": "raw_pluto_zipcode",
    "lotarea": "raw_pluto_lotarea",
    "bldgarea": "raw_pluto_bldgarea",
    "unitsres": "raw_pluto_unitsres",
    "yearbuilt": "raw_pluto_yearbuilt",
    "numfloors": "raw_pluto_numfloors",
    "bldgclass": "raw_pluto_bldgclass",
    "landuse": "raw_pluto_landuse",
    "version": "raw_pluto_version",
}


def _json_safe(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def export() -> dict:
    if not PART4_PATH.is_file():
        raise FileNotFoundError("Part 4 selected-model result is missing; complete the one-time final holdout evaluation first.")
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Labeled training table not found: {DATA_PATH}")
    result = json.loads(PART4_PATH.read_text(encoding="utf-8"))
    model_name = result["selected_model"]
    config_path = ROOT / "experiments/configs" / f"{model_name}.json"
    cv_path = config_path.with_name(config_path.stem + ".results.json")
    if not config_path.is_file() or not cv_path.is_file():
        raise FileNotFoundError(f"Selected model config/results not found for {model_name}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cv = json.loads(cv_path.read_text(encoding="utf-8"))
    if "best_params" not in cv:
        raise ValueError("Selected model results do not contain tuned parameters")

    # Keep the raw PLUTO snapshot as text. Numeric-looking category codes such
    # as landuse "01" must not be rounded to integer 1 before feature building.
    raw_dtypes = {column: str for column in RAW_FIELDS.values()}
    data = pd.read_csv(DATA_PATH, parse_dates=["sale_date"], dtype=raw_dtypes)
    development = data.loc[data["sale_date"].between("2025-01-01", "2025-06-30")].copy()
    if development.empty:
        raise ValueError("No January–June development data available")
    features = config["features"]
    X = development[features]
    y = development["label"].astype(int)
    numeric = [f for f in features if f not in {"zipcode", "bldgclass", "landuse"}]
    categorical = [f for f in features if f in {"zipcode", "bldgclass", "landuse"}]
    model = _pipeline(config, numeric, categorical, cv["best_params"])
    model.fit(X, y)

    sample = development.sort_values(["sale_date", "block", "lot"], kind="stable").iloc[0]
    missing_raw = [column for column in RAW_FIELDS.values() if column not in data.columns]
    if missing_raw:
        raise ValueError("Part 2 table lacks raw PLUTO fields needed for the parity example: " + ", ".join(missing_raw))
    raw_lot = {key: _json_safe(sample[column]) for key, column in RAW_FIELDS.items()}
    raw_features = build_features(raw_lot, sample["sale_date"].date())
    if tuple(raw_features) != FEATURE_ORDER:
        raise ValueError("Feature order does not match the A5 training schema")
    frame = pd.DataFrame([raw_features], columns=features)
    probability = float(model.predict_proba(frame)[0, 1])
    prediction = {
        "predicted_class": "above_median" if probability >= 0.5 else "at_or_below_median",
        "probability_above_median": probability,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT_DIR / "selected_model.joblib"
    metadata_path = OUTPUT_DIR / "metadata.json"
    example_path = OUTPUT_DIR / "example.json"
    joblib.dump(model, model_path)
    metadata = {
        "model_version": f"a4-2025-{model_name}-v1",
        "selected_config": model_name,
        "training_date_range": {
            "start": development["sale_date"].min().date().isoformat(),
            "end": development["sale_date"].max().date().isoformat(),
        },
        "training_split": "January–June 2025 development rows only",
        "pluto_version": "24v2",
        "feature_module": "pipeline.features",
        "feature_list_in_order": features,
        "decision_threshold": 0.5,
        "threshold_rule": "probability >= 0.5 => above_median",
        "primary_metric": "Brier score",
        "cross_validation_brier_score": result["selected_cv_brier_score"],
        "final_holdout_brier_score": result["holdout_brier_score"],
        "model_artifact": model_path.name,
    }
    example = {
        "request": {
            "address": raw_lot["address"],
            "proposed_sale_date": sample["sale_date"].date().isoformat(),
        },
        "resolved_pluto_lot": raw_lot,
        "features_in_order": raw_features,
        "prediction": prediction,
        "note": "Prediction generated by the exported A4 model and the shared feature function; no sale outcome is included.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    example_path.write_text(json.dumps(example, indent=2), encoding="utf-8")
    return {"model": str(model_path), "metadata": str(metadata_path), "example": str(example_path)}


if __name__ == "__main__":
    try:
        print(json.dumps(export(), indent=2))
    except Exception as exc:
        print(f"A5 hand-off not generated: {exc}", file=sys.stderr)
        raise SystemExit(2)
