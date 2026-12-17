"""A5 FastAPI prediction service."""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
import re
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pipeline.features import FEATURE_ORDER, build_features

ROOT=Path(__file__).resolve().parents[1]
DATA_PATH=Path(os.getenv("PLUTO_DATA", ROOT/"data/processed/pluto_lots.csv"))
MODEL_PATH=Path(os.getenv("MODEL_PATH", ROOT/"models/selected_model.joblib"))
META_PATH=Path(os.getenv("MODEL_METADATA", ROOT/"models/metadata.json"))

class PredictRequest(BaseModel):
    address: str = Field(min_length=1, max_length=200)
    proposed_sale_date: date

app=FastAPI(title="Queens Sale Prediction",version="1.0.0")

def normalize_address(value: str) -> str:
    text=re.sub(r"[^A-Z0-9 ]+", " ", value.upper())
    text=re.sub(r"\b(QUEENS|NY|NEW YORK)\b", " ", text)
    text=re.sub(r"\b\d{5}(?:\s+\d{4})?\b", " ", text)
    return " ".join(text.split())

def resolve_lots(address: str, lots: list[dict[str,Any]]) -> list[dict[str,Any]]:
    query=normalize_address(address)
    return [r for r in lots if normalize_address(str(r.get("address", ""))) == query]

def _load_runtime():
    if not DATA_PATH.exists() or not MODEL_PATH.exists() or not META_PATH.exists(): return None
    import joblib
    import pandas as pd
    # Preserve categorical text exactly as it appeared in PLUTO/training; pandas
    # otherwise turns numeric-looking land-use codes such as "1" into 1.0.
    category_types={name:str for name in ("address","borocode","bbl","zipcode","bldgclass","landuse","version")}
    lots=pd.read_csv(DATA_PATH,dtype=category_types).to_dict(orient="records")
    metadata=json.loads(META_PATH.read_text(encoding="utf-8"))
    if metadata.get("pluto_version") != "24v2": raise RuntimeError("Only PLUTO 24v2 artifacts are supported")
    features=metadata.get("feature_list_in_order")
    if not features or any(f not in FEATURE_ORDER for f in features): raise RuntimeError("Model feature metadata is incompatible with pipeline.features")
    return lots,joblib.load(MODEL_PATH),metadata,pd

def predict(payload: PredictRequest, runtime=None) -> dict:
    runtime=runtime if runtime is not None else _load_runtime()
    if runtime is None: raise HTTPException(status_code=503,detail="Prediction artifacts or imported PLUTO data are unavailable; complete the A4 handoff and PLUTO import.")
    lots,model,metadata,pd=runtime
    matches=resolve_lots(payload.address,lots)
    if not matches: raise HTTPException(status_code=404,detail="No PLUTO lot matched this address. Check the Queens street address and try a supported street format.")
    if len(matches)>1: raise HTTPException(status_code=409,detail="Address matches multiple PLUTO lots. Include a more specific address or unit/house number.")
    lot=matches[0]
    if lot.get("version") != "24v2": raise HTTPException(status_code=422,detail="Matched lot is not from PLUTO 24v2.")
    features=build_features(lot,payload.proposed_sale_date)
    ordered=metadata["feature_list_in_order"]
    frame=pd.DataFrame([{k:features[k] for k in ordered}],columns=ordered)
    probability=float(model.predict_proba(frame)[0,1]); threshold=float(metadata.get("decision_threshold",0.5))
    return {"predicted_class":"above_median" if probability>=threshold else "at_or_below_median","probability_above_median":probability,
            "model_version":metadata["model_version"],"pluto_version":"24v2","bbl":str(lot["bbl"]),"features":features}

@app.post("/predict")
def predict_endpoint(payload: PredictRequest):
    return predict(payload)
