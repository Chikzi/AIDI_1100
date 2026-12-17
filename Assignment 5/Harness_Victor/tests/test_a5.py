import pandas as pd
import numpy as np
import pytest
from fastapi.testclient import TestClient
import json
from pathlib import Path

from api import main as service
from api.main import PredictRequest, app, predict, resolve_lots
from pipeline.import_pluto import import_file, validate_records
from pipeline.features import build_features

LOT={"borocode":"4","block":13572,"lot":97,"address":"247-10 143 AVENUE","zipcode":"11422","lotarea":"2850","bldgarea":"1800","unitsres":"1","yearbuilt":"1980","numfloors":"2","bldgclass":"A1","landuse":"1","version":"24v2","bbl":"4135720097"}

class Model:
    def predict_proba(self, frame):
        assert list(frame.columns)==["zipcode","bldgclass","landuse","log_lotarea","building_age","yearbuilt_missing","floor_area_per_res_unit","numfloors"]
        return np.array([[0.38,0.62]])

RUNTIME=([LOT],Model(),{"model_version":"test-model","pluto_version":"24v2","feature_list_in_order":["zipcode","bldgclass","landuse","log_lotarea","building_age","yearbuilt_missing","floor_area_per_res_unit","numfloors"],"decision_threshold":0.5},pd)

def test_address_normalization_supports_city_state_and_zip():
    assert len(resolve_lots("247-10 143 Avenue, Queens, NY 11422",[LOT]))==1

def test_good_request_returns_prediction_and_trace_metadata():
    result=predict(PredictRequest(address="247-10 143 Avenue, Queens, NY 11422",proposed_sale_date="2025-06-15"),RUNTIME)
    assert result["predicted_class"]=="above_median"
    assert result["probability_above_median"]==0.62
    assert result["bbl"]==LOT["bbl"]
    assert result["features"]==build_features(LOT,"2025-06-15")

def test_not_found_and_ambiguous_are_explicit():
    with pytest.raises(Exception) as not_found:
        predict(PredictRequest(address="1 unknown road",proposed_sale_date="2025-06-15"),RUNTIME)
    assert getattr(not_found.value,"status_code")==404
    with pytest.raises(Exception) as ambiguous:
        predict(PredictRequest(address=LOT["address"],proposed_sale_date="2025-06-15"),([LOT,dict(LOT,bbl="4135720098")],*RUNTIME[1:]))
    assert getattr(ambiguous.value,"status_code")==409

def test_invalid_date_is_rejected_by_request_model():
    with pytest.raises(ValueError): PredictRequest(address="x",proposed_sale_date="not-a-date")

def test_http_endpoint_good_request(monkeypatch):
    monkeypatch.setattr(service,"_load_runtime",lambda:RUNTIME)
    response=TestClient(app).post("/predict",json={"address":"247-10 143 Avenue, Queens, NY 11422","proposed_sale_date":"2025-06-15"})
    assert response.status_code==200
    assert response.json()["bbl"]==LOT["bbl"]

@pytest.mark.parametrize(("body","status"),[
    ({"address":"1 unknown road","proposed_sale_date":"2025-06-15"},404),
    ({"address":"247-10 143 Avenue","proposed_sale_date":"not-a-date"},422),
])
def test_http_endpoint_problem_requests(monkeypatch,body,status):
    monkeypatch.setattr(service,"_load_runtime",lambda:RUNTIME)
    assert TestClient(app).post("/predict",json=body).status_code==status

def test_import_rejects_bad_contract_record():
    clean,rejects=validate_records(pd.DataFrame([LOT,dict(LOT,lot=98,zipcode="12",lotarea="-1")]))
    assert len(clean)==1
    assert len(rejects)==1
    assert "five-digit ZIP" in rejects.iloc[0].reject_reason
    assert "non-negative" in rejects.iloc[0].reject_reason

def test_import_is_idempotent_by_bbl():
    clean,_=validate_records(pd.DataFrame([LOT,LOT]))
    assert len(clean)==1

def test_import_file_rerun_replaces_outputs_without_duplicates(tmp_path):
    source=tmp_path/"source.csv"; output=tmp_path/"processed/lots.csv"; rejects=tmp_path/"processed/rejects.csv"
    pd.DataFrame([LOT,LOT,dict(LOT,lot=98,zipcode="12")]).to_csv(source,index=False)
    first=import_file(source,output,rejects); second=import_file(source,output,rejects)
    assert first["clean_rows"]==second["clean_rows"]==1
    assert first["rejected_rows"]==second["rejected_rows"]==1
    assert len(pd.read_csv(output))==1
    assert len(pd.read_csv(rejects))==1

def test_saved_a4_example_feature_parity_when_handoff_exists():
    example_path=Path(__file__).resolve().parents[1]/"models/example.json"
    if not example_path.exists(): pytest.skip("A4 handoff example has not been generated")
    example=json.loads(example_path.read_text(encoding="utf-8"))
    rebuilt=service.build_features(example["resolved_pluto_lot"],example["request"]["proposed_sale_date"])
    assert rebuilt==example["features_in_order"]
    runtime=service._load_runtime()
    result=predict(PredictRequest(**example["request"]),runtime)
    assert result["features"]==example["features_in_order"]
    assert result["probability_above_median"]==example["prediction"]["probability_above_median"]
    assert result["predicted_class"]==example["prediction"]["predicted_class"]
