from pathlib import Path

import pandas as pd

from pipeline import build_training_data as training
from pipeline.features import FEATURE_ORDER, build_features


def _sale_rows(dates, prices):
    return pd.DataFrame({
        "BOROUGH": ["QUEENS"] * len(dates),
        "BLOCK": [13572] * len(dates),
        "LOT": [97] * len(dates),
        "BUILDING CLASS CATEGORY": ["01 ONE FAMILY DWELLINGS"] * len(dates),
        "SALE PRICE": prices,
        "SALE DATE": dates,
    })


def test_build_uses_preceding_year_and_excludes_sale_day(monkeypatch):
    earlier_dates = pd.date_range("2024-02-01", periods=20, freq="D")
    sales_2024 = _sale_rows(earlier_dates, list(range(10000, 30000, 1000)))
    target_date = pd.Timestamp("2025-01-21")
    # A same-day sale must not enter the target's comparison pool.
    sales_2025 = _sale_rows([target_date], [20000])
    pluto = pd.DataFrame([{
        "borocode": "4", "block": "13572", "lot": "97", "address": "247-10 143 AVENUE",
        "zipcode": "11422", "lotarea": "2850", "bldgarea": "1800", "unitsres": "1",
        "yearbuilt": "1980", "numfloors": "2", "bldgclass": "A1", "landuse": "1", "version": "24v2",
    }])

    def read_sales(path):
        return sales_2024 if str(path).endswith("2024.xlsx") else sales_2025

    monkeypatch.setattr(training, "_read_sales", read_sales)
    monkeypatch.setattr(training, "_read_pluto", lambda _: pluto)
    rows, audit = training.build(Path("2024.xlsx"), Path("2025.xlsx"), Path("pluto.csv"))

    assert len(rows) == 1
    row = rows.iloc[0]
    assert row.sale_date == "2025-01-21"
    assert row.comparison_window_start == "2024-01-21"
    assert row.comparison_window_end == "2025-01-20"
    assert row.comparison_sale_count == 20
    assert row.comparison_median == 19500
    assert row.label == 1
    assert audit["excluded_2025_fewer_than_20_comparables"] == 0
    expected = build_features(pluto.iloc[0].to_dict(), "2025-01-21")
    assert {name: row[name] for name in FEATURE_ORDER} == expected
