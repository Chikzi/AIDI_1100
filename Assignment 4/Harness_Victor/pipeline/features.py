"""Prediction-time features shared by training and A5.

Input is one matched PLUTO lot record and the proposed/sale date. This module
does not inspect sales outcomes or comparison labels.
"""

from __future__ import annotations

from datetime import date, datetime
import math
from typing import Any, Mapping


FEATURE_ORDER = (
    "zipcode",
    "bldgclass",
    "landuse",
    "log_lotarea",
    "building_age",
    "yearbuilt_missing",
    "floor_area_per_res_unit",
    "numfloors",
)


def _number(value: Any) -> float | None:
    if value is None or str(value).strip() in {"", "None", "nan", "NaN"}:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def build_features(pluto_record: Mapping[str, Any], sale_date: date | datetime | str) -> dict[str, Any]:
    """Return A3-approved features in stable model input order.

    Missing or invalid numeric source values become ``None`` for later
    training-fold imputation. A PLUTO yearbuilt value of zero is treated as
    missing. Lot area is log1p transformed only when positive.
    """
    when = _date(sale_date)
    yearbuilt = _number(pluto_record.get("yearbuilt"))
    valid_year = yearbuilt is not None and 0 < yearbuilt <= when.year
    lotarea = _number(pluto_record.get("lotarea"))
    bldgarea = _number(pluto_record.get("bldgarea"))
    unitsres = _number(pluto_record.get("unitsres"))

    values = {
        "zipcode": _category(pluto_record.get("zipcode")),
        "bldgclass": _category(pluto_record.get("bldgclass")),
        "landuse": _category(pluto_record.get("landuse")),
        "log_lotarea": math.log1p(lotarea) if lotarea is not None and lotarea > 0 else None,
        "building_age": when.year - int(yearbuilt) if valid_year else None,
        "yearbuilt_missing": int(not valid_year),
        "floor_area_per_res_unit": bldgarea / unitsres if bldgarea is not None and bldgarea > 0 and unitsres is not None and unitsres > 0 else None,
        "numfloors": _number(pluto_record.get("numfloors")),
    }
    return {name: values[name] for name in FEATURE_ORDER}


def _category(value: Any) -> str | None:
    if value is None or str(value).strip() in {"", "None", "nan", "NaN"}:
        return None
    return str(value).strip()
