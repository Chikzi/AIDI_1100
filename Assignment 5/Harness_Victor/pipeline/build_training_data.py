"""Build the labeled 2025 Queens training table from raw source files.

Run from the workspace root:
    python -m pipeline.build_training_data

Raw input filenames and output path can be overridden with CLI arguments.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path
import re
import sys
from typing import Any
import zipfile

import pandas as pd

from .features import FEATURE_ORDER, build_features


DEFAULT_RAW = Path("data/raw")
DEFAULT_OUT = Path("data/processed/queens_2025_labeled.csv")
EXPECTED = {
    "joined_2025_eligible": 7908,
    "labeled_2025": 7894,
    "jan_jun_rows": 3750,
    "jan_jun_positive_share": 0.541,
    "jul_dec_rows": 4144,
    "jul_dec_positive_share": 0.531,
}


def _norm_col(name: Any) -> str:
    return re.sub(r"[^A-Z0-9]+", " ", str(name).upper()).strip()


def _read_sales(path: Path) -> pd.DataFrame:
    """Read an annual sales workbook, finding the real header row by names."""
    raw = pd.read_excel(path, header=None, dtype=object)
    required = {"BOROUGH", "BLOCK", "LOT", "BUILDING CLASS CATEGORY", "SALE PRICE", "SALE DATE"}
    for idx in range(min(20, len(raw))):
        names = [_norm_col(v) for v in raw.iloc[idx].tolist()]
        if required.issubset(set(names)):
            frame = raw.iloc[idx + 1 :].copy()
            frame.columns = names
            return frame.dropna(how="all").reset_index(drop=True)
    raise ValueError(f"Could not locate required sales columns in first 20 rows of {path}")


def _read_pluto(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            candidates = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            if len(candidates) != 1:
                raise ValueError(f"Expected one CSV in {path}; found {candidates}")
            with archive.open(candidates[0]) as stream:
                return pd.read_csv(stream, dtype=str, low_memory=False)
    return pd.read_csv(path, dtype=str, low_memory=False)


def _key_number(series: pd.Series) -> pd.Series:
    # Workbook numeric keys may be rendered as 123.0; PLUTO keys are strings.
    return pd.to_numeric(series.astype(str).str.replace(r"\.0$", "", regex=True), errors="coerce").astype("Int64")


def _borough_code(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip().str.upper()
    return text.map({"QUEENS": "4", "QN": "4", "4": "4"}).fillna(text)


def _prepare_sales(path: Path, source_year: int) -> pd.DataFrame:
    df = _read_sales(path)
    df["source_year"] = source_year
    df["borough_key"] = _borough_code(df["BOROUGH"])
    df["block_key"] = _key_number(df["BLOCK"])
    df["lot_key"] = _key_number(df["LOT"])
    df["sale_price"] = pd.to_numeric(df["SALE PRICE"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    df["sale_date"] = pd.to_datetime(df["SALE DATE"], errors="coerce")
    category = df["BUILDING CLASS CATEGORY"].astype(str).str.extract(r"^\s*(\d{1,2})", expand=False)
    df["eligible_class"] = category.isin({"1", "2", "3", "01", "02", "03"})
    df["eligible"] = df["borough_key"].eq("4") & df["eligible_class"] & df["sale_price"].ge(10000) & df["sale_date"].notna()
    return df


def build(raw_2024: Path, raw_2025: Path, pluto_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return labeled target rows and audit counts."""
    sales = pd.concat([_prepare_sales(raw_2024, 2024), _prepare_sales(raw_2025, 2025)], ignore_index=True)
    eligible = sales.loc[sales["eligible"]].copy()

    pluto = _read_pluto(pluto_path)
    pluto.columns = [_norm_col(c).lower().replace(" ", "") for c in pluto.columns]
    needed = {"borocode", "block", "lot", "address", "zipcode", "lotarea", "bldgarea", "unitsres", "yearbuilt", "numfloors", "bldgclass", "landuse"}
    absent = needed - set(pluto.columns)
    if absent:
        raise ValueError(f"PLUTO input missing columns: {sorted(absent)}")
    if "version" in pluto.columns and not pluto["version"].dropna().astype(str).eq("24v2").all():
        raise ValueError("PLUTO input contains records outside version 24v2")
    pluto["borough_key"] = _borough_code(pluto["borocode"])
    pluto["block_key"] = _key_number(pluto["block"])
    pluto["lot_key"] = _key_number(pluto["lot"])
    pluto["zip_valid"] = pluto["zipcode"].astype(str).str.fullmatch(r"(?!00000)\d{5}")
    if pluto.duplicated(["borough_key", "block_key", "lot_key"]).any():
        raise ValueError("PLUTO has duplicate borough/block/lot keys; refusing ambiguous join")

    pluto_columns = ["borough_key", "block_key", "lot_key", "zip_valid", *sorted(needed - {"borocode", "block", "lot"})]
    if "version" in pluto.columns:
        pluto_columns.append("version")
    joined = eligible.merge(pluto[pluto_columns], on=["borough_key", "block_key", "lot_key"], how="left", indicator=True, validate="many_to_one")
    joined["matched_valid_zip"] = joined["_merge"].eq("both") & joined["zip_valid"].fillna(False)
    joined_2025 = joined.loc[(joined["source_year"].eq(2025)) & joined["matched_valid_zip"]].copy()

    # Comparison pool consists of eligible, PLUTO-matched, valid-ZIP sales.
    pool = joined.loc[joined["matched_valid_zip"], ["sale_date", "sale_price", "zipcode"]].copy()
    pool["sale_day"] = pool["sale_date"].dt.date
    pool_groups = {z: group.sort_values("sale_day") for z, group in pool.groupby("zipcode", sort=False)}

    feature_records: list[dict[str, Any]] = []
    for row in joined_2025.itertuples(index=False):
        sale_day = row.sale_date.date()
        start_day = (row.sale_date - pd.DateOffset(months=12)).date()
        comparisons = pool_groups[row.zipcode]
        mask = (comparisons["sale_day"] >= start_day) & (comparisons["sale_day"] < sale_day)
        comparable = comparisons.loc[mask, "sale_price"]
        count = int(comparable.size)
        if count < 20:
            continue
        median = float(comparable.median())
        raw_features = {field: getattr(row, field) for field in needed - {"borocode", "block", "lot", "zipcode"}}
        raw_features["zipcode"] = row.zipcode
        features = build_features(raw_features, sale_day)
        record = {
            "sale_date": sale_day.isoformat(),
            "borough": row.borough_key,
            "block": int(row.block_key),
            "lot": int(row.lot_key),
            "sale_price": float(row.sale_price),
            "comparison_window_start": start_day.isoformat(),
            "comparison_window_end": (sale_day - timedelta(days=1)).isoformat(),
            "comparison_sale_count": count,
            "comparison_median": median,
            "label": int(row.sale_price > median),
            "raw_pluto_address": row.address,
            "raw_pluto_borocode": row.borough_key,
            "raw_pluto_block": int(row.block_key),
            "raw_pluto_lot": int(row.lot_key),
            "raw_pluto_zipcode": row.zipcode,
            "raw_pluto_lotarea": row.lotarea,
            "raw_pluto_bldgarea": row.bldgarea,
            "raw_pluto_unitsres": row.unitsres,
            "raw_pluto_yearbuilt": row.yearbuilt,
            "raw_pluto_numfloors": row.numfloors,
            "raw_pluto_bldgclass": row.bldgclass,
            "raw_pluto_landuse": row.landuse,
            "raw_pluto_version": getattr(row, "version", "24v2"),
            **features,
        }
        feature_records.append(record)

    result = pd.DataFrame(feature_records)
    raw_columns = [
        "raw_pluto_address", "raw_pluto_borocode", "raw_pluto_block", "raw_pluto_lot",
        "raw_pluto_zipcode", "raw_pluto_lotarea", "raw_pluto_bldgarea", "raw_pluto_unitsres",
        "raw_pluto_yearbuilt", "raw_pluto_numfloors", "raw_pluto_bldgclass", "raw_pluto_landuse", "raw_pluto_version",
    ]
    ordered = ["sale_date", "borough", "block", "lot", "sale_price", "comparison_window_start", "comparison_window_end", "comparison_sale_count", "comparison_median", "label", *raw_columns, *FEATURE_ORDER]
    result = result.reindex(columns=ordered)
    half = result["sale_date"].between("2025-01-01", "2025-06-30") if not result.empty else pd.Series(dtype=bool)
    holdout = result["sale_date"].between("2025-07-01", "2025-12-31") if not result.empty else pd.Series(dtype=bool)
    audit = {
        "eligible_sales_2024_before_join": int((eligible.source_year == 2024).sum()),
        "eligible_sales_2025_before_join": int((eligible.source_year == 2025).sum()),
        "joined_eligible_2025_with_valid_pluto_zip": int(len(joined_2025)),
        "eligible_joined_2024_comparison_pool": int(((joined.source_year == 2024) & joined.matched_valid_zip).sum()),
        "labeled_2025": int(len(result)),
        "jan_jun_rows": int(half.sum()),
        "jan_jun_positive_share": float(result.loc[half, "label"].mean()) if half.any() else None,
        "jul_dec_rows": int(holdout.sum()),
        "jul_dec_positive_share": float(result.loc[holdout, "label"].mean()) if holdout.any() else None,
        "excluded_2025_no_pluto_or_invalid_zip": int(((joined.source_year == 2025) & ~joined.matched_valid_zip).sum()),
        "excluded_2025_fewer_than_20_comparables": int(len(joined_2025) - len(result)),
        "expected_reference": EXPECTED,
    }
    audit["reference_check"] = {
        "joined_2025_eligible": {"actual": audit["joined_eligible_2025_with_valid_pluto_zip"], "expected": EXPECTED["joined_2025_eligible"], "match": audit["joined_eligible_2025_with_valid_pluto_zip"] == EXPECTED["joined_2025_eligible"]},
        "labeled_2025": {"actual": audit["labeled_2025"], "expected": EXPECTED["labeled_2025"], "match": audit["labeled_2025"] == EXPECTED["labeled_2025"]},
        "jan_jun_rows": {"actual": audit["jan_jun_rows"], "expected": EXPECTED["jan_jun_rows"], "match": audit["jan_jun_rows"] == EXPECTED["jan_jun_rows"]},
        "jan_jun_positive_share_rounded_3dp": {"actual": round(audit["jan_jun_positive_share"], 3) if audit["jan_jun_positive_share"] is not None else None, "expected": EXPECTED["jan_jun_positive_share"], "match": round(audit["jan_jun_positive_share"], 3) == EXPECTED["jan_jun_positive_share"] if audit["jan_jun_positive_share"] is not None else False},
        "jul_dec_rows": {"actual": audit["jul_dec_rows"], "expected": EXPECTED["jul_dec_rows"], "match": audit["jul_dec_rows"] == EXPECTED["jul_dec_rows"]},
        "jul_dec_positive_share_rounded_3dp": {"actual": round(audit["jul_dec_positive_share"], 3) if audit["jul_dec_positive_share"] is not None else None, "expected": EXPECTED["jul_dec_positive_share"], "match": round(audit["jul_dec_positive_share"], 3) == EXPECTED["jul_dec_positive_share"] if audit["jul_dec_positive_share"] is not None else False},
    }
    return result, audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales-2024", type=Path, default=DEFAULT_RAW / "2024_queens.xlsx")
    parser.add_argument("--sales-2025", type=Path, default=DEFAULT_RAW / "2025_queens.xlsx")
    parser.add_argument("--pluto", type=Path, default=DEFAULT_RAW / "pluto_24v2.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    missing = [str(path) for path in (args.sales_2024, args.sales_2025, args.pluto) if not path.is_file()]
    if missing:
        print("Missing raw input file(s):\n  " + "\n  ".join(missing), file=sys.stderr)
        print("Place the source files in data/raw or pass their paths with --sales-2024, --sales-2025, and --pluto.", file=sys.stderr)
        return 2
    rows, audit = build(args.sales_2024, args.sales_2025, args.pluto)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output, index=False)
    audit_path = args.output.with_name(args.output.stem + "_audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows):,} rows to {args.output}")
    print(pd.Series(audit).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
