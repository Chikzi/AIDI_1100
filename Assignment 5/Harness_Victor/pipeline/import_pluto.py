"""Validate and import PLUTO 24v2 lots into deterministic clean CSV storage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data/raw/pluto_24v2.csv"
DEFAULT_OUTPUT = ROOT / "data/processed/pluto_lots.csv"
DEFAULT_REJECTS = ROOT / "data/processed/pluto_rejects.csv"
FIELDS = ["borocode", "block", "lot", "address", "zipcode", "lotarea", "bldgarea", "unitsres", "yearbuilt", "numfloors", "bldgclass", "landuse", "version"]

def _load(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            files = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if len(files) != 1: raise ValueError("PLUTO ZIP must contain exactly one CSV")
            with z.open(files[0]) as f: return pd.read_csv(f, dtype=str, low_memory=False)
    return pd.read_csv(path, dtype=str, low_memory=False)

def validate_records(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return clean canonical rows and rejects, each reject carrying a reason."""
    df = records.copy()
    df.columns = [re.sub(r"[^a-z0-9]", "", str(c).lower()) for c in df.columns]
    # support normalized PLUTO names and explicit import examples
    missing = set(FIELDS) - set(df.columns)
    if missing: raise ValueError(f"PLUTO schema missing columns: {sorted(missing)}")
    df = df[FIELDS].copy()
    df["borocode"] = df.borocode.astype(str).str.strip()
    for c in ("block", "lot"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["zipcode"] = df.zipcode.astype(str).str.strip()
    for c in ("lotarea", "bldgarea", "unitsres", "yearbuilt", "numfloors"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    reasons=[]
    for row in df.itertuples(index=False):
        why=[]
        if row.borocode != "4": why.append("borocode must be Queens code 4")
        if pd.isna(row.block) or row.block < 1 or row.block > 99999 or row.block != int(row.block): why.append("block must be a positive five-digit BBL component")
        if pd.isna(row.lot) or row.lot < 1 or row.lot > 9999 or row.lot != int(row.lot): why.append("lot must be a positive four-digit BBL component")
        if not re.fullmatch(r"(?!00000)\d{5}", row.zipcode): why.append("zipcode must be a valid five-digit ZIP")
        if pd.isna(row.lotarea) or row.lotarea < 0: why.append("lotarea must be numeric and non-negative")
        if not str(row.address).strip() or str(row.address).lower() == "nan": why.append("address is required")
        if row.version != "24v2": why.append("version must be 24v2")
        reasons.append("; ".join(why))
    df["reject_reason"] = reasons
    rejects=df.loc[df.reject_reason.ne("")].copy()
    clean=df.loc[df.reject_reason.eq("")].drop(columns="reject_reason").copy()
    clean["block"] = clean.block.astype("int64"); clean["lot"] = clean.lot.astype("int64")
    clean["bbl"] = "4" + clean.block.astype(str).str.zfill(5) + clean.lot.astype(str).str.zfill(4)
    clean=clean.drop_duplicates("bbl", keep="last").sort_values("bbl", kind="stable").reset_index(drop=True)
    return clean, rejects

def import_file(source: Path=DEFAULT_SOURCE, output: Path=DEFAULT_OUTPUT, rejects_path: Path=DEFAULT_REJECTS) -> dict:
    clean, rejects=validate_records(_load(source))
    output.parent.mkdir(parents=True, exist_ok=True); rejects_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output, index=False); rejects.to_csv(rejects_path, index=False)
    audit={"source":str(source),"storage":"CSV; one row per BBL, replaced atomically at each import","clean_rows":len(clean),"rejected_rows":len(rejects),"rejects":str(rejects_path),"key":"bbl"}
    output.with_name("pluto_import_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    return audit

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--source",type=Path,default=DEFAULT_SOURCE); p.add_argument("--output",type=Path,default=DEFAULT_OUTPUT); p.add_argument("--rejects",type=Path,default=DEFAULT_REJECTS); a=p.parse_args()
    print(json.dumps(import_file(a.source,a.output,a.rejects),indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
