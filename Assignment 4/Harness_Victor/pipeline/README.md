# A4 Part 2: training data pipeline

Put the official 2024 Queens sales workbook, 2025 Queens sales workbook, and PLUTO 24v2 CSV in `data/raw/` using these names:

- `2024_queens.xlsx`
- `2025_queens.xlsx`
- `pluto_24v2.csv` (a ZIP containing one CSV is also accepted)

From the workspace root, run:

```powershell
python -m pipeline.build_training_data
```

The command writes `data/processed/queens_2025_labeled.csv` and a sibling `queens_2025_labeled_audit.json`. Override source or output paths with `--sales-2024`, `--sales-2025`, `--pluto`, or `--output`.

The build applies the A3 eligibility rule (Queens building class category 01–03 and price at least $10,000), joins on borough/block/lot, takes ZIP and property fields from PLUTO, and requires a five-digit ZIP other than `00000`. Each target's comparison pool is the eligible, joined sales in its PLUTO ZIP from the date 12 calendar months earlier through the day before the target sale. Groups with fewer than 20 comparables are skipped; label 1 means strictly above the group median. Repeated sales remain separate dated rows.

The CSV includes outcome/audit fields for A4, raw PLUTO source fields for the saved A5 example, and the ordered prediction-time features defined in `features.py`. Do not include `sale_price`, comparison count, median, window, or raw PLUTO columns as model predictors. The feature function uses only a PLUTO lot record and proposed/sale date, and can be imported by A5.

Reference counts are included in the audit for review. The current workspace did not contain the three raw source files when this pipeline was authored, so those counts still need to be verified against the official files.
