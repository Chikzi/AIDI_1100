# A4 — Implementation and experiments

Use this route only after the A3 design decisions are complete. Implement the approved training-data and model experiments; do not quietly change the target or A3 decisions.

## Inputs

- Approved `A3.md` decisions and `GLOSSARY.md`.
- 2024 and 2025 Queens sales workbooks and PLUTO 24v2, with provenance and schema evidence.
- The A3-selected feature set, benchmark, models, validation strategy, tuning method, and primary metric.

## Work

1. Join sales to PLUTO by borough, block, and lot; use PLUTO ZIP and selected property features.
2. Apply the eligible-sale rules and construct the preceding-12-month ZIP comparison median using only sales before each 2025 sale; skip labels with fewer than 20 comparables.
3. Build the approved features and training rows; report row counts, exclusions, class shares, and checks for leakage.
4. Train the simple benchmark and at least two selected models; tune and compare using the approved chronological procedure.
5. Evaluate January–June 2025 for development and reserve July–December 2025 for the single final evaluation.

## Outputs

- Reproducible data-preparation and experiment artifacts, including split-level evidence and model comparisons.
- Recorded deviations from A3 with reasons and owner confirmation for material changes.

## Check

- Join, eligibility, label-window, minimum-comparison-count, and split boundaries are tested and auditable.
- Preprocessing is fit on training data only; no random split mixes future dates into development.
- The final holdout is used once after model selection, with the primary metric and benchmark comparison reported.
