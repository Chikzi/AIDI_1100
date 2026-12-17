# A4 Part 3 experiments

## Run order

From the workspace root, first rebuild the labeled table, then run:

```powershell
python -m pipeline.build_training_data
python -m experiments.run_experiment experiments/configs/00_prevalence_benchmark.json
python -m experiments.run_experiment experiments/configs/01_logistic_full.json
python -m experiments.run_experiment experiments/configs/02_random_forest_full.json
python -m experiments.run_experiment experiments/configs/03_logistic_without_zip.json
python -m experiments.run_experiment experiments/configs/04_logistic_without_scaling.json
```

Each run writes a `.results.json` file beside its config. Add `--data path/to/labeled.csv` to override the Part 2 output. Each model config tunes 20 deterministic randomized configurations; all preprocessing is fit inside each training fold.

## Validation and comparison plan

- The runner uses expanding folds: January–February train / March validate, January–March / April, January–April / May, and January–May / June. It requires all four folds and filters the development table to January–June 2025 only.
- Brier score is primary; ROC AUC is secondary. The prevalence benchmark predicts each fold's training positive share.
- Three one-factor comparisons are pre-registered in the configs: random forest versus logistic regression (model family), logistic regression without ZIP (feature set), and logistic regression without numeric scaling (preprocessing). Their expected outcomes are written before execution.
- The final July–December holdout is deliberately not scored by this development runner. It is reserved for one evaluation after model selection in Part 4.

## Current run status

The official 2024/2025 workbooks and PLUTO 24v2 archive were used. All five registered runs have saved result files beside their configs; the selected model and one-time holdout report are in `final_holdout/`.

## Part 4 finalization

The finalization was run after the full-feature model results and SHAP were available. It selected logistic regression, scored Jul–Dec once, and saved the class shares, metrics, PSI, SHAP contributions, and holdout lock in `final_holdout/`. Do not rerun finalization: the holdout lock intentionally prevents a second score.
