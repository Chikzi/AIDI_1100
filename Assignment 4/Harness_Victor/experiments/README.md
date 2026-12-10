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

The required labeled CSV is not present because the raw 2024/2025 workbooks and PLUTO file are not available in this workspace. The configs are ready, but no model scores are reported until the Part 2 build can run on those official inputs.

## Part 4 finalization

After both full-feature model configs have results, approve/install SHAP in the A4 environment and run `python -m experiments.finalize_selection`. It chooses the lower-CV-Brier full-feature model, fits it on Jan–Jun, compares it with the prevalence benchmark on Jul–Dec once, reports class shares and PSI for ZIP, log lot area, and building age, and ranks SHAP contributions on a development-only sample. A lock file prevents a second holdout evaluation. The script refuses to start if inputs, model results, or SHAP are missing.
