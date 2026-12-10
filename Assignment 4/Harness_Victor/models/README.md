# A5 hand-off artifacts

After Part 4 has selected and evaluated a model, run:

```powershell
python -m pipeline.export_a5_handoff
```

This refits the selected model and its preprocessing on January–June 2025 only, then writes `selected_model.joblib`, `metadata.json`, and `example.json`. The example contains the raw PLUTO lot inputs, proposed date, exact feature row from `pipeline.features.build_features`, and the prediction produced by the exported model.

These artifacts cannot be generated until the raw Part 2 files are present, the Part 3 model results exist, and Part 4 has produced its selected-model/one-time-holdout result. The Part 2 pipeline preserves the raw PLUTO fields required to reproduce the example.
