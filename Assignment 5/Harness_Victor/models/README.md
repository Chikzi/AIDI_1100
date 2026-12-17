# A5 hand-off artifacts

The selected model handoff is ready. To regenerate it after a future experiment, run:

```powershell
python -m pipeline.export_a5_handoff
```

This refits the selected model and its preprocessing on January–June 2025 only, then writes `selected_model.joblib`, `metadata.json`, and `example.json`. The example contains the raw PLUTO lot inputs, proposed date, exact feature row from `pipeline.features.build_features`, and the prediction produced by the exported model.

This refits the selected configuration on January–June development data. The current Part 4 holdout has already been consumed once; do not rerun finalization. The Part 2 table preserves the raw PLUTO fields required to reproduce the example.
