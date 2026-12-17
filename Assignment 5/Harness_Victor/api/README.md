# A5 local service

1. Put official PLUTO 24v2 at `data/raw/pluto_24v2.csv` (the PLUTO ZIP is accepted).
2. Import: `python -m pipeline.import_pluto`. Inspect `data/processed/pluto_rejects.csv` and the import audit.
3. After the A4 handoff and import exist, build the image: `docker build -t queens-sale-a5 .`.
4. Run it with the imported data and model directory mounted read-only:

   ```powershell
   docker run --rm -p 8000:8000 `
     -v "${PWD}/data/processed:/app/data/processed:ro" `
     -v "${PWD}/models:/app/models:ro" `
     queens-sale-a5
   ```
5. POST JSON to `http://localhost:8000/predict`, for example `{"address":"247-10 143 Avenue, Queens, NY 11422","proposed_sale_date":"2025-06-15"}`.

The image contains service code; imported data and selected-model artifacts are mounted at runtime so the same image can use a refreshed validated PLUTO import. Set `PLUTO_DATA`, `MODEL_PATH`, or `MODEL_METADATA` to override paths. Address matching normalizes punctuation and optional borough/state/ZIP, then requires exact equality with a PLUTO address. Unsupported formats, no match, ambiguity, and invalid dates receive explicit HTTP errors.

Run focused checks with `python -m pytest`. The saved A4 example parity test is skipped until `models/example.json` exists; real serving requires the selected A4 model, metadata, and imported PLUTO table.
