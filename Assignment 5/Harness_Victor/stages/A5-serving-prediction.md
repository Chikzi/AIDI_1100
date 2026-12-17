# A5 — Serving and prediction-time pipeline

Use this route after A4 has a selected, evaluated model. An API request contains a Queens address and proposed sale date; construct the approved feature row at prediction time.

## Inputs

- A4-selected model and its exact preprocessing artifact.
- Approved address/date-buildable features from `A3.md`.
- PLUTO 24v2 lookup data and the A4 feature definitions.
- The A5 API contract and expected model output.

## Work

1. Validate and geocode/resolve the address to one PLUTO lot; handle not-found and ambiguous matches explicitly.
2. Derive every feature from the resolved lot and proposed date using the same definitions as training.
3. Apply the persisted preprocessing and model, returning the requested class/probability and a clear response.
4. Add input, feature-parity, and endpoint tests; identify drift and explainability signals selected in A3.

## Outputs

- FastAPI prediction endpoint, prediction-time feature pipeline, and focused tests.
- Documented request/response behavior and explicit handling for unsupported or unresolved addresses.

## Check

- A known address/date yields a deterministic feature row aligned with the A4 schema and transformations.
- Invalid, unmatched, and ambiguous inputs return explicit errors rather than misleading predictions.
- Endpoint output matches the agreed contract; no sale-result-only field is required from the caller.
