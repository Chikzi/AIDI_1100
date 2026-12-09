# A3 — Research and design

Use this route for Assignment 3. For the full A3 submission, complete the assignment's four parts in `A3.md`; when a request scopes work to only part of A3, do only that part. Keep answers as concise decision notes, not an implementation.

## Inputs

- Assignment 3 brief supplied by the owner.
- `GLOSSARY.md` and any existing A3 decisions.
- Source data documentation and evidence gathered for the assigned questions.

## Work

1. Build/adapt and walk-test the A3–A5 harness (Part 1).
2. Frame the user, prediction, and training-row unit (Part 2).
3. Research and choose models, preprocessing, balance/outlier handling, temporal validation, features, tuning, metrics, drift, and explanation (Part 3).
4. Choose at least five address-and-date-buildable features and exclude unavailable-at-prediction-time sales fields (Part 4).
5. Keep decisions consistent with the eligible-sale, label, and comparison-window definitions. Cite evidence for claims about actual data.

## Outputs

- `A3.md`: concise answers and justified decisions for the required A3 parts.
- `GLOSSARY.md`: settled project terms only.
- Evidence links or small data checks supporting the decisions.

## Check

- All A3 prompts are answered with reasons; choices are mutually consistent and grounded in the brief/data.
- Features can be built from an address and proposed date; no target leakage or future inputs.
- The harness walk test used a fresh agent with no prior history and the result/change is recorded.
- No model is trained and no A4/A5 implementation is started in this stage.
