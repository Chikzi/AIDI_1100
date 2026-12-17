# Queens Sale Prediction Workspace

This workspace prepares a Queens-home sale classification project across Assignments 3–5. Follow the assignment brief and the stage route for the current task; do not jump ahead.

## Route

| Request | Read |
|---|---|
| A3 research and design | `stages/A3-research-design.md` |
| A4 implementation and experiments | `stages/A4-implementation-experiments.md` |
| A5 serving and prediction-time pipelines | `stages/A5-serving-prediction.md` |
| Clarify domain terms or record a decision | `.agents/skills/queens-domain-decisions/SKILL.md` and `GLOSSARY.md` |

Read only the routed stage and its linked inputs first. Keep each stage's evidence, outputs, and check together. Ask the owner only when a consequential choice cannot be resolved from the assignment or existing decisions.

## Project boundaries

- Supported track: predict whether an eligible Queens home sale price is above the recent-comparable median for its PLUTO ZIP code.
- A3 is research and design; A4 implements training data and compares models; A5 serves predictions from an address and proposed date.
- Keep features buildable at prediction time. Do not use future or post-sale information as predictors.
- This workspace is Windows-based. Prefer portable Markdown and existing tools; do not install frameworks or external skills unless a task requires them and the owner approves.
- Preserve existing work. Do not add model code during A3.

## Shared language

Use the canonical terms in `GLOSSARY.md`. Resolve fuzzy or conflicting terms before they become labels, features, or API behavior.
