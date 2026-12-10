# Queens Sale Prediction Glossary

- **Eligible sale** — A Queens one- to three-family sale (building class category `01`–`03`) with recorded price of at least $10,000 and a matched PLUTO lot with a valid ZIP.
- **Comparison window** — The 12 months before a 2025 sale, ending the day before that sale; eligible sales in the same PLUTO ZIP form its comparison group.
- **Comparison median** — Median recorded price of eligible sales in the comparison window; a target is skipped when the group has fewer than 20 sales.
- **Above-median label** — `1` when the sale price is strictly greater than its comparison median; `0` when equal to or below it.
- **Prediction-time feature** — A property or date-derived value available from a Queens address and proposed sale date, without needing the future sale outcome.
- **Training row** — One eligible 2025 sale with a valid label and its property features; repeated sales of a lot remain separate dated events.
