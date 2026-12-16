# Drift report – control

- Date: 2026-12-02 22:23 UTC
- Run id: `control`
- LLM model: `google_genai:gemini-3.1-flash-lite`
- Seed: 7
- α: 0.05
- Reference (R): `data/processed/synthea_covid10k/W1_2019_summer.csv` (3342 patients)
- Current (C): `data/processed/synthea_covid10k/W2_2019_autumn.csv` (3337 patients)

## Verdict

- Verdict: **no_drift**
- Drift type: **none**

The analysis of the synthetic EHR data shows no evidence of drift between the reference and current batches. All statistical tests, including univariate drift detection and classifier-based two-sample tests, yielded no significant results.

## Detectors

| Detector | Result |
|---|---|
| Univariate + Holm | 0 of 63 features drifted (BH: 0) |
| C2ST logistic regression | AUC 0.4989, p 0.542 |
| C2ST decision tree | AUC 0.5, p 0.499 |
| C2ST gradient boosting | AUC 0.5039, p 0.349 |

## Drivers

No drivers reported.

## Subgroups

No subgroup notes.

## Review

- Status: approved_by_reviewer
- Review rounds: 0
- Remaining issues: none

## Human decision

- Decision: **approved**
- Comment: –
- Reviewer: robertochiper
- Time: 2026-12-02T22:23:59+00:00
- Status before the decision: approved_by_reviewer

## Provenance

- Tool calls: 0
- LLM calls: 2
- Tokens: 5429 in, 133 out
- Duration: 35.8 s
- Every event of the run is in `log.jsonl`.

Evidence only: drift in the input data does not show that any model became less accurate.
