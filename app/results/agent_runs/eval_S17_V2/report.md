# Drift report – eval_S17_V2

- Date: 2026-12-02 22:13 UTC
- Run id: `eval_S17_V2`
- LLM model: `google_genai:gemini-3.1-flash-lite`
- Seed: 7
- α: 0.05
- Reference (R): `(in memory)` (1000 patients)
- Current (C): `(in memory)` (1000 patients)

## Verdict

- Verdict: **drift**
- Drift type: **dependency**

The analysis indicates dependency drift between the reference and current batches. While no individual features showed univariate drift (n_drifted_holm = 0), the classifier performance (HGB AUC 0.7744) indicates significant multivariate differences. The primary drivers of this drift are age_years and insurance type. Subgroup analysis reveals that these differences are concentrated within specific age bands, suggesting that the relationship between these variables and the batch identity has shifted.

## Detectors

| Detector | Result |
|---|---|
| Univariate + Holm | 0 of 63 features drifted (BH: 0) |
| C2ST logistic regression | AUC 0.4977, p 0.55 |
| C2ST decision tree | AUC 0.6215, p < 0.001 |
| C2ST gradient boosting | AUC 0.7744, p < 0.001 |

## Drivers

| Rank | Feature | Domain | Evidence | R → C | PSI | p_Holm | auc_drop |
|---|---|---|---|---|---|---|---|
| 1 | Age (years) (`age_years`) | demographics | c2st_without_feature | – | – | – | 0.2934 |
| 2 | Insurance type (`insurance`) | demographics | c2st_without_feature | – | – | – | 0.0371 |

1. **Age (years)**: Age (years) is the primary driver of the observed dependency drift, with an AUC drop of 0.2934 when removed from the classifier.
2. **Insurance type**: Insurance type contributes to the dependency drift, with an AUC drop of 0.0371 when removed from the classifier.

## Subgroups

- Significant drift was detected within specific age bands (0-17, 18-44, 45-64), particularly involving insurance type and n_active_conditions. No drift was detected when segmenting by gender.

## Review

- Status: approved_by_reviewer
- Review rounds: 1
- Remaining issues: none

## Human decision

- Decision: **auto_approved**
- Comment: –
- Reviewer: robertochiper
- Time: 2026-12-02T22:13:18+00:00
- Status before the decision: approved_by_reviewer

## Provenance

- Tool calls: 5
- LLM calls: 6
- Tokens: 23083 in, 942 out
- Duration: 40.2 s
- Every event of the run is in `log.jsonl`.

Evidence only: drift in the input data does not show that any model became less accurate.
