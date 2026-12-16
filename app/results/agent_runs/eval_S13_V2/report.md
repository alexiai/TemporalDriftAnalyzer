# Drift report – eval_S13_V2

- Date: 2026-12-02 21:53 UTC
- Run id: `eval_S13_V2`
- LLM model: `google_genai:gemini-3.1-flash-lite`
- Seed: 7
- α: 0.05
- Reference (R): `(in memory)` (1000 patients)
- Current (C): `(in memory)` (1000 patients)

## Verdict

- Verdict: **drift**
- Drift type: **marginal**

The analysis indicates significant data drift between the reference and current batches. The primary driver is a substantial increase in the mean number of encounters. Obesity prevalence also increased. The drift is pervasive across demographic subgroups. The overall model performance in distinguishing between batches is high (AUC 0.81).

## Detectors

| Detector | Result |
|---|---|
| Univariate + Holm | 2 of 63 features drifted (BH: 3) |
| C2ST logistic regression | AUC 0.813, p < 0.001 |
| C2ST decision tree | AUC 0.7817, p < 0.001 |
| C2ST gradient boosting | AUC 0.8107, p < 0.001 |

## Drivers

| Rank | Feature | Domain | Evidence | R → C | PSI | p_Holm | auc_drop |
|---|---|---|---|---|---|---|---|
| 1 | Encounters (`n_encounters`) | utilization | both | mean: 2.011 → 2.989 | 0.7167 | < 0.001 | 0.2463 |
| 2 | Body mass index 30+ - obesity (finding) (`dx_162864005`) | diagnoses | univariate | prevalence: 36.6% → 39.4% | 0.3158 | < 0.001 | – |

1. **Encounters**: The mean number of encounters increased from 2.011 to 2.989. This feature is the primary driver of the observed drift, with an AUC drop of 0.2463 when excluded from the two-sample test.
2. **Body mass index 30+ - obesity (finding)**: The prevalence of Body mass index 30+ - obesity (finding) increased from 36.6% to 39.4%.

## Subgroups

- Drift in n_encounters and dx_162864005 is consistent across all age bands and genders. Additional drift in chronic kidney disease was observed in the 0-17 age group.

## Review

- Status: failed_review
- Review rounds: 2
- Remaining issues (2):
  - missing_driver: The analysis failed to include the top 3 drivers as required by the core summary, which identifies 3 drifted features (n_encounters, dx_162864005, and n_active_medications or others depending on the threshold). Please include the third driver.
  - inconsistent_subgroup_notes: The subgroup notes state that drift in chronic kidney disease was observed in the 0-17 age group, but the findings do not list this feature as a driver, creating an inconsistency.

## Human decision

- Decision: **auto_approved**
- Comment: –
- Reviewer: robertochiper
- Time: 2026-12-02T21:53:30+00:00
- Status before the decision: failed_review

## Provenance

- Tool calls: 5
- LLM calls: 7
- Tokens: 33257 in, 2178 out
- Duration: 48.4 s
- Every event of the run is in `log.jsonl`.

Evidence only: drift in the input data does not show that any model became less accurate.
