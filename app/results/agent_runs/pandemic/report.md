# Drift report – pandemic

- Date: 2026-12-02 22:24 UTC
- Run id: `pandemic`
- LLM model: `google_genai:gemini-3.1-flash-lite`
- Seed: 7
- α: 0.05
- Reference (R): `data/processed/synthea_covid10k/W2_2019_autumn.csv` (2506 patients)
- Current (C): `data/processed/synthea_covid10k/W3_2020_spring.csv` (6974 patients)

## Verdict

- Verdict: **drift**
- Drift type: **marginal**

Significant data drift was detected, with 45 features showing statistically significant changes. The drift is primarily driven by a large increase in COVID-19 related diagnoses and symptoms, as well as an increase in the number of new conditions and length of stay. The changes are widespread across all demographic subgroups. The C2ST model achieved an AUC of 0.97, indicating strong distinguishability between the reference and current batches. The drift is classified as marginal due to the high number of drifted features.

## Detectors

| Detector | Result |
|---|---|
| Univariate + Holm | 45 of 63 features drifted (BH: 50) |
| C2ST logistic regression | AUC 0.97, p < 0.001 |
| C2ST decision tree | AUC 0.9678, p < 0.001 |
| C2ST gradient boosting | AUC 0.9705, p < 0.001 |

## Drivers

| Rank | Feature | Domain | Evidence | R → C | PSI | p_Holm | auc_drop |
|---|---|---|---|---|---|---|---|
| 1 | COVID-19 (`dx_840539006`) | diagnoses | univariate | prevalence: 0.0% → 90.3% | 10.3321 | < 0.001 | – |
| 2 | Suspected COVID-19 (`dx_840544004`) | diagnoses | univariate | prevalence: 0.0% → 86.7% | 9.6033 | < 0.001 | – |
| 3 | Fever (finding) (`dx_386661006`) | diagnoses | univariate | prevalence: 0.0% → 82.7% | 8.9016 | < 0.001 | – |
| 4 | Cough (finding) (`dx_49727002`) | diagnoses | univariate | prevalence: 0.0% → 63.6% | 6.2182 | < 0.001 | – |
| 5 | New diagnoses (`n_new_conditions`) | diagnoses | univariate | mean: 0.2837 → 6.2749 | 4.6907 | < 0.001 | – |
| 6 | Loss of taste (finding) (`dx_36955009`) | diagnoses | univariate | prevalence: 0.0% → 47.9% | 4.3745 | < 0.001 | – |
| 7 | Fatigue (finding) (`dx_84229001`) | diagnoses | univariate | prevalence: 0.0% → 36.0% | 3.1098 | < 0.001 | – |
| 8 | Sputum finding (finding) (`dx_248595008`) | diagnoses | univariate | prevalence: 0.0% → 30.3% | 2.5373 | < 0.001 | – |
| 9 | Active conditions (`n_active_conditions`) | diagnoses | univariate | mean: 3.662 → 9.5684 | 2.3064 | < 0.001 | – |
| 10 | Longest stay (h) (`max_stay_hours`) | length_of_stay | univariate | mean: 4.919 → 60.7637 | 2.0183 | < 0.001 | – |

1. **COVID-19**: The prevalence of COVID-19 diagnoses increased from 0.0% in the reference batch to 90.3% in the current batch.
2. **Suspected COVID-19**: The prevalence of suspected COVID-19 diagnoses increased from 0.0% in the reference batch to 86.7% in the current batch.
3. **Fever (finding)**: The prevalence of fever diagnoses increased from 0.0% in the reference batch to 82.7% in the current batch.
4. **Cough (finding)**: The prevalence of cough diagnoses increased from 0.0% in the reference batch to 63.7% in the current batch.
5. **New diagnoses**: The mean number of new conditions increased from 0.3 in the reference batch to 6.3 in the current batch.
6. **Loss of taste (finding)**: The prevalence of loss of taste diagnoses increased from 0.0% in the reference batch to 47.9% in the current batch.
7. **Fatigue (finding)**: The prevalence of fatigue diagnoses increased from 0.0% in the reference batch to 36.0% in the current batch.
8. **Sputum finding (finding)**: The prevalence of sputum finding diagnoses increased from 0.0% in the reference batch to 30.3% in the current batch.
9. **Active conditions**: The mean number of active conditions increased from 3.7 in the reference batch to 9.6 in the current batch.
10. **Longest stay (h)**: The mean longest stay increased from 4.9 hours in the reference batch to 60.8 hours in the current batch.

## Subgroups

- Drift is consistent across all age bands (0-17, 18-44, 45-64, 65+).
- Drift is consistent across both gender groups (F, M).

## Review

- Status: approved_by_reviewer
- Review rounds: 1
- Remaining issues: none

## Human decision

- Decision: **approved**
- Comment: –
- Reviewer: robertochiper
- Time: 2026-12-02T22:24:56+00:00
- Status before the decision: approved_by_reviewer

## Provenance

- Tool calls: 8
- LLM calls: 5
- Tokens: 29422 in, 2856 out
- Duration: 46.7 s
- Every event of the run is in `log.jsonl`.

Evidence only: drift in the input data does not show that any model became less accurate.
