# Temporal Drift Analyzer

Temporal Drift Analyzer compares two cohorts of electronic-health-record profiles and explains whether their distributions changed, which features contributed to the change, and how confident the evidence is.

The project combines deterministic statistical analysis, classifier two-sample tests, interactive visualizations, and a Gemini-assisted report workflow with human review.

> Research prototype. The system detects changes in input data. It does not prove that a predictive model lost accuracy and it does not provide medical advice.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](app/requirements.txt)
[![Tests](https://img.shields.io/badge/tests-67%20passed-16A34A)](app/tests)
[![Data](https://img.shields.io/badge/data-Synthea%20%2B%20MIMIC--IV-7C3AED)](app/data)
[![License](https://img.shields.io/badge/license-academic%20research-0F172A)](app/static/LICENSE)

## Why this project matters

Healthcare data pipelines change over time: coding practices, patient mix, care pathways, and recording systems can all move. A model trained on yesterday's cohort may therefore receive a different input distribution tomorrow. Temporal Drift Analyzer is an end-to-end research prototype for detecting, explaining, validating, and reviewing that change before it is treated as a modelling or operational issue.

The project is designed to be useful to both an ML engineer and a data scientist: the statistical layer is deterministic and reproducible, while the agent layer turns structured evidence into a readable report without replacing the underlying tests.

## Highlights

- 63 Synthea features across six clinical domains.
- Synthetic temporal comparisons between 2019 windows and the pandemic-onset window.
- Deidentified MIMIC-IV Demo comparison with 100 patient profiles.
- KS, chi-square/Fisher and missingness tests.
- Holm and Benjamini–Hochberg correction, PSI and SMD effect sizes.
- Logistic regression, decision tree, and gradient-boosting C2ST models.
- Controlled validation with injected shifts and known ground truth.
- Interactive Overview, Features, Validation, Report, and CSV upload workflows.
- Gemini analysis agent, deterministic validator, and Gemini reviewer.
- Human review with Approve, Reject & re-analyze, and Reject & close.
- Five revision routes: significance, feature, dependency, subgroup, and interpretation.
- Evidence export as CSV, JSON, Markdown, and approved PDF.

## Demo

The accelerated walkthrough shows the complete application journey: cohort selection, drift analysis, feature inspection, validation, Gemini report generation, structured human review, targeted re-analysis, and final approval.

[Watch the accelerated application demo](demo/temporal-drift-analyzer-demo.mp4)

The demo uses bundled deidentified demonstration data and contains no API key or patient identifier.

## Results at a glance

| Experiment | Main result |
|---|---|
| Seasonal control, W1 → W2 | 0/63 Holm signals, HGB AUC ≈ 0.504 |
| Pandemic onset, W2 → W3 | 45/63 Holm signals, HGB AUC ≈ 0.971 |
| MIMIC-IV Demo | 1/9 signal at α=0.05, 0/9 at α=0.0125 |
| Controlled E1 evaluation | Feature localisation precision 0.973, pooled recall 0.579 |
| MIMIC age subgroup check | Insufficient data in every subgroup |

The MIMIC result is a sensitivity analysis. Admission type has Holm-adjusted p≈0.0154, so it passes α=0.05 and does not pass the stricter Bonferroni threshold α=0.0125. The observations do not change between versions.

## Screenshots

### Overview

![Interactive overview with verdict, feature coverage, domain chart and drift drivers](documentation/figures/s7_overview.png)

### Feature evidence

![Feature detail with distributions, adjusted p-values, PSI and AUC drop](documentation/figures/s7_feature.png)

### Controlled validation

![Validation run with injected features, precision and recall](documentation/figures/s7_validation.png)

### Human review and targeted revision

![Human review form with the five revision routes](documentation/figures/s7_review.png)

![Version history after a targeted revision](documentation/figures/s7_history.png)

## How the report workflow works

1. The Python analyzer computes the cohort comparison.
2. The analysis agent investigates the evidence through restricted tools.
3. The deterministic validator checks values, rules, and feature claims.
4. The reviewer agent checks consistency, direction, scope, and unsupported causal claims.
5. A named human chooses the final action.

The reviewer can approve the report, close it as rejected, or request one targeted re-analysis. The revision router validates the request and runs exactly one of these operations.

| Revision route | Operation | Changes α? |
|---|---|---|
| Verify significance | Recompute the four detector decisions | Yes |
| Inspect a feature | Compare distributions, missingness, and tests | No |
| Test a dependency | Refit gradient boosting without one feature | No |
| Compare subgroups | Run Holm tests inside eligible groups | No |
| Revise interpretation | Regenerate wording from existing evidence | No |

The report keeps the original findings, revision request, executed tools, evidence coverage, reviewer result, and final human decision.

## Quick start on Windows

Requirements are Python 3.10–3.12 and internet access for dependency installation.

1. Copy `app/.env.example` to `app/.env`.
2. Add your own `GOOGLE_API_KEY` to `app/.env`.
3. Double-click `Start.cmd`.
4. Open [http://127.0.0.1:8051](http://127.0.0.1:8051).

Never commit or distribute `app/.env`.

## Manual setup

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r app\requirements.txt
python app\dashboard.py
```

macOS or Linux:

```bash
source .venv/bin/activate
pip install -r app/requirements.txt
python app/dashboard.py
```

The built-in Overview and Features analyses are deterministic. Report generation requires a valid Gemini key, network access, and available provider quota.

## Data sources

### Synthea

The primary experiments use the public Synthea COVID-19 10k export. Patient profiles are built from three 90-day windows: W1 June–August 2019, W2 September–November 2019, and W3 March–May 2020. The derived profiles contain demographics, utilisation, length of stay, costs, diagnoses, and medications.

### MIMIC-IV Demo

The application includes 100 deidentified profiles derived from the MIMIC-IV Clinical Database Demo v2.2. The two comparison groups are anchor-year groups 2011–2013 and 2014–2016, with 43 and 57 patients. See [the data notice](app/data/processed/mimic/README.md) for attribution and ODbL terms.

### Custom CSV files

Upload two UTF-8 CSV files with a unique `patient_id` column and matching feature schemas. At least 30 patients must remain in each cohort after shared IDs are separated. Use only authorised deidentified data.

## Reproducible analysis

From `app/`:

```bash
python -m pytest -q tests
python scripts/final_evaluation.py
```

The first command runs the automated test suite. The second reproduces the local H1–H6 revision-router measurements and writes `results/final_evaluation.json`.

The optional live Gemini test consumes API quota:

```bash
python scripts/revision_trace.py
```

## Project structure

```text
app/                        Application, analyzer, data, scripts, and tests
documentation/              Technical report, LaTeX source, bibliography, and figures
demo/                       Accelerated end-to-end application walkthrough
Start.cmd                   Windows launcher
```

## Privacy and limitations

- The prototype has no authentication or shared review database.
- Web review state is temporary and expires after inactivity.
- Gemini receives aggregate statistics and tool results. Uploaded data require explicit authorisation.
- Model wording can vary between runs and does not replace statistical checks.
- The MIMIC Demo case is too small for clinical conclusions.
- Input drift alone does not establish predictive-performance degradation.

## Technical report

The full report, LaTeX sources, bibliography, screenshots, SWOT analysis, MIMIC-IV case study, sustainability measurements, and Human Review evaluation protocol are in [`documentation/`](documentation/).

The repository is intentionally documented in English so that the implementation, evidence, and reproduction path are accessible to technical reviewers.

## License and attribution

The project is provided for academic research. Third-party notices are retained in their respective directories. The derived MIMIC-IV Demo profiles retain the attribution and Open Database License notice supplied with the data.
