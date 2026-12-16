# MIMIC-IV Demo derived profiles

Contains information from [MIMIC-IV Clinical Database Demo v2.2](https://physionet.org/content/mimic-iv-demo/2.2/), Johnson, A., Bulgarelli, L., Pollard, T., Horng, S., Celi, L. A., & Mark, R. (2023), PhysioNet, https://doi.org/10.13026/dp1f-ex47.
PhysioNet: Goldberger et al. (2000), Circulation 101(23), e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215

The original and these derived databases are available under the [Open Data Commons Open Database License v1.0](https://opendatacommons.org/licenses/odbl/1-0/). Retain attribution and share adapted databases under ODbL. This notice covers the two CSV files, not the application code.

From app run python scripts/build_mimic.py PATH_TO_HOSP with patients, admissions, procedures_icd and prescriptions (.csv.gz) from the version above. We select each patient's first recorded admission, remove identifiers and dates, count coded procedure rows, prescription rows and distinct non-null drug names, use ED registration as a binary indicator and measure elapsed admission days. Missing linked rows count as zero recorded events. Insurance is a payer category, not a financial amount. Age is anchor age. The 2011 and 2014 files refer to anchor_year_group 2011–2013 and 2014–2016, not exact admission dates. The groups are small and distinct. Dates were shifted per person. Do not infer a hospital trend, treatment effects or a change in model quality. Do not try to identify patients.
