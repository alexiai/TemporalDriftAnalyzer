"""First results: drift between time windows of the Synthea COVID-19 10k export.

W1 (summer 2019) vs W2 (autumn 2019) = control comparison (no change expected);
W2 (autumn 2019) vs W3 (spring 2020) = pandemic onset.

Usage:
    python scripts/run_natural.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_analyzer.analyzer import analyze  # noqa: E402
from drift_analyzer.plots import compare_feature, short_label, top_drivers_chart  # noqa: E402
from drift_analyzer.schema import infer_schema  # noqa: E402
from drift_analyzer.synthea import disjoint_patients  # noqa: E402

warnings.filterwarnings("ignore")
PROC = Path("data/processed/synthea_covid10k")
OUT = Path("results/first_results")

NICE = {
    "age_years": "Age (years)", "n_encounters": "Encounters", "n_ambulatory": "Ambulatory visits",
    "n_wellness": "Wellness visits", "n_outpatient": "Outpatient visits", "n_emergency": "Emergency visits",
    "n_urgentcare": "Urgent-care visits", "n_inpatient": "Inpatient admissions", "n_procedures": "Procedures",
    "n_immunizations": "Immunizations", "inpatient_days": "Inpatient days", "max_stay_hours": "Longest stay (h)",
    "mean_visit_minutes": "Mean visit duration (min)", "total_claim_cost": "Total claim cost",
    "payer_coverage_ratio": "Payer coverage ratio", "insurance": "Insurance type",
    "n_active_conditions": "Active conditions", "n_new_conditions": "New diagnoses",
    "n_active_medications": "Active medications", "n_new_medications": "New prescriptions",
    "gender": "Gender", "race": "Race", "ethnicity": "Ethnicity",
}


def descriptions() -> dict[str, str]:
    v = json.loads((PROC / "vocabulary.json").read_text())
    d = {f"dx_{k}": val for k, val in v["conditions"].items()}
    d.update({f"rx_{k}": val for k, val in v["medications"].items()})
    d.update(NICE)
    return d


def main() -> None:
    desc = descriptions()
    w = {k: pd.read_csv(PROC / f"{k}.csv", index_col=0) for k in ("W1_2019_summer", "W2_2019_autumn", "W3_2020_spring")}
    rows = []
    for a, b, label in (("W1_2019_summer", "W2_2019_autumn", "control"),
                        ("W2_2019_autumn", "W3_2020_spring", "pandemic")):
        ref, cur = disjoint_patients(w[a], w[b], seed=7)
        rep = analyze(ref, cur, infer_schema(ref), seed=7, descriptions=desc)
        out = OUT / label
        out.mkdir(parents=True, exist_ok=True)
        rep.features.to_csv(out / "features.csv", index=False)
        rep.tests.to_csv(out / "tests.csv", index=False)
        rep.classifiers["hgb"].importance.to_csv(out / "hgb_permutation_importance.csv", index=False)
        ref_name, cur_name = a.split("_", 1)[1].replace("_", " "), b.split("_", 1)[1].replace("_", " ")

        ax = top_drivers_chart(rep.features, desc, k=12, title=f"Top drift drivers: {cur_name} vs {ref_name}")
        ax.figure.savefig(out / "top_drivers.png")
        plt.close(ax.figure)
        top = rep.top_drivers(4)
        fig, axes = plt.subplots(1, 4, figsize=(12.4, 2.6))
        for axi, (_, r) in zip(np.atleast_1d(axes), top.iterrows()):
            compare_feature(ref[r.feature], cur[r.feature], r.kind, short_label(r.feature, desc, 30), axi, ref_name, cur_name)
        fig.tight_layout()
        fig.savefig(out / "top_distributions.png")
        plt.close(fig)
        explanations = [rep.explain(f) for f in rep.top_drivers(10).feature]
        (out / "top_drivers.txt").write_text("\n".join(explanations) + "\n", encoding="utf-8")

        rows.append({
            "comparison": label, "reference": a, "current": b, "n_ref": len(ref), "n_cur": len(cur),
            "n_features": len(rep.features), "n_drifted_holm": int(rep.features.drift_holm.sum()),
            "n_drifted_bh": int(rep.features.drift_bh.sum()), "n_psi_major": int((rep.features.psi > 0.25).sum()),
            "max_psi": float(rep.features.psi.max()),
            **{f"auc_{m}": r.auc for m, r in rep.classifiers.items()},
            **{f"p_{m}": r.p_value for m, r in rep.classifiers.items()},
            "seconds_total": rep.timings["total"],
            "top5": " | ".join(rep.top_drivers(5).feature.map(lambda f: desc.get(f, f))),
        })
        print(label, rows[-1]["n_drifted_holm"], "drifted;", {m: round(r.auc, 3) for m, r in rep.classifiers.items()},
              f"{rep.timings['total']:.1f}s", flush=True)
        for e in explanations[:8]:
            print("   ", e)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main()
