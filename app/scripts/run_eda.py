"""Exploratory data analysis of the Synthea exports and the patient-window profiles.

Usage:
    python scripts/run_eda.py --raw data/raw
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_analyzer.plots import SERIES, TEXT_2, style  # noqa: E402
from drift_analyzer.schema import infer_schema  # noqa: E402

OUT = Path("results/eda")
PROC = Path("data/processed")
WIN = ["W1_2019_summer", "W2_2019_autumn", "W3_2020_spring"]
WIN_LABEL = {"W1_2019_summer": "W1 Jun-Aug 2019", "W2_2019_autumn": "W2 Sep-Nov 2019", "W3_2020_spring": "W3 Mar-May 2020"}
WIN_COLOR = dict(zip(WIN, SERIES[:3]))


def monthly_encounters(raw: Path) -> None:
    enc = pd.read_csv(raw / "10k_synthea_covid19_csv" / "encounters.csv", usecols=["START", "ENCOUNTERCLASS"])
    enc["START"] = pd.to_datetime(enc.START, utc=True).dt.tz_localize(None)
    enc = enc[(enc.START >= "2019-06-01") & (enc.START < "2020-05-28")]
    m = enc.groupby([enc.START.dt.to_period("M"), "ENCOUNTERCLASS"]).size().unstack(fill_value=0)
    m.to_csv(OUT / "monthly_encounters_by_class.csv")
    order = ["wellness", "ambulatory", "outpatient", "emergency", "urgentcare", "inpatient"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(m))
    for i, c in enumerate(order):
        ax.plot(x, m[c], color=SERIES[i], lw=2, marker="o", ms=3.5, label=c)
    ax.set_xticks(x)
    ax.set_xticklabels([p.strftime("%b\n%y") for p in m.index], fontsize=7.5)
    ax.set_ylabel("Encounters per month")
    for lo, hi, w in ((0, 2.9, "W1"), (3, 5.9, "W2"), (8.9, 11.9, "W3")):
        ax.axvspan(lo, hi, color="#f0efec", zorder=0)
        ax.text((lo + hi) / 2, ax.get_ylim()[1] * 0.93, w, ha="center", color=TEXT_2, fontsize=8)
    ax.legend(ncol=3, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, 0.88))
    ax.set_title("Synthea COVID-19 10k: encounters by class and month", loc="left")
    fig.savefig(OUT / "monthly_encounters.png")
    plt.close(fig)


def window_summary(w: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for k, d in w.items():
        rows.append({
            "window": WIN_LABEL[k], "patients": len(d), "age_mean": d.age_years.mean(),
            "female_pct": 100 * (d.gender == "F").mean(), "encounters_mean": d.n_encounters.mean(),
            "with_inpatient_pct": 100 * (d.n_inpatient > 0).mean(), "with_emergency_pct": 100 * (d.n_emergency > 0).mean(),
            "inpatient_days_mean": d.inpatient_days.mean(), "claim_cost_median": d.total_claim_cost.median(),
            "active_conditions_mean": d.n_active_conditions.mean(), "active_meds_mean": d.n_active_medications.mean(),
            "medicare_pct": 100 * (d.insurance == "Medicare").mean(), "no_insurance_pct": 100 * (d.insurance == "No insurance").mean(),
            "missing_cells_pct": 100 * d.isna().to_numpy().mean(),
        })
    return pd.DataFrame(rows)


def distributions(w: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 2.8))
    for k, d in w.items():
        a = np.sort(d.age_years.to_numpy())
        axes[0].step(a, np.arange(1, len(a) + 1) / len(a), color=WIN_COLOR[k], lw=2, label=WIN_LABEL[k], where="post")
        e = d.n_encounters.clip(upper=10).value_counts(normalize=True).sort_index()
        axes[1].plot(e.index, e.values * 100, color=WIN_COLOR[k], lw=2, marker="o", ms=4, label=WIN_LABEL[k])
        c = np.sort(np.log10(d.total_claim_cost.clip(lower=1)))
        axes[2].step(c, np.arange(1, len(c) + 1) / len(c), color=WIN_COLOR[k], lw=2, where="post", label=WIN_LABEL[k])
    axes[0].set(xlabel="Age at window start (years)", ylabel="Empirical CDF", title="Age")
    axes[1].set(xlabel="Encounters in window (10 = 10+)", ylabel="Patients (%)", title="Encounters")
    axes[2].set(xlabel="log10 total claim cost", ylabel="Empirical CDF", title="Claim cost")
    ins = pd.DataFrame({WIN_LABEL[k]: d.insurance.value_counts(normalize=True) * 100 for k, d in w.items()}).fillna(0)
    ins = ins.loc[["Private", "Medicare", "Medicaid", "No insurance", "Dual eligible"]]
    x = np.arange(len(ins))
    for i, k in enumerate(w):
        axes[3].bar(x + (i - 1) * 0.27, ins[WIN_LABEL[k]], width=0.25, color=WIN_COLOR[k], label=WIN_LABEL[k], edgecolor="white")
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(["Private", "Medicare", "Medicaid", "None", "Dual"], fontsize=7.5, rotation=30)
    axes[3].set(ylabel="Patients (%)", title="Insurance (last encounter)")
    axes[3].grid(axis="x", visible=False)
    for a in axes:
        a.title.set_position((0, 1))
        a.title.set_horizontalalignment("left")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "window_distributions.png")
    plt.close(fig)


def code_prevalence(w: dict[str, pd.DataFrame], vocab: dict) -> pd.DataFrame:
    desc = {f"dx_{k}": v for k, v in vocab["conditions"].items()}
    desc.update({f"rx_{k}": v for k, v in vocab["medications"].items()})
    cols = [c for c in w[WIN[0]].columns if c.startswith(("dx_", "rx_"))]
    prev = pd.DataFrame({WIN_LABEL[k]: d[cols].mean() * 100 for k, d in w.items()})
    prev["description"] = [desc[c] for c in prev.index]
    prev = prev.sort_values(WIN_LABEL[WIN[0]], ascending=False)
    top = pd.concat([prev.head(8), prev.sort_values(WIN_LABEL[WIN[2]], ascending=False).head(8)]).drop_duplicates("description")
    top = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * len(top) + 0.9))
    y = np.arange(len(top))
    for i, k in enumerate(w):
        ax.barh(y + (i - 1) * 0.27, top[WIN_LABEL[k]], height=0.25, color=WIN_COLOR[k], label=WIN_LABEL[k], edgecolor="white")
    ax.set_yticks(y)
    lab = top.description.str.replace(r" \((finding|disorder)\)", "", regex=True)
    ax.set_yticklabels([s if len(s) < 40 else s[:38] + "…" for s in lab], fontsize=8)
    ax.set_xlabel("Patients with the code active in the window (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.set_title("Most prevalent codes before vs during the pandemic", loc="left")
    fig.savefig(OUT / "code_prevalence.png")
    plt.close(fig)
    return prev


def correlations(d: pd.DataFrame) -> None:
    schema = infer_schema(d)
    num = [s.name for s in schema if s.kind == "numeric"]
    c = d[num].corr(method="spearman")
    c.to_csv(OUT / "spearman_W1.csv")
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    # diverging blue <-> red with a neutral gray midpoint
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#184f95", "#6da7ec", "#f0efec", "#ec8b8a", "#b02a29"])
    im = ax.imshow(c.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(num)))
    ax.set_yticks(range(len(num)))
    ax.set_xticklabels(num, rotation=90, fontsize=7)
    ax.set_yticklabels(num, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman correlation")
    ax.set_title("Dependencies between numeric features (W1)", loc="left")
    fig.savefig(OUT / "correlations_W1.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    monthly_encounters(Path(args.raw))
    w = {k: pd.read_csv(PROC / "synthea_covid10k" / f"{k}.csv", index_col=0) for k in WIN}
    window_summary(w).round(2).to_csv(OUT / "window_summary.csv", index=False)
    distributions(w)
    vocab = json.loads((PROC / "synthea_covid10k" / "vocabulary.json").read_text())
    code_prevalence(w, vocab).round(2).to_csv(OUT / "code_prevalence.csv")
    w1 = w["W1_2019_summer"]
    correlations(w1)
    schema = infer_schema(w1)
    pd.DataFrame([{"feature": s.name, "kind": s.kind, "domain": s.domain,
                   "missing_pct": 100 * w1[s.name].isna().mean(), "n_unique": w1[s.name].nunique()}
                  for s in schema]).to_csv(OUT / "feature_catalogue.csv", index=False)
    print(pd.read_csv(OUT / "window_summary.csv").T.to_string())


if __name__ == "__main__":
    main()
