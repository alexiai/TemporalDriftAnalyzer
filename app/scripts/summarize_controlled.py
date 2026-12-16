"""Turn results/controlled/runs.csv into summary tables and figures.

Usage:
    python scripts/summarize_controlled.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_analyzer.inject import LEVELS  # noqa: E402
from drift_analyzer.plots import SERIES, TEXT_2, style  # noqa: E402

RUNS = Path("results/controlled/runs.csv")
OUT = Path("results/controlled")
METHODS = {"univariate_holm": "Univariate + Holm", "c2st_logreg": "C2ST logistic reg.",
           "c2st_tree": "C2ST decision tree", "c2st_hgb": "C2ST gradient boosting"}
METHOD_COLOR = dict(zip(METHODS, SERIES[:4]))
FEATURE_METHODS = {"univariate_holm": "Univariate + Holm", "univariate_bh": "Univariate + BH",
                   "psi_0.1": "PSI > 0.1 rule", "c2st_hgb_importance": "C2ST-GB permutation importance"}
RANKERS = {"p_value": "p-value", "psi": "PSI", "c2st_importance": "C2ST-GB importance"}
SHIFT_TITLE = {"prevalence": "Code prevalence", "count_increase": "Utilisation counts", "scale": "LOS / cost scale",
               "category_mix": "Demographic / payer mix", "missingness": "Missing values",
               "dependency": "Dependency (age shuffled)"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return centre - half, centre + half


def rate(s: pd.Series) -> str:
    k, n = int(s.sum()), len(s)
    lo, hi = wilson(k, n)
    return f"{k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def main() -> None:
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    runs = pd.read_csv(args.runs)
    main_runs = runs[runs.n == 1000]

    # ---------------------------------------------------------------- false alarms
    null = main_runs[main_runs["shift"] == "none"]
    fa = pd.DataFrame([{"method": METHODS[m], "false_alarm_rate [95% CI]": rate(null[f"alarm_{m}"])} for m in METHODS])
    fa_feat = pd.DataFrame([{"method": FEATURE_METHODS[m],
                             "runs_with_any_flag": f"{(null[f'flagged_{m}'] > 0).mean():.3f}",
                             "mean_flagged_features": f"{null[f'flagged_{m}'].mean():.2f}"} for m in FEATURE_METHODS])
    fa.to_csv(OUT / "table_false_alarms.csv", index=False)
    fa_feat.to_csv(OUT / "table_false_flags_features.csv", index=False)

    # ---------------------------------------------------------------- detection power
    shifted = main_runs[~main_runs["shift"].isin(["none"])]
    rows = []
    for (shift, level), g in shifted.groupby(["shift", "level"]):
        for m in METHODS:
            k, n = int(g[f"alarm_{m}"].sum()), len(g)
            lo, hi = wilson(k, n)
            rows.append({"shift": shift, "level": level, "method": m, "rate": k / n, "lo": lo, "hi": hi, "n_runs": n})
    power = pd.DataFrame(rows)
    power.to_csv(OUT / "detection_power.csv", index=False)
    wide = power.assign(cell=lambda d: d.rate.map(lambda r: f"{r:.2f}")).pivot_table(
        index=["shift", "level"], columns="method", values="cell", aggfunc="first")[list(METHODS)]
    wide.to_csv(OUT / "table_detection_power.csv")

    shifts = list(LEVELS)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharey=True)
    for ax, shift in zip(axes.ravel(), shifts):
        p = power[power["shift"] == shift]
        for m in METHODS:
            q = p[p.method == m].sort_values("level")
            ax.plot(q.level, q.rate, color=METHOD_COLOR[m], lw=2, marker="o", ms=5, label=METHODS[m])
        ax.set_xticks([1, 2, 3, 4])
        mags = LEVELS[shift]
        fmt = (lambda v: f"{v:.0%}")
        ax.set_xticklabels([f"L{i}\n{fmt(v)}" for i, v in enumerate(mags, 1)], fontsize=7.5)
        ax.set_title(SHIFT_TITLE[shift], loc="left")
        ax.set_ylim(-0.03, 1.03)
        ax.axhline(0.05, color=TEXT_2, lw=0.8, ls=(0, (3, 3)))
    for ax in axes[:, 0]:
        ax.set_ylabel("Detection rate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "detection_power.png")
    plt.close(fig)

    # ---------------------------------------------------------------- feature-level precision / recall
    loc = main_runs[~main_runs["shift"].isin(["none", "dependency"])]
    pr_rows = []
    for m in FEATURE_METHODS:
        for level, g in loc.groupby("level"):
            tp, fl, tr = g[f"tp_{m}"].sum(), g[f"flagged_{m}"].sum(), g.n_truth.sum()
            prec = tp / fl if fl else np.nan
            rec = tp / tr
            pr_rows.append({"method": FEATURE_METHODS[m], "level": level, "precision": prec, "recall": rec,
                            "f1": 2 * prec * rec / (prec + rec) if prec and rec else 0.0})
        tp, fl, tr = loc[f"tp_{m}"].sum(), loc[f"flagged_{m}"].sum(), loc.n_truth.sum()
        prec, rec = tp / fl, tp / tr
        pr_rows.append({"method": FEATURE_METHODS[m], "level": "all", "precision": prec, "recall": rec,
                        "f1": 2 * prec * rec / (prec + rec)})
    pr = pd.DataFrame(pr_rows)
    pr.round(3).to_csv(OUT / "table_feature_precision_recall.csv", index=False)
    rec_by_shift = pd.DataFrame({FEATURE_METHODS[m]: loc.groupby("shift").apply(
        lambda g: g[f"tp_{m}"].sum() / g.n_truth.sum(), include_groups=False) for m in FEATURE_METHODS})
    rec_by_shift.round(3).to_csv(OUT / "table_feature_recall_by_shift.csv")

    # ---------------------------------------------------------------- ranking of drift drivers
    rk = []
    for shift, g in main_runs[main_runs["shift"] != "none"].groupby("shift"):
        row = {"shift": shift}
        for r in RANKERS:
            row[f"R@k {RANKERS[r]}"] = g[f"recall_at_k_{r}"].mean()
            row[f"R@5 {RANKERS[r]}"] = g[f"recall_at_5_{r}"].mean()
        rk.append(row)
    rank = pd.DataFrame(rk)
    rank.round(3).to_csv(OUT / "table_ranking.csv", index=False)

    # ---------------------------------------------------------------- sample size
    ss_rows = []
    mixed2 = runs[(runs["shift"] == "mixed") & (runs.level == 2)]
    nulls = runs[runs["shift"] == "none"]
    for n in sorted(runs.n.unique()):
        g, z = mixed2[mixed2.n == n], nulls[nulls.n == n]
        for m in METHODS:
            ss_rows.append({"n": n, "method": m, "power": g[f"alarm_{m}"].mean(), "false_alarm": z[f"alarm_{m}"].mean(),
                            "n_runs": len(g), "n_null": len(z)})
    ss = pd.DataFrame(ss_rows)
    ss.round(3).to_csv(OUT / "table_sample_size.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for m in METHODS:
        q = ss[ss.method == m]
        ax.plot(q.n, q.power, color=METHOD_COLOR[m], lw=2, marker="o", ms=5, label=METHODS[m])
    ax.set_xscale("log")
    ax.set_xticks(sorted(runs.n.unique()))
    ax.set_xticklabels([str(n) for n in sorted(runs.n.unique())])
    ax.set_xlabel("Records per batch")
    ax.set_ylabel("Detection rate")
    ax.set_title("Mixed shift, level 2: effect of batch size", loc="left")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(OUT / "sample_size.png")
    plt.close(fig)

    # ---------------------------------------------------------------- runtime
    rt = pd.DataFrame([{"component": c, "mean_seconds": main_runs[f"sec_{c}"].mean(),
                        "p95_seconds": main_runs[f"sec_{c}"].quantile(0.95)}
                       for c in ("univariate", "c2st_logreg", "c2st_tree", "c2st_hgb")])
    rt.round(3).to_csv(OUT / "table_runtime.csv", index=False)

    # paired comparison: univariate vs C2ST-GB on the same shifted runs (exact McNemar)
    mc = []
    for shift, g in shifted.groupby("shift"):
        b = int((g.alarm_univariate_holm & ~g.alarm_c2st_hgb).sum())
        c = int((~g.alarm_univariate_holm & g.alarm_c2st_hgb).sum())
        p = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        mc.append({"shift": shift, "only_univariate": b, "only_c2st_hgb": c, "mcnemar_p": p})
    pd.DataFrame(mc).round(4).to_csv(OUT / "table_mcnemar.csv", index=False)

    for name in ("table_false_alarms", "table_false_flags_features", "table_detection_power",
                 "table_feature_precision_recall", "table_feature_recall_by_shift", "table_ranking",
                 "table_sample_size", "table_runtime", "table_mcnemar"):
        print(f"\n== {name}")
        print(pd.read_csv(OUT / f"{name}.csv").to_string())


if __name__ == "__main__":
    main()
