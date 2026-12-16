"""Shared matplotlib styling and the charts used in the drift report."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# validated categorical order (blue, orange, aqua, yellow, magenta, green, violet, red)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
REF_COLOR, CUR_COLOR = SERIES[0], SERIES[1]
TEXT, TEXT_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DOMAIN_COLORS = {
    "demographics": SERIES[0], "utilization": SERIES[1], "length_of_stay": SERIES[2],
    "cost": SERIES[3], "diagnoses": SERIES[4], "medications": SERIES[5],
}
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "text.color": TEXT,
    })


def short_label(feature: str, descriptions: dict[str, str], width: int = 34) -> str:
    text = descriptions.get(feature, feature)
    text = text.replace(" (finding)", "").replace(" (disorder)", "").replace(" (situation)", "")
    return text if len(text) <= width else text[: width - 1] + "…"


def top_drivers_chart(features: pd.DataFrame, descriptions: dict[str, str], k: int = 12, ax=None, title=None):
    style()
    top = features.sort_values("rank").head(k).iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.2, 0.32 * k + 0.9))
    colors = [DOMAIN_COLORS.get(d, "#888") for d in top.domain]
    ax.barh(np.arange(len(top)), top.psi, color=colors, height=0.72, edgecolor="white", linewidth=1.0)
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels([short_label(f, descriptions) + ("" if s else "  (n.s.)")
                        for f, s in zip(top.feature, top.drift_holm)])
    ax.set_xlabel("Population stability index (PSI)")
    if top.psi.max() > 3:
        ax.set_xscale("log")
        ax.set_xlabel("Population stability index (PSI, log scale)")
    for x in (0.1, 0.25):
        ax.axvline(x, color=TEXT_2, lw=0.8, ls=(0, (3, 3)))
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for d, c in DOMAIN_COLORS.items() if d in set(top.domain)]
    labels = [d.replace("_", " ") for d in DOMAIN_COLORS if d in set(top.domain)]
    ax.legend(handles, labels, loc="lower right", fontsize=8)
    if title:
        ax.set_title(title, loc="left")
    return ax


def compare_feature(ref: pd.Series, cur: pd.Series, kind: str, label: str, ax, ref_name="reference",
                    cur_name="current"):
    """ECDF for numeric features, prevalence bars for codes, category shares otherwise."""
    style()
    if kind == "numeric":
        a, b = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
        both = np.r_[a, b]
        hi = np.quantile(both, 0.99) if len(both) else 1
        lo = both.min() if len(both) else 0
        if hi <= lo:
            hi = lo + 1
        for v, c, n in ((a, REF_COLOR, ref_name), (b, CUR_COLOR, cur_name)):
            xs = np.sort(np.clip(v, lo, hi))
            ax.step(xs, np.arange(1, len(xs) + 1) / max(len(xs), 1), where="post", color=c, lw=2, label=n)
        ax.set_ylabel("Empirical CDF")
        ax.set_ylim(0, 1.02)
    elif kind == "binary":
        vals = [100 * ref.dropna().astype(float).mean(), 100 * cur.dropna().astype(float).mean()]
        ax.bar([0, 1], vals, width=0.6, color=[REF_COLOR, CUR_COLOR], edgecolor="white")
        for x, v in zip([0, 1], vals):
            ax.text(x, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([ref_name, cur_name], fontsize=8)
        ax.set_ylabel("Patients with code (%)")
        ax.set_ylim(0, max(vals) * 1.18 + 1)
        ax.grid(axis="x", visible=False)
        ax.set_title(label, loc="left", fontsize=9)
        return
    else:
        r = ref.astype(object).where(ref.notna(), "missing").astype(str)
        c = cur.astype(object).where(cur.notna(), "missing").astype(str)
        cats = (pd.concat([r, c]).value_counts().index[:6]).tolist()
        rp = r.value_counts(normalize=True).reindex(cats, fill_value=0)
        cp = c.value_counts(normalize=True).reindex(cats, fill_value=0)
        x = np.arange(len(cats))
        ax.bar(x - 0.2, rp * 100, width=0.38, color=REF_COLOR, label=ref_name, edgecolor="white")
        ax.bar(x + 0.2, cp * 100, width=0.38, color=CUR_COLOR, label=cur_name, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels([k[:12] for k in cats], fontsize=7.5, rotation=20)
        ax.set_ylabel("Share of patients (%)")
        ax.grid(axis="x", visible=False)
    ax.set_title(label, loc="left", fontsize=9)
    ax.legend(fontsize=7.5)
