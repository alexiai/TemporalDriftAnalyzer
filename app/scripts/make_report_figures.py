"""Copy the figures used by the technical report into documentation/figures.

Usage:
    python scripts/make_report_figures.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

RES = Path("results")
DOC = Path("../documentation/figures")
COPIES = {
    "eda/monthly_encounters.png": "eda_monthly_encounters.png",
    "eda/window_distributions.png": "eda_window_distributions.png",
    "eda/code_prevalence.png": "eda_code_prevalence.png",
    "eda/correlations_W1.png": "eda_correlations.png",
    "first_results/pandemic/top_drivers.png": "results_pandemic_top_drivers.png",
    "first_results/pandemic/top_distributions.png": "results_pandemic_distributions.png",
}


def main() -> None:
    DOC.mkdir(parents=True, exist_ok=True)
    for src, dst in COPIES.items():
        shutil.copy(RES / src, DOC / dst)


if __name__ == "__main__":
    main()
