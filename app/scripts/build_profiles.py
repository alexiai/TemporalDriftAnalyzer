"""Build patient-window profiles from the public Synthea COVID-19 10k CSV export.

Usage:
    python scripts/build_profiles.py --raw data/raw --out data/processed
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_analyzer.synthea import build_profiles, build_vocabulary, load_synthea  # noqa: E402

# Equal-length (90-day) windows inside the fully exported period of the COVID-19 data set.
COVID_WINDOWS = {
    "W1_2019_summer": ("2019-06-01", "2019-08-30"),
    "W2_2019_autumn": ("2019-08-30", "2019-11-28"),
    "W3_2020_spring": ("2020-02-28", "2020-05-28"),
}
DATASETS = {
    "synthea_covid10k": ("10k_synthea_covid19_csv", COVID_WINDOWS),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()
    for name, (sub, windows) in DATASETS.items():
        src = Path(args.raw) / sub
        if not src.exists():
            print(f"skip {name}: {src} not found")
            continue
        print(f"loading {name} ...", flush=True)
        t = load_synthea(src)
        vocab = build_vocabulary(t, list(windows.values()), k_conditions=25, k_medications=15)
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "vocabulary.json").write_text(json.dumps({"conditions": vocab.conditions,
                                                         "medications": vocab.medications}, indent=1))
        meta = {}
        for w, (s, e) in windows.items():
            prof = build_profiles(t, s, e, vocab)
            prof.to_csv(out / f"{w}.csv")
            meta[w] = {"start": s, "end": e, "n_patients": len(prof), "n_features": prof.shape[1]}
            print(f"  {w}: {len(prof)} patients x {prof.shape[1]} features", flush=True)
        # pool for the injected-shift experiments (E1): pre-pandemic window W1 with its own
        # vocabulary, so that every code feature is informative before any shift is injected
        w1 = windows["W1_2019_summer"]
        v1 = build_vocabulary(t, [w1], k_conditions=25, k_medications=15)
        pool = build_profiles(t, *w1, v1)
        pool.to_csv(out / "pool_W1_own_vocabulary.csv")
        (out / "pool_vocabulary.json").write_text(json.dumps({"conditions": v1.conditions,
                                                              "medications": v1.medications}, indent=1))
        meta["pool_W1_own_vocabulary"] = {"start": w1[0], "end": w1[1], "n_patients": len(pool), "n_features": pool.shape[1]}
        print(f"  E1 pool: {len(pool)} patients x {pool.shape[1]} features", flush=True)
        (out / "windows.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
