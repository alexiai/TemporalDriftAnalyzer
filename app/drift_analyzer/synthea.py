"""Load Synthea CSV exports and turn them into patient-window profiles.

A *patient-window profile* is one row per patient who had at least one
encounter inside a time window [start, end). Every column belongs to one of
the clinical domains named in the challenge (demographics, utilization,
length of stay, cost, diagnoses, medications), so drift can be reported per
domain as well as per feature.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ENCOUNTER_CLASSES = ["ambulatory", "wellness", "outpatient", "emergency", "urgentcare", "inpatient"]
PUBLIC_PAYERS = {
    "Medicare": "Medicare",
    "Medicaid": "Medicaid",
    "Dual Eligible": "Dual eligible",
    "NO_INSURANCE": "No insurance",
}


def _to_naive(series: pd.Series) -> pd.Series:
    """Parse ISO dates/timestamps and drop the timezone (Synthea writes UTC)."""
    out = pd.to_datetime(series, utc=True, format="ISO8601", errors="coerce")
    return out.dt.tz_localize(None)


def load_synthea(directory: str | Path) -> dict[str, pd.DataFrame]:
    """Read the Synthea tables needed for profiling (others are ignored)."""
    d = Path(directory)
    t: dict[str, pd.DataFrame] = {}
    pat = pd.read_csv(d / "patients.csv", usecols=["Id", "BIRTHDATE", "DEATHDATE", "RACE", "ETHNICITY", "GENDER"])
    pat["BIRTHDATE"] = _to_naive(pat.BIRTHDATE)
    pat["DEATHDATE"] = _to_naive(pat.DEATHDATE)
    t["patients"] = pat.set_index("Id")

    enc = pd.read_csv(
        d / "encounters.csv",
        usecols=["Id", "START", "STOP", "PATIENT", "PAYER", "ENCOUNTERCLASS", "TOTAL_CLAIM_COST", "PAYER_COVERAGE"],
    )
    enc["START"] = _to_naive(enc.START)
    enc["STOP"] = _to_naive(enc.STOP)
    t["encounters"] = enc

    for name in ("conditions", "medications"):
        df = pd.read_csv(d / f"{name}.csv", usecols=["START", "STOP", "PATIENT", "CODE", "DESCRIPTION"])
        df["START"] = _to_naive(df.START)
        df["STOP"] = _to_naive(df.STOP)
        df["CODE"] = df.CODE.astype(str)
        t[name] = df

    proc = pd.read_csv(d / "procedures.csv")
    date_col = "DATE" if "DATE" in proc.columns else "START"
    t["procedures"] = pd.DataFrame({"DATE": _to_naive(proc[date_col]), "PATIENT": proc.PATIENT})
    imm = pd.read_csv(d / "immunizations.csv", usecols=["DATE", "PATIENT"])
    imm["DATE"] = _to_naive(imm.DATE)
    t["immunizations"] = imm

    payers_file = d / "payers.csv"
    if payers_file.exists():
        payers = pd.read_csv(payers_file, usecols=["Id", "NAME"])
        t["payer_names"] = payers.set_index("Id").NAME
    else:
        t["payer_names"] = pd.Series(dtype=str)
    return t


def _active(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Rows whose [START, STOP] interval overlaps [start, end)."""
    return (df.START < end) & (df.STOP.isna() | (df.STOP >= start))


@dataclass
class CodeVocabulary:
    """Diagnosis and medication codes that become binary indicator features."""

    conditions: dict[str, str] = field(default_factory=dict)
    medications: dict[str, str] = field(default_factory=dict)

    def describe(self, feature: str) -> str:
        if feature.startswith("dx_"):
            return self.conditions.get(feature[3:], feature)
        if feature.startswith("rx_"):
            return self.medications.get(feature[3:], feature)
        return feature


def build_vocabulary(
    t: dict[str, pd.DataFrame],
    windows: list[tuple[str, str]],
    k_conditions: int = 25,
    k_medications: int = 15,
    min_prevalence: float = 0.01,
) -> CodeVocabulary:
    """Pick the most prevalent codes (patient-level prevalence) pooled over windows."""
    vocab = CodeVocabulary()
    for table, k, target in (("conditions", k_conditions, vocab.conditions), ("medications", k_medications, vocab.medications)):
        counts: dict[str, int] = {}
        n_total = 0
        desc = {}
        for start, end in windows:
            s, e = pd.Timestamp(start), pd.Timestamp(end)
            enc = t["encounters"]
            ids = enc.loc[(enc.START >= s) & (enc.START < e), "PATIENT"].unique()
            n_total += len(ids)
            df = t[table]
            act = df[_active(df, s, e) & df.PATIENT.isin(ids)]
            per_code = act.groupby("CODE").PATIENT.nunique()
            for code, n in per_code.items():
                counts[code] = counts.get(code, 0) + int(n)
            desc.update(act.drop_duplicates("CODE").set_index("CODE").DESCRIPTION.to_dict())
        prev = pd.Series(counts, dtype=float) / max(n_total, 1)
        prev = prev[prev >= min_prevalence].sort_values(ascending=False).head(k)
        for code in prev.index:
            target[code] = desc.get(code, code)
    return vocab


def _payer_category(payer_ids: pd.Series, names: pd.Series) -> pd.Series:
    name = payer_ids.map(names)
    return name.map(lambda n: PUBLIC_PAYERS.get(n, "Private") if isinstance(n, str) else np.nan)


def build_profiles(t: dict[str, pd.DataFrame], start: str, end: str, vocab: CodeVocabulary) -> pd.DataFrame:
    """One row per patient with >=1 encounter in [start, end)."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    enc = t["encounters"]
    w = enc[(enc.START >= s) & (enc.START < e)].copy()
    ids = pd.Index(np.sort(w.PATIENT.unique()), name="patient_id")
    prof = pd.DataFrame(index=ids)

    # --- demographics
    pat = t["patients"].reindex(ids)
    prof["age_years"] = ((s - pat.BIRTHDATE).dt.days / 365.25).round(2)
    prof["gender"] = pat.GENDER
    prof["race"] = pat.RACE
    prof["ethnicity"] = pat.ETHNICITY

    # --- utilization
    g = w.groupby("PATIENT")
    prof["n_encounters"] = g.size().reindex(ids).fillna(0).astype(int)
    cls = pd.crosstab(w.PATIENT, w.ENCOUNTERCLASS).reindex(index=ids, columns=ENCOUNTER_CLASSES).fillna(0)
    for c in ENCOUNTER_CLASSES:
        prof[f"n_{c}"] = cls[c].astype(int)
    for table, col in (("procedures", "n_procedures"), ("immunizations", "n_immunizations")):
        df = t[table]
        sub = df[(df.DATE >= s) & (df.DATE < e)]
        prof[col] = sub.groupby("PATIENT").size().reindex(ids).fillna(0).astype(int)

    # --- length of stay
    dur_h = (w.STOP - w.START).dt.total_seconds() / 3600.0
    inpatient = w.ENCOUNTERCLASS.eq("inpatient")
    prof["inpatient_days"] = (dur_h.where(inpatient, 0.0) / 24.0).groupby(w.PATIENT).sum().reindex(ids).fillna(0.0)
    prof["max_stay_hours"] = dur_h.groupby(w.PATIENT).max().reindex(ids)
    prof["mean_visit_minutes"] = (dur_h[~inpatient] * 60.0).groupby(w.PATIENT[~inpatient]).mean().reindex(ids)

    # --- cost and insurance
    total = g.TOTAL_CLAIM_COST.sum().reindex(ids)
    covered = g.PAYER_COVERAGE.sum().reindex(ids)
    prof["total_claim_cost"] = total
    prof["payer_coverage_ratio"] = (covered / total).where(total > 0).clip(0, 1)
    last_payer = w.sort_values("START").groupby("PATIENT").PAYER.last().reindex(ids)
    prof["insurance"] = _payer_category(last_payer, t["payer_names"])

    # --- diagnoses and medications
    for table, prefix, codes, n_active, n_new in (
        ("conditions", "dx_", vocab.conditions, "n_active_conditions", "n_new_conditions"),
        ("medications", "rx_", vocab.medications, "n_active_medications", "n_new_medications"),
    ):
        df = t[table]
        act = df[_active(df, s, e) & df.PATIENT.isin(ids)]
        prof[n_active] = act.groupby("PATIENT").CODE.nunique().reindex(ids).fillna(0).astype(int)
        new = act[act.START >= s]
        prof[n_new] = new.groupby("PATIENT").CODE.nunique().reindex(ids).fillna(0).astype(int)
        present = pd.crosstab(act.PATIENT, act.CODE).reindex(index=ids, columns=list(codes)).fillna(0) > 0
        for code in codes:
            prof[f"{prefix}{code}"] = present[code].astype(int)
    return prof


def disjoint_patients(a: pd.DataFrame, b: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Patients present in both windows are kept in only one of them (at random).

    This makes the two batches independent samples, which the two-sample
    tests assume.
    """
    rng = np.random.default_rng(seed)
    shared = a.index.intersection(b.index)
    to_a = rng.random(len(shared)) < 0.5
    drop_from_b = shared[to_a]
    drop_from_a = shared[~to_a]
    return a.drop(index=drop_from_a), b.drop(index=drop_from_b)
