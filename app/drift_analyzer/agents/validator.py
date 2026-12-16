"""Deterministic validator of the analysis agent's findings (checks V1–V11) and the V0 baseline.

The expected verdict, drift type and drivers are computed from session.report with rules R5–R8, so the
same code defines what V0 reports and what the validator accepts from the LLM.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable

import pandas as pd
from pydantic import ValidationError

from .schemas import Claim, Driver, Findings, Issue
from .session import Session, p3, r4
from .tools import AUC_DROP_MIN, subgroup_drift

MAX_DRIVERS = 10
MAX_EXPLANATION_WORDS = 40
MAX_SUMMARY_WORDS = 120
CONSTANTS = [0.05, 0.001, 0.02, 0, 17, 18, 44, 45, 64, 65, *range(1, 11)]
NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?%?")
PROPORTIONS = ("prevalence", "share", "missing_rate")


# ---------------------------------------------------------------- expected results (R5–R8)
def expected_verdict(session: Session) -> str:
    """R5. C2ST p-values are rounded as in the summary the agent reads."""
    rep = session.report
    c2st_sig = any(r.p_value < session.alpha for r in rep.classifiers.values())
    return "drift" if bool(rep.features.drift_holm.any()) or c2st_sig else "no_drift"


def expected_drift_type(session: Session) -> str:
    """R6."""
    if expected_verdict(session) == "no_drift":
        return "none"
    return "marginal" if bool(session.report.features.drift_holm.any()) else "dependency"


def cache_drivers(session: Session) -> list[str]:
    """R8: features tested with c2st_without_feature with auc_drop >= 0.02, by auc_drop descending."""
    hits = [(f, r["auc_drop"]) for f, r in session.c2st_cache.items() if r["auc_drop"] >= AUC_DROP_MIN]
    return [f for f, _ in sorted(hits, key=lambda t: -t[1])]


def expected_drivers(session: Session) -> list[str]:
    """R7 / R8: the driver list the findings must contain, in order."""
    t = expected_drift_type(session)
    if t == "marginal":
        f = session.report.features.sort_values("rank")
        return f.feature[f.drift_holm].head(MAX_DRIVERS).tolist()
    if t == "dependency":
        return cache_drivers(session)[:MAX_DRIVERS]
    return []


def expected_evidence(session: Session, feature: str) -> str:
    """R7: 'both' if c2st_without_feature gave auc_drop >= 0.02 for the feature, else 'univariate'."""
    hit = session.c2st_cache.get(feature)
    return "both" if hit is not None and hit["auc_drop"] >= AUC_DROP_MIN else "univariate"


def _row(session: Session, feature: str) -> pd.Series:
    return session.features.loc[feature]


def claim_options(session: Session, feature: str) -> dict[str, tuple[str | None, float, float]]:
    """statistic -> (category, ref, cur) that a claim on this feature may use: the summary statistic
    (mean, prevalence, or share with its category), plus missing_rate when missingness drifted."""
    r = _row(session, feature)
    kind = str(r.summary_kind)
    if kind.startswith("share of '"):
        opts = {"share": (kind[len("share of '"):-1], r.ref_summary, r.cur_summary)}
    else:
        opts = {kind: (None, r.ref_summary, r.cur_summary)}
    if bool(r.missingness_drift):
        opts["missing_rate"] = (None, r.missing_ref, r.missing_cur)
    return opts


def default_statistic(session: Session, feature: str) -> str:
    """missing_rate when the missingness test is the stronger signal, else the feature's summary statistic."""
    opts = claim_options(session, feature)
    if "missing_rate" in opts:
        t = session.report.tests
        t = t[t.feature == feature]
        p_miss = t.loc[t.test == "missingness", "p_holm"].min()
        p_val = t.loc[t.test != "missingness", "p_holm"].min()
        if p_miss <= p_val:
            return "missing_rate"
    return next(iter(opts))


def make_claim(session: Session, feature: str, statistic: str | None = None) -> Claim:
    statistic = statistic or default_statistic(session, feature)
    category, ref, cur = claim_options(session, feature)[statistic]
    r = _row(session, feature)
    return Claim(feature=feature, statistic=statistic, category=category, ref_value=r4(ref), cur_value=r4(cur),
                 psi=r4(r.psi), p_holm=p3(r.p_holm))


# ---------------------------------------------------------------- V0 baseline
def fmt_num(v: float) -> str:
    """Plain decimal (never scientific notation), at most 4 decimals."""
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def fmt_value(v: float, statistic: str) -> str:
    return f"{v * 100:.1f}%" if statistic in PROPORTIONS else fmt_num(v)


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3g}"


def claim_sentence(session: Session, c: Claim, name: str) -> str:
    stat = {"prevalence": "prevalence", "mean": "mean", "missing_rate": "missing rate",
            "share": f"share of '{c.category}'"}[c.statistic]
    direction = "rose" if c.cur_value > c.ref_value else "fell" if c.cur_value < c.ref_value else "stayed"
    return (f"{name}: {stat} {direction} from {fmt_value(c.ref_value, c.statistic)} to "
            f"{fmt_value(c.cur_value, c.statistic)} (PSI {fmt_num(c.psi)}, p_Holm {fmt_p(c.p_holm)}).")


def _fit(text_with_name, name: str, feature: str) -> str:
    """Use the readable name unless the sentence gets too long, then the feature code."""
    text = text_with_name(name)
    if len(text) > 300 or len(text.split()) > MAX_EXPLANATION_WORDS:
        text = text_with_name(feature)
    return text


def baseline_findings(session: Session) -> Findings:
    """V0: deterministic findings by R5–R8 with template text. Uses no LLM; evidence follows R7 with whatever
    c2st_without_feature results are in the session (none in V0, hence 'univariate')."""
    verdict, dtype = expected_verdict(session), expected_drift_type(session)
    drivers = []
    for rank, feature in enumerate(expected_drivers(session), 1):
        r = _row(session, feature)
        name = session.name(feature)
        if dtype == "marginal":
            claim = make_claim(session, feature)
            evidence = expected_evidence(session, feature)
            auc_drop = session.c2st_cache[feature]["auc_drop"] if evidence == "both" else None
            extra = f" Removing it lowers the classifier AUC by {fmt_num(auc_drop)}." if auc_drop is not None else ""
            text = _fit(lambda n: claim_sentence(session, claim, n) + extra, name, feature)
        else:
            claim, evidence = None, "c2st_without_feature"
            auc_drop = session.c2st_cache[feature]["auc_drop"]
            text = _fit(lambda n: f"Removing {n} from the gradient-boosting classifier lowers its AUC by "
                                  f"{fmt_num(auc_drop)}; its own distribution did not drift.", name, feature)
        drivers.append(Driver(rank=rank, feature=feature, domain=str(r.domain), evidence=evidence, claim=claim,
                              auc_drop=auc_drop, explanation=text))
    return Findings(verdict=verdict, drift_type=dtype, drivers=drivers, subgroup_notes=[],
                    summary=baseline_summary(session, dtype, drivers))


def baseline_summary(session: Session, dtype: str, drivers: list[Driver]) -> str:
    rep = session.report
    f = rep.features
    aucs = {m: fmt_num(r4(r.auc)) for m, r in rep.classifiers.items()}
    auc_txt = (f"C2ST AUC: logistic regression {aucs['logreg']}, decision tree {aucs['tree']}, "
               f"gradient boosting {aucs['hgb']}.")
    if dtype == "none":
        return ("No drift: no feature drifted after Holm correction and no classifier two-sample test was "
                f"significant at alpha {session.alpha}. " + auc_txt)
    if dtype == "marginal":
        top = drivers[0].feature
        name = session.name(top) if len(session.name(top)) <= 120 else top
        return (f"Drift detected (marginal): {int(f.drift_holm.sum())} of {len(f)} features drifted after Holm "
                f"correction; {len(drivers)} driver{'' if len(drivers) == 1 else 's'} reported. The top driver is {name}. " + auc_txt)
    hgb = rep.classifiers["hgb"]
    base = (f"Drift detected (dependency): no feature drifted after Holm correction, but a classifier "
            f"two-sample test was significant at alpha {session.alpha}. " + auc_txt)
    if not drivers:
        return base + " The change could not be localised to a feature."
    names = ", ".join(d.feature for d in drivers)
    return base + f" Removing {names} lowers the gradient-boosting AUC (p {fmt_p(p3(hgb.p_value))}) by at least 0.02."


# ---------------------------------------------------------------- number rule (V9)
def _numbers(obj) -> Iterable[float]:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if not (isinstance(obj, float) and math.isnan(obj)):
            yield float(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _numbers(v)


def allowed_numbers(findings: Findings, session: Session, tools_called: list[str]) -> list[float]:
    rep = session.report
    f = rep.features
    vals: list[float] = [float(c) for c in CONSTANTS]
    vals += list(_numbers(getattr(session,"revision_evidence",{})))
    vals += [session.alpha, len(session.ref), len(session.cur), len(f), int(f.drift_holm.sum()), int(f.drift_bh.sum())]
    for r in rep.classifiers.values():
        vals += [r4(r.auc), p3(r.p_value)]
    feats = set(f.feature)
    for d in findings.drivers:
        if d.feature in feats:
            r = _row(session, d.feature)
            vals += [r4(r.ref_summary), r4(r.cur_summary), r4(r.missing_ref), r4(r.missing_cur), r4(r.psi),
                     p3(r.p_holm)]
        if d.feature in session.c2st_cache:
            vals += list(_numbers(session.c2st_cache[d.feature]))
    for t in tools_called:
        if t.startswith("subgroup_drift:"):
            vals += list(_numbers(subgroup_drift(session, t.split(":", 1)[1])))
    return [v for v in vals if v is not None and not math.isnan(v)]


def _strip_names(text: str, session: Session) -> str:
    """Remove feature names and their descriptions, so codes and doses are not read as numbers."""
    names = set()
    for s in session.schema:
        names.add(s.name)
        if s.name in session.descriptions:
            names.add(session.descriptions[s.name])
    for n in sorted(names, key=len, reverse=True):
        text = re.sub(re.escape(n), " ", text, flags=re.IGNORECASE)
    return text


def extract_numbers(text: str) -> list[str]:
    """Numbers in a text, by the regex NUM_RE. A digit glued to a letter or '_' (C2ST, W1, COVID-19) is part of a name, and
    a '-' between a letter/digit and a number is a hyphen, not a sign (18-44)."""
    out = []
    for m in NUM_RE.finditer(text):
        tok, start = m.group(), m.start()
        if tok.startswith("-"):
            before = text[start - 1] if start > 0 else " "
            if before.isalnum() or before == "_":
                if before.isalpha() or before == "_":
                    continue                    # COVID-19
                tok, start = tok[1:], start + 1  # 18-44 -> 44
        before = text[start - 1] if start > 0 else " "
        if before.isalpha() or before == "_" or before == ".":
            continue
        out.append(tok)
    return out


def number_supported(tok: str, allowed: list[float]) -> bool:
    pct = tok.endswith("%")
    s = tok.rstrip("%").replace(",", ".")
    decimals = len(s.split(".", 1)[1]) if "." in s else 0
    x = float(s)
    tol = 0.5 * 10 ** (-decimals)
    if pct:
        x, tol = x / 100, tol / 100
    return any(abs(x - v) <= tol + 1e-12 for v in allowed)


# ---------------------------------------------------------------- checks
def _close_abs(x: float, v: float, tol: float) -> bool:
    return abs(x - v) <= tol + 1e-12


def _close_rel(x: float, v: float, rel: float) -> bool:
    if v == 0:
        return abs(x) <= 0.001
    # a value copied from a tool is rounded to 4 decimals: that rounding is always accepted
    return abs(x - v) <= rel * abs(v) or abs(x - v) <= 0.00005 + 1e-12


def _p_close(x: float, v: float) -> bool:
    return (x < 1e-10 and v < 1e-10) or (v != 0 and abs(x - v) <= 0.01 * abs(v))


def _check_claim(session: Session, d: Driver) -> list[str]:
    c = d.claim
    problems = []
    if c.feature != d.feature:
        problems.append(f"claim.feature {c.feature!r} differs from driver feature {d.feature!r}")
        return problems
    opts = claim_options(session, d.feature)
    if c.statistic not in opts:
        return [f"statistic {c.statistic!r} not available for {d.feature}; use one of {sorted(opts)}"]
    category, ref, cur = opts[c.statistic]
    if c.statistic == "share" and c.category != category:
        problems.append(f"category should be {category!r}, not {c.category!r}")
    for label, x, v in (("ref_value", c.ref_value, ref), ("cur_value", c.cur_value, cur)):
        ok = _close_abs(x, v, 0.0005) if c.statistic in PROPORTIONS else _close_rel(x, v, 0.005)
        if not ok:
            problems.append(f"{label} {x} should be {r4(v)}")
    r = _row(session, d.feature)
    if not _close_rel(c.psi, r.psi, 0.005):
        problems.append(f"psi {c.psi} should be {r4(r.psi)}")
    if not _p_close(c.p_holm, r.p_holm):
        problems.append(f"p_holm {c.p_holm} should be {p3(r.p_holm)}")
    return problems


def validate(findings: Findings | dict, session: Session, tools_called: list[str]) -> list[Issue]:
    """Return every rule violation; [] means the findings are consistent with the tools."""
    if not isinstance(findings, Findings):
        try:
            findings = Findings.model_validate(findings)
        except ValidationError as e:
            return [Issue(code="V1", message=f"schema_invalid: {str(e)[:500]}")]
    issues: list[Issue] = []

    def add(code: str, name: str, msg: str, rank: int | None = None):
        issues.append(Issue(code=code, driver_rank=rank, message=f"{name}: {msg}"))

    verdict, dtype = expected_verdict(session), expected_drift_type(session)
    if findings.verdict != verdict:
        add("V2", "verdict_mismatch", f"verdict should be {verdict!r} by rule R5")
    if findings.drift_type != dtype:
        add("V3", "drift_type_mismatch", f"drift_type should be {dtype!r} by rule R6")

    known = set(session.report.features.feature)
    for d in findings.drivers:
        if d.feature not in known:
            add("V4", "unknown_feature", f"{d.feature!r} is not a feature of the data", d.rank)
            continue
        if dtype == "marginal":
            supported = bool(_row(session, d.feature).drift_holm)
        elif dtype == "dependency":
            hit = session.c2st_cache.get(d.feature)
            supported = hit is not None and hit["auc_drop"] >= AUC_DROP_MIN
        else:
            supported = False
        if not supported:
            add("V5", "driver_not_supported",
                f"{d.feature} is not supported as a driver for drift_type {dtype!r}", d.rank)

    names = [d.feature for d in findings.drivers]
    expected = expected_drivers(session)
    if dtype == "dependency":
        drops = [session.c2st_cache[n]["auc_drop"] if n in session.c2st_cache else math.nan for n in names]
        order_ok = all(a >= b for a, b in zip(drops, drops[1:]))
        list_ok = set(names) == set(expected) and len(names) == len(expected) and order_ok
    else:
        list_ok = names == expected
    if not list_ok:
        add("V6", "drivers_mismatch", f"drivers should be {expected} (in this order), not {names}")
    elif [d.rank for d in findings.drivers] != list(range(1, len(names) + 1)):
        add("V6", "drivers_mismatch", "driver ranks must be 1, 2, ... in list order")

    for d in findings.drivers:
        if d.feature not in known:
            continue
        if d.claim is not None:
            problems = _check_claim(session, d)
            if problems:
                add("V7", "claim_value_mismatch", f"{d.feature}: " + "; ".join(problems), d.rank)
        if d.evidence != "c2st_without_feature" and d.claim is None:
            add("V8", "evidence_mismatch", f"{d.feature}: evidence {d.evidence!r} needs a claim", d.rank)
        if d.evidence != "univariate":
            hit = session.c2st_cache.get(d.feature)
            if d.auc_drop is None:
                add("V8", "evidence_mismatch", f"{d.feature}: evidence {d.evidence!r} needs auc_drop", d.rank)
            elif hit is None:
                add("V8", "evidence_mismatch", f"{d.feature}: c2st_without_feature was not called for it", d.rank)
            elif not _close_abs(d.auc_drop, hit["auc_drop"], 0.0005):
                add("V8", "evidence_mismatch", f"{d.feature}: auc_drop should be {hit['auc_drop']}", d.rank)
        if dtype == "marginal" and findings.drift_type == "marginal":
            want = expected_evidence(session, d.feature)
            if d.evidence != want:
                add("V8", "evidence_mismatch", f"{d.feature}: evidence should be {want!r} by rule R7", d.rank)
        if dtype == "dependency" and findings.drift_type == "dependency" and d.evidence != "c2st_without_feature":
            add("V8", "evidence_mismatch", f"{d.feature}: evidence should be 'c2st_without_feature' by rule R8",
                d.rank)

    allowed = allowed_numbers(findings, session, tools_called)
    texts = [(d.rank, d.explanation) for d in findings.drivers]
    texts += [(None, findings.summary)] + [(None, n) for n in findings.subgroup_notes]
    for rank, text in texts:
        bad = [t for t in extract_numbers(_strip_names(text, session)) if not number_supported(t, allowed)]
        if bad:
            where = f"driver {rank}" if rank else "summary/subgroup notes"
            add("V9", "unsupported_number", f"{where}: numbers not found in any tool result: {bad}", rank)

    for d in findings.drivers:
        n = len(d.explanation.split())
        if n > MAX_EXPLANATION_WORDS:
            add("V10", "too_long", f"explanation has {n} words (max {MAX_EXPLANATION_WORDS})", d.rank)
    n = len(findings.summary.split())
    if n > MAX_SUMMARY_WORDS:
        add("V10", "too_long", f"summary has {n} words (max {MAX_SUMMARY_WORDS})")

    from .revision import options
    required = {"subgroup_drift:"+c for c in options(session) if c in ("age_band","gender")}
    if findings.verdict == "drift" and not required <= set(tools_called):
        add("V11", "subgroup_skipped", "verdict is drift but subgroup_drift was not called for all available age and gender groups")
    return issues
