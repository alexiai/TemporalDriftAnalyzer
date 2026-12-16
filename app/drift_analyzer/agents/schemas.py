"""Pydantic v2 schemas of the agents' outputs: findings (analysis agent) and review result (reviewer)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Claim(BaseModel):
    feature: str
    statistic: Literal["prevalence", "mean", "share", "missing_rate"]
    category: str | None = None        # only for statistic == "share"
    ref_value: float
    cur_value: float
    psi: float
    p_holm: float


class Driver(BaseModel):
    rank: int = Field(ge=1, le=10)
    feature: str
    domain: str
    evidence: Literal["univariate", "c2st_without_feature", "both"]
    claim: Claim | None = None         # required if evidence != "c2st_without_feature"
    auc_drop: float | None = None      # required if evidence != "univariate"
    explanation: str = Field(max_length=300)


class Findings(BaseModel):
    verdict: Literal["drift", "no_drift"]
    drift_type: Literal["none", "marginal", "dependency"]
    drivers: list[Driver] = Field(default_factory=list, max_length=10)
    subgroup_notes: list[str] = Field(default_factory=list, max_length=3)
    summary: str = Field(max_length=900)


class Issue(BaseModel):
    code: str                      # V1–V11 (validator) or Q1–Q4 (reviewer)
    driver_rank: int | None = None
    message: str


class ReviewResult(BaseModel):
    decision: Literal["approve", "revise"]
    issues: list[Issue] = Field(default_factory=list)
    feedback: str = Field(max_length=600)   # instructions for the analysis agent
