"""Temporal Drift Analyzer: compare a reference and a current batch of EHR-derived records."""
from .analyzer import DriftReport, analyze
from .schema import FeatureSpec, infer_schema

__all__ = ["analyze", "DriftReport", "infer_schema", "FeatureSpec"]
__version__ = "0.2.0"
