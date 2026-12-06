"""Exact paired top-k comparisons under stratified sampling."""

from .inference import intervals
from .moments import conditional, design_variance, draw, moments
from .ranking import METRICS, exact_rates, outranking_counts

__all__ = [
    "METRICS",
    "conditional",
    "design_variance",
    "draw",
    "exact_rates",
    "intervals",
    "moments",
    "outranking_counts",
]
