"""Intervals from fixed-query survey estimates and signed variance estimates."""

from statistics import NormalDist

import numpy as np
from scipy.special import xlog1py, xlogy
from scipy.stats import t


def _chernoff(center, log_level, n, upper):
    lo, hi = (center.copy(), np.ones_like(center)) if upper else (np.zeros_like(center), center.copy())
    const = xlogy(center, center) + xlog1py(1 - center, -center)
    for _ in range(45):
        mid = (lo + hi) / 2
        p = np.clip(mid, np.finfo(float).tiny, np.nextafter(1.0, 0.0))
        kl = const - xlogy(center, p) - xlog1py(1 - center, -p)
        go_right = kl <= log_level / n if upper else kl > log_level / n
        lo, hi = np.where(go_right, mid, lo), np.where(go_right, hi, mid)
    return hi if upper else lo


def _wilson(center, n, critical):
    denominator = 1 + critical**2 / n
    adjusted = (center + critical**2 / (2 * n)) / denominator
    radius = critical * np.sqrt(center * (1 - center) / n + critical**2 / (4 * n * n)) / denominator
    return np.clip(adjusted - radius, 0, 1), np.clip(adjusted + radius, 0, 1)


def intervals(point, variance, *, alpha=0.05, one_sided=False):
    """Return named interval endpoints for each row of (surveys, queries) inputs."""
    point = np.asarray(point, dtype=float)
    variance = np.asarray(variance, dtype=float)
    if point.ndim != 2 or point.shape != variance.shape or point.shape[1] < 2:
        raise ValueError("use aligned matrices with at least two queries")
    if not 0 < alpha < 1 or not np.isfinite(variance).all() or not np.all((0 <= point) & (point <= 1)):
        raise ValueError("use a valid error level, finite variances, and probabilities in [0, 1]")
    n = point.shape[1]
    center = point.mean(axis=1)
    se = np.sqrt(np.maximum(0, variance.sum(axis=1))) / n
    tail = alpha if one_sided else alpha / 2
    z = NormalDist().inv_cdf(1 - tail)
    log_bound = np.log(2 / tail)
    eb = np.sqrt(2 * point.var(axis=1, ddof=1) * log_bound / n) + 7 * log_bound / (3 * (n - 1))
    bounded_methods = (
        ("normal", z * se),
        ("student_t", t.ppf(1 - tail, n - 1) * se),
        ("empirical_bernstein", eb),
    )
    out = {}
    for name, width in bounded_methods:
        lower = None if one_sided else np.clip(center - width, 0, 1)
        out[name] = lower, np.clip(center + width, 0, 1)
    lower, upper = _wilson(center, n, z)
    out["fractional_wilson"] = (None if one_sided else lower, upper)
    lower = None if one_sided else _chernoff(center, -np.log(tail), n, upper=False)
    out["kl"] = lower, _chernoff(center, -np.log(tail), n, upper=True)

    # The signed variance estimate equals the squared loss minus the joint moment.
    nothing = np.clip(1 - 2 * point + point**2 - variance, 0, 1)
    with np.errstate(divide="ignore"):
        log_product = np.log(nothing).sum(axis=1)
    upper = -np.expm1((np.log(tail) + log_product) / (2 * n))
    out["overlap_zero_event"] = lower, upper if one_sided else np.maximum(lower, upper)
    return out
