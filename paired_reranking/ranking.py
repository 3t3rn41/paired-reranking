"""Convert paired scores to counts and calculate joint retrieval outcomes."""

import numpy as np
from scipy.stats import hypergeom

from .moments import DEFAULT_CUTOFFS, INT_MAX, _counts, _vector, moments

METRICS = ("old_hit", "new_hit", "gain", "loss", "net")


def outranking_counts(old_scores, new_scores, relevant, strata):
    """Return sorted stratum labels and four outranking counts per stratum."""
    old = np.asarray(old_scores, dtype=float)
    new = np.asarray(new_scores, dtype=float)
    relevant = np.asarray(relevant)
    strata = np.asarray(strata)
    if old.ndim != 1 or not (old.shape == new.shape == relevant.shape == strata.shape):
        raise ValueError("scores, relevance, and strata must be aligned one-dimensional vectors")
    if relevant.dtype != np.bool_ or not relevant.any():
        raise ValueError("use a Boolean mask containing at least one relevant candidate")
    if not np.issubdtype(strata.dtype, np.integer) or not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError("use integer stratum labels and finite scores")
    labels, groups = np.unique(strata, return_inverse=True)
    negative = ~relevant
    flags = 2 * (old[negative] > old[relevant].max()) + (new[negative] > new[relevant].max())
    counts = np.zeros((len(labels), 4), dtype=np.intc)
    np.add.at(counts, (groups[negative], flags), 1)
    return labels, counts


def _hit_probabilities(counts, deploy, ks, flag):
    population = counts.sum(axis=-1)
    outranking = counts[..., flag] + counts[..., 3]
    mass = np.ones(counts.shape[:-2] + (1,))
    for h, quota in enumerate(deploy):
        if quota == 0:
            continue
        draws = np.arange(quota + 1)
        probabilities = hypergeom.pmf(draws, population[..., h, None], outranking[..., h, None], quota)
        n = mass.shape[-1]
        combined = np.zeros(mass.shape[:-1] + (n + quota,))
        for j in draws:
            combined[..., j:j + n] += mass * probabilities[..., j, None]
        mass = combined
    positions = np.minimum(ks - 1, mass.shape[-1] - 1)
    return np.clip(np.take(mass.cumsum(axis=-1), positions, axis=-1), 0, 1)


def exact_rates(counts, deploy, ks=DEFAULT_CUTOFFS, *, threads=1):
    """Return rates with shape (..., cutoffs, len(METRICS))."""
    deploy = _vector(deploy, "deployment quotas")
    counts = _counts(counts, len(deploy))
    ks = _vector(ks, "rank cutoffs", minimum=1, maximum=INT_MAX)
    loss = moments(counts, deploy, ks, threads=threads)[0]
    gain = moments(counts[..., [0, 2, 1, 3]], deploy, ks, threads=threads)[0]
    old = _hit_probabilities(counts, deploy, ks, flag=2)
    new = _hit_probabilities(counts, deploy, ks, flag=1)
    net = new - old
    tolerance = 5e-12
    if (np.any(np.abs(net - (gain - loss)) > tolerance)
            or np.any(old - loss < -tolerance) or np.any(new - gain < -tolerance)
            or np.any(1 - old - gain < -tolerance)):
        raise ArithmeticError("paired outcomes violate the four-cell partition")
    return np.stack((old, new, gain, loss, net), axis=-1)
