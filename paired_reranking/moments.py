"""NumPy bindings for the finite-population top-k kernel."""

import ctypes as ct
from functools import lru_cache
from math import prod
from operator import index
from pathlib import Path

import numpy as np

DEFAULT_CUTOFFS = (1, 3, 5, 10)
MAX_STRATUM_SIZE = 512
INT_MAX = np.iinfo(np.intc).max


@lru_cache(maxsize=1)
def _library():
    path = Path(__file__).with_name("topk.so")
    if not path.is_file():
        raise FileNotFoundError("Run make from the repository root to build topk.so")
    lib = ct.CDLL(str(path))
    integer = ct.POINTER(ct.c_int)
    real = ct.POINTER(ct.c_double)
    i = ct.c_int
    lib.paired_moments.argtypes = (i, i, integer, integer, integer, i, integer, real, real, real, i)
    lib.paired_moments.restype = None
    lib.paired_conditional.argtypes = (i, i, integer, integer, integer, integer, i, integer, real, i)
    lib.paired_conditional.restype = None
    return lib


def _ints(values, name, minimum=0, maximum=MAX_STRATUM_SIZE):
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.integer) or np.any((array < minimum) | (array > maximum)):
        raise ValueError(f"{name} must contain integers between {minimum} and {maximum}")
    return np.ascontiguousarray(array, dtype=np.intc)


def _counts(values, strata):
    counts = _ints(values, "counts")
    if counts.ndim < 2 or counts.shape[-2:] != (strata, 4) or counts.size > INT_MAX:
        raise ValueError("expected counts of shape (..., strata, 4)")
    if np.any(counts.sum(axis=-1) > MAX_STRATUM_SIZE):
        raise ValueError(f"each stratum supports at most {MAX_STRATUM_SIZE} candidates")
    return counts


def _vector(values, name, minimum=0, maximum=MAX_STRATUM_SIZE):
    values = np.asarray(values)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a nonempty vector")
    return _ints(values, name, minimum, maximum)


def _address(array, scalar=ct.c_int):
    return None if array is None else array.ctypes.data_as(ct.POINTER(scalar))


def _outputs(counts, cutoffs, threads):
    threads = index(threads)
    if not 1 <= threads <= INT_MAX:
        raise ValueError("threads must be positive")
    shape = counts.shape[:-2] + (len(cutoffs),)
    if prod(shape) > INT_MAX:
        raise ValueError("too many output values for the compiled kernel")
    return np.empty(shape, np.float64), threads


def _check_state_space(deploy, cutoffs, dimensions):
    if len(cutoffs) == 1 and cutoffs[0] == 1:
        return
    limit = int(deploy.sum()) + 1
    if limit**dimensions > INT_MAX:
        raise ValueError("deployment quotas exceed the compiled kernel's state range")


def moments(counts, deploy, ks=DEFAULT_CUTOFFS, reference=None, *, threads=1, marginals=False):
    """Return paired loss, optional independent baseline, and optional joint moment."""
    deploy = _vector(deploy, "deployment quotas")
    counts = _counts(counts, len(deploy))
    ks = _vector(ks, "rank cutoffs", minimum=1, maximum=INT_MAX)
    sizes = counts.sum(axis=-1)
    if np.any(sizes < deploy):
        raise ValueError("deployment quotas exceed available counts")
    if reference is not None:
        reference = _vector(reference, "reference sizes", minimum=-1)
        if reference.shape != deploy.shape or np.any((reference != -1) & (reference < deploy)):
            raise ValueError("each reference must allow a full draw or be -1 for disjoint draws")
        union = np.where(reference == -1, 2 * deploy, np.minimum(reference, 2 * deploy))
        if np.any(sizes < union):
            raise ValueError("scored counts cannot support the largest deployment union")
    _check_state_space(deploy, ks, dimensions=2 if reference is None else 4)
    point, threads = _outputs(counts, ks, threads)
    independent = np.empty_like(point) if marginals else None
    joint = np.empty_like(point) if reference is not None else None
    _library().paired_moments(
        point.size // len(ks), len(deploy), _address(counts), _address(deploy),
        _address(reference), len(ks), _address(ks), _address(point, ct.c_double),
        _address(independent, ct.c_double), _address(joint, ct.c_double), threads,
    )
    return np.clip(point, 0, 1), independent, joint


def design_variance(population_counts, deploy, survey, ks=DEFAULT_CUTOFFS, *, threads=1):
    """Return paired loss and the design variance of its survey estimator."""
    survey = _vector(survey, "survey quotas")
    population_counts = _counts(population_counts, len(survey))
    if np.any(survey > population_counts.sum(axis=-1)):
        raise ValueError("survey quotas exceed the population")
    point, _, second = moments(population_counts, deploy, ks, reference=survey, threads=threads)
    variance = second - point**2
    if np.any(variance < -2e-11):
        raise ArithmeticError("negative design variance")
    return point, np.maximum(variance, 0)


def conditional(pilot, fresh, population, deploy, ks=(1,), *, threads=1):
    """Estimate paired loss after observing a pilot and a sample from its remainder."""
    deploy = _vector(deploy, "deployment quotas")
    ks = _vector(ks, "rank cutoffs", minimum=1, maximum=INT_MAX)
    population = _vector(population, "population sizes")
    pilot = _counts(pilot, len(deploy))
    fresh = _counts(fresh, len(deploy))
    if pilot.shape != fresh.shape or population.shape != deploy.shape or np.any(deploy > population):
        raise ValueError("pilot, fresh, population, and deployment shapes or quotas do not agree")
    p, r = pilot.sum(axis=-1), fresh.sum(axis=-1)
    if np.any(p + r > population) or np.any(r < np.minimum(deploy, population - p)):
        raise ValueError("stage two must cover every possible deployment from the remainder")
    _check_state_space(deploy, ks, dimensions=2)
    out, threads = _outputs(pilot, ks, threads)
    _library().paired_conditional(
        out.size // len(ks), len(deploy), _address(pilot), _address(fresh),
        _address(population), _address(deploy), len(ks), _address(ks),
        _address(out, ct.c_double), threads,
    )
    return np.clip(out, 0, 1)


def draw(rng, population_counts, sizes, trials):
    """Draw count samples of shape (trials, queries, strata, 4) without replacement."""
    sizes = _vector(sizes, "sample quotas")
    population_counts = _counts(population_counts, len(sizes))
    trials = index(trials)
    if population_counts.ndim != 3 or trials < 1:
        raise ValueError("expected a batch of populations and a positive trial count")
    if np.any(sizes > population_counts.sum(axis=-1)):
        raise ValueError("sample quotas exceed the population")
    out = np.empty((trials, *population_counts.shape), dtype=np.intc)
    for i, row in enumerate(population_counts):
        for h, (counts, size) in enumerate(zip(row, sizes, strict=True)):
            out[:, i, h] = rng.multivariate_hypergeometric(counts, int(size), size=trials)
    return out
