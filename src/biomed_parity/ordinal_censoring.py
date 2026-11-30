"""Turnbull support and ordinal codes for censored numeric outcomes."""

from dataclasses import dataclass
from numbers import Integral
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .interval_censoring import _interval_probabilities, _maximal_intersections


@dataclass(frozen=True)
class CensoredOrdinalEncoding:
    """Support intervals, observation codes, and marginal probability masses."""

    support_lower: NDArray[np.float64]
    support_upper: NDArray[np.float64]
    lower_codes: NDArray[np.intp]
    upper_codes: NDArray[np.intp]
    left_censored: NDArray[np.bool_]
    right_censored: NDArray[np.bool_]
    mass: NDArray[np.float64]
    iterations: int
    converged: bool

    @property
    def survival(self) -> NDArray[np.float64]:
        """Probability of the current or a higher support interval."""
        return np.cumsum(self.mass[::-1])[::-1]


def _rounded_bounds(lower, upper, precision):
    a, b = np.asarray(lower), np.asarray(upper)
    if a.ndim != 1 or not len(a) or b.shape != a.shape or a.dtype.kind not in "biuf" or b.dtype.kind not in "biuf":
        raise ValueError("lower and upper must be nonempty aligned numeric vectors")
    a, b = a.astype(float), b.astype(float)
    left, right = np.isneginf(a), np.isposinf(b)
    if (np.isnan(a).any() or np.isnan(b).any() or np.any(a > b) or (left & right).any()
            or np.isposinf(a).any() or np.isneginf(b).any()):
        raise ValueError("each interval must be ordered and have at least one finite endpoint")
    endpoints = np.r_[a[~left], b[~right]]
    multiplier = 10.**precision if np.any(endpoints != np.trunc(endpoints)) else 1.
    if np.max(np.abs(endpoints)) > (2.**52 - 1) / multiplier:
        raise ValueError("the requested precision cannot resolve the outcome endpoints")
    return np.rint(a * multiplier), np.rint(b * multiplier), left, right, multiplier


def _turnbull_mass(start, end, size, max_iterations):
    count = len(start)
    end = end + 1
    mass = np.full(size, 1 / size)

    def gradient(values):
        probability = _interval_probabilities(values, start, end)
        if np.any(probability <= 0):
            raise ValueError("an observation has numerically zero cumulative probability")
        inverse = 1 / probability
        enter = np.bincount(start, weights=inverse, minlength=size + 1)
        leave = np.bincount(end, weights=inverse, minlength=size + 1)
        return np.cumsum((enter - leave)[:-1])

    for iterations in range(1, max_iterations + 1):
        updated = mass * (gradient(mass) / count)
        converged = np.max(np.abs(updated - mass)) < 1e-8
        mass = updated
        if converged:
            break
    supported = (mass >= 1e-5) | (gradient(mass) >= count * (1 - 1e-6))
    return mass, supported, iterations, bool(converged)


def _consolidate_support(lower, upper, start, end, mass, supported):
    survivors = np.flatnonzero(supported)
    size = len(survivors)
    new_start = np.searchsorted(survivors, start, side="left")
    new_end = np.searchsorted(survivors, end, side="right") - 1
    if size == 0 or np.any(new_start > new_end):
        raise ValueError("some observations lack an estimable support interval")
    placement = np.minimum(np.searchsorted(survivors, np.arange(len(lower)), side="left"), size - 1)
    new_lower, new_upper = np.full(size, np.inf), np.full(size, -np.inf)
    np.minimum.at(new_lower, placement, lower)
    np.maximum.at(new_upper, placement, upper)
    new_mass = np.bincount(placement, weights=mass, minlength=size)
    return new_lower, new_upper, new_start, new_end, new_mass


def _right_only_levels(a, right):
    exact = np.unique(a[~right])
    trail = right & (a >= exact[-1])
    if trail.any():
        first_tail = a[trail].min()
        level = first_tail + (first_tail == exact[-1])
        exact = np.r_[exact, level]
    right = right & ~trail
    start = np.searchsorted(exact, a, side="right") - 1
    start[trail] = len(exact) - 1
    end = np.where(right, len(exact) - 1, start)
    observed = np.bincount(start[~right], minlength=len(exact))
    stop = np.bincount(start[start >= 0], minlength=len(exact))
    risk = np.cumsum(stop[::-1])[::-1]
    hazards = observed / risk
    mass = np.r_[1., np.cumprod(1 - hazards[:-1])] * hazards
    return exact, np.maximum(0, start + right), end, right & (start >= 0), mass


def encode_censored_ordinal(
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    precision: int = 7,
    consolidate: bool = True,
    max_iterations: int = 10000,
) -> CensoredOrdinalEncoding:
    """Estimate an ordered support grid for censored continuous observations.

    Exact and closed finite intervals are supplied as pairs of endpoints.
    One-sided censoring uses an infinite endpoint and excludes its finite
    threshold. Decimal endpoints are rounded to `precision` places before
    computing Turnbull maximal intersections. With the default consolidation,
    intersections with no estimable mass are joined to neighboring intervals.

    Samples containing only exact and right-censored outcomes with at least
    one exact value use the rms 8.2-1 Kaplan–Meier shortcut, pooling trailing
    censored outcomes into one terminal category. The zero-based codes in
    the result are inclusive bounds and can be passed directly to fit_ordinal
    as an encoded outcome.
    """
    if not isinstance(precision, Integral) or isinstance(precision, (bool, np.bool_)) or not 0 <= precision <= 15:
        raise ValueError("precision must be an integer in [0, 15]")
    if not isinstance(consolidate, (bool, np.bool_)):
        raise ValueError("consolidate must be Boolean")
    if (not isinstance(max_iterations, Integral) or isinstance(max_iterations, (bool, np.bool_))
            or max_iterations < 1):
        raise ValueError("max_iterations must be a positive integer")
    a, b, left, right, scale = _rounded_bounds(lower, upper, precision)
    if np.all((a == b) | right) and np.any(a == b):
        grid, start, end, right, mass = _right_only_levels(a, right)
        return CensoredOrdinalEncoding(grid / scale, grid / scale, start, end, left, right, mass, 0, True)
    a[right] += 1
    b[left] -= 1
    grid, _, start, stop = _maximal_intersections(a, b, (True, True))
    if np.any(start >= stop):
        raise ValueError("an observation contains no admissible support interval")
    lo, hi = grid.T
    end = stop - 1
    mass, supported, steps, converged = _turnbull_mass(start, end, len(lo), max_iterations)
    if not converged:
        warnings.warn("Turnbull support probabilities did not fully converge", RuntimeWarning, stacklevel=2)
    if consolidate and not supported.all():
        lo, hi, start, end, mass = _consolidate_support(lo, hi, start, end, mass, supported)
    return CensoredOrdinalEncoding(lo / scale, hi / scale, start, end, left, right, mass, steps, converged)
