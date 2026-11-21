"""Repeated inference for nonbinding exact binomial efficacy monitoring."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from numbers import Integral, Real
from typing import Literal
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import beta

from .group_sequential import _spending
from .group_sequential_binomial import (
    _increment_masses,
    _integer_efficacy_thresholds,
    _open_probability,
    _sample_sizes,
    _thresholds,
)
from .group_sequential_inference import RepeatedConfidenceIntervals, RepeatedPValues, _increasing, _numeric_vector


SpendingFunction = Callable[[float, NDArray[np.float64]], ArrayLike]


@dataclass(frozen=True)
class BinomialRepeatedPValues(RepeatedPValues):
    """Repeated p-values, running minima and the integer limits at those p-values."""

    efficacy_boundaries: NDArray[np.intp]


@dataclass(frozen=True)
class BinomialEfficacyInterval:
    """Fixed-look Clopper–Pearson interval on the efficacy scale."""

    estimate: float
    lower: float
    upper: float


@dataclass(frozen=True)
class BinomialEfficacyIntervals:
    """Efficacy and both repeated intervals and their running intersections."""

    estimate: NDArray[np.float64]
    repeated: RepeatedConfidenceIntervals
    sequential: RepeatedConfidenceIntervals


def _positive_real(value, name):
    if (
        not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
        or not np.isfinite(value) or value <= 0
    ):
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _observed_counts(sample_sizes, events):
    sizes = _sample_sizes(sample_sizes)
    counts = _thresholds(events, "events", sizes, lower=True)
    if counts[0] < 0 or np.any(np.diff(counts) < 0) or np.any(np.diff(sizes - counts) < 0):
        raise ValueError("both experimental and control cumulative event counts must be nondecreasing and nonnegative")
    return sizes, counts


def _spending_inputs(sizes, planned_final_events, spending_times, parameter):
    if planned_final_events is None:
        planned = sizes[-1]
    else:
        planned = _positive_real(planned_final_events, "planned_final_events")
    if np.count_nonzero(sizes >= planned) > 1:
        raise ValueError("at most the final observed look may reach or exceed planned_final_events")
    times = sizes / planned if spending_times is None else _increasing(spending_times, "spending_times")
    if times.shape != sizes.shape or np.count_nonzero(times >= 1) > 1:
        raise ValueError("spending_times must contain one time per look and reach 1 only at the last look")
    if parameter is not None and (not isinstance(parameter, Real) or not np.isfinite(parameter)):
        raise ValueError("parameter must be a finite real number")
    return np.minimum(times, 1)


def _spending_limit(alpha, times, spending, parameter):
    if callable(spending):
        if parameter is not None:
            raise ValueError("a custom spending function must capture its own parameters")
        cumulative = _numeric_vector(spending(alpha, times.copy()), "cumulative alpha")
        if (
            cumulative.shape != times.shape or np.any(np.diff(cumulative) < 0)
            or cumulative[0] < 0 or cumulative[-1] > alpha
        ):
            raise ValueError("a spending function must return nondecreasing cumulative spending in [0, alpha]")
    else:
        cumulative = _spending(times, alpha, spending, parameter)
        cumulative[times == 1] = alpha
    return cumulative * (1 + 1e-10) + np.finfo(float).tiny


def _iteration_limit(max_iterations):
    if not isinstance(max_iterations, Integral) or isinstance(max_iterations, bool) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    return max_iterations


def _bracket_rejection(rejects, low, high, tolerance, max_iterations):
    for _ in range(max_iterations):
        mid = low + (high - low) / 2
        if mid == low or mid == high:
            break
        if rejects(mid):
            high = mid
        else:
            low = mid
        if high - low <= tolerance:
            break
    return low, high


def binomial_repeated_pvalues(
    sample_sizes: ArrayLike,
    events: ArrayLike,
    null_probability: float,
    *,
    planned_final_events: float | None = None,
    spending_times: ArrayLike | None = None,
    spending: str | SpendingFunction = "hsd",
    parameter: float | None = None,
    direction: Literal["lower", "upper"] = "lower",
    search_interval: ArrayLike = (1e-20, 0.9999),
    tolerance: float = 1e-8,
    max_iterations: int = 100,
    check: bool = False,
) -> BinomialRepeatedPValues:
    """Invert discrete spending thresholds to recover one-sided repeated p-values.

    Counts refer to the experimental arm with lower-tail efficacy by default.
    For interim reporting, supply the planned final total, or an explicit
    spending schedule. Futility and harm stops play no role in this inversion.
    For custom spending, provide a callable taking alpha and the spending times.
    """
    sizes, counts = _observed_counts(sample_sizes, events)
    p0 = _open_probability(null_probability, "null_probability")
    times = _spending_inputs(sizes, planned_final_events, spending_times, parameter)
    interval = np.sort(_numeric_vector(search_interval, "search_interval"))
    if interval.size != 2 or not 0 < interval[0] < interval[1] < 1:
        raise ValueError("search_interval must contain two distinct values in (0, 1)")
    tolerance = np.log1p(_positive_real(tolerance, "tolerance"))
    max_iterations = _iteration_limit(max_iterations)
    if direction not in ("lower", "upper"):
        raise ValueError("direction must be 'lower' or 'upper'")
    if not isinstance(check, (bool, np.bool_)):
        raise ValueError("check must be boolean")

    reflect = direction == "upper"
    tail_counts = sizes - counts if reflect else counts
    increment_mass = _increment_masses(sizes, p0, reflect=reflect)

    @cache
    def limits(alpha):
        budget = _spending_limit(alpha, times, spending, parameter)
        return _integer_efficacy_thresholds(increment_mass, budget)[0]

    if check:
        thresholds = np.stack([limits(alpha) for alpha in np.linspace(*interval, num=25)])
        nonmonotone = np.flatnonzero(np.any(np.diff(thresholds, axis=0) < 0, axis=0)) + 1
        if nonmonotone.size:
            warn(f"exact binomial efficacy bounds were not monotone in alpha at looks {nonmonotone.tolist()}",
                 RuntimeWarning, stacklevel=2)

    low, high = interval
    repeated = np.empty(len(sizes))
    at_repeated = np.empty(len(sizes), dtype=np.intp)
    for look, count in enumerate(tail_counts):
        if count <= limits(low)[look]:
            alpha = low
        elif count > limits(high)[look]:
            alpha = high
        else:
            _, boundary = _bracket_rejection(
                lambda log_alpha: count <= limits(np.exp(log_alpha))[look],
                np.log(low), np.log(high), tolerance, max_iterations,
            )
            alpha = np.exp(boundary)
        repeated[look] = alpha
        at_repeated[look] = limits(alpha)[look]
    if reflect:
        at_repeated = sizes - at_repeated
    return BinomialRepeatedPValues(repeated, np.minimum.accumulate(repeated), at_repeated)


def _efficacy(odds_component, complement, ratio):
    with np.errstate(divide="ignore", over="ignore"):
        return 1 - (np.asarray(odds_component) / complement) / ratio


def binomial_efficacy_confidence_interval(
    events: int,
    total_events: int,
    *,
    allocation_ratio: float = 1.0,
    confidence_level: float = 0.95,
    alternative: Literal["two.sided", "lower", "upper"] = "two.sided",
) -> BinomialEfficacyInterval:
    """Transform fixed-look Clopper–Pearson limits to relative efficacy."""
    sizes, counts = _observed_counts([total_events], [events])
    ratio = _positive_real(allocation_ratio, "allocation_ratio")
    tail = 1 - _open_probability(confidence_level, "confidence_level")
    if alternative not in ("two.sided", "lower", "upper"):
        raise ValueError("alternative must be 'two.sided', 'lower', or 'upper'")
    if alternative == "two.sided":
        tail /= 2
    x, other = counts[0], sizes[0] - counts[0]
    # Use the mirrored lower beta quantile when estimating the upper
    # event-probability limit so the complement is accurate near one.
    lower_p = beta.ppf(tail, x, other + 1) if x > 0 and alternative != "lower" else 0
    upper_complement = beta.ppf(tail, other, x + 1) if other > 0 and alternative != "upper" else 0
    return BinomialEfficacyInterval(
        float(_efficacy(x, other, ratio)),
        float(_efficacy(1 - upper_complement, upper_complement, ratio)),
        float(_efficacy(lower_p, 1 - lower_p, ratio)),
    )


def _upper_probability_limits(sizes, counts, spend_limit, tolerance, max_iterations):
    edge = np.sqrt(np.finfo(float).eps)
    low, high = edge, 1 - edge

    @cache
    def rejects(probability):
        boundaries, _ = _integer_efficacy_thresholds(_increment_masses(sizes, probability), spend_limit)
        return counts <= boundaries

    limits = np.empty(len(sizes))
    for look in range(len(sizes)):
        if rejects(low)[look]:
            limits[look] = 0
        elif not rejects(high)[look]:
            limits[look] = 1
        else:
            limits[look], _ = _bracket_rejection(
                lambda probability: rejects(probability)[look], low, high, tolerance, max_iterations,
            )
    return limits


def binomial_efficacy_confidence_intervals(
    sample_sizes: ArrayLike,
    events: ArrayLike,
    *,
    allocation_ratio: float = 1.0,
    confidence_level: float = 0.95,
    planned_final_events: float | None = None,
    spending_times: ArrayLike | None = None,
    spending: str | SpendingFunction = "hsd",
    parameter: float | None = None,
    tolerance: float = 1e-8,
    max_iterations: int = 100,
) -> BinomialEfficacyIntervals:
    """Invert both exact spending tails and intersect the intervals over looks."""
    sizes, counts = _observed_counts(sample_sizes, events)
    times = _spending_inputs(sizes, planned_final_events, spending_times, parameter)
    ratio = _positive_real(allocation_ratio, "allocation_ratio")
    tail_alpha = (1 - _open_probability(confidence_level, "confidence_level")) / 2
    tolerance = _positive_real(tolerance, "tolerance")
    max_iterations = _iteration_limit(max_iterations)
    budget = _spending_limit(tail_alpha, times, spending, parameter)
    other = sizes - counts
    upper = _upper_probability_limits(sizes, counts, budget, tolerance, max_iterations)
    mirror = _upper_probability_limits(sizes, other, budget, tolerance, max_iterations)
    lower_efficacy = _efficacy(upper, 1 - upper, ratio)
    upper_efficacy = _efficacy(1 - mirror, mirror, ratio)
    return BinomialEfficacyIntervals(
        _efficacy(counts, other, ratio),
        RepeatedConfidenceIntervals(lower_efficacy, upper_efficacy),
        RepeatedConfidenceIntervals(np.maximum.accumulate(lower_efficacy), np.minimum.accumulate(upper_efficacy)),
    )
