"""Repeated and terminal inference for exact binomial efficacy monitoring."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from numbers import Integral, Real
from typing import Literal
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import rel_entr
from scipy.stats import beta

from ._group_sequential_binomial_inversion import (
    _bracket_rejection,
    _hull_probability_limits,
    _hull_repeated_pvalues,
)
from .group_sequential import _spending
from .group_sequential_binomial import (
    _check_threshold_order,
    _increment_masses,
    _integer_efficacy_thresholds,
    _integer_vector,
    _open_probability,
    _sample_sizes,
    _stage_count_probabilities,
    _thresholds,
)
from .group_sequential_inference import RepeatedConfidenceIntervals, RepeatedPValues, _increasing, _numeric_vector


SpendingFunction = Callable[[float, NDArray[np.float64]], ArrayLike]


@dataclass(frozen=True)
class BinomialRepeatedPValues(RepeatedPValues):
    """Repeated p-values, running minima and the integer limits at those p-values."""

    efficacy_boundaries: NDArray[np.intp]


@dataclass(frozen=True)
class BinomialTerminalPValue:
    """Point-null p-value evaluated on the planned stopping sample space."""

    p_value: float
    observed_probability: float
    stop_by_stage: NDArray[np.float64]
    tail_by_stage: NDArray[np.float64]
    ordering: str


@dataclass(frozen=True)
class BinomialStagewiseInterval:
    """Exact stagewise confidence interval for the binomial probability."""

    estimate: float
    lower: float
    upper: float
    confidence_level: float


@dataclass(frozen=True)
class BinomialStagewiseMedian:
    """Half-tail bounds and their midpoint on the event probability scale."""

    lower: float
    upper: float
    median_unbiased: float


def _terminal_score(count, size, probability, ordering):
    if ordering == "mle":
        return count / size
    difference = count - size * probability
    if ordering == "score":
        return difference / np.sqrt(size * probability * (1 - probability))
    estimate = count / size
    divergence = rel_entr(estimate, probability) + rel_entr(1 - estimate, 1 - probability)
    return np.sign(difference) * np.sqrt(np.maximum(0., 2 * size * divergence))


def _terminal_plan(sample_sizes, lower_boundaries, upper_boundaries, stage, count):
    sizes = _sample_sizes(sample_sizes)
    lower = _thresholds(lower_boundaries, "lower_boundaries", sizes, lower=True)
    upper = _thresholds(upper_boundaries, "upper_boundaries", sizes)
    _check_threshold_order(lower, upper)
    if (not isinstance(stage, Integral) or isinstance(stage, (bool, np.bool_)) or not 1 <= stage <= len(sizes)
            or not isinstance(count, Integral) or isinstance(count, (bool, np.bool_)) or not 0 <= count <= sizes[stage - 1]):
        raise ValueError("stage and count must identify an in-range planned analysis and count")
    observed = int(stage) - 1
    if observed < len(sizes) - 1 and lower[observed] < count < upper[observed]:
        raise ValueError("the observed count does not stop the trial at the supplied stage")
    increment = np.diff(sizes, prepend=0)
    smallest = largest = 0
    for index in range(observed):
        smallest = max(smallest, lower[index] + 1)
        largest = min(largest + increment[index], upper[index] - 1)
        if smallest > largest:
            raise ValueError("the supplied stage cannot be reached under the planned stopping rules")
    if not smallest <= count <= largest + increment[observed]:
        raise ValueError("the supplied count cannot be reached under the planned stopping rules")
    return sizes, lower, upper, observed, increment


def binomial_terminal_pvalue(
    sample_sizes: ArrayLike,
    lower_boundaries: ArrayLike,
    upper_boundaries: ArrayLike,
    *,
    stage: int,
    count: int,
    probability: float,
    direction: Literal["lower", "upper"] = "lower",
    ordering: Literal["stagewise", "mle", "score", "signed_likelihood"] = "stagewise",
) -> BinomialTerminalPValue:
    """Calculate an exact one-sided p-value at a planned terminal outcome.

    ``stage`` is one-based. ``count`` is the binomial count at stopping.
    The complete planned design sets the sample space, including the last
    look and all active futility boundaries. Tied outcomes are included
    in the tail. ``probability`` specifies a simple null hypothesis.
    """
    sizes, lower, upper, observed, increment = _terminal_plan(sample_sizes, lower_boundaries, upper_boundaries, stage, count)
    if direction not in ("lower", "upper"):
        raise ValueError("direction must be lower or upper")
    if ordering not in ("stagewise", "mle", "score", "signed_likelihood"):
        raise ValueError("ordering must be stagewise, mle, score or signed_likelihood")
    if ordering in ("score", "signed_likelihood"):
        probability = _open_probability(probability, "probability")
    elif (not isinstance(probability, Real) or isinstance(probability, (bool, np.bool_))
            or not np.isfinite(probability) or not 0 <= probability <= 1):
        raise ValueError("probability must be in [0, 1]")
    final = len(sizes) - 1
    sign = -1 if direction == "lower" else 1

    def stage_zone(index, counts):
        if index == final:
            return np.ones_like(counts)
        efficacy = counts <= lower[index] if direction == "lower" else counts >= upper[index]
        return 2 * efficacy.astype(np.intp)

    if ordering == "stagewise":
        observed_zone = int(stage_zone(observed, np.asarray(count)))
    else:
        observed_score = sign * _terminal_score(count, sizes[observed], probability, ordering)
        tolerance = 16 * np.finfo(float).eps * max(1., abs(observed_score))
    total = np.zeros(len(sizes))
    tail = np.zeros(len(sizes))
    observed_probability = 0.
    support = [np.arange(size + 1) for size in increment]
    for index, (mass, offset, _, _) in enumerate(_stage_count_probabilities(increment, support, lower, upper, probability, 0)):
        counts = np.arange(offset, offset + len(mass))
        if index != final:
            stops = (counts <= lower[index]) | (counts >= upper[index])
            counts, mass = counts[stops], mass[stops]
        total[index] = mass.sum()
        if index == observed:
            observed_probability = float(mass[counts == count].sum())
        if ordering == "stagewise":
            zone = stage_zone(index, counts)
            preferred_stage = (index < observed and observed_zone == 2) or (index > observed and observed_zone == 0)
            preferred_count = (index == observed) & (sign * counts >= sign * count)
            selected = (zone > observed_zone) | ((zone == observed_zone) & (preferred_stage | preferred_count))
        else:
            score = sign * _terminal_score(counts, sizes[index], probability, ordering)
            selected = score >= observed_score - tolerance
        tail[index] = mass[selected].sum()
    return BinomialTerminalPValue(float(np.clip(tail.sum(), 0., 1.)), observed_probability, total, tail, ordering)


def _stagewise_limits(sample_sizes, lower_boundaries, upper_boundaries, stage, count, alpha, alternative):
    def tail(probability, direction):
        return binomial_terminal_pvalue(
            sample_sizes, lower_boundaries, upper_boundaries, stage=stage, count=count,
            probability=probability, direction=direction,
        ).p_value - alpha

    lower = 0.
    if alternative != "upper" and tail(0., "upper") < 0:
        lower = brentq(lambda probability: tail(probability, "upper"), 0., 1., xtol=5e-15)
    upper = 1.
    if alternative != "lower" and tail(1., "lower") < 0:
        upper = brentq(lambda probability: tail(probability, "lower"), 0., 1., xtol=5e-15)
    return lower, upper


def binomial_stagewise_confidence_interval(
    sample_sizes: ArrayLike,
    lower_boundaries: ArrayLike,
    upper_boundaries: ArrayLike,
    *,
    stage: int,
    count: int,
    confidence_level: float = .95,
    alternative: Literal["two-sided", "lower", "upper"] = "two-sided",
) -> BinomialStagewiseInterval:
    """Invert the planned stagewise stopping tails for a binomial probability.

    ``lower`` and ``upper`` request a one-sided lower or upper bound.
    ``two-sided`` allocates the same error probability to each tail.
    """
    confidence_level = _open_probability(confidence_level, "confidence_level")
    if alternative not in ("two-sided", "lower", "upper"):
        raise ValueError("alternative must be two-sided, lower or upper")
    alpha = (1 - confidence_level) / (2 if alternative == "two-sided" else 1)
    lower, upper = _stagewise_limits(
        sample_sizes, lower_boundaries, upper_boundaries, stage, count, alpha, alternative,
    )
    estimate = count / np.asarray(sample_sizes)[stage - 1]
    return BinomialStagewiseInterval(float(estimate), lower, upper, float(confidence_level))


def binomial_stagewise_median_estimate(
    sample_sizes: ArrayLike,
    lower_boundaries: ArrayLike,
    upper_boundaries: ArrayLike,
    *,
    stage: int,
    count: int,
) -> BinomialStagewiseMedian:
    """Use the midpoint of the discrete stagewise half-tail bounds."""
    lower, upper = _stagewise_limits(
        sample_sizes, lower_boundaries, upper_boundaries, stage, count, .5, "two-sided",
    )
    return BinomialStagewiseMedian(lower, upper, (lower + upper) / 2)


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


def _observed_counts(sample_sizes, events, *, allow_repeated=False):
    sizes = _integer_vector(sample_sizes, "sample_sizes") if allow_repeated else _sample_sizes(sample_sizes)
    counts = _thresholds(events, "events", sizes, lower=True)
    if sizes[0] < 0 or counts[0] < 0 or np.any(np.diff(counts) < 0) or np.any(np.diff(sizes - counts) < 0):
        raise ValueError("both experimental and control cumulative event counts must be nondecreasing and nonnegative")
    return sizes, counts


def _apply_final_review(times, final_review):
    if final_review is None:
        return times
    if (not isinstance(final_review, Integral) or isinstance(final_review, (bool, np.bool_))
            or not 1 <= final_review <= len(times)):
        raise ValueError("final_review must identify a completed one-based review")
    times = times.copy()
    times[final_review - 1:] = 1.
    return times


def _review_times(sizes, planned_final_events, spending_times, final_review):
    if spending_times is None:
        planned = (max(int(sizes[-1]), 1) if planned_final_events is None
                   else _positive_real(planned_final_events, "planned_final_events"))
        times = sizes / planned
    else:
        times = _numeric_vector(spending_times, "spending_times")
        if times.shape != sizes.shape or times[0] < 0 or np.any(np.diff(times) < 0):
            raise ValueError("spending_times must be nonnegative and nondecreasing, with one value per review")
    return _apply_final_review(np.minimum(times, 1.), final_review)


def _spending_inputs(sizes, planned_final_events, spending_times):
    if planned_final_events is None:
        planned = sizes[-1]
    else:
        planned = _positive_real(planned_final_events, "planned_final_events")
    if np.count_nonzero(sizes >= planned) > 1:
        raise ValueError("at most the final observed look may reach or exceed planned_final_events")
    times = sizes / planned if spending_times is None else _increasing(spending_times, "spending_times")
    if times.shape != sizes.shape or np.count_nonzero(times >= 1) > 1:
        raise ValueError("spending_times must contain one time per look and reach 1 only at the last look")
    return np.minimum(times, 1)


def _spending_inversion_inputs(sample_sizes, events, planned_final_events, spending_times, final_review, inversion):
    if inversion not in ("bisection", "hull"):
        raise ValueError("inversion must be bisection or hull")
    hull = inversion == "hull"
    sizes, counts = _observed_counts(sample_sizes, events, allow_repeated=hull)
    if hull:
        times = _review_times(sizes, planned_final_events, spending_times, final_review)
    else:
        times = _apply_final_review(_spending_inputs(sizes, planned_final_events, spending_times), final_review)
    return sizes, counts, times


def _spending_limit(alpha, times, spending, parameter):
    if parameter is not None and (not isinstance(parameter, Real) or not np.isfinite(parameter)):
        raise ValueError("parameter must be a finite real number")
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


def binomial_repeated_pvalues(
    sample_sizes: ArrayLike,
    events: ArrayLike,
    null_probability: float,
    *,
    planned_final_events: float | None = None,
    spending_times: ArrayLike | None = None,
    final_review: int | None = None,
    spending: str | SpendingFunction = "hsd",
    parameter: float | None = None,
    direction: Literal["lower", "upper"] = "lower",
    inversion: Literal["bisection", "hull"] = "bisection",
    search_interval: ArrayLike = (1e-20, 0.9999),
    tolerance: float = 1e-8,
    max_iterations: int = 100,
    check: bool = False,
) -> BinomialRepeatedPValues:
    """Invert discrete spending thresholds to recover one-sided repeated p-values.

    Counts refer to the experimental arm with lower-tail efficacy by default.
    For interim reporting, supply the planned final total, or an explicit
    spending schedule. Futility and harm stops play no role in this inversion.
    Hull inversion follows all changes in the integer boundaries, including
    intervals of renewed acceptance. It allows zero or unchanged event counts.
    For custom spending, provide a callable taking alpha and the spending times
    and returning cumulative budgets that are nondecreasing in alpha.
    """
    sizes, counts, times = _spending_inversion_inputs(
        sample_sizes, events, planned_final_events, spending_times, final_review, inversion,
    )
    p0 = _open_probability(null_probability, "null_probability")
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
    def spend_at(alpha):
        return _spending_limit(alpha, times, spending, parameter)

    @cache
    def limits(alpha):
        return _integer_efficacy_thresholds(increment_mass, spend_at(alpha))[0]

    if check:
        thresholds = np.stack([limits(alpha) for alpha in np.linspace(*interval, num=25)])
        nonmonotone = np.flatnonzero(np.any(np.diff(thresholds, axis=0) < 0, axis=0)) + 1
        if nonmonotone.size:
            warn(f"exact binomial efficacy bounds were not monotone in alpha at looks {nonmonotone.tolist()}",
                 RuntimeWarning, stacklevel=2)

    low, high = interval
    if inversion == "hull":
        repeated = _hull_repeated_pvalues(increment_mass, tail_counts, spend_at, low, high, tolerance, max_iterations)
    else:
        repeated = np.empty(len(sizes))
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
    at_repeated = np.array([limits(alpha)[look] for look, alpha in enumerate(repeated)])
    if reflect:
        at_repeated = sizes - at_repeated
    return BinomialRepeatedPValues(repeated, np.minimum.accumulate(repeated), at_repeated)


def _efficacy(odds_component, complement, ratio):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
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
    final_review: int | None = None,
    spending: str | SpendingFunction = "hsd",
    parameter: float | None = None,
    inversion: Literal["bisection", "hull"] = "bisection",
    tolerance: float = 1e-8,
    max_iterations: int = 100,
) -> BinomialEfficacyIntervals:
    """Invert both exact spending tails and intersect the intervals over looks.

    Hull inversion traces integer boundary changes, including any later
    return to acceptance. It supports zero or unchanged cumulative counts.
    The one-based final review spends the remaining budget at that review.
    """
    sizes, counts, times = _spending_inversion_inputs(
        sample_sizes, events, planned_final_events, spending_times, final_review, inversion,
    )
    ratio = _positive_real(allocation_ratio, "allocation_ratio")
    tail_alpha = (1 - _open_probability(confidence_level, "confidence_level")) / 2
    tolerance = _positive_real(tolerance, "tolerance")
    max_iterations = _iteration_limit(max_iterations)
    budget = _spending_limit(tail_alpha, times, spending, parameter)
    other = sizes - counts
    limits = _hull_probability_limits if inversion == "hull" else _upper_probability_limits
    upper = limits(sizes, counts, budget, tolerance, max_iterations)
    mirror = limits(sizes, other, budget, tolerance, max_iterations)
    lower_efficacy = _efficacy(upper, 1 - upper, ratio)
    upper_efficacy = _efficacy(1 - mirror, mirror, ratio)
    return BinomialEfficacyIntervals(
        _efficacy(counts, other, ratio),
        RepeatedConfidenceIntervals(lower_efficacy, upper_efficacy),
        RepeatedConfidenceIntervals(np.maximum.accumulate(lower_efficacy), np.minimum.accumulate(upper_efficacy)),
    )
