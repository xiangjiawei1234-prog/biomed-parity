"""Median estimates from exact binomial spending at the completed reviews."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logit
from scipy.stats import beta

from .group_sequential_binomial import (
    _increment_masses,
    _integer_efficacy_thresholds,
    _integer_vector,
    _stage_count_probabilities,
    _thresholds,
)
from .group_sequential_binomial_inference import (
    SpendingFunction,
    _bracket_rejection,
    _iteration_limit,
    _positive_real,
    _spending_limit,
)
from .group_sequential_inference import _numeric_vector


@dataclass(frozen=True)
class BinomialMedianEstimate:
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    median_unbiased: NDArray[np.float64]


@dataclass(frozen=True)
class BinomialMedianEstimates:
    estimate: NDArray[np.float64]
    repeated: BinomialMedianEstimate
    sequential: BinomialMedianEstimate
    spending_times: NDArray[np.float64]
    scale: str


def _review_times(sizes, planned_final_events, spending_times, final_review):
    if spending_times is None:
        planned = (max(int(sizes[-1]), 1) if planned_final_events is None
                   else _positive_real(planned_final_events, "planned_final_events"))
        times = sizes / planned
    else:
        times = _numeric_vector(spending_times, "spending_times")
        if times.shape != sizes.shape or times[0] < 0 or np.any(np.diff(times) < 0):
            raise ValueError("spending_times must be nonnegative and nondecreasing, with one value per review")
    times = np.minimum(times, 1.)
    if final_review is not None:
        if (not isinstance(final_review, Integral) or isinstance(final_review, (bool, np.bool_))
                or not 1 <= final_review <= len(times)):
            raise ValueError("final_review must identify a completed one-based review")
        times[final_review - 1:] = 1.
    return times


def _last_accepted_probability(sizes, budget, count, tolerance, max_iterations):
    if count == sizes[-1]:
        return 1.
    edge = np.sqrt(np.finfo(float).eps)
    if _integer_efficacy_thresholds(_increment_masses(sizes, 1 - edge), budget)[0][-1] < count:
        return 1.

    # The marginal probability bounds the cumulative crossing probability from
    # below for a boundary at count. An incremental budget can pay for that
    # boundary by itself when its marginal probability is sufficiently small.
    left = np.clip(beta.isf(budget[-1], count + 1, sizes[-1] - count) - tolerance, edge, 1 - edge)
    incremental = np.diff(budget, prepend=0)
    possible = (sizes > count) & (incremental > 0)
    marginal = beta.isf(incremental[possible], count + 1, sizes[possible] - count)
    right = np.clip(np.min(marginal, initial=1.) + tolerance, left, 1 - edge)

    increments = np.diff(sizes, prepend=0)
    support = [np.arange(size + 1) for size in increments]
    no_upper = sizes + 1
    event_time = {}

    def next_event(boundaries, probability):
        cut = right
        for index, boundary in enumerate(boundaries):
            if boundary + 1 >= sizes[index]:
                continue
            end = index + 1
            candidate = (*boundaries[:index], boundary + 1)
            if candidate not in event_time:
                def within_budget(p):
                    masses = _stage_count_probabilities(
                        increments[:end], support[:end], candidate, no_upper[:end], p, 0,
                    )
                    return sum(mass[:rejected].sum() for mass, _, rejected, _ in masses) <= budget[index]

                if within_budget(right):
                    event_time[candidate] = _bracket_rejection(
                        within_budget, probability, right, tolerance / 4, max_iterations,
                    )[1]
                else:
                    event_time[candidate] = np.inf
            cut = min(cut, max(event_time[candidate], probability))
        return cut

    probability = float(left)
    supremum = probability
    while probability < right:
        boundaries, _ = _integer_efficacy_thresholds(_increment_masses(sizes, probability), budget)
        cut = next_event(boundaries, probability)
        if boundaries[-1] < count:
            supremum = cut
        # Recompute the complete greedy path after each event. An earlier
        # boundary increase may decrease a later boundary by spending more.
        probability = min(right, max(np.nextafter(probability, right), cut + tolerance / 8))
    return supremum


def binomial_efficacy_median_estimates(
    sample_sizes: ArrayLike,
    events: ArrayLike,
    *,
    allocation_ratio: float = 1.,
    planned_final_events: float | None = None,
    spending_times: ArrayLike | None = None,
    final_review: int | None = None,
    spending: str | SpendingFunction = "hsd",
    parameter: float | None = None,
    scale: Literal["efficacy", "HR"] = "efficacy",
    tolerance: float = 1e-8,
    max_iterations: int = 100,
) -> BinomialMedianEstimates:
    """Compute approximate median-unbiased estimates by inverting exact tails.

    Both tails spend one half. Estimates are the midpoints of the corresponding
    bounds on the log hazard-ratio scale. The sequential bounds retain the
    strongest bounds observed so far. Reviews can have zero or unchanged counts.
    """
    sizes = _integer_vector(sample_sizes, "sample_sizes")
    counts = _thresholds(events, "events", sizes, lower=True)
    if sizes[0] < 0 or counts[0] < 0 or np.any(np.diff(counts) < 0) or np.any(np.diff(sizes - counts) < 0):
        raise ValueError("both experimental and control cumulative event counts must be nondecreasing and nonnegative")
    if scale not in ("efficacy", "HR"):
        raise ValueError("scale must be efficacy or HR")
    ratio = _positive_real(allocation_ratio, "allocation_ratio")
    tolerance = _positive_real(tolerance, "tolerance")
    max_iterations = _iteration_limit(max_iterations)
    if parameter is not None and (not isinstance(parameter, Real) or not np.isfinite(parameter)):
        raise ValueError("parameter must be a finite real number")
    times = _review_times(sizes, planned_final_events, spending_times, final_review)
    budget = _spending_limit(.5, times, spending, parameter)

    def probability_limits(observed):
        return np.array([
            _last_accepted_probability(sizes[:end], budget[:end], count, tolerance, max_iterations)
            for end, count in enumerate(observed, start=1)
        ])

    log_ratio = np.log(ratio)
    lower = -logit(probability_limits(sizes - counts)) - log_ratio
    upper = logit(probability_limits(counts)) - log_ratio
    raw = np.divide(counts, sizes - counts, out=np.full(sizes.size, np.inf), where=sizes != counts)
    raw[sizes == 0] = np.nan

    def convert(log_lower, log_upper):
        with np.errstate(invalid="ignore", over="ignore", under="ignore"):
            midpoint = np.exp((log_lower + log_upper) / 2)
            low_hr, high_hr = np.exp(log_lower), np.exp(log_upper)
        if scale == "efficacy":
            return BinomialMedianEstimate(1 - high_hr, 1 - low_hr, 1 - midpoint)
        return BinomialMedianEstimate(low_hr, high_hr, midpoint)

    with np.errstate(over="ignore"):
        estimate = raw / ratio
    if scale == "efficacy":
        estimate = 1 - estimate
    return BinomialMedianEstimates(
        estimate, convert(lower, upper),
        convert(np.maximum.accumulate(lower), np.minimum.accumulate(upper)), times, scale,
    )
