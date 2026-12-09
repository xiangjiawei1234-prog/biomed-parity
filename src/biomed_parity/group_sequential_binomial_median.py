"""Median estimates from exact binomial spending at the completed reviews."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logit

from ._group_sequential_binomial_inversion import _hull_probability_limits
from .group_sequential_binomial_inference import (
    SpendingFunction,
    _iteration_limit,
    _observed_counts,
    _positive_real,
    _review_times,
    _spending_limit,
)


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
    sizes, counts = _observed_counts(sample_sizes, events, allow_repeated=True)
    if scale not in ("efficacy", "HR"):
        raise ValueError("scale must be efficacy or HR")
    ratio = _positive_real(allocation_ratio, "allocation_ratio")
    tolerance = _positive_real(tolerance, "tolerance")
    max_iterations = _iteration_limit(max_iterations)
    times = _review_times(sizes, planned_final_events, spending_times, final_review)
    budget = _spending_limit(.5, times, spending, parameter)

    log_ratio = np.log(ratio)
    reflected = _hull_probability_limits(sizes, sizes - counts, budget, tolerance, max_iterations)
    lower = -logit(reflected) - log_ratio
    upper = logit(_hull_probability_limits(sizes, counts, budget, tolerance, max_iterations)) - log_ratio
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
