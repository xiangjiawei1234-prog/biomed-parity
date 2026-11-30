"""Exact nonbinding spending designs for sequential binomial event counts."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit
from scipy.stats import binom

from .group_sequential import _information_vector
from .group_sequential_binomial import (
    BinomialHarmProbabilities, _increment_masses, _integer_efficacy_thresholds, _open_probability,
    _propagate, _sample_sizes,
)
from .group_sequential_spending import SpendingFunction, _cumulative_spending, _testing_mask
from .group_sequential_survival import GroupSequentialSurvivalDesign


@dataclass(frozen=True)
class BinomialSpendingDesign:
    """Event-count cutoffs, calibration budgets, and exact operating characteristics."""

    test_type: int
    sample_sizes: NDArray[np.intp]
    efficacy_boundaries: NDArray[np.intp]
    futility_boundaries: NDArray[np.intp]
    harm_boundaries: NDArray[np.intp]
    cumulative_alpha: NDArray[np.float64]
    cumulative_lower_spending: NDArray[np.float64] | None
    cumulative_harm_spending: NDArray[np.float64] | None
    achieved_alpha: NDArray[np.float64]
    achieved_lower_spending: NDArray[np.float64] | None
    achieved_harm_spending: NDArray[np.float64] | None
    operating_characteristics: BinomialHarmProbabilities

    @property
    def power(self) -> float:
        """Probability of crossing efficacy under the alternative."""
        return float(self.operating_characteristics.lower_total[1])


class _IncompatibleFutilityBoundary(ValueError):
    pass


def _event_spending_times(values, fallback, max_spend, name):
    times = np.asarray(fallback if values is None else values)
    if (times.shape != fallback.shape or times.dtype.kind not in "iuf" or not np.isfinite(times).all()
            or times[0] <= 0 or np.any(np.diff(times) <= 0) or np.count_nonzero(times >= 1) > 1):
        raise ValueError(f"{name} must strictly increase and reach 1 only at the last analysis")
    times = np.minimum(times, 1.)
    if max_spend:
        times[-1] = 1.
    return times


def _eligible_spending(times, tested, budget, family, parameter, name):
    cumulative = _cumulative_spending(times, None, budget, name, family, parameter, maximum=1.)
    latest = np.maximum.accumulate(np.where(tested, np.arange(len(tested)), -1))
    return np.r_[0., cumulative][latest + 1]


def _upper_cutoff(probability, lower, upper, target, spent, tolerance):
    tail = np.r_[np.cumsum(probability[::-1])[::-1], 0.]
    admissible = target * (1 + tolerance) - spent
    candidates = tail[lower:upper + 1]
    return min(upper, lower + int(np.searchsorted(-candidates, -admissible, side="left")))


def _continue(probability, efficacy, upper):
    probability[:efficacy + 1] = 0.
    probability[upper:] = 0.
    return probability


def _lower_stops(
    sizes, efficacy, null, alternative, test_type, lower_target, harm_target, test_futility,
    test_harm, complete_null_spending,
):
    lower_increment = _increment_masses(sizes, null if test_type == 6 else alternative)
    harm_increment = _increment_masses(sizes, null) if test_type == 8 else None
    futility, harm = sizes + 1, sizes + 1
    lower_spent = harm_spent = 0.
    lower_remaining, harm_remaining = np.ones(1), np.ones(1)
    for i, size in enumerate(sizes):
        lower_mass = np.convolve(lower_remaining, lower_increment[i])
        minimum, maximum = int(efficacy[i] + 1), int(size + 1)
        if test_type != 8 and i:
            minimum = max(minimum, futility[i - 1])
            maximum = min(maximum, size - sizes[i - 1] + futility[i - 1])
        if minimum > maximum:
            raise _IncompatibleFutilityBoundary(f"no compatible integer futility boundary at analysis {i + 1}")
        if not test_futility[i]:
            futility[i] = maximum
        elif complete_null_spending and i == len(sizes) - 1:
            futility[i] = minimum
        else:
            tolerance = 1e-10 if test_type in (6, 8) else 64 * np.finfo(float).eps
            futility[i] = _upper_cutoff(
                lower_mass, minimum, maximum, lower_target[i], lower_spent, tolerance,
            )
        if harm_increment is not None:
            harm_mass = np.convolve(harm_remaining, harm_increment[i])
            if test_harm[i]:
                first = futility[i] if test_futility[i] else minimum
                harm[i] = _upper_cutoff(harm_mass, first, maximum, harm_target[i], harm_spent, 1e-10)
            harm_spent += harm_mass[harm[i]:].sum()
            harm_remaining = _continue(harm_mass, efficacy[i], harm[i])
        stopping = min(futility[i], harm[i])
        lower_spent += lower_mass[stopping:].sum()
        lower_remaining = _continue(lower_mass, efficacy[i], stopping)
    return futility, harm


def binomial_spending_design(
    sample_sizes: ArrayLike,
    null_probability: float,
    alternative_probability: float,
    *,
    test_type: Literal[1, 4, 6, 8] = 4,
    alpha: float = .025,
    beta: float = .1,
    astar: float | None = None,
    efficacy_spending: str | SpendingFunction = "ldof",
    efficacy_parameter: float | None = None,
    lower_spending: str | SpendingFunction = "hsd",
    lower_parameter: float | None = -2.,
    harm_spending: str | SpendingFunction = "hsd",
    harm_parameter: float | None = -4.,
    efficacy_timing: ArrayLike | None = None,
    lower_timing: ArrayLike | None = None,
    harm_timing: ArrayLike | None = None,
    planned_events: int | None = None,
    max_spend: bool = False,
    test_efficacy: bool | ArrayLike = True,
    test_futility: bool | ArrayLike = True,
    test_harm: bool | ArrayLike = True,
) -> BinomialSpendingDesign:
    """Calibrate nonrandomized event-count cutoffs at fixed analysis sizes.

    Efficacy rejects for small counts and its nonbinding calibration
    ignores all large-count stops. Test type 1 only calibrates efficacy.
    Type 4 calibrates alternative-based futility, type 6 calibrates the
    large-count stop under the null, and type 8 calibrates alternative
    futility plus a null-based harm boundary on a separate monitoring path.
    The returned upper-stop probabilities classify harm and futility
    exclusively on the main trial path.
    """
    sizes = _sample_sizes(sample_sizes)
    null = _open_probability(null_probability, "null_probability")
    alternative = _open_probability(alternative_probability, "alternative_probability")
    if isinstance(test_type, (bool, np.bool_)) or not isinstance(test_type, Integral) or test_type not in (1, 4, 6, 8):
        raise ValueError("test_type must be 1, 4, 6, or 8")
    alpha = _open_probability(alpha, "alpha")
    if test_type in (4, 8):
        beta = _open_probability(beta, "beta")
    if not isinstance(max_spend, (bool, np.bool_)):
        raise ValueError("max_spend must be Boolean")
    if planned_events is None:
        planned_events = int(sizes[-1])
    if isinstance(planned_events, (bool, np.bool_)) or not isinstance(planned_events, Integral) or planned_events <= 0:
        raise ValueError("planned_events must be a positive integer")
    if test_type in (6, 8):
        astar = 1 - alpha if astar is None else _open_probability(astar, "astar")
        if not isinstance(astar, Real) or not 0 < astar <= 1 - alpha:
            raise ValueError("astar must not exceed 1 - alpha")
    efficacy_tested = _testing_mask(test_efficacy, len(sizes), "test_efficacy")
    futility_tested = _testing_mask(test_futility, len(sizes), "test_futility")
    harm_tested = _testing_mask(test_harm, len(sizes), "test_harm")
    fractions = sizes / planned_events
    upper_time = _event_spending_times(efficacy_timing, fractions, max_spend, "efficacy_timing")
    alpha_target = _eligible_spending(upper_time, efficacy_tested, alpha, efficacy_spending, efficacy_parameter, "alpha")
    efficacy, attained_alpha = _integer_efficacy_thresholds(
        _increment_masses(sizes, null), alpha_target * (1 + 64 * np.finfo(float).eps), testing=efficacy_tested,
    )
    lower_target = harm_target = None
    futility, harm = sizes + 1, sizes + 1
    if test_type != 1:
        lower_time = _event_spending_times(lower_timing, upper_time, max_spend, "lower_timing")
        lower_budget = astar if test_type == 6 else beta
        lower_target = _eligible_spending(lower_time, futility_tested, lower_budget, lower_spending, lower_parameter,
                                          "lower budget")
        if test_type == 8:
            harm_time = _event_spending_times(harm_timing, lower_time, max_spend, "harm_timing")
            harm_target = _eligible_spending(harm_time, harm_tested, astar, harm_spending, harm_parameter, "harm budget")
        complete = test_type == 6 and lower_time[-1] == 1 and np.isclose(astar, 1 - alpha, atol=0, rtol=1e-7)
        futility, harm = _lower_stops(
            sizes, efficacy, null, alternative, test_type, lower_target, harm_target, futility_tested, harm_tested,
            complete,
        )
    working = _propagate(sizes, efficacy, np.minimum(futility, harm), np.array([null, alternative]), harm=harm)
    achieved_lower = np.cumsum(working.upper[:, int(test_type != 6)]) if test_type != 1 else None
    achieved_harm = None
    if test_type == 8:
        monitor = _propagate(sizes, efficacy, harm, np.array([null]))
        achieved_harm = np.cumsum(monitor.upper[:, 0])
    return BinomialSpendingDesign(
        int(test_type), sizes, efficacy, futility, harm, alpha_target, lower_target, harm_target,
        attained_alpha, achieved_lower, achieved_harm, working,
    )


def _most_powerful_binomial_test(size, null, alternative, alpha):
    cutoff = int(binom.ppf(alpha, size, null))
    below = binom.cdf(cutoff - 1, size, null)
    at_cutoff = binom.pmf(cutoff, size, null)
    fraction = np.clip((alpha - below) / at_cutoff, 0., 1.) if at_cutoff > 0 else 0.
    return float(binom.cdf(cutoff - 1, size, alternative) + fraction * binom.pmf(cutoff, size, alternative))


def binomial_spending_from_survival(
    design: GroupSequentialSurvivalDesign,
    *,
    observed_events: ArrayLike | None = None,
    **spending_overrides,
) -> BinomialSpendingDesign:
    """Convert a proportional-hazards survival plan to exact event-count boundaries.

    Use observed cumulative event counts when supplied. Otherwise, round
    planned counts to the nearest integer with ties upward. Inherit the
    survival plan's alpha, beta, and spending families unless overridden.
    """
    if not isinstance(design, GroupSequentialSurvivalDesign):
        raise ValueError("design must be a GroupSequentialSurvivalDesign")
    targets = np.asarray(design.event_targets)
    planned = np.floor(targets + .5).astype(np.intp)
    counts = _sample_sizes(planned if observed_events is None else observed_events)
    if (len(planned) == 1) != (len(counts) == 1):
        raise ValueError("a fixed plan requires one analysis; a sequential plan requires at least two")
    monitoring = design._monitoring
    if monitoring is None:
        if "test_type" not in spending_overrides:
            raise ValueError("specify test_type for a survival plan without stored monitoring settings")
        defaults = {}
    else:
        defaults = dict(test_type=monitoring.test_type, alpha=monitoring.alpha, beta=monitoring.beta,
                        efficacy_spending=monitoring.spending, efficacy_parameter=monitoring.parameter,
                        lower_spending=monitoring.futility_spending, lower_parameter=monitoring.futility_parameter)
        if monitoring.astar is not None:
            defaults["astar"] = monitoring.astar
        if monitoring.harm_spending is not None:
            defaults.update(harm_spending=monitoring.harm_spending, harm_parameter=monitoring.harm_parameter)
    options = defaults | {"planned_events": int(planned[-1])} | spending_overrides
    if options["test_type"] not in (1, 4, 6, 8):
        raise ValueError("exact conversion requires nonbinding test type 1, 4, 6, or 8")
    log_ratio = np.log(design.trial.allocation_ratio)
    null = float(expit(log_ratio + np.log(design.trial.null_hazard_ratio)))
    alternative = float(expit(log_ratio + np.log(design.trial.hazard_ratio)))
    return binomial_spending_design(counts, null, alternative, **options)


def binomial_spending_sample_size(
    information_fractions: ArrayLike,
    null_probability: float,
    alternative_probability: float,
    *,
    maximum_events: int,
    minimum_events: int = 1,
    target_power: float | None = None,
    **spending_options,
) -> BinomialSpendingDesign:
    """Find the smallest final event count meeting a power target within the search range.

    Analysis counts use nearest integer rounding with ties upward. Counts
    must be distinct and positive. Each candidate recalibrates its own
    exact thresholds, since power need not be monotone in the integer count.
    The randomized fixed-sample Neyman–Pearson test gives a lower bound on
    the required count. A candidate's final count is its planned count.
    """
    fractions = _information_vector(information_fractions)
    null = _open_probability(null_probability, "null_probability")
    alternative = _open_probability(alternative_probability, "alternative_probability")
    if alternative >= null:
        raise ValueError("sample-size planning requires an alternative probability below the null")
    if any(isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral)
           for n in (maximum_events, minimum_events)) or not 1 <= minimum_events <= maximum_events:
        raise ValueError("event-count limits must be positive ordered integers")
    if "planned_events" in spending_options:
        raise ValueError("each candidate sets planned_events to its final count; use spending times for early spending")
    alpha = _open_probability(spending_options.get("alpha", .025), "alpha")
    if target_power is None:
        target_power = 1 - _open_probability(spending_options.get("beta", .1), "beta")
    target_power = _open_probability(target_power, "target_power")
    attainable = target_power - 1e-12
    if _most_powerful_binomial_test(maximum_events, null, alternative, alpha) < attainable:
        raise ValueError("even the randomized fixed-sample test cannot attain the target within maximum_events")
    first, last = max(minimum_events, len(fractions)), maximum_events
    while first < last:
        count = (first + last) // 2
        if _most_powerful_binomial_test(count, null, alternative, alpha) >= attainable:
            last = count
        else:
            first = count + 1
    for count in range(first, maximum_events + 1):
        sizes = np.floor(fractions * count + .5).astype(np.intp)
        if sizes[0] < 1 or np.any(np.diff(sizes) <= 0):
            continue
        try:
            design = binomial_spending_design(sizes, null, alternative, **spending_options)
        except _IncompatibleFutilityBoundary:
            continue
        if design.power >= target_power - 64 * np.finfo(float).eps:
            return design
    raise ValueError("no integer design meets the target power by maximum_events")
