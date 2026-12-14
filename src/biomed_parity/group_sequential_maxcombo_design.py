"""Enrollment and event targets for fixed-calendar MaxCombo trials."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from ._group_sequential_accrual import _bounded_design, _mixed_accrual
from .group_sequential_maxcombo import (
    MaxComboInformation, MaxComboPower, _MaximumDistribution, _maximum_crossings,
    maxcombo_information, maxcombo_power,
)
from .group_sequential_spending import FutilitySpending, _testing_mask
from .group_sequential_survival import (
    SurvivalTrial, _integer_accrual_multiplier, _scalar, _validate_enrollment_multiple, _with_accrual_scale,
)
from .group_sequential_weighted_logrank import FlemingHarringtonWeight


@dataclass(frozen=True)
class MaxComboDesign:
    """Scaled accrual plan, expected counts and operating characteristics."""

    trial: SurvivalTrial
    accrual_multiplier: float
    information: MaxComboInformation
    operating_characteristics: MaxComboPower
    target_power: float
    planned_enrollment: int | None = None

    @property
    def sample_size(self) -> float:
        """Expected cumulative enrollment by the final analysis."""
        return float(self.information.counts.total_enrollment[-1])

    @property
    def event_targets(self) -> NDArray[np.float64]:
        """Expected cumulative alternative events at the supplied calendar looks."""
        return self.information.counts.total_events

    @property
    def power(self) -> float:
        return self.operating_characteristics.power


def _solve_scale(info, operating, target, convention, max_points, tolerance, enrollment_multiple):
    fractions = operating.alternative.information_fractions
    upper = operating.upper_boundaries
    lower = operating.lower_boundaries
    enabled = ~(np.isneginf(lower) & np.isposinf(upper))
    look, _ = np.nonzero(info.active)
    drift = np.where(enabled[look], info.drift, 0.)
    if convention == "gsdesign2":
        enrollment = info.counts.total_enrollment / info.planned_enrollment
        drift *= np.sqrt(enrollment[look]) * np.sqrt(enrollment[-1])
    largest = np.max(drift, initial=0.)
    if largest <= 0:
        raise ValueError("sample-size search requires positive drift at a monitored analysis")
    baseline_enrollment = info.counts.total_enrollment[-1]

    if np.any(drift < 0):
        def fixed_power(shift):
            # An infinite positive component puts that look's maximum above
            # every finite boundary while leaving disabled boundaries intact.
            saturated = np.zeros(upper.size, dtype=bool)
            saturated[look[np.isposinf(shift)]] = True
            shifted_lower = np.where(saturated & np.isfinite(lower), -np.inf, lower)
            shifted_upper = np.where(saturated & np.isfinite(upper), -np.inf, upper)
            means = np.where(saturated[look], 0., shift)
            distribution = _MaximumDistribution(info.active, means, info.covariance, max_points, tolerance)
            return _maximum_crossings(distribution, fractions, shifted_lower, shifted_upper).upper_total

        return _mixed_accrual(
            drift, fixed_power, target, baseline_enrollment, enrollment_multiple,
            probability_tolerance=tolerance, strength_tolerance=max(1e-8, tolerance),
        )

    positive = np.zeros(info.active.shape, dtype=bool)
    positive[info.active] = drift > 0
    positive_look = positive.any(axis=1)
    limiting_lower = np.where(positive_look & np.isfinite(lower), -np.inf, lower)
    limiting_upper = np.where(positive_look & np.isfinite(upper), -np.inf, upper)

    base = _MaximumDistribution(info.active, np.zeros_like(drift), info.covariance, max_points, tolerance)
    limiting_power = _maximum_crossings(base, fractions, limiting_lower, limiting_upper).upper_total
    if target >= limiting_power:
        raise ValueError("the stopping boundaries cannot attain the target power at finite enrollment")
    if _maximum_crossings(base, fractions, lower, upper).upper_total >= target:
        raise ValueError("target power must exceed the efficacy probability at zero drift")
    direction = drift / largest

    def power_gap(strength):
        distribution = _MaximumDistribution(info.active, direction * strength, info.covariance, max_points, tolerance)
        return _maximum_crossings(distribution, fractions, lower, upper).upper_total - target

    high = 1.
    while power_gap(high) < 0:
        high *= 2
        if not np.isfinite(high):
            raise ValueError("the stopping boundaries do not give a finite sample size")
    root = brentq(power_gap, 0., high, xtol=1e-8)
    with np.errstate(over="ignore", under="ignore"):
        multiplier = np.square(root / largest)
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("the required accrual multiplier is outside the representable range")
    return _integer_accrual_multiplier(multiplier, baseline_enrollment, enrollment_multiple)


def _alternative_scale(info, options, target, multiple):
    """Recompute alternative lower spending and any binding alpha spending."""
    # The final lower crossing follows final efficacy. It cannot affect
    # power and its integral need only be computed in the returned design.
    mask = _testing_mask(options["test_futility"], len(info.analysis_times), "test_futility").copy()
    mask[-1] = False
    search = dict(options, test_futility=mask)
    initial = maxcombo_power(replace(info, mean_score=np.zeros_like(info.mean_score)), **search)
    if not options["binding"]:
        search["upper_boundaries"] = initial.upper_boundaries
    look, _ = np.nonzero(info.active)
    largest = np.max(info.drift[np.isfinite(initial.upper_boundaries[look])], initial=0.)
    if largest <= 0:
        raise ValueError("sample-size search requires positive drift at a monitored analysis")
    base = info.counts.total_enrollment[-1]

    def gap(strength):
        # Multiplying the score mean alone gives the same standardized
        # Gaussian shifts as multiplying all event moments by strength².
        shifted = replace(info, mean_score=info.mean_score * (strength / largest))
        return maxcombo_power(shifted, **search).power - target

    if initial.power >= target:
        raise ValueError("target power must exceed the efficacy probability at zero drift")
    low, high = 0., 1.
    for _ in range(80):
        if gap(high) >= 0:
            break
        low, high = high, 2 * high
    else:
        raise ValueError("the stopping boundaries cannot attain the target power")
    root = brentq(gap, low, high, xtol=max(1e-8, options["integration_tolerance"]))
    multiplier = (root / largest) ** 2
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("the required accrual multiplier is outside the representable range")
    return _integer_accrual_multiplier(multiplier, base, multiple)


def maxcombo_design(
    trial: SurvivalTrial,
    weights: Iterable[FlemingHarringtonWeight],
    *,
    analysis_times: ArrayLike,
    hazard_ratios: ArrayLike | None = None,
    active: ArrayLike | None = None,
    upper_boundaries: ArrayLike | None = None,
    lower_boundaries: ArrayLike | None = None,
    futility_spending: FutilitySpending | None = None,
    test_futility: bool | ArrayLike = True,
    spending_fractions: ArrayLike | None = None,
    alpha: float = 0.025,
    beta: float = 0.20,
    spending: str = "hsd",
    parameter: float | None = None,
    binding: bool = False,
    convention: Literal["separate", "gsdesign2"] = "separate",
    max_points: int = 1_000_000,
    integration_tolerance: float = 1e-7,
    enrollment_multiple: int | None = None,
    max_enrollment: int | None = None,
) -> MaxComboDesign:
    """Find a common accrual-rate multiplier for power at fixed calendar looks.

    The timing, component weights, hazard and dropout rates stay fixed.
    Score covariance scales directly with enrollment; standardized means
    scale with its square root. Mixed-sign drift is searched with fixed
    boundaries for the first feasible enrollment. With an enrollment_multiple,
    select the first feasible whole multiple and recompute the projections.
    Null futility spending has enrollment-independent boundaries and can be
    calibrated before the search. Alternative spending is recalibrated
    at every candidate enrollment and after rounding.
    With max_enrollment and enrollment_multiple, evaluate all allowed
    sizes in ascending order up to the inclusive limit and stop at the
    first success, even when the power curve is nonmonotone.
    """
    _validate_enrollment_multiple(enrollment_multiple)
    beta = _scalar(beta, "beta", positive=True)
    target = 1 - beta
    if not 0 < target < 1:
        raise ValueError("beta must be in (0, 1) and yield a representable target power")
    dynamic = isinstance(futility_spending, FutilitySpending) and futility_spending.hypothesis == "alternative"
    baseline = maxcombo_information(
        trial, weights, analysis_times=analysis_times, hazard_ratios=hazard_ratios, active=active,
    )
    power_options = dict(
        lower_boundaries=lower_boundaries, spending_fractions=spending_fractions,
        futility_spending=futility_spending, test_futility=test_futility,
        binding=binding, convention=convention, max_points=max_points, integration_tolerance=integration_tolerance,
    )

    def design_at(multiplier, enrollment):
        with np.errstate(over="ignore", under="ignore"):
            scaled_trial = _with_accrual_scale(trial, multiplier)
        information = maxcombo_information(
            scaled_trial, baseline.weights, analysis_times=baseline.analysis_times,
            hazard_ratios=hazard_ratios, active=baseline.active,
        )
        achieved = maxcombo_power(information, **power_options)
        return MaxComboDesign(scaled_trial, multiplier, information, achieved, target, enrollment)

    if dynamic or max_enrollment is not None:
        power_options.update(upper_boundaries=upper_boundaries, alpha=alpha, spending=spending, parameter=parameter)
    if max_enrollment is not None:
        return _bounded_design(
            design_at, target, baseline.counts.total_enrollment[-1], enrollment_multiple, max_enrollment,
        )
    if dynamic:
        multiplier, enrollment = _alternative_scale(baseline, power_options, target, enrollment_multiple)
    else:
        operating = maxcombo_power(
            baseline, upper_boundaries=upper_boundaries, alpha=alpha, spending=spending, parameter=parameter,
            **power_options,
        )
        multiplier, enrollment = _solve_scale(
            baseline, operating, target, convention, max_points, integration_tolerance, enrollment_multiple,
        )
        power_options["upper_boundaries"] = operating.upper_boundaries
    return design_at(multiplier, enrollment)
