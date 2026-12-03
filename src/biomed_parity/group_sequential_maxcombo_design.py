"""Enrollment and event targets for fixed-calendar MaxCombo trials."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from .group_sequential_maxcombo import (
    MaxComboInformation, MaxComboPower, _MaximumDistribution, _maximum_crossings,
    maxcombo_information, maxcombo_power,
)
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


def _solve_scale(info, operating, target, convention, max_points, tolerance):
    fractions = operating.alternative.information_fractions
    upper = operating.upper_boundaries
    lower = operating.lower_boundaries
    enabled = ~(np.isneginf(lower) & np.isposinf(upper))
    look, _ = np.nonzero(info.active)
    drift = np.where(enabled[look], info.drift, 0.)
    if convention == "gsdesign2":
        enrollment = info.counts.total_enrollment / info.planned_enrollment
        drift *= np.sqrt(enrollment[look]) * np.sqrt(enrollment[-1])
    if np.any(drift < 0):
        raise ValueError("sample-size search requires nonnegative drift in all monitored components")
    largest = np.max(drift, initial=0.)
    if largest <= 0:
        raise ValueError("sample-size search requires positive drift at a monitored analysis")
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
    return float(multiplier)


def maxcombo_design(
    trial: SurvivalTrial,
    weights: Iterable[FlemingHarringtonWeight],
    *,
    analysis_times: ArrayLike,
    hazard_ratios: ArrayLike | None = None,
    active: ArrayLike | None = None,
    upper_boundaries: ArrayLike | None = None,
    lower_boundaries: ArrayLike | None = None,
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
) -> MaxComboDesign:
    """Find a common accrual-rate multiplier for power at fixed calendar looks.

    The timing, component weights, hazard and dropout rates stay fixed.
    Score covariance scales directly with enrollment; standardized means
    scale with its square root. Every monitored component must have
    nonnegative drift to make the sample-size objective monotone.
    With an enrollment_multiple, round enrollment up to a whole multiple
    before recomputing the projected events and stopping probabilities.
    """
    _validate_enrollment_multiple(enrollment_multiple)
    beta = _scalar(beta, "beta", positive=True)
    target = 1 - beta
    if not 0 < target < 1:
        raise ValueError("beta must be in (0, 1) and yield a representable target power")
    baseline = maxcombo_information(
        trial, weights, analysis_times=analysis_times, hazard_ratios=hazard_ratios, active=active,
    )
    power_options = dict(
        lower_boundaries=lower_boundaries, spending_fractions=spending_fractions,
        binding=binding, convention=convention, max_points=max_points, integration_tolerance=integration_tolerance,
    )
    operating = maxcombo_power(
        baseline, upper_boundaries=upper_boundaries, alpha=alpha, spending=spending, parameter=parameter,
        **power_options,
    )
    multiplier = _solve_scale(baseline, operating, target, convention, max_points, integration_tolerance)
    multiplier, enrollment = _integer_accrual_multiplier(
        multiplier, baseline.counts.total_enrollment[-1], enrollment_multiple,
    )
    with np.errstate(over="ignore", under="ignore"):
        scaled_trial = _with_accrual_scale(trial, multiplier)
    information = maxcombo_information(
        scaled_trial, baseline.weights, analysis_times=baseline.analysis_times,
        hazard_ratios=hazard_ratios, active=baseline.active,
    )
    achieved = maxcombo_power(information, upper_boundaries=operating.upper_boundaries, **power_options)
    return MaxComboDesign(scaled_trial, multiplier, information, achieved, target, enrollment)
