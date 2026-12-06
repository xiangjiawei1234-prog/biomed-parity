"""Enrollment and event requirements for weighted log-rank trials."""

from dataclasses import dataclass, replace
from math import sqrt
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from .group_sequential import _crossings, _information_vector
from .group_sequential_spending import FutilitySpending, HarmSpending, SpendingFunction
from .group_sequential_survival import (
    SurvivalTrial, _integer_accrual_multiplier, _scalar, _validate_enrollment_multiple, _with_accrual_scale,
)
from .group_sequential_weighted_logrank import (
    FlemingHarringtonWeight,
    ModestLogrankWeight,
    WeightedLogrankInformation,
    WeightedLogrankPower,
    _timeline,
    weighted_logrank_information,
    weighted_logrank_power,
)


@dataclass(frozen=True)
class WeightedLogrankDesign:
    """Scaled enrollment plan, projected information and crossing probabilities."""

    trial: SurvivalTrial
    accrual_multiplier: float
    information: WeightedLogrankInformation
    operating_characteristics: WeightedLogrankPower
    target_power: float
    planned_enrollment: int | None = None

    @property
    def event_targets(self) -> NDArray[np.float64]:
        """Cumulative projected events under the alternative at each look."""
        return self.information.counts.total_events

    @property
    def sample_size(self) -> float:
        """Expected cumulative enrollment by the final analysis."""
        return float(self.information.counts.total_enrollment[-1])

    @property
    def power(self) -> float:
        return self.operating_characteristics.power


def _planned_timing(project, times, fractions, use_alternative):
    reference = project(times)
    if len(fractions) == 1:
        return reference
    measure = "information" if use_alternative else "null_information"
    by_time = getattr(reference, measure)
    final = times[-1]
    maximum = by_time[-1]
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("the final analysis must have positive finite information")
    adjusted = list(times) if len(times) > 1 else [0.0] * (len(fractions) - 1) + [final]
    minima = by_time if len(times) > 1 else np.zeros(len(fractions))

    def information_at(time):
        return getattr(project(time), measure)[0] if time > 0 else 0.0

    for look, fraction in enumerate(fractions[:-1]):
        target = fraction * maximum
        if minima[look] < target:
            adjusted[look] = brentq(lambda time: information_at(time) - target, adjusted[look], final)
    return reference if np.array_equal(adjusted, times) else project(adjusted)


def _mixed_accrual(direction, power, target, unit_strength):
    """Find the first feasible strength or the first feasible enrollment unit."""
    discrete = unit_strength is not None

    def strength(point):
        return sqrt(point) * unit_strength if discrete else point

    def evaluate(point):
        return power(direction * strength(point))

    def optimistic(first, last):
        # Raising any coordinate of the Gaussian effect can only help a path
        # reach efficacy before futility with these fixed boundaries.
        shift = direction * strength(first)
        positive = direction > 0
        shift[positive] = np.inf if last is None else direction[positive] * strength(last)
        return power(shift)

    at_zero = evaluate(0)
    if at_zero >= target:
        raise ValueError("target power must exceed the efficacy probability at zero drift")
    last = 1
    for _ in range(160 if discrete else 80):
        at_last = evaluate(last)
        if at_last >= target or optimistic(last, None) + 2e-12 < target:
            break
        last *= 2
    else:
        at_last = evaluate(last)

    pending = [(0, last, at_zero, at_last)]
    while pending:
        left, right, at_left, at_right = pending.pop()
        if at_left >= target:
            return left
        if optimistic(left, right) + 2e-12 < target:
            continue
        short = right - left <= (1 if discrete else 1e-12 * max(1., right))
        if short:
            if at_right >= target:
                return right
            continue
        middle = (left + right) // 2 if discrete else (left + right) / 2
        at_middle = evaluate(middle)
        pending.extend(((middle, right, at_middle, at_right), (left, middle, at_left, at_middle)))
    raise ValueError("the stopping boundaries cannot attain the target power within the enrollment search range")


def _accrual_multiplier(
    information, operating, alternative_information, target_power, *, enrollment_multiple, recalibrate=None,
):
    upper = operating.upper_boundaries
    lower = operating.lower_boundaries
    fractions = operating.alternative.information_fractions
    active = ~(np.isneginf(lower) & np.isposinf(upper))
    drift = np.where(active, information.theta * np.sqrt(alternative_information), 0.0)
    maximum = np.max(drift[np.isfinite(upper)], initial=0.0)
    if maximum <= 0:
        raise ValueError("sample-size search requires positive drift at an active efficacy analysis")
    direction = drift / maximum
    baseline_enrollment = information.counts.total_enrollment[-1]

    if np.any(drift < 0):
        if recalibrate is not None:
            raise ValueError("alternative futility spending requires nonnegative drift at all active analyses")

        def fixed_power(shift):
            adjusted_lower = np.subtract(lower, shift, out=lower.copy(), where=np.isfinite(lower))
            adjusted_upper = np.subtract(upper, shift, out=upper.copy(), where=np.isfinite(upper))
            return _crossings(fractions, adjusted_lower, adjusted_upper)[0].sum()

        unit_strength = None if enrollment_multiple is None else maximum * sqrt(enrollment_multiple / baseline_enrollment)
        first = _mixed_accrual(direction, fixed_power, target_power, unit_strength)
        if enrollment_multiple is not None:
            enrollment = int(enrollment_multiple) * first
            multiplier = enrollment / baseline_enrollment
        else:
            enrollment = None
            with np.errstate(over="ignore", under="ignore"):
                multiplier = np.square(first / maximum)
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("the required accrual multiplier is outside the representable range")
        return float(multiplier), enrollment

    if recalibrate is None:
        limiting_lower = np.where((drift > 0) & np.isfinite(lower), -np.inf, lower)
        limiting_upper = np.where((drift > 0) & np.isfinite(upper), -np.inf, upper)
        limit = _crossings(fractions, limiting_lower, limiting_upper)[0].sum()
        if target_power >= limit:
            raise ValueError("the stopping boundaries cannot attain the target power at finite enrollment")

    def objective(strength):
        shift = direction * strength
        if recalibrate is not None:
            return recalibrate(shift).power - target_power
        return _crossings(fractions, lower - shift, upper - shift)[0].sum() - target_power

    if objective(0.0) >= 0:
        raise ValueError("target power must exceed the efficacy probability at zero drift")
    high = 1.0
    for _ in range(80):
        if objective(high) >= 0:
            break
        high *= 2
    else:
        raise ValueError("the stopping boundaries do not give a finite sample size within the numerical search range")
    strength = brentq(objective, 0.0, high, xtol=1e-12, rtol=1e-12)
    with np.errstate(over="ignore", under="ignore"):
        multiplier = np.square(strength / maximum)
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("the required accrual multiplier is outside the representable range")
    return _integer_accrual_multiplier(multiplier, baseline_enrollment, enrollment_multiple)


def weighted_logrank_design(
    trial: SurvivalTrial,
    *,
    analysis_times: ArrayLike,
    information_fractions: ArrayLike | None = None,
    hazard_ratios: ArrayLike | None = None,
    weight: str | FlemingHarringtonWeight | ModestLogrankWeight = "logrank",
    information_scale: Literal["null", "alternative", "separate"] = "null",
    upper_boundaries: ArrayLike | None = None,
    lower_boundaries: ArrayLike | None = None,
    alpha: float = 0.025,
    beta: float = 0.1,
    spending: str | SpendingFunction = "ldof",
    parameter: float | None = None,
    binding: bool = False,
    futility_spending: FutilitySpending | None = None,
    efficacy_timing: ArrayLike | None = None,
    test_efficacy: bool | ArrayLike = True,
    test_futility: bool | ArrayLike = True,
    harm_boundaries: ArrayLike | None = None,
    harm_spending: HarmSpending | None = None,
    test_harm: bool | ArrayLike = True,
    enrollment_multiple: int | None = None,
) -> WeightedLogrankDesign:
    """Solve one common accrual multiplier at fixed information/calendar timing.

    Provide calendar looks alone, a final calendar time with information
    fractions, or a calendar minimum for each fraction. The fractions are
    defined under the null for the null and separate scales and under the
    alternative for the alternative scale. Alternative-based futility
    spending is recalibrated at each candidate enrollment.
    Optional harm monitoring is evaluated for the selected enrollment.

    At least one efficacy analysis must have positive drift. With fixed
    boundaries, nonmonotone power is searched for its earliest crossing.
    Alternative-based futility spending requires nonnegative drift.
    With an enrollment_multiple, select the first feasible integer multiple.
    """
    _validate_enrollment_multiple(enrollment_multiple)
    times = _timeline(analysis_times, "analysis_times")
    fractions = (
        np.ones(1) if information_fractions is None else _information_vector(np.atleast_1d(information_fractions))
    )
    if len(times) > 1 and len(fractions) > 1 and times.shape != fractions.shape:
        raise ValueError("provide one final analysis time or a calendar minimum for each information fraction")
    beta = _scalar(beta, "beta", positive=True)
    if beta >= 0.5 or 1 - beta == 1:
        raise ValueError("beta must be in (0, 0.5) and yield a target power below 1")
    if information_scale not in ("null", "alternative", "separate"):
        raise ValueError("information_scale must be 'null', 'alternative' or 'separate'")

    def project(schedule):
        return weighted_logrank_information(trial, analysis_times=schedule, hazard_ratios=hazard_ratios, weight=weight)

    baseline = _planned_timing(project, times, fractions, information_scale == "alternative")
    options = dict(upper_boundaries=upper_boundaries, lower_boundaries=lower_boundaries,
                   information_scale=information_scale, alpha=alpha, spending=spending, parameter=parameter,
                   binding=binding, futility_spending=futility_spending, efficacy_timing=efficacy_timing,
                   test_efficacy=test_efficacy, test_futility=test_futility)
    dynamic = isinstance(futility_spending, FutilitySpending) and futility_spending.hypothesis == "alternative"
    initial = replace(baseline, theta=np.zeros_like(baseline.theta)) if dynamic else baseline
    operating = weighted_logrank_power(initial, **options)
    alternative = baseline.null_information if information_scale == "null" else baseline.information
    target_power = 1 - beta
    recalibrate = None
    if dynamic:
        def recalibrate(shift):
            model = replace(baseline, theta=shift / np.sqrt(alternative))
            return weighted_logrank_power(model, **options)

    multiplier, enrollment = _accrual_multiplier(
        baseline, operating, alternative, target_power, enrollment_multiple=enrollment_multiple,
        recalibrate=recalibrate,
    )
    with np.errstate(over="ignore", under="ignore"):
        scaled_trial = _with_accrual_scale(trial, multiplier)
    information = weighted_logrank_information(
        scaled_trial, analysis_times=baseline.analysis_times, hazard_ratios=hazard_ratios, weight=weight,
    )
    achieved = weighted_logrank_power(information, **options, harm_boundaries=harm_boundaries,
                                     harm_spending=harm_spending, test_harm=test_harm)
    return WeightedLogrankDesign(scaled_trial, multiplier, information, achieved, target_power, enrollment)
