"""Joint score moments and crossing probabilities for MaxCombo survival tests."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import multivariate_normal

from .group_sequential import CrossingProbabilities, _bound_vector, _design_spending, _information_vector
from .group_sequential_spending import FutilitySpending, _spending_increments, _testing_mask
from .group_sequential_survival import SurvivalTrial, SurvivalTrialCounts, _expected_counts, _rate_matrix
from .group_sequential_weighted_logrank import (
    FlemingHarringtonWeight, _accrual_curve, _calendar, _hazard_curves, _risk_shares, _weight_at,
)


@dataclass(frozen=True)
class MaxComboInformation:
    """Moments by calendar look and component, with look-major active covariance."""

    analysis_times: NDArray[np.float64]
    weights: tuple[FlemingHarringtonWeight, ...]
    active: NDArray[np.bool_]
    counts: SurvivalTrialCounts
    planned_enrollment: float
    mean_score: NDArray[np.float64]
    information: NDArray[np.float64]
    null_information: NDArray[np.float64]
    covariance: NDArray[np.float64]
    null_covariance: NDArray[np.float64]

    @property
    def drift(self) -> NDArray[np.float64]:
        """Alternative standardized means, where positive values favor treatment."""
        return -self.mean_score[self.active] / np.sqrt(self.information[self.active])


@dataclass(frozen=True)
class MaxComboPower:
    """First crossings of a common maximum across active component statistics."""

    upper_boundaries: NDArray[np.float64]
    lower_boundaries: NDArray[np.float64]
    null: CrossingProbabilities
    alternative: CrossingProbabilities
    calibration_null: CrossingProbabilities

    @property
    def power(self) -> float:
        return self.alternative.upper_total

    @property
    def type1_error(self) -> float:
        return self.null.upper_total

    @property
    def design_type1_error(self) -> float:
        return self.calibration_null.upper_total


def _moments_at_look(time, weights, accrual, curves, fractions, breakpoints):
    def integrand(age):
        failure, cumulative, dropout = curves(age)
        at_risk = np.exp(-cumulative - dropout) * accrual(time - age)
        score, covariance = None, []
        for arms in (slice(0, 2), slice(2, 4)):
            risk = at_risk[arms] * fractions[:, None]
            shares = _risk_shares(risk)
            intensity = shares.prod(axis=0) * (risk * failure[arms]).sum(axis=0)
            weight_values = np.stack([_weight_at(w, fractions, cumulative[arms]) for w in weights])
            covariance.append(np.einsum("is,js,s->ij", weight_values, weight_values, intensity))
            if score is None:
                effect = shares[0] * risk[1] * (failure[1] - failure[0])
                score = np.einsum("is,s->i", weight_values, effect)
        return np.concatenate((score, *[matrix.ravel() for matrix in covariance]))

    points = np.unique(breakpoints[(breakpoints > 0) & (breakpoints < time)])
    return quad_vec(integrand, 0, time, points=points, epsabs=1e-9, epsrel=1e-9)[0]


def maxcombo_information(
    trial: SurvivalTrial,
    weights: Iterable[FlemingHarringtonWeight],
    *,
    hazard_ratios: ArrayLike | None = None,
    analysis_times: ArrayLike | None = None,
    event_targets: ArrayLike | None = None,
    active: ArrayLike | None = None,
    max_time: float = 1000.0,
) -> MaxComboInformation:
    """Project score moments and cross-look covariances under both hypotheses.

    The columns of active, if supplied, correspond to weights and its rows
    to scheduled analyses. Covariance rows follow active entries from left
    to right within each successive analysis. Null covariance uses equal
    allocation-weighted event hazards; arm-specific dropout is retained.
    """
    if not isinstance(trial, SurvivalTrial):
        raise ValueError("trial must be a SurvivalTrial")
    try:
        weights = tuple(weights)
    except TypeError as error:
        raise ValueError("weights must be an iterable of FlemingHarringtonWeight values") from error
    if not weights or any(not isinstance(weight, FlemingHarringtonWeight) for weight in weights):
        raise ValueError("weights must contain at least one FlemingHarringtonWeight")
    control = trial.control_hazards
    ratios = _rate_matrix(
        trial.hazard_ratio if hazard_ratios is None else hazard_ratios, "hazard_ratios", *control.shape,
    )
    with np.errstate(over="ignore"):
        experimental = control * ratios
        planned = float((trial.accrual_rates * trial.accrual_durations[:, None]).sum())
    if not np.isfinite(experimental).all():
        raise ValueError("experimental hazards must be finite")
    if not np.isfinite(planned) or planned <= 0:
        raise ValueError("the trial must have finite, positive projected enrollment")
    times = _calendar(trial, experimental, analysis_times, event_targets, max_time)
    if np.any(np.diff(times) <= 0):
        raise ValueError("projected analysis times must be strictly increasing")
    shape = (len(times), len(weights))
    active = np.ones(shape, dtype=bool) if active is None else np.asarray(active)
    if active.shape != shape or active.dtype.kind != "b" or not np.all(active.any(axis=1)):
        raise ValueError("active must be a Boolean look-by-component matrix with at least one test at each look")
    counts = [_expected_counts(trial, time, control, experimental) for time in times]
    stacked_counts = SurvivalTrialCounts(*(
        np.stack([getattr(row, name) for row in counts]) for name in SurvivalTrialCounts.__dataclass_fields__
    ))
    allocation = trial.allocation_ratio
    fractions = np.array([1 / (1 + allocation), allocation / (1 + allocation)])
    accrual_ends, accrual = _accrual_curve(trial)
    hazard_ends, curves = _hazard_curves(trial, experimental, fractions)
    moments = np.stack([
        _moments_at_look(time, weights, accrual, curves, fractions, np.r_[hazard_ends, time - accrual_ends])
        for time in times
    ])
    score = moments[:, :len(weights)]
    by_look = moments[:, len(weights):].reshape(len(times), 2, len(weights), len(weights))
    marginal = np.diagonal(by_look, axis1=2, axis2=3)
    if not np.isfinite(moments).all() or np.any(marginal[:, 0][active] <= 0) or np.any(marginal[:, 1][active] <= 0):
        raise ValueError("every active test must have finite and positive information")
    looks, tests = np.nonzero(active)
    earlier_look = np.minimum.outer(looks, looks)
    covariance = by_look[earlier_look, 0, tests[:, None], tests[None, :]]
    null_covariance = by_look[earlier_look, 1, tests[:, None], tests[None, :]]
    return MaxComboInformation(
        times, weights, active.copy(), stacked_counts, planned, score, marginal[:, 0], marginal[:, 1],
        covariance, null_covariance,
    )


def _correlation(matrix):
    sd = np.sqrt(np.diag(matrix))
    return np.clip(matrix / np.outer(sd, sd), -1, 1)


class _MaximumDistribution:
    def __init__(self, active, means, covariance, max_points, tolerance):
        self.looks = np.nonzero(active)[0]
        self.means = means
        self.correlation = _correlation(covariance)
        self.max_points = max_points
        self.tolerance = tolerance
        self.cache = {}

    def cdf(self, limits):
        selected = np.flatnonzero(~np.isposinf(limits))
        if not selected.size:
            return 1.0
        key = tuple(limits[:selected[-1] + 1])
        if key not in self.cache:
            if np.isneginf(key).any():
                return 0.0
            bound = np.r_[key, np.full(self.looks[-1] + 1 - len(key), np.inf)][self.looks]
            keep = np.isfinite(bound)
            threshold = bound[keep] - self.means[keep]
            if threshold.size == 1:
                value = ndtr(threshold[0])
            else:
                covariance = self.correlation[np.ix_(keep, keep)]
                value = multivariate_normal.cdf(
                    threshold, cov=covariance, allow_singular=True, maxpts=self.max_points,
                    abseps=self.tolerance, releps=self.tolerance,
                )
            if not np.isfinite(value):
                raise ArithmeticError("Gaussian probability could not be integrated at the requested limits")
            self.cache[key] = float(value)
        return self.cache[key]

    def continuing_below(self, previous_lower, previous_upper, boundary):
        if np.any(previous_lower >= previous_upper):
            return 0.0
        # Inclusion-exclusion applies each finite earlier lower limit to
        # the joint event that all active statistics lie below their limits.
        limits = np.r_[previous_upper, boundary]
        terms = [(limits, 1)]
        for look in np.flatnonzero(np.isfinite(previous_lower)):
            added = []
            for upper, sign in terms:
                replacement = upper.copy()
                replacement[look] = previous_lower[look]
                added.append((replacement, -sign))
            terms.extend(added)
        return fsum(sign * self.cdf(upper) for upper, sign in terms)


def _maximum_crossings(distribution, fractions, lower, upper):
    continuing = np.zeros_like(fractions)
    efficacy = np.zeros_like(fractions)
    futility = np.zeros_like(fractions)
    available = 1.0
    for look in range(len(fractions)):
        if available <= 0:
            break
        before_efficacy = distribution.continuing_below(lower[:look], upper[:look], upper[look])
        before_futility = distribution.continuing_below(lower[:look], upper[:look], lower[look])
        before_efficacy = np.clip(before_efficacy, 0, available)
        before_futility = np.clip(before_futility, 0, before_efficacy)
        efficacy[look] = available - before_efficacy
        futility[look] = before_futility
        available = before_efficacy - before_futility
        continuing[look] = available
    return CrossingProbabilities(fractions, efficacy, futility, continuing)


def _efficacy_bound(distribution, previous_lower, previous_upper, lower, target):
    past = distribution.continuing_below(previous_lower, previous_upper, np.inf)
    minimum = max(lower, -12.)
    maximum = max(12., minimum + 1.)

    def remaining(value):
        return distribution.continuing_below(previous_lower, previous_upper, value) - past + target

    if not np.isfinite(minimum) or remaining(minimum) > 0:
        raise ValueError("binding lower boundaries leave insufficient probability for efficacy spending")
    if remaining(maximum) < 0:
        raise ArithmeticError("the requested efficacy spending exceeds numerical tail precision")
    return brentq(remaining, minimum, maximum, xtol=1e-8)


def _efficacy_boundaries(distribution, lower, cumulative):
    upper = np.full_like(cumulative, np.inf)
    increments = np.diff(cumulative, prepend=0)
    for look in np.flatnonzero(increments > 0):
        upper[look] = _efficacy_bound(distribution, lower[:look], upper[:look], lower[look], increments[look])
    return upper


def _futility_bound(distribution, lower, upper, look, target):
    def remaining(value):
        return distribution.continuing_below(lower[:look], upper[:look], value) - target

    if remaining(upper[look]) <= 0:
        return upper[look]
    center = np.max(distribution.means[distribution.looks == look])
    left = min(center - 12., upper[look] - 1.)
    right = min(center + 12., upper[look])
    return brentq(remaining, left, right, xtol=1e-8)


def maxcombo_power(
    information: MaxComboInformation,
    *,
    upper_boundaries: ArrayLike | None = None,
    lower_boundaries: ArrayLike | None = None,
    futility_spending: FutilitySpending | None = None,
    test_futility: bool | ArrayLike = True,
    spending_fractions: ArrayLike | None = None,
    alpha: float = 0.025,
    spending: str = "hsd",
    parameter: float | None = None,
    binding: bool = False,
    convention: Literal["separate", "gsdesign2"] = "separate",
    max_points: int = 1_000_000,
    integration_tolerance: float = 1e-7,
) -> MaxComboPower:
    """Compute first crossings for fixed or alpha-spent maximum boundaries.

    The separate convention uses the score distribution under each
    hypothesis. The gsdesign2 convention shares alternative correlations
    under both hypotheses and additionally rescales alternative drift by
    the enrollment fractions used by gsDesign2 1.2.0.

    Futility spending calibrates the first lower crossings under the selected
    hypothesis. Disabled looks carry their spending to the next enabled look.
    """
    if not isinstance(information, MaxComboInformation):
        raise ValueError("information must be a MaxComboInformation")
    if not isinstance(binding, (bool, np.bool_)):
        raise ValueError("binding must be boolean")
    if not isinstance(max_points, Integral) or isinstance(max_points, (bool, np.bool_)) or max_points <= 0:
        raise ValueError("max_points must be a positive integer")
    if not isinstance(integration_tolerance, Real) or not 0 < integration_tolerance < 1:
        raise ValueError("integration_tolerance must be in (0, 1)")
    n_looks = len(information.analysis_times)
    if spending_fractions is None:
        projected = information.null_information
        included = information.active.any(axis=0)
        fractions = (projected[:, included] / projected[-1, included]).min(axis=1)
    else:
        fractions = _information_vector(spending_fractions)
        if len(fractions) != n_looks:
            raise ValueError("spending_fractions must have one value per analysis")
    futility_mask = _testing_mask(test_futility, n_looks, "test_futility")
    if futility_spending is not None:
        if not isinstance(futility_spending, FutilitySpending) or futility_spending.hypothesis not in ("null", "alternative"):
            raise ValueError("futility_spending must specify a valid FutilitySpending hypothesis")
        if lower_boundaries is not None:
            raise ValueError("futility_spending and lower_boundaries are mutually exclusive")
    no_futility = np.full(n_looks, -np.inf)
    fixed_lower = no_futility if lower_boundaries is None else _bound_vector(lower_boundaries, n_looks, "lower_boundaries")
    lower = np.where(futility_mask, fixed_lower, -np.inf)
    calibration_lower = lower if binding else no_futility
    drift = information.drift
    if convention == "separate":
        null_covariance = information.null_covariance
    elif convention == "gsdesign2":
        null_covariance = information.covariance
        enrollment = information.counts.total_enrollment
        drift = drift * np.broadcast_to(
            (np.sqrt(enrollment / information.planned_enrollment)
             * np.sqrt(enrollment[-1] / information.planned_enrollment))[:, None], information.active.shape,
        )[information.active]
    else:
        raise ValueError("convention must be 'separate' or 'gsdesign2'")
    if not np.isfinite(drift).all():
        raise ValueError("the schedule must give a finite drift for every active test")
    null = _MaximumDistribution(information.active, np.zeros_like(drift), null_covariance,
                                max_points, integration_tolerance)
    alternative = (
        null if not np.any(drift) and np.allclose(null_covariance, information.covariance, rtol=1e-13, atol=0)
        else _MaximumDistribution(information.active, drift, information.covariance, max_points, integration_tolerance)
    )
    alpha_step = beta_step = np.zeros(n_looks)
    if upper_boundaries is None:
        cumulative = _design_spending(_information_vector(fractions), alpha, "alpha", spending, parameter)
        alpha_step = np.diff(cumulative, prepend=0)
        upper = np.full(n_looks, np.inf)
    else:
        upper = _bound_vector(upper_boundaries, n_looks, "upper_boundaries")
    if futility_spending is not None:
        against_alternative = futility_spending.hypothesis == "alternative"
        futility_distribution = alternative if against_alternative else null
        futility_time = fractions
        if against_alternative and spending_fractions is None and convention == "separate":
            included = information.active.any(axis=0)
            projected = information.information[:, included]
            futility_time = (projected / projected[-1]).min(axis=1)
        beta_step = _spending_increments(
            futility_time, futility_spending.timing, futility_mask, futility_spending.total, "futility total",
            futility_spending.spending, futility_spending.parameter,
        )
    for look in np.flatnonzero((alpha_step > 0) | (beta_step > 0)):
        if alpha_step[look] > 0:
            upper[look] = _efficacy_bound(
                null, calibration_lower[:look], upper[:look], calibration_lower[look], alpha_step[look],
            )
        if beta_step[look] > 0:
            lower[look] = _futility_bound(futility_distribution, lower, upper, look, beta_step[look])
    if np.any(lower > upper):
        raise ValueError("lower boundaries must not exceed upper boundaries")
    actual_null = _maximum_crossings(null, fractions, lower, upper)
    return MaxComboPower(
        upper, lower, actual_null, _maximum_crossings(alternative, fractions, lower, upper),
        actual_null if np.array_equal(lower, calibration_lower)
        else _maximum_crossings(null, fractions, calibration_lower, upper),
    )
