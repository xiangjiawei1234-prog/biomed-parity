"""Single-look MaxCombo tests from observed survival data."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import fsum
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import log_ndtr
from scipy.stats import multivariate_normal, norm

from ._survival_inputs import _encode_labels, _event_vector, _fix_near_ties, _numeric_vector
from .group_sequential_weighted_logrank import FlemingHarringtonWeight


MaxComboWeight = FlemingHarringtonWeight | Callable[[float], float]
Alternative = Literal["greater", "less", "two-sided"]

_DEFAULT_WEIGHTS = tuple(FlemingHarringtonWeight(rho, gamma) for rho, gamma in ((0, 0), (0, 1), (1, 0), (1, 1)))


@dataclass(frozen=True)
class MaxComboTestResult:
    """Weighted scores, their joint null distribution and one analysis result."""

    groups: tuple[str | float | int, ...]
    strata: tuple[str | float | int, ...] | None
    weights: tuple[MaxComboWeight, ...]
    observed: NDArray[np.float64]
    expected: NDArray[np.float64]
    score: NDArray[np.float64]
    covariance: NDArray[np.float64]
    correlation: NDArray[np.float64]
    z: NDArray[np.float64]
    component_pvalues: NDArray[np.float64]
    active: NDArray[np.bool_]
    alternative: Alternative
    statistic: float
    pvalue: float
    critical_value: float | None


def _weights(rules, survival):
    values = np.empty((len(rules), len(survival)))
    for j, rule in enumerate(rules):
        if isinstance(rule, FlemingHarringtonWeight):
            values[j] = survival**rule.survival_power * (1 - survival)**rule.failure_power
        else:
            raw = [rule(float(value)) for value in survival]
            if not all(isinstance(value, Real) and np.isfinite(value) for value in raw):
                raise ValueError("a weighting function must return one finite real value per survival probability")
            values[j] = raw
    return values


def _risk_count(time, entry, evaluation):
    left = np.searchsorted(np.sort(time), evaluation, side="left")
    entered = time.size if entry is None else np.searchsorted(np.sort(entry), evaluation, side="left")
    return entered - left


def _stratum_moments(time, event, treated, entry, rules):
    evaluation, inverse = np.unique(time[event], return_inverse=True)
    n = _risk_count(time, entry, evaluation)
    experimental = _risk_count(time[treated], None if entry is None else entry[treated], evaluation)
    deaths = np.bincount(inverse)
    observed = np.bincount(inverse, weights=treated[event], minlength=len(evaluation))
    expected = experimental / n * deaths
    probability = np.r_[1., np.cumprod(1 - deaths / n)[:-1]]
    weights = _weights(rules, probability)
    proportion = experimental / n
    correction = np.divide(n - deaths, n - 1, out=np.zeros(len(n)), where=n > 1)
    variance = deaths * correction * proportion * (1 - proportion)
    return (
        np.einsum("ij,j->i", weights, observed),
        np.einsum("ij,j->i", weights, expected),
        np.einsum("ij,j->i", weights, np.where(variance > 0, expected - observed, 0.)),
        np.einsum("ij,kj,j->ik", weights, weights, variance),
    )


def _component_tail(value, two_sided):
    with np.errstate(under="ignore"):
        return np.exp(log_ndtr(-value) + (np.log(2.) if two_sided else 0.))


class _MaximumTail:
    def __init__(self, correlation, two_sided, max_points, tolerance):
        kept = []
        limit = 1 - 16 * np.finfo(float).eps
        for i in range(len(correlation)):
            pair = correlation[i, kept]
            pair = np.abs(pair) if two_sided else pair
            if not np.any(pair >= limit):
                kept.append(i)
        self.correlation = correlation[np.ix_(kept, kept)]
        self.two_sided = two_sided
        self.max_points = max_points
        self.tolerance = tolerance

    def probability(self, value):
        # The first component to exceed the threshold gives disjoint events.
        # Direct tail integration retains small probabilities when a joint
        # CDF of the retained components rounds to one.
        first = _component_tail(value, self.two_sided)
        terms = [first]
        for i in range(1, len(self.correlation)):
            signs = np.r_[np.ones(i), -1.]
            covariance = self.correlation[:i + 1, :i + 1] * np.outer(signs, signs)
            upper = np.r_[np.full(i, value), -value]
            lower = np.r_[np.full(i, -value), -np.inf] if self.two_sided else None
            term = multivariate_normal.cdf(
                upper, cov=covariance, allow_singular=True, lower_limit=lower,
                maxpts=self.max_points, releps=self.tolerance, abseps=self.tolerance * first,
            )
            if not np.isfinite(term):
                raise ArithmeticError("the MaxCombo normal tail could not be integrated")
            terms.append(max(0., term) * (2 if self.two_sided else 1))
        return float(min(fsum(terms), 1.))

    def critical_value(self, alpha):
        adjusted = alpha / 2 if self.two_sided else alpha
        low = norm.isf(adjusted)
        if len(self.correlation) == 1:
            return float(low)
        high = norm.isf(adjusted / len(self.correlation))
        # Bonferroni bounds enclose the root up to numerical integration.
        return float(brentq(lambda z: self.probability(z) - alpha, low - 1e-5, high + 1e-5, xtol=1e-8))


def maxcombo_test(
    time: ArrayLike,
    event: ArrayLike,
    group: ArrayLike,
    *,
    weights: Iterable[MaxComboWeight] = _DEFAULT_WEIGHTS,
    strata: ArrayLike | None = None,
    entry: ArrayLike | None = None,
    group_order: ArrayLike | None = None,
    strata_order: ArrayLike | None = None,
    alternative: Alternative = "greater",
    timefix: bool = True,
    alpha: float | None = None,
    max_points: int = 1_000_000,
    integration_tolerance: float = 1e-7,
) -> MaxComboTestResult:
    """Compare two right-censored groups at a single planned analysis.

    A positive statistic favors the second group. The default weights are
    FH(0,0), FH(0,1), FH(1,0) and FH(1,1). A scalar weighting callable is
    evaluated on each pooled Kaplan–Meier left limit within a stratum.
    Failures tied with censoring are counted in the common risk set.
    """
    time = _numeric_vector(time, "time")
    event = _event_vector(event)
    if event.shape != time.shape or np.any(time < 0):
        raise ValueError("time must be nonnegative and have the same length as event")
    if not isinstance(timefix, (bool, np.bool_)):
        raise ValueError("timefix must be boolean")
    if entry is not None:
        entry = _numeric_vector(entry, "entry")
        if entry.shape != time.shape or np.any(entry < 0) or np.any(entry >= time):
            raise ValueError("entry must align with time and satisfy 0 <= entry < time")
        if timefix:
            entry, time = np.split(_fix_near_ties(np.r_[entry, time]), 2)
            if np.any(entry >= time):
                raise ValueError("timefix makes an entry time equal to its exit time")
    elif timefix:
        time = _fix_near_ties(time)

    groups, code = _encode_labels(group, group_order, len(time), "group")
    if len(groups) != 2:
        raise ValueError("MaxCombo requires exactly two groups")
    treated = code.astype(bool)
    if strata is not None:
        strata, strata_code = _encode_labels(strata, strata_order, len(time), "strata")
    else:
        if strata_order is not None:
            raise ValueError("strata_order requires strata")
        strata_code = np.zeros(len(time), dtype=np.intp)
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError("alternative must be 'greater', 'less', or 'two-sided'")
    if alpha is not None and (not isinstance(alpha, Real) or not 0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")
    if not isinstance(max_points, Integral) or isinstance(max_points, (bool, np.bool_)) or max_points <= 0:
        raise ValueError("max_points must be a positive integer")
    if not isinstance(integration_tolerance, Real) or not 0 < integration_tolerance < 1:
        raise ValueError("integration_tolerance must be in (0, 1)")
    try:
        rules = tuple(weights)
    except TypeError as error:
        raise ValueError("weights must be an iterable of weight specifications") from error
    if not rules or any(not isinstance(rule, FlemingHarringtonWeight) and not callable(rule) for rule in rules):
        raise ValueError("weights must contain FlemingHarringtonWeight values or scalar callables")

    observed, expected, score = np.zeros((3, len(rules)))
    covariance = np.zeros((len(rules), len(rules)))
    order = np.argsort(strata_code, kind="stable")
    segments = np.split(order, np.flatnonzero(np.diff(strata_code[order])) + 1)
    with np.errstate(over="ignore", invalid="ignore"):
        for rows in segments:
            if not event[rows].any():
                continue
            actual, fitted, residual, variance = _stratum_moments(
                time[rows], event[rows], treated[rows], None if entry is None else entry[rows], rules,
            )
            observed += actual
            expected += fitted
            score += residual
            covariance += variance
    if not all(np.isfinite(values).all() for values in (observed, expected, score, covariance)):
        raise ValueError("weighted score moments must be finite")
    standard_errors = np.sqrt(np.diag(covariance))
    active = standard_errors > 0
    if not active.any():
        raise ValueError("the test requires at least one weight with positive score variance")
    correlation = np.full(covariance.shape, np.nan)
    block = np.ix_(active, active)
    corr = (covariance[block] / standard_errors[active, None]) / standard_errors[None, active]
    corr = np.clip((corr + corr.T) * 0.5, -1., 1.)
    np.fill_diagonal(corr, 1.)
    correlation[block] = corr
    z = np.full(len(rules), np.nan)
    z[active] = score[active] / standard_errors[active]
    if alternative == "two-sided":
        directional = np.abs(z[active])
    else:
        directional = z[active] if alternative == "greater" else -z[active]
    statistic = float(directional.max())
    component_pvalues = np.full(len(rules), np.nan)
    component_pvalues[active] = _component_tail(directional, alternative == "two-sided")
    distribution = _MaximumTail(corr, alternative == "two-sided", max_points, integration_tolerance)
    return MaxComboTestResult(
        groups, strata, rules, observed, expected, score, covariance, correlation, z, component_pvalues, active, alternative,
        statistic, distribution.probability(statistic), None if alpha is None else distribution.critical_value(alpha),
    )
