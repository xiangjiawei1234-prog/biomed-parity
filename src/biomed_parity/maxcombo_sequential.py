"""Group-sequential MaxCombo inference from nested calendar looks."""

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_inputs import _encode_labels, _event_vector, _fix_near_ties, _numeric_vector
from .group_sequential import _bound_vector
from .group_sequential_maxcombo import (
    _MaximumDistribution, _correlation, _efficacy_boundaries, _maximum_crossings,
)
from .group_sequential_weighted_logrank import FlemingHarringtonWeight
from .maxcombo_test import MaxComboWeight, _DEFAULT_WEIGHTS, _MaximumTail, _risk_count, _weights


@dataclass(frozen=True)
class SequentialMaxComboResult:
    """Observed statistics, efficacy boundaries, and joint null probabilities."""

    analysis_times: NDArray[np.float64]
    groups: tuple[str | float | int, ...]
    strata: tuple[str | float | int, ...] | None
    weights: tuple[MaxComboWeight, ...]
    risk_rows: NDArray[np.intp]
    observed_events: NDArray[np.intp]
    active: NDArray[np.bool_]
    observed: NDArray[np.float64]
    expected: NDArray[np.float64]
    score: NDArray[np.float64]
    covariance: NDArray[np.float64]
    correlation: NDArray[np.float64]
    z: NDArray[np.float64]
    statistic: NDArray[np.float64]
    nominal_pvalue: NDArray[np.float64]
    upper_boundaries: NDArray[np.float64]
    lower_boundaries: NDArray[np.float64]
    null_efficacy: NDArray[np.float64]
    null_futility: NDArray[np.float64]
    null_continuing: NDArray[np.float64]
    calibration_efficacy: NDArray[np.float64]
    first_crossing: int | None
    stop_reason: Literal["efficacy", "futility"] | None

    @property
    def type1_error(self) -> float:
        """Probability of any efficacy crossing under the joint null."""
        return float(self.null_efficacy.sum())


class _Events(NamedTuple):
    time: NDArray[np.float64]
    survival_after: NDArray[np.float64]
    weights: NDArray[np.float64]
    observed: NDArray[np.float64]
    expected: NDArray[np.float64]
    variance: NDArray[np.float64]


def _stratum_events(time, event, treated, delayed, rules):
    ages, inverse = np.unique(time[event], return_inverse=True)
    total = _risk_count(time, delayed, ages)
    experimental = _risk_count(time[treated], None if delayed is None else delayed[treated], ages)
    deaths = np.bincount(inverse)
    observed = np.bincount(inverse, weights=treated[event], minlength=len(ages))
    share = experimental / total
    expected = deaths * share
    correction = np.divide(total - deaths, total - 1, out=np.zeros(len(ages)), where=total > 1)
    variance = deaths * correction * share * (1 - share)
    survival = np.cumprod(1 - deaths / total)
    return _Events(ages, survival, _weights(rules, np.r_[1., survival[:-1]]), observed, expected, variance)


def _event_covariance(earlier, later, rules):
    block = np.zeros((len(rules), len(rules)))
    for key, first in earlier.items():
        second = later[key]
        if earlier is later:
            later_weights = first.weights
        else:
            preceding = np.searchsorted(second.time, first.time, side="left")
            later_weights = _weights(rules, np.r_[1., second.survival_after][preceding])
        block += np.einsum("ij,kj,j->ik", first.weights, later_weights, first.variance)
    return block


def _overlap_covariance(records, active, rules):
    offsets = np.r_[0, np.cumsum(active.sum(axis=1))]
    covariance = np.zeros((offsets[-1], offsets[-1]))
    for i, earlier in enumerate(records):
        rows = slice(offsets[i], offsets[i + 1])
        for j in range(i, len(records)):
            cols = slice(offsets[j], offsets[j + 1])
            block = _event_covariance(earlier, records[j], rules)[np.ix_(active[i], active[j])]
            covariance[rows, cols] = block
            covariance[cols, rows] = block.T
    if not np.isfinite(covariance).all() or np.any(np.diag(covariance) <= 0):
        raise ValueError("every active weight must have finite and positive variance at its look")
    scale = np.sqrt(np.diag(covariance))
    correlation = (covariance / scale[:, None]) / scale[None, :]
    correlation = (correlation + correlation.T) * 0.5
    np.fill_diagonal(correlation, 1.)
    eigenvalues, vectors = np.linalg.eigh(correlation)
    if eigenvalues[0] < -1e-10 * eigenvalues[-1]:
        raise ValueError("estimated cross-look correlation is not positive semidefinite")
    calibrated = covariance
    if eigenvalues[0] < 0:
        # Remove only eigenvalue noise from otherwise singular covariance.
        projected = (vectors * np.maximum(eigenvalues, 0.)) @ vectors.T
        calibrated = _correlation(projected) * np.outer(scale, scale)
    return covariance, correlation, calibrated, offsets


def sequential_maxcombo_test(
    time: ArrayLike,
    event: ArrayLike,
    group: ArrayLike,
    calendar_entry: ArrayLike,
    analysis_times: ArrayLike,
    *,
    weights: Iterable[MaxComboWeight] = _DEFAULT_WEIGHTS,
    active: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    entry: ArrayLike | None = None,
    group_order: ArrayLike | None = None,
    strata_order: ArrayLike | None = None,
    alternative: Literal["greater", "less"] = "greater",
    timefix: bool = True,
    upper_boundaries: ArrayLike | None = None,
    cumulative_alpha: ArrayLike | None = None,
    conditional_alpha: ArrayLike | None = None,
    lower_boundaries: ArrayLike | None = None,
    binding: bool = False,
    max_points: int = 1_000_000,
    integration_tolerance: float = 1e-7,
) -> SequentialMaxComboResult:
    """Reconstruct nested calendar looks and apply a one-sided MaxCombo rule.

    Follow-up time and delayed risk entry are measured from each subject's
    calendar enrollment date. At a look, terminal events and ordinary
    censorings are observed only through that date. Supply either one
    fixed upper boundary per look, predetermined cumulative alpha, or
    conditional alpha given no earlier efficacy crossing. The joint null
    uses overlapping weighted log-rank increments
    with each look's separately estimated pooled survival weights.
    """
    time = _numeric_vector(time, "time")
    event = _event_vector(event)
    calendar_entry = _numeric_vector(calendar_entry, "calendar_entry")
    looks = _numeric_vector(analysis_times, "analysis_times")
    if event.shape != time.shape or calendar_entry.shape != time.shape or np.any(time < 0):
        raise ValueError("event, calendar_entry and nonnegative follow-up time must align")
    if np.any(np.diff(looks) <= 0):
        raise ValueError("analysis_times must be strictly increasing")
    if not all(isinstance(x, (bool, np.bool_)) for x in (timefix, binding)):
        raise ValueError("timefix and binding must be boolean")
    if alternative not in ("greater", "less"):
        raise ValueError("alternative must be 'greater' or 'less'")
    if not isinstance(max_points, Integral) or isinstance(max_points, (bool, np.bool_)) or max_points <= 0:
        raise ValueError("max_points must be a positive integer")
    if not isinstance(integration_tolerance, Real) or not 0 < integration_tolerance < 1:
        raise ValueError("integration_tolerance must be in (0, 1)")
    if entry is not None:
        entry = _numeric_vector(entry, "entry")
        if entry.shape != time.shape or np.any(entry < 0) or np.any(entry >= time):
            raise ValueError("entry must align with time and satisfy 0 <= entry < time")
    groups, code = _encode_labels(group, group_order, len(time), "group")
    if len(groups) != 2:
        raise ValueError("MaxCombo requires exactly two groups")
    treated = code.astype(bool)
    if strata is None:
        if strata_order is not None:
            raise ValueError("strata_order requires strata")
        strata_code = np.zeros(len(time), dtype=np.intp)
    else:
        strata, strata_code = _encode_labels(strata, strata_order, len(time), "strata")
    try:
        rules = tuple(weights)
    except TypeError as error:
        raise ValueError("weights must be an iterable of weight specifications") from error
    if not rules or any(not isinstance(rule, FlemingHarringtonWeight) and not callable(rule) for rule in rules):
        raise ValueError("weights must contain FlemingHarringtonWeight values or scalar callables")

    shape = (len(looks), len(rules))
    active = np.ones(shape, dtype=bool) if active is None else np.asarray(active)
    if active.shape != shape or active.dtype.kind != "b" or not np.all(active.any(axis=1)):
        raise ValueError("active must be a Boolean look-by-weight matrix with an active weight at every look")
    if sum(x is not None for x in (upper_boundaries, cumulative_alpha, conditional_alpha)) != 1:
        raise ValueError("supply exactly one of upper_boundaries, cumulative_alpha, and conditional_alpha")
    no_futility = np.full(len(looks), -np.inf)
    lower = no_futility if lower_boundaries is None else _bound_vector(lower_boundaries, len(looks), "lower_boundaries")
    calibration_lower = lower if binding else no_futility
    if upper_boundaries is not None:
        upper = _bound_vector(upper_boundaries, len(looks), "upper_boundaries")
        if np.any(lower > upper):
            raise ValueError("lower boundaries must not exceed upper boundaries")
    elif cumulative_alpha is not None:
        cumulative = _numeric_vector(cumulative_alpha, "cumulative_alpha")
        if len(cumulative) != len(looks) or cumulative[0] < 0 or cumulative[-1] >= 1 or np.any(np.diff(cumulative) < 0):
            raise ValueError("cumulative_alpha must be nondecreasing in [0, 1) with one value per look")
    else:
        conditional = _numeric_vector(conditional_alpha, "conditional_alpha")
        if len(conditional) != len(looks) or np.any((conditional < 0) | (conditional >= 1)):
            raise ValueError("conditional_alpha must be in [0, 1) with one value per look")
        if np.any(~np.isneginf(calibration_lower)):
            raise ValueError("conditional_alpha requires calibration without binding futility")
        cumulative = -np.expm1(np.cumsum(np.log1p(-conditional)))
        if cumulative[-1] >= 1:
            raise ValueError("conditional_alpha implies complete null spending within floating-point precision")

    by_look = []
    risk_rows, observed_events = np.zeros((2, len(looks)), dtype=np.intp)
    observed, expected, score = np.zeros((3, *shape))
    for k, look in enumerate(looks):
        with np.errstate(over="ignore"):
            possible_follow_up = look - calendar_entry
        seen = possible_follow_up >= 0 if entry is None else possible_follow_up > entry
        reported = seen & event & (time <= possible_follow_up)
        risk_rows[k], observed_events[k] = seen.sum(), reported.sum()
        stop = np.minimum(time[seen], possible_follow_up[seen])
        delayed = None if entry is None else entry[seen]
        if timefix and delayed is None:
            stop = _fix_near_ties(stop)
        elif timefix:
            delayed, stop = np.split(_fix_near_ties(np.r_[delayed, stop]), 2)
            if np.any(delayed >= stop):
                raise ValueError("timefix makes an entry time equal to its exit time")
        local_strata = strata_code[seen]
        local_event = reported[seen]
        local_treated = treated[seen]
        records = {}
        with np.errstate(over="ignore", invalid="ignore"):
            for key in np.unique(local_strata[local_event]):
                rows = local_strata == key
                current = _stratum_events(
                    stop[rows], local_event[rows], local_treated[rows], None if delayed is None else delayed[rows], rules,
                )
                records[key] = current
                observed[k] += np.einsum("ij,j->i", current.weights, current.observed)
                expected[k] += np.einsum("ij,j->i", current.weights, current.expected)
                residual = np.where(current.variance > 0, current.expected - current.observed, 0.)
                score[k] += np.einsum("ij,j->i", current.weights, residual)
        by_look.append(records)

    if not all(np.isfinite(values).all() for values in (observed, expected, score)):
        raise ValueError("weighted score moments must be finite")
    covariance, correlation, calibrated, offsets = _overlap_covariance(by_look, active, rules)
    z = np.full(shape, np.nan)
    z[active] = score[active] / np.sqrt(np.diag(covariance))
    direction = z if alternative == "greater" else -z
    statistic = np.nanmax(direction, axis=1)
    nominal = np.array([
        _MaximumTail(
            _correlation(calibrated[offsets[k]:offsets[k + 1], offsets[k]:offsets[k + 1]]),
            False, max_points, integration_tolerance,
        ).probability(statistic[k])
        for k in range(len(looks))
    ])
    distribution = _MaximumDistribution(active, np.zeros(active.sum()), calibrated, max_points, integration_tolerance)
    if upper_boundaries is None:
        upper = _efficacy_boundaries(distribution, calibration_lower, cumulative)
        if np.any(lower > upper):
            raise ValueError("lower boundaries must not exceed upper boundaries")
    null = _maximum_crossings(distribution, looks, lower, upper)
    calibration = null if np.array_equal(lower, calibration_lower) else _maximum_crossings(
        distribution, looks, calibration_lower, upper,
    )
    crossed = np.flatnonzero((statistic >= upper) | (statistic <= lower))
    first = int(crossed[0]) if len(crossed) else None
    reason = None if first is None else ("efficacy" if statistic[first] >= upper[first] else "futility")
    return SequentialMaxComboResult(
        looks, groups, strata, rules, risk_rows, observed_events, active.copy(), observed, expected, score,
        covariance, correlation, z, statistic, nominal, upper, lower, null.upper, null.lower,
        null.continuing, calibration.upper, first, reason,
    )
