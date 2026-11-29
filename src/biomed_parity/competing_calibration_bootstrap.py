"""Cohort-bootstrap inference for a fixed competing-risk calibration grid."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .calibration import _resamples
from .competing_calibration import RiskCalibration, _calibration_table, _local_risk, _pseudovalues


@dataclass(frozen=True)
class RiskCalibrationBootstrap:
    point: RiskCalibration
    draws: NDArray[np.float64]
    valid_counts: NDArray[np.int64]
    complete_count: int
    standard_error: NDArray[np.float64]
    pointwise_interval: NDArray[np.float64]
    simultaneous_interval: NDArray[np.float64]


def _calibration_intervals(draws, estimate, confidence_level, bounds=None):
    valid = np.isfinite(draws)
    valid_counts = valid.sum(axis=0)
    covered = np.isfinite(estimate)
    pointwise = np.full((len(estimate), 2), np.nan)
    simultaneous = pointwise.copy()
    errors = np.full(len(estimate), np.nan)
    tail = (1 - confidence_level) / 2
    for j in np.flatnonzero((valid_counts >= 2) & covered):
        estimates = draws[valid[:, j], j]
        errors[j] = estimates.std(ddof=1)
        pointwise[j] = np.quantile(estimates, [tail, 1 - tail])
    complete = valid[:, covered].all(axis=1) if covered.any() else np.zeros(len(draws), dtype=bool)
    if complete.sum() >= 2:
        difference = np.abs(draws[complete][:, covered] - estimate[covered])
        critical = np.quantile(difference.max(axis=1), confidence_level)
        simultaneous[covered] = estimate[covered, None] + [-critical, critical]
        if bounds is not None:
            simultaneous = simultaneous.clip(*bounds)
    return valid_counts, int(complete.sum()), errors, pointwise, simultaneous


def bootstrap_competing_risk_calibration(
    time: ArrayLike,
    status: ArrayLike,
    risks: ArrayLike,
    horizon: float,
    *,
    cause: int = 1,
    method: Literal["quantile", "nne"] = "quantile",
    estimator: Literal["local", "jackknife"] = "local",
    groups: int | ArrayLike = 10,
    bandwidth: float | None = None,
    round_digits: int | None = 2,
    confidence_level: float = .95,
    n_resamples: int | None = None,
    seed: int | np.random.Generator | None = None,
    bootstrap_indices: ArrayLike | None = None,
) -> RiskCalibrationBootstrap:
    """Resample validation-cohort rows and keep predictions and neighborhoods fixed.

    Each draw recomputes the local Aalen–Johansen curve or the full-cohort
    jackknife pseudo-values. This measures calibration uncertainty conditional
    on the given model, predictions, and grouping. If no indices are supplied,
    1,000 ordinary row draws are used by default. Simultaneous bounds use a
    maximum absolute deviation over the finite original calibration grid.
    """
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be strictly between zero and one")
    times, events, neighborhoods, point = _calibration_table(
        time, status, risks, horizon, cause, method, estimator, groups, bandwidth, round_digits,
    )
    if bootstrap_indices is None:
        count = 1000 if n_resamples is None else n_resamples
        if not isinstance(count, Integral) or isinstance(count, (bool, np.bool_)) or count < 1:
            raise ValueError("n_resamples must be a positive integer")
        rng = np.random.default_rng(seed)
        selections = (rng.integers(0, len(times), len(times)) for _ in range(count))
    else:
        selections = _resamples(len(times), bootstrap_indices, n_resamples, seed)
        count = len(selections)

    draws = np.empty((count, len(neighborhoods)))
    for i, selection in enumerate(selections):
        multiplicity = np.bincount(selection.astype(np.intp, copy=False), minlength=len(times))
        if estimator == "local":
            for j, neighbors in enumerate(neighborhoods):
                rows = np.repeat(neighbors, multiplicity[neighbors])
                draws[i, j] = _local_risk(times[rows], events[rows], cause, horizon)
        else:
            rows = np.repeat(np.arange(len(times)), multiplicity)
            if times[rows].max() < horizon:
                draws[i] = np.nan
                continue
            pseudo = _pseudovalues(times[rows], events[rows], cause, horizon)
            totals = np.bincount(rows, weights=pseudo, minlength=len(times))
            for j, neighbors in enumerate(neighborhoods):
                size = multiplicity[neighbors].sum()
                draws[i, j] = totals[neighbors].sum() / size if size else np.nan

    bounds = (0., 1.) if estimator == "local" else None
    return RiskCalibrationBootstrap(point, draws, *_calibration_intervals(draws, point.observed, confidence_level, bounds))
