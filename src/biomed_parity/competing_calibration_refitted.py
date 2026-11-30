"""Nearest-neighbor calibration bands that include refitting uncertainty."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_inputs import _numeric_vector
from .competing_calibration import RiskCalibration, _outcomes, _round_risks, calibrate_competing_risks
from .competing_calibration_bootstrap import _calibration_intervals
from .competing_calibration_external import CalibrationBootstrapBand
from .risk_bootstrap import _resamples
from .risk_cross_validation import RiskRefit, _validation_risks
from .risk_external_bootstrap import _external_draws


@dataclass(frozen=True)
class RefittedNneCalibration:
    point: RiskCalibration
    grid: NDArray[np.float64]
    observed: CalibrationBootstrapBand
    gap: CalibrationBootstrapBand
    training_indices: NDArray[np.intp]
    validation_indices: NDArray[np.intp]


def _calibration_draws(n, training_size, training, validation, n_resamples, resample, seed):
    if training_size is not None:
        mode = "both" if resample is None else resample
        fit, score = _external_draws(training_size, n, training, validation, n_resamples, mode, seed)
        return fit, score, mode == "validation"
    if resample not in (None, "paired") or validation is not None:
        raise ValueError("same-cohort calibration uses paired training_indices; supply training_size for two cohorts")
    count = 200 if n_resamples is None else n_resamples
    if not isinstance(count, Integral) or isinstance(count, (bool, np.bool_)) or count < 1:
        raise ValueError("n_resamples must be a positive integer")
    rows = _resamples(training, n, None, count, True, seed)
    if n_resamples is not None and len(rows) != count:
        raise ValueError("n_resamples must match the number of training_indices draws")
    rows.flags.writeable = False
    return rows, rows, False


def bootstrap_refitted_nne_calibration(
    time: ArrayLike,
    status: ArrayLike,
    horizon: float,
    refit_model: RiskRefit,
    *,
    grid: ArrayLike | None = None,
    estimator: Literal["local", "jackknife"] = "local",
    bandwidth: float | None = None,
    round_digits: int | None = 2,
    cause: int = 1,
    confidence_level: float = .95,
    training_size: int | None = None,
    training_indices: ArrayLike | None = None,
    validation_indices: ArrayLike | None = None,
    n_resamples: int | None = None,
    resample: Literal["paired", "both", "training", "validation"] | None = None,
    seed: int | np.random.Generator | None = None,
) -> RefittedNneCalibration:
    """Refit models and calibrate their predictions on a fixed probability grid.

    Omit training_size for the same cohort with paired row resampling. Supply
    training_size for an independent development cohort and choose whether to
    resample both cohorts or only one. The callback takes training indices,
    validation indices, and a one-element horizon array.

    Each draw constructs new neighborhoods with the original bandwidth. The
    returned calibration curve is interpolated on the fixed grid within its
    observed prediction range, preserving undefined local estimates.
    """
    if not callable(refit_model):
        raise ValueError("refit_model must be callable")
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if estimator not in ("local", "jackknife"):
        raise ValueError("estimator must be 'local' or 'jackknife'")
    if training_size is not None and (not isinstance(training_size, Integral) or
                                      isinstance(training_size, (bool, np.bool_)) or training_size < 2):
        raise ValueError("training_size must be an integer of at least two")
    times, events = _outcomes(time, status, horizon, cause)
    if len(times) < 2:
        raise ValueError("refitted calibration requires at least two subjects")
    training, validation, reuse_model = _calibration_draws(
        len(times), training_size, training_indices, validation_indices, n_resamples, resample, seed,
    )
    full_training = np.arange(len(times) if training_size is None else training_size)
    full_validation = np.arange(len(times))
    evaluation = np.array([horizon], dtype=float)
    full_training.flags.writeable = full_validation.flags.writeable = evaluation.flags.writeable = False
    original_risks = _validation_risks(refit_model, full_training, full_validation, evaluation, "original model")[:, 0]
    point = calibrate_competing_risks(times, events, original_risks, horizon, cause=cause, method="nne",
                                      estimator=estimator, bandwidth=bandwidth, round_digits=round_digits)
    grid = point.predicted.copy() if grid is None else _numeric_vector(grid, "grid")
    if np.any((grid < 0) | (grid > 1)) or np.any(np.diff(grid) <= 0):
        raise ValueError("grid must contain increasing probabilities in [0, 1]")

    def evaluate(curve):
        return np.interp(grid, curve.predicted, curve.observed, left=np.nan, right=np.nan)

    estimate = evaluate(point)
    draws = np.full((len(training), len(grid)), np.nan)
    for index, (fit, score) in enumerate(zip(training, validation, strict=True)):
        if times[score].max() < horizon or (estimator == "jackknife" and len(score) < 2):
            continue
        risk = original_risks[score] if reuse_model else _validation_risks(
            refit_model, fit, score, evaluation, f"calibration resample {index}",
        )[:, 0]
        if bandwidth is None and point.bandwidth >= 1:
            risk = _round_risks(risk, round_digits)
        curve = calibrate_competing_risks(times[score], events[score], risk, horizon, cause=cause, method="nne",
                                          estimator=estimator, bandwidth=point.bandwidth, round_digits=round_digits)
        draws[index] = evaluate(curve)
    bounds = (0., 1.) if estimator == "local" else None
    observed = CalibrationBootstrapBand(estimate, draws, *_calibration_intervals(draws, estimate, confidence_level, bounds))
    gap = CalibrationBootstrapBand(
        estimate - grid, draws - grid, observed.valid_counts, observed.complete_count, observed.standard_error,
        observed.pointwise_interval - grid[:, None], observed.simultaneous_interval - grid[:, None],
    )
    return RefittedNneCalibration(point, grid, observed, gap, training, validation)
