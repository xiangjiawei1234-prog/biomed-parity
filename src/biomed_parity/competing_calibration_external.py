"""External competing-risk calibration with development and validation uncertainty."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_inputs import _numeric_vector
from .competing_calibration import RiskCalibration, _local_risk, _outcomes, _pseudovalues
from .competing_calibration_bootstrap import _calibration_intervals
from .risk_cross_validation import RiskRefit, _validation_risks
from .risk_external_bootstrap import _external_draws


@dataclass(frozen=True)
class CalibrationBootstrapBand:
    estimate: NDArray[np.float64]
    draws: NDArray[np.float64]
    valid_counts: NDArray[np.int64]
    complete_count: int
    standard_error: NDArray[np.float64]
    pointwise_interval: NDArray[np.float64]
    simultaneous_interval: NDArray[np.float64]


@dataclass(frozen=True)
class ExternalCalibrationBootstrap:
    point: RiskCalibration
    predicted: CalibrationBootstrapBand
    observed: CalibrationBootstrapBand
    gap: CalibrationBootstrapBand
    training_indices: NDArray[np.intp]
    validation_indices: NDArray[np.intp]


def _cutpoints(risks, cutpoints):
    if isinstance(cutpoints, Integral) and not isinstance(cutpoints, (bool, np.bool_)):
        if cutpoints < 1:
            raise ValueError("cutpoints must be a positive quantile count or increasing probabilities")
        inner = np.quantile(risks, np.arange(1, cutpoints) / cutpoints)
        return np.unique(np.r_[0., inner, 1.])
    edges = _numeric_vector(cutpoints, "cutpoints")
    if len(edges) < 2 or edges[0] != 0 or edges[-1] != 1 or np.any(np.diff(edges) <= 0):
        raise ValueError("cutpoints must increase from 0 to 1")
    return edges


def _fixed_calibration(times, events, risks, horizon, cause, edges, estimator):
    bins = np.searchsorted(edges[1:], risks, side="left")
    n = len(edges) - 1
    size = np.bincount(bins, minlength=n)
    predicted = np.full(n, np.nan)
    np.divide(np.bincount(bins, weights=risks, minlength=n), size, out=predicted, where=size > 0)
    observed = np.full(n, np.nan)
    pseudo = None
    if estimator == "local":
        for group in np.flatnonzero(size):
            rows = bins == group
            observed[group] = _local_risk(times[rows], events[rows], cause, horizon)
    elif len(times) >= 2 and times.max() >= horizon:
        pseudo = _pseudovalues(times, events, cause, horizon)
        np.divide(np.bincount(bins, weights=pseudo, minlength=n), size, out=observed, where=size > 0)
    return RiskCalibration(float(horizon), predicted, observed, size, edges, pseudo)


def bootstrap_external_competing_risk_calibration(
    time: ArrayLike,
    status: ArrayLike,
    horizon: float,
    refit_model: RiskRefit,
    *,
    training_size: int,
    cutpoints: ArrayLike | int = 5,
    estimator: Literal["local", "jackknife"] = "local",
    cause: int = 1,
    confidence_level: float = .95,
    n_resamples: int | None = None,
    training_indices: ArrayLike | None = None,
    validation_indices: ArrayLike | None = None,
    resample: Literal["both", "training", "validation"] = "both",
    seed: int | np.random.Generator | None = None,
) -> ExternalCalibrationBootstrap:
    """Calibrate a refitted model on an independent external cohort.

    Callbacks receive development row indices, external row indices, and a
    one-element horizon vector, and return a row-by-one probability matrix.
    Both cohorts can be resampled independently. Validation-only draws use
    the full-development predictions. Repeated rows retain multiplicity.

    Probability group cutpoints begin at zero and end at one. An integer
    produces that many quantile groups in the original external predictions,
    with duplicate cutpoints removed. Only group boundaries remain fixed
    across replicates. The result summarizes the predicted risk, observed
    risk, and their paired difference (observed minus predicted).
    """
    if not isinstance(training_size, Integral) or isinstance(training_size, (bool, np.bool_)) or training_size < 2:
        raise ValueError("training_size must be an integer of at least two")
    if not callable(refit_model):
        raise ValueError("refit_model must be callable")
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if estimator not in ("local", "jackknife"):
        raise ValueError("estimator must be 'local' or 'jackknife'")
    times, events = _outcomes(time, status, horizon, cause)
    if len(times) < 2:
        raise ValueError("external validation requires at least two subjects")
    training, validation = _external_draws(training_size, len(times), training_indices, validation_indices,
                                           n_resamples, resample, seed)
    all_training, all_validation = np.arange(training_size), np.arange(len(times))
    evaluation = np.array([horizon], dtype=float)
    all_training.flags.writeable = all_validation.flags.writeable = evaluation.flags.writeable = False
    original_risks = _validation_risks(refit_model, all_training, all_validation, evaluation, "original model")[:, 0]
    edges = _cutpoints(original_risks, cutpoints)
    point = _fixed_calibration(times, events, original_risks, horizon, cause, edges, estimator)
    predicted = np.empty((len(training), len(edges) - 1))
    observed = np.empty_like(predicted)
    for i, (train, visit) in enumerate(zip(training, validation, strict=True)):
        if resample == "validation":
            risks = original_risks[visit]
        else:
            risks = _validation_risks(refit_model, train, visit, evaluation, f"model resample {i + 1}")[:, 0]
        draw = _fixed_calibration(times[visit], events[visit], risks, horizon, cause, edges, estimator)
        predicted[i], observed[i] = draw.predicted, draw.observed

    def band(values, center, bounds):
        return CalibrationBootstrapBand(center, values, *_calibration_intervals(values, center, confidence_level, bounds))

    observed_bounds = (0., 1.) if estimator == "local" else None
    gap_bounds = (-1., 1.) if estimator == "local" else None
    return ExternalCalibrationBootstrap(
        point, band(predicted, point.predicted, (0., 1.)), band(observed, point.observed, observed_bounds),
        band(observed - predicted, point.observed - point.predicted, gap_bounds), training, validation,
    )
