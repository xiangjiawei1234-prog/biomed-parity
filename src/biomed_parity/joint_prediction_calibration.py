"""Cox-smoothed calibration of single-event landmark predictions."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from ._cox import _RiskSets, _fit_likelihood
from ._survival_inputs import _fix_near_ties, _numeric_vector
from .joint_prediction_accuracy import _Landmark
from .splines import fit_restricted_cubic_spline


@dataclass(frozen=True)
class DynamicCalibration:
    """Landmark calibration curve, pointwise intervals, and absolute error indices."""

    landmark: float
    horizon: float
    included: NDArray[np.bool_]
    n_events: int
    predicted: NDArray[np.float64]
    observed: NDArray[np.float64]
    confidence_intervals: NDArray[np.float64] | None
    subject_predictions: NDArray[np.float64]
    subject_calibrated: NDArray[np.float64]
    ici: float
    e50: float
    e90: float
    knots: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    coefficient_covariance: NDArray[np.float64]
    log_likelihood: float


def _cloglog(probability):
    if np.any((probability <= 0) | (probability >= 1)):
        raise ValueError("calibration requires predicted risks strictly between zero and one")
    return np.log(-np.log1p(-probability))


def _calibration_knots(predictor, df):
    lower, upper = np.quantile(predictor, [0.05, 0.95])
    if lower == upper:
        raise ValueError("the prediction distribution does not support distinct spline boundary knots")
    if df == 1:
        return np.array([lower, upper])
    inside = predictor[(predictor >= lower) & (predictor <= upper)]
    interior = np.quantile(inside, np.arange(1, df) / df)
    on_left, on_right = interior == lower, interior == upper
    if on_left.all() or on_right.all():
        raise ValueError("all interior spline knots coincide with a boundary knot")
    if on_left.any():
        interior[on_left] += (interior[~on_left].min() - lower) / 8
    if on_right.any():
        interior[on_right] -= (upper - interior[~on_right].max()) / 8
    return np.unique(np.r_[lower, interior, upper])


def _knot_value_design(training, prediction, knots):
    values = np.r_[training, prediction]
    if len(knots) == 2:
        design = ((values - knots[0]) / (knots[1] - knots[0]))[:, None]
    else:
        spline = fit_restricted_cubic_spline(training, knots=knots)
        reference = spline.transform(knots)
        raw = spline.transform(values) - reference[0]
        # Natural spline design whose remaining knot rows are unit vectors.
        design = np.linalg.solve((reference[1:] - reference[0]).T, raw.T).T
    return design[:len(training)], design[len(training):]


def _efron_baseline(risk_sets, beta):
    log_risk = np.einsum("ij,j->i", risk_sets.design, beta)
    shift = max(log_risk)
    risk = np.exp(log_risk - shift)
    first, after = risk_sets.starts[:-1], risk_sets.starts[1:]
    deaths = np.add.reduceat(risk_sets.status.astype(int), first)
    at_deaths = np.repeat(np.arange(len(deaths)), deaths)
    fraction = (np.arange(len(at_deaths)) - np.repeat(np.cumsum(deaths) - deaths, deaths)) / deaths[at_deaths]
    event_risk = np.add.reduceat(risk * risk_sets.status, first)
    denominator = np.cumsum(risk)[after - 1][at_deaths] - fraction * event_risk[at_deaths]
    if np.any(denominator <= 0):
        raise ValueError("Cox baseline risk sets do not support a finite estimate")
    inverse = 1 / denominator
    design_mass = risk[:, None] * risk_sets.design
    event_design = np.add.reduceat(design_mass * risk_sets.status[:, None], first, axis=0)
    risk_design = np.cumsum(design_mass, axis=0)[after - 1][at_deaths]
    moment = risk_design - fraction[:, None] * event_design[at_deaths]
    squared = inverse**2
    return shift, inverse.sum(), squared.sum(), np.einsum("i,ij->j", squared, moment)


def _predicted_incidence(log_relative_risk, baseline):
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        cumulative = np.exp(log_relative_risk + np.log(baseline))
        return -np.expm1(-cumulative)


def dynamic_calibration(
    time: ArrayLike,
    event: ArrayLike,
    risks: ArrayLike,
    landmark: float,
    horizon: float,
    *,
    entry: ArrayLike | None = None,
    df: int | None = None,
    prediction_grid: ArrayLike | None = None,
    confidence_level: float | None = 0.95,
    convention: str = "standard",
) -> DynamicCalibration:
    """Estimate a smooth calibration curve and ICI, E50, and E90.

    The landmark risk set contains those already entered who remain under
    follow-up. A Cox model on a natural spline of complementary log-log
    predicted risk estimates observed risk at the horizon. The default
    grid spans the first to ninety-ninth percentiles of predicted risks.
    """
    data = _Landmark.prepare(time, event, landmark, horizon, entry, "model-based", convention)
    if data.compatibility:
        data.outcomes(data.horizon)
    events = data.event & (data.time <= data.horizon)
    count = int(events.sum())
    if count == 0:
        raise ValueError("calibration requires an observed event between the landmark and horizon")
    risk = data.probabilities(risks, "risks", np.ones_like(events))
    if df is None:
        df = 3 if count > 25 else 2
    if not isinstance(df, Integral) or isinstance(df, (bool, np.bool_)) or not 1 <= df < len(risk):
        raise ValueError("df must be a positive integer smaller than the landmark cohort")
    if confidence_level is not None and (not isinstance(confidence_level, Real) or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must be between zero and one or None")
    grid = (
        np.linspace(*np.quantile(risk, [0.01, 0.99]), 101) if prediction_grid is None
        else _numeric_vector(np.atleast_1d(prediction_grid), "prediction_grid")
    )
    predictor, plot_predictor = _cloglog(risk), _cloglog(grid)
    knots = _calibration_knots(predictor, df)
    design, new_design = _knot_value_design(predictor, plot_predictor, knots)
    center, scale = design.mean(axis=0), design.std(axis=0)
    if np.any(scale == 0):
        raise ValueError("prediction risks do not support the requested Cox spline")
    scaled = (design - center) / scale
    if np.linalg.matrix_rank(scaled) < scaled.shape[1]:
        raise ValueError("prediction risks do not yield a full-rank Cox calibration design")
    stop = _fix_near_ties(np.minimum(data.time, data.horizon))
    sets = _RiskSets.build(stop, events, scaled, np.ones(len(risk)), np.arange(len(risk)))
    beta, log_likelihood, _, covariance = _fit_likelihood([sets], scaled.shape[1], "efron")

    shift, baseline, variance, integrated_design = _efron_baseline(sets, beta)
    z_new = (new_design - center) / scale
    log_relative = np.einsum("ij,j->i", z_new, beta) - shift
    observed = _predicted_incidence(log_relative, baseline)
    subject = _predicted_incidence(np.einsum("ij,j->i", scaled, beta) - shift, baseline)
    absolute_error = np.abs(subject - risk)
    intervals = None
    if confidence_level is not None:
        delta = baseline * z_new - integrated_design
        error = np.sqrt(variance + np.einsum("ij,jk,ik->i", delta, covariance, delta))
        width = norm.isf((1 - confidence_level) / 2) * error
        intervals = np.column_stack((
            _predicted_incidence(log_relative, np.maximum(baseline - width, 0)),
            _predicted_incidence(log_relative, baseline + width),
        ))

    full_prediction = np.full(len(data.included), np.nan)
    full_calibrated = np.full(len(data.included), np.nan)
    full_prediction[data.included] = risk
    full_calibrated[data.included] = subject
    e50, e90 = np.quantile(absolute_error, [0.5, 0.9])
    return DynamicCalibration(
        data.landmark, data.horizon, data.included, count, grid, observed, intervals,
        full_prediction, full_calibrated, float(absolute_error.mean()), float(e50), float(e90),
        knots, beta / scale, covariance / np.outer(scale, scale), float(log_likelihood),
    )
