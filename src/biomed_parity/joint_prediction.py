"""Dynamic survival prediction under a Gaussian shared-parameter joint model."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import qr, solve_triangular
from scipy.optimize import minimize
from scipy.special import exprel, logsumexp, roots_hermitenorm

from ._survival_inputs import _numeric_vector


@dataclass(frozen=True)
class JointPredictionDraw:
    """One draw of shared model parameters, with fixed effects for the subject."""

    longitudinal_intercept: float
    longitudinal_slope: float
    residual_sd: float
    random_effect_covariance: ArrayLike
    baseline_rates: ArrayLike
    association: float
    log_hazard_offset: float = 0.0


@dataclass(frozen=True)
class DynamicSurvivalPrediction:
    """Dynamic probabilities and uncertainty across the supplied parameter draws."""

    horizons: NDArray[np.float64]
    risk: NDArray[np.float64]
    survival: NDArray[np.float64]
    log_survival: NDArray[np.float64]
    risk_draws: NDArray[np.float64]
    draw_log_landmark_survival: NDArray[np.float64]
    parameter_standard_deviation: NDArray[np.float64] | None
    risk_credible_intervals: NDArray[np.float64] | None


def _optional_vector(values, name):
    array = np.asarray(values)
    return np.empty(0) if array.shape == (0,) else _numeric_vector(values, name)


def _covariance_factor(values):
    covariance = np.asarray(values)
    if (covariance.shape not in ((1, 1), (2, 2))
            or covariance.dtype.kind not in "iuf" or not np.isfinite(covariance).all()):
        raise ValueError("random_effect_covariance must be a finite 1×1 or 2×2 real matrix")
    covariance = covariance.astype(float)
    magnitude = np.abs(covariance).max()
    if not np.allclose(covariance, covariance.T, rtol=0, atol=1e-12 * magnitude):
        raise ValueError("random_effect_covariance must be symmetric")
    covariance = covariance / 2 + covariance.T / 2
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(covariance)
        if values[0] < -1e-12 * magnitude:
            raise ValueError("random_effect_covariance must be positive semidefinite") from None
        positive = values > 0
        return vectors[:, positive] * np.sqrt(values[positive])


def _conditional_gaussian(times, residuals, residual_sd, prior_factor):
    """Gaussian posterior of the random effects, before landmark conditioning."""
    dimension, rank = prior_factor.shape
    if rank == 0 or len(times) == 0:
        return np.zeros(dimension), prior_factor
    design = np.ones((len(times), dimension))
    if dimension == 2:
        design[:, 1] = times
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        standardized = design.dot(prior_factor) / residual_sd
        response = residuals / residual_sd
    if not (np.isfinite(standardized).all() and np.isfinite(response).all()):
        raise ValueError("longitudinal model exceeds the supported numerical range")
    # A QR factorization of the augmented least-squares system gives both
    # the posterior mean and a covariance factor without forming normal equations.
    orthogonal, triangular = qr(np.vstack((np.eye(rank), standardized)), mode="economic")
    conditional = solve_triangular(triangular, orthogonal[rank:].T.dot(response))
    inverse_factor = solve_triangular(triangular, np.eye(rank))
    return prior_factor.dot(conditional), prior_factor.dot(inverse_factor)


@lru_cache(maxsize=16)
def _normal_quadrature(order, dimension):
    if dimension == 0:
        return np.empty((1, 0)), np.zeros(1)
    nodes, weights = roots_hermitenorm(order)
    with np.errstate(divide="ignore"):
        log_weights = np.log(weights) - np.log(np.sqrt(2 * np.pi))
    if dimension == 1:
        return nodes[:, None], log_weights
    grid = np.column_stack((np.repeat(nodes, order), np.tile(nodes, order)))
    return grid, np.add.outer(log_weights, log_weights).ravel()


def _log_hazard_pieces(low, high, rates, intercept, slope):
    width = high - low
    anchor = np.where(slope > 0, high, low)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        k = np.abs(slope) * width
        # The large-k expression avoids losing the integral of a steep
        # slope when the product of slope and interval width overflows.
        log_width = np.where(
            k > 1, np.log(-np.expm1(-k)) - np.log(np.abs(slope)),
            np.log(width) + np.log(exprel(-np.minimum(k, 1))),
        )
        log_pieces = intercept + slope * anchor + np.log(rates) + log_width
    return log_pieces, anchor, k


def _landmark_quadrature(nodes, log_weights, landmark, breaks, rates, intercept, slope, loading):
    """Recenter the Gaussian rule at the mode of the event-free posterior."""
    low = np.r_[0.0, breaks]
    high = np.minimum(landmark, np.r_[breaks, np.inf])
    use = (high > low) & (rates > 0)
    if not use.any() or not loading.shape[1]:
        return nodes, log_weights
    low, high = low[use], high[use]
    width = high - low
    rates = rates[use]
    rank = loading.shape[1]

    def landmark_moments(z):
        a, c = np.array([intercept, slope]) + loading.dot(z)
        log_mass, anchor, k = _log_hazard_pieces(low, high, rates, a, c)
        log_hazard = logsumexp(log_mass)
        # The displacement from the larger-hazard endpoint has density
        # proportional to exp(-k*x), for x between zero and one.
        large = k >= 1e-3
        small = np.minimum(k, 1e-3)
        displacement = 0.5 - small / 12
        variance = 1 / 12 - small**2 / 240
        kl = k[large]
        reciprocal = 1 / kl
        exp_neg = np.exp(-kl)
        denominator = -np.expm1(-kl)
        displacement[large] = reciprocal - exp_neg / denominator
        variance[large] = reciprocal**2 - exp_neg / denominator**2
        time_means = anchor + np.copysign(width, -c) * displacement
        mean_loading = loading[0] + time_means[:, None] * loading[1]
        with np.errstate(over="ignore", invalid="ignore"):
            weights = np.exp(log_mass - log_hazard)
            curvature = weights.dot((np.sqrt(variance) * width)**2)
        return log_hazard, weights, mean_loading, curvature

    def objective(z):
        log_hazard, weights, mean_loading, _ = landmark_moments(z)
        value = np.logaddexp(log_hazard, np.log1p(z.dot(z) / 2))
        gradient = np.exp(log_hazard - value) * weights.dot(mean_loading) + np.exp(-value) * z
        return value, gradient

    mode = minimize(objective, np.zeros(rank), method="BFGS", jac=True, options={"gtol": 1e-9})
    log_hazard, weights, mean_loading, curvature = landmark_moments(mode.x)
    if not np.isfinite(log_hazard) or log_hazard > np.log(np.finfo(float).max):
        return nodes, log_weights
    with np.errstate(over="ignore", invalid="ignore"):
        information = mean_loading.T.dot(weights[:, None] * mean_loading)
        information += curvature * np.outer(loading[1], loading[1])
        precision = np.eye(rank) + np.exp(log_hazard) * information
    if not np.isfinite(precision).all():
        return nodes, log_weights
    cholesky = np.linalg.cholesky(precision)
    inverse_factor = solve_triangular(cholesky, np.eye(rank), lower=True)
    shifted = nodes.dot(inverse_factor) + mode.x
    correction = (np.einsum("ij,ij->i", nodes, nodes) - np.einsum("ij,ij->i", shifted, shifted)) / 2
    return shifted, log_weights + correction - np.log(cholesky.diagonal()).sum()


def _cumulative_hazard(start, stop, breakpoints, rates, intercept, slope):
    low = np.maximum(start, np.r_[0.0, breakpoints])
    high = np.minimum(stop, np.r_[breakpoints, np.inf])
    use = (high > low) & (rates > 0)
    if not use.any():
        return np.zeros_like(intercept)
    log_pieces, _, _ = _log_hazard_pieces(low[use], high[use], rates[use], intercept[:, None], slope[:, None])
    if np.isnan(log_pieces).any():
        raise ValueError("joint hazard exceeds the supported numerical range")
    with np.errstate(over="ignore", under="ignore"):
        return np.exp(logsumexp(log_pieces, axis=1))


def _predict_draw(draw, times, measurements, landmark, horizons, breaks, order):
    if not isinstance(draw, JointPredictionDraw):
        raise ValueError("draws must contain JointPredictionDraw values")
    numbers = (draw.longitudinal_intercept, draw.longitudinal_slope, draw.residual_sd,
               draw.association, draw.log_hazard_offset)
    if any(not isinstance(value, Real) or not np.isfinite(value) for value in numbers) or draw.residual_sd <= 0:
        raise ValueError("draw coefficients must be finite and residual_sd must be positive")
    rates = _numeric_vector(draw.baseline_rates, "baseline_rates")
    if len(rates) != len(breaks) + 1 or np.any(rates < 0):
        raise ValueError("baseline_rates must be nonnegative with one rate per interval")
    factor = _covariance_factor(draw.random_effect_covariance)
    dimension = factor.shape[0]
    if draw.association == 0 or not np.any(rates):
        intercept = np.array([draw.log_hazard_offset])
        slope = np.zeros(1)
        log_weights = np.zeros(1)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            residuals = measurements - draw.longitudinal_intercept - draw.longitudinal_slope * times
        mean, factor = _conditional_gaussian(times, residuals, draw.residual_sd, factor)
        nodes, log_weights = _normal_quadrature(order, factor.shape[1])
        with np.errstate(over="ignore", invalid="ignore"):
            intercept = draw.association * (draw.longitudinal_intercept + mean[0]) + draw.log_hazard_offset
            slope = draw.association * (draw.longitudinal_slope + (mean[1] if dimension == 2 else 0))
            if dimension == 1:
                factor = np.vstack((factor, np.zeros((1, factor.shape[1]))))
            loading = draw.association * factor
        if not (np.isfinite(intercept) and np.isfinite(slope) and np.isfinite(loading).all()):
            raise ValueError("joint hazard exceeds the supported numerical range")
        nodes, log_weights = _landmark_quadrature(
            nodes, log_weights, landmark, breaks, rates, intercept, slope, loading,
        )
        intercept, slope = (nodes.dot(loading.T) + [intercept, slope]).T

    past_hazard = _cumulative_hazard(0.0, landmark, breaks, rates, intercept, slope)
    log_mass = log_weights - past_hazard
    normalization = logsumexp(log_mass)
    if not np.isfinite(normalization):
        raise ValueError("landmark survival could not be resolved at the quadrature nodes")
    weights = np.exp(log_mass - normalization)
    risk = np.empty(len(horizons))
    log_survival = np.empty(len(horizons))
    for j, horizon in enumerate(horizons):
        future_hazard = _cumulative_hazard(landmark, horizon, breaks, rates, intercept, slope)
        risk[j] = weights.dot(-np.expm1(-future_hazard))
        log_survival[j] = logsumexp(log_mass - normalization - future_hazard)
    risk = np.clip(risk, 0, 1)
    log_survival = np.minimum(log_survival, 0)
    risk[horizons == landmark] = log_survival[horizons == landmark] = 0
    return risk, log_survival, min(float(normalization), 0.0)


def dynamic_survival_prediction(
    measurement_times: ArrayLike,
    measurements: ArrayLike,
    landmark: float,
    horizons: ArrayLike,
    draws: Iterable[JointPredictionDraw],
    *,
    baseline_breakpoints: ArrayLike = (),
    quadrature_order: int = 48,
    confidence_level: float = 0.95,
) -> DynamicSurvivalPrediction:
    """Predict event by each absolute horizon given event-free history.

    The longitudinal marker has an affine time mean, with a random intercept
    or a random intercept and slope. The event hazard uses the shared current
    marker value and a piecewise constant baseline. Breakpoints are the
    positive internal boundaries, and the last rate continues indefinitely.
    Each draw integrates its own conditional random effects. The supplied
    draws retain equal weight in the resulting parameter-posterior summary.
    """
    if not isinstance(landmark, Real) or not np.isfinite(landmark) or landmark < 0:
        raise ValueError("landmark must be finite and nonnegative")
    evaluation = _numeric_vector(horizons, "horizons")
    if np.any(evaluation < landmark):
        raise ValueError("horizons must occur at or after landmark")
    times = _optional_vector(measurement_times, "measurement_times")
    marker = _optional_vector(measurements, "measurements")
    if times.shape != marker.shape or np.any((times < 0) | (times > landmark)):
        raise ValueError("measurements and times must align within [0, landmark]")
    breaks = _optional_vector(baseline_breakpoints, "baseline_breakpoints")
    if np.any(breaks <= 0) or np.any(np.diff(breaks) <= 0):
        raise ValueError("baseline_breakpoints must be positive and strictly increasing")
    if (not isinstance(quadrature_order, Integral) or isinstance(quadrature_order, (bool, np.bool_))
            or quadrature_order < 2):
        raise ValueError("quadrature_order must be an integer of at least two")
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")
    try:
        draws = tuple(draws)
    except TypeError as error:
        raise ValueError("draws must be a nonempty iterable of JointPredictionDraw values") from error
    if not draws:
        raise ValueError("draws must contain at least one JointPredictionDraw")
    summaries = [
        _predict_draw(draw, times, marker, landmark, evaluation, breaks, quadrature_order) for draw in draws
    ]
    risk_draws, log_survival_draws, log_landmark = (np.asarray(column) for column in zip(*summaries, strict=True))
    log_survival = np.minimum(logsumexp(log_survival_draws, axis=0) - np.log(len(draws)), 0)
    deviation, bounds = None, None
    if len(draws) > 1:
        alpha = (1 - confidence_level) / 2
        deviation = risk_draws.std(axis=0, ddof=1)
        bounds = np.quantile(risk_draws, [alpha, 1 - alpha], axis=0).T
    return DynamicSurvivalPrediction(
        evaluation, risk_draws.mean(axis=0), np.exp(log_survival), log_survival,
        risk_draws, log_landmark, deviation, bounds,
    )
