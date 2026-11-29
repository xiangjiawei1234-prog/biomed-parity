"""Parametric regression for mixed interval-censored survival data."""

from dataclasses import dataclass
from math import log, pi

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import erfcx, log_expit, log_ndtr, ndtri_exp

from .interval_censoring import _observation_intervals
from .interval_regression import _real_design


_BASELINE_NAMES = {
    "exponential": ("log_scale",),
    "weibull": ("log_shape", "log_scale"),
    "loglogistic": ("log_alpha", "log_beta"),
    "lnorm": ("mu", "log_s"),
}
_LOCATION = {"exponential": 0, "weibull": 1, "loglogistic": 0, "lnorm": 0}


@dataclass(frozen=True)
class IntervalParametricFit:
    """Baseline parameters at the mean design, then raw-design coefficients."""

    distribution: str
    model: str
    baseline_parameter_names: tuple[str, ...]
    baseline_parameters: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64]
    center: NDArray[np.float64]
    log_likelihood: float

    def _effect(self, moderators):
        if moderators is None:
            return np.array(0.0)
        design = _real_design(moderators)
        if not design.ndim or design.shape[-1] != len(self.coefficients):
            raise ValueError("moderators must contain one value per fitted coefficient")
        return np.einsum("...j,j->...", design - self.center, self.coefficients)

    def _prediction(self, time, moderators):
        time = np.asarray(time)
        if time.dtype.kind not in "biuf" or np.isnan(time).any() or np.any(time < 0):
            raise ValueError("time must contain nonnegative numbers")
        with np.errstate(divide="ignore"):
            log_time = np.log(time.astype(float))
        return _log_values(log_time, self._effect(moderators), self.baseline_parameters,
                           self.distribution, self.model)

    def survival(self, time: ArrayLike, moderators: ArrayLike | None = None) -> NDArray[np.float64]:
        """Return survival at time, broadcasting over supplied moderator rows."""
        return np.exp(self._prediction(time, moderators)[1])

    def event_probability(self, time: ArrayLike, moderators: ArrayLike | None = None) -> NDArray[np.float64]:
        """Return the probability that the event time is no greater than time."""
        return np.exp(self._prediction(time, moderators)[0])

    def quantile(self, probability: ArrayLike, moderators: ArrayLike | None = None) -> NDArray[np.float64]:
        """Return event-time quantiles, with probabilities zero and one allowed."""
        probability = _real_design(probability)
        if np.any((probability < 0) | (probability > 1)):
            raise ValueError("probability must be in [0, 1]")
        effect = self._effect(moderators)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            log_cdf, log_survival = np.log(probability), np.log1p(-probability)
            log_hazard = np.log(-log_survival)
            if self.model == "ph":
                log_hazard = log_hazard - effect
                log_cdf, log_survival = _hazard_probabilities(log_hazard)
            elif self.model == "po":
                log_odds = log_cdf - log_survival + effect
                log_cdf, log_survival = log_expit(log_odds), log_expit(-log_odds)
                log_hazard = _log_cumulative(log_cdf, log_survival)
            log_time = _baseline_quantile(log_cdf, log_survival, log_hazard, self.baseline_parameters,
                                          self.distribution)
            if self.model == "aft":
                log_time = log_time + effect
            return np.exp(log_time)


def _hazard_probabilities(log_cumulative):
    log_survival = -np.exp(log_cumulative)
    log_cdf = np.where(log_cumulative < -36, log_cumulative, np.log(-np.expm1(log_survival)))
    return log_cdf, log_survival


def _log_cumulative(log_cdf, log_survival):
    return np.where(log_cdf < -36, log_cdf, np.log(-log_survival))


def _baseline_quantile(log_cdf, log_survival, log_hazard, parameters, distribution):
    if distribution == "exponential":
        return parameters[0] + log_hazard
    if distribution == "weibull":
        return parameters[1] + log_hazard * np.exp(-parameters[0])
    if distribution == "loglogistic":
        return parameters[0] + (log_cdf - log_survival) * np.exp(-parameters[1])
    normal = np.where(log_cdf < -log(2), ndtri_exp(log_cdf), -ndtri_exp(log_survival))
    return parameters[0] + np.exp(parameters[1]) * normal


def _baseline(log_time, parameters, distribution):
    if distribution in ("exponential", "weibull"):
        log_shape, log_scale = (0.0, parameters[0]) if distribution == "exponential" else parameters
        log_cumulative = np.exp(log_shape) * (log_time - log_scale)
        log_cdf, log_survival = _hazard_probabilities(log_cumulative)
        log_hazard = log_shape + log_cumulative - log_time
    elif distribution == "loglogistic":
        log_scale, log_shape = parameters
        odds = np.exp(log_shape) * (log_time - log_scale)
        log_cdf, log_survival = log_expit(odds), log_expit(-odds)
        log_cumulative = _log_cumulative(log_cdf, log_survival)
        log_hazard = log_shape + log_cdf - log_time
    else:
        location, log_scale = parameters
        z = (log_time - location) * np.exp(-log_scale)
        log_cdf, log_survival = log_ndtr(z), log_ndtr(-z)
        log_cumulative = _log_cumulative(log_cdf, log_survival)
        log_mills = np.where(z > 0, log(2 / pi) / 2 - np.log(erfcx(z / np.sqrt(2))),
                             -0.5 * z * z - log(2 * pi) / 2 - log_survival)
        log_hazard = log_mills - log_scale - log_time
    return log_cdf, log_survival, log_cumulative, log_hazard


def _log_values(log_time, effect, parameters, distribution, model):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        clock = log_time - effect if model == "aft" else log_time
        log_cdf, log_survival, log_cumulative, log_hazard = _baseline(clock, parameters, distribution)
        if model == "ph":
            log_cdf, log_survival = _hazard_probabilities(log_cumulative + effect)
            log_density = log_hazard + effect + log_survival
        elif model == "po":
            base = log_cdf
            odds = base - log_survival - effect
            log_cdf, log_survival = log_expit(odds), log_expit(-odds)
            log_density = log_hazard + (log_cdf - base) + log_survival
        else:
            log_density = log_hazard + log_survival - effect
    return log_cdf, log_survival, log_density


def _log_difference(large, small):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isneginf(large), -np.inf, large + np.log(-np.expm1(small - large)))


def _log_observations(log_left, log_right, exact, effect, parameters, distribution, model):
    lower_cdf, lower_survival, log_density = _log_values(log_left, effect, parameters, distribution, model)
    upper_cdf, upper_survival, _ = _log_values(log_right, effect, parameters, distribution, model)
    log_probability = np.where(upper_cdf < lower_survival, _log_difference(upper_cdf, lower_cdf),
                               _log_difference(lower_survival, upper_survival))
    return np.where(exact, log_density, log_probability)


def _information(objective, coefficients):
    # Finite differences of the unpenalized observed negative log likelihood.
    steps = np.finfo(float).eps**0.25 * np.maximum(1.0, np.abs(coefficients))
    moves = np.diag(steps)
    information = np.empty((len(steps), len(steps)))
    value = objective(coefficients)
    for i, dx in enumerate(moves):
        information[i, i] = (objective(coefficients + dx) + objective(coefficients - dx) - 2 * value) / steps[i]**2
        for j in range(i):
            dy = moves[j]
            cross = (objective(coefficients + dx + dy) + objective(coefficients - dx - dy)
                     - objective(coefficients + dx - dy) - objective(coefficients - dx + dy))
            information[i, j] = information[j, i] = cross / (4 * steps[i] * steps[j])
    if not np.isfinite(information).all():
        raise np.linalg.LinAlgError("the observed information is not finite")
    return information


def fit_interval_parametric(
    left: ArrayLike,
    right: ArrayLike,
    moderators: ArrayLike | None = None,
    *,
    model: str = "ph",
    distribution: str = "weibull",
    weights: ArrayLike | None = None,
) -> IntervalParametricFit:
    """Fit an unpenalized PH, PO, or AFT model by interval likelihood.

    Use zero on the left for left censoring and infinity or NaN on the
    right for right censoring. Exact times must be positive. Finite intervals
    narrower than 1e-6 are evaluated at their midpoint as in icenReg.
    ``moderators`` is a finite numeric design without an intercept.
    """
    if distribution not in _BASELINE_NAMES or model not in ("ph", "po", "aft"):
        raise ValueError("distribution must be exponential, weibull, loglogistic, or lnorm and model ph, po, or aft")
    right = np.asarray(right)
    if right.dtype.kind in "biuf":
        right = np.where(np.isnan(right), np.inf, right)
    left, right, _, weighting, active = _observation_intervals(left, right, (0, 1), weights)
    design = np.zeros((len(active), 0)) if moderators is None else _real_design(moderators)
    if design.ndim != 2 or design.shape[0] != len(active):
        raise ValueError("moderators must be a matrix with one row per observation")
    magnitude = np.max(np.abs(design), axis=0)
    magnitude[magnitude == 0] = 1
    design = design / magnitude
    relative_center = design.mean(axis=0)
    design = design[active] - relative_center
    relative_scale = design.std(axis=0)
    if np.any(relative_scale == 0):
        raise ValueError("moderators must have full rank without an intercept on positive-weight observations")
    design = design / relative_scale
    if np.linalg.matrix_rank(np.column_stack((np.ones(len(left)), design))) < design.shape[1] + 1:
        raise ValueError("moderators must have full rank without an intercept on positive-weight observations")
    center, scale = relative_center * magnitude, relative_scale * magnitude
    if np.any(scale == 0):
        raise ValueError("moderators are below the supported numerical scale")
    exact = right - left < 1e-6
    if np.any(exact & (right == 0)):
        raise ValueError("exact event times must be positive")
    if not np.isfinite(right).any() or not np.any((left > 0) | exact):
        raise ValueError("constant censoring direction does not identify a finite location")
    # Time and column rescaling keep numeric derivatives on comparable scales.
    left = np.where(exact, left + (right - left) * 0.5, left)
    right = np.where(exact, left, right)
    with np.errstate(divide="ignore"):
        log_left, log_right = np.log(left), np.log(right)
    proxy = np.where(np.isfinite(log_left), log_left, log_right)
    anchor = float(np.median(proxy[np.isfinite(proxy)]))
    log_left -= anchor
    log_right -= anchor
    with np.errstate(over="ignore"):
        total_weight = weighting.sum()
    if not np.isfinite(total_weight):
        raise ValueError("total weight is outside the supported numerical range")
    normalized = weighting / total_weight
    names = _BASELINE_NAMES[distribution]
    n_base = len(names)

    def objective(parameters):
        effect = np.einsum("ij,j->i", design, parameters[n_base:])
        log_obs = _log_observations(log_left, log_right, exact, effect, parameters[:n_base], distribution, model)
        if not np.isfinite(log_obs).all():
            return np.inf
        return -float(np.sum(normalized * log_obs))

    initial = np.zeros(n_base + design.shape[1])
    with np.errstate(invalid="ignore", over="ignore"):
        optimum = minimize(objective, initial, method="BFGS", jac="3-point", options={"gtol": 1e-8})
    if not np.isfinite(optimum.fun) or not np.isfinite(optimum.jac).all() or np.max(np.abs(optimum.jac)) > 1e-6:
        raise np.linalg.LinAlgError("interval likelihood did not converge to a finite stationary estimate")
    information = _information(objective, optimum.x)
    covariance = cho_solve(cho_factor(information), np.eye(len(optimum.x))) / total_weight
    parameter_scale = np.r_[np.ones(n_base), scale]
    covariance = covariance / parameter_scale[:, None] / parameter_scale[None, :]
    baseline = optimum.x[:n_base].copy()
    baseline[_LOCATION[distribution]] += anchor
    log_likelihood = -(optimum.fun * total_weight + anchor * weighting[exact].sum())
    return IntervalParametricFit(distribution, model, names, baseline, optimum.x[n_base:] / scale, covariance, center,
                                 float(log_likelihood))
