"""Parametric regression for mixed interval-censored survival data."""

from dataclasses import dataclass
from math import log, pi

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize
from scipy.special import (
    erfcx, gammainc, gammaincc, gammainccinv, gammaincinv, gammaln, log_expit, log_ndtr, ndtri_exp,
)

from .interval_censoring import _observation_intervals
from .interval_regression import _real_design


_BASELINE_NAMES = {
    "exponential": ("log_scale",),
    "weibull": ("log_shape", "log_scale"),
    "loglogistic": ("log_alpha", "log_beta"),
    "lnorm": ("mu", "log_s"),
    "gamma": ("log_shape", "log_scale"),
    "generalgamma": ("mu", "log_s", "Q"),
}
_LOCATION = {"exponential": 0, "weibull": 1, "loglogistic": 0, "lnorm": 0, "gamma": 1, "generalgamma": 0}
_LOG_TWO_PI_HALF = log(2 * pi) / 2
_FLOAT_EPS = np.finfo(float).eps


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

    def _time_values(self, time, effect):
        with np.errstate(divide="ignore"):
            return _log_values(np.log(time), effect, self.baseline_parameters, self.distribution, self.model)

    def _prediction(self, time, moderators, entry, right_truncation):
        time = _times(time, "time")
        effect = self._effect(moderators)
        if entry is None and right_truncation is None:
            return self._time_values(time, effect)[:2]
        entry, right_truncation = _truncation_window(entry, right_truncation)
        before = self._time_values(entry, effect)
        after = self._time_values(right_truncation, effect)
        observed = self._time_values(np.clip(time, entry, right_truncation), effect)
        log_mass = _window_probability(before, after)
        if not np.isfinite(log_mass).all():
            raise ValueError("the truncation window has numerically zero event probability")
        return _window_probability(before, observed) - log_mass, _window_probability(observed, after) - log_mass

    def survival(
        self, time: ArrayLike, moderators: ArrayLike | None = None, *,
        entry: ArrayLike | None = None, right_truncation: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Return survival, optionally conditional on a given inclusion window."""
        return np.exp(self._prediction(time, moderators, entry, right_truncation)[1])

    def event_probability(
        self, time: ArrayLike, moderators: ArrayLike | None = None, *,
        entry: ArrayLike | None = None, right_truncation: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Return the event-time CDF, optionally conditional on inclusion."""
        return np.exp(self._prediction(time, moderators, entry, right_truncation)[0])

    def quantile(
        self, probability: ArrayLike, moderators: ArrayLike | None = None, *,
        entry: ArrayLike | None = None, right_truncation: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Return event-time quantiles with optional inclusion conditioning."""
        probability = _real_design(probability)
        if np.any((probability < 0) | (probability > 1)):
            raise ValueError("probability must be in [0, 1]")
        effect = self._effect(moderators)
        conditional = entry is not None or right_truncation is not None
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            log_cdf, log_survival = np.log(probability), np.log1p(-probability)
            log_hazard = np.log(-log_survival)
            if conditional:
                entry, right_truncation = _truncation_window(entry, right_truncation)
                before = self._time_values(entry, effect)
                after = self._time_values(right_truncation, effect)
                if not np.isfinite(_window_probability(before, after)).all():
                    raise ValueError("the truncation window has numerically zero event probability")
                log_p, log_q = log_cdf, log_survival
                log_cdf = np.logaddexp(log_q + before[0], log_p + after[0])
                log_survival = np.logaddexp(log_q + before[1], log_p + after[1])
                log_hazard = _log_cumulative(log_cdf, log_survival)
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
            time = np.exp(log_time)
            if conditional:
                time = np.clip(time, entry, right_truncation)
                time = np.where(probability == 0, entry, np.where(probability == 1, right_truncation, time))
            return time


def _times(values, name, *, finite=False):
    values = np.asarray(values)
    if (values.dtype.kind not in "biuf" or np.isnan(values).any() or np.any(values < 0)
            or (finite and not np.isfinite(values).all())):
        raise ValueError(f"{name} must contain {'finite ' if finite else ''}nonnegative numbers")
    return values.astype(float, copy=False)


def _truncation_window(entry, right_truncation, *, rows=None):
    entry = _times(0. if entry is None else entry, "entry", finite=True)
    right_truncation = _times(np.inf if right_truncation is None else right_truncation, "right_truncation")
    if rows is not None and any(value.shape not in ((), (1,), rows) for value in (entry, right_truncation)):
        raise ValueError("truncation bounds must be scalars or contain one value per observation")
    if np.any(entry >= right_truncation):
        raise ValueError("right_truncation must be strictly greater than entry")
    return entry, right_truncation


def _hazard_probabilities(log_cumulative):
    log_survival = -np.exp(log_cumulative)
    log_cdf = np.where(log_cumulative < -36, log_cumulative, np.log(-np.expm1(log_survival)))
    return log_cdf, log_survival


def _log_cumulative(log_cdf, log_survival):
    return np.where(log_cdf < -36, log_cdf, np.log(-log_survival))


def _exp_remainder_factor(value):
    """Return (exp(value) - 1 - value) / value**2, including its limit."""
    series = 0.5 + value * (1/6 + value * (1/24 + value * (1/120 + value * (1/720 + value/5040))))
    return np.where(np.abs(value) < 0.01, series, (np.expm1(value) - value) / value**2)


def _stirling_error(shape):
    reciprocal = 1 / shape
    square = reciprocal**2
    return reciprocal * (1/12 - square * (1/360 - square * (1/1260 - square * (1/1680 - square/1188))))


def _gamma_tail_integral(argument, shape, upper):
    # Substitute x = argument * exp(±v), then scale v by the endpoint slope.
    # The remaining integrand is bounded by exp(-u), even in far tails.
    slope = abs(argument - shape)

    def integrand(u):
        move = u / slope * (1 if upper else -1)
        if move > 700:
            return 0.0
        penalty = argument * move**2 * float(_exp_remainder_factor(np.float64(move))) if move else 0.0
        return float(np.exp(-u - penalty))

    integral, _ = quad(integrand, 0, np.inf, epsabs=5e-14, epsrel=5e-14)
    return log(integral) - log(slope)


def _gamma_logs(log_argument, shape, log_ratio=None):
    """Log tails and the log of x times the unit-scale Gamma density."""
    log_argument = np.asarray(log_argument, dtype=float)
    if not 0 < shape < np.inf:
        return tuple(np.full_like(log_argument, np.nan) for _ in range(3))
    argument = np.exp(log_argument)
    if log_ratio is not None:
        argument = np.where(np.abs(log_ratio) < 0.5, shape + shape * np.expm1(log_ratio), argument)
    cdf, survival = gammainc(shape, argument), gammaincc(shape, argument)
    log_cdf = np.where(cdf < 0.5, np.log(cdf), np.log1p(-survival))
    log_survival = np.where(survival < 0.5, np.log(survival), np.log1p(-cdf))
    if shape < 16:
        log_kernel = shape * log_argument - argument - gammaln(shape)
    else:
        ratio = log_argument - log(shape) if log_ratio is None else log_ratio
        log_kernel = (log(shape) / 2 - _LOG_TWO_PI_HALF - _stirling_error(shape)
                      - shape * ratio**2 * _exp_remainder_factor(ratio))
    log_kernel = np.where(np.isfinite(log_argument), log_kernel, -np.inf)
    below_machine_range = (argument == 0) & np.isfinite(log_argument)
    log_cdf = np.where(below_machine_range, shape * log_argument - gammaln(shape + 1), log_cdf)
    log_survival = np.where(below_machine_range, np.log(-np.expm1(log_cdf)), log_survival)
    tail_domain = (argument > 0) & np.isfinite(argument) & np.isfinite(log_kernel)
    for values, upper in ((log_cdf, False), (log_survival, True)):
        underflow = np.isneginf(values) & tail_domain
        for index in np.flatnonzero(underflow):
            values.flat[index] = log_kernel.flat[index] + _gamma_tail_integral(float(argument.flat[index]), shape, upper)
    return log_cdf, log_survival, log_kernel


def _gamma_inverse_log(log_cdf, log_survival, shape):
    lower = log_cdf < -log(2)
    inverse = np.where(lower, gammaincinv(shape, np.exp(log_cdf)), gammainccinv(shape, np.exp(log_survival)))
    result = np.asarray(np.log(inverse))
    target = np.where(lower, log_cdf, log_survival)
    for index in np.flatnonzero(~np.isfinite(result) & np.isfinite(target)):
        probability = target.flat[index]
        tail_index = 0 if np.asarray(lower).flat[index] else 1
        direction = 1 if tail_index == 0 else -1

        def root(value):
            return direction * (_gamma_logs(value, shape)[tail_index] - probability)

        center = log(shape)
        step = 1.0
        while root(center - step) > 0 or root(center + step) < 0:
            step *= 2
        result.flat[index] = brentq(root, center - step, center + step, xtol=1e-12)
    return result


def _normal_limit(value, shape):
    return (abs(shape) <= 1e-5) & (abs(shape) * np.maximum(1, np.abs(value))**3 <= 1e-3)


def _general_gamma_logs(log_time, parameters):
    location, log_scale, shape = parameters
    value = (log_time - location) * np.exp(-log_scale)
    if abs(shape) <= _FLOAT_EPS:
        return log_ndtr(value), log_ndtr(-value), -value**2/2 - _LOG_TWO_PI_HALF - log_scale - log_time
    normal = _normal_limit(value, shape)
    log_cdf = np.empty_like(value)
    log_survival = np.empty_like(value)
    log_density = np.empty_like(value)
    if np.any(normal):
        # Expand the signed-shape density about the log-normal limit and integrate its moments.
        w = value[normal]
        square = w**2
        log_phi = -square/2 - _LOG_TWO_PI_HALF
        correction = shape * (square + 2)/6 - shape**2 * w * (square**2 + 2*square + 6)/72
        lower, upper = log_ndtr(w), log_ndtr(-w)
        log_cdf[normal] = lower + np.log1p(correction * np.exp(log_phi - lower))
        log_survival[normal] = upper + np.log1p(-correction * np.exp(log_phi - upper))
        log_density[normal] = (-square * _exp_remainder_factor(shape * w) - _LOG_TWO_PI_HALF
                               - _stirling_error(shape**-2) - log_scale - log_time[normal])
    if np.any(~normal):
        ratio = shape * value[~normal]
        size = shape**-2
        lower, upper, kernel = _gamma_logs(np.log(size) + ratio, size, ratio)
        log_cdf[~normal], log_survival[~normal] = (lower, upper) if shape > 0 else (upper, lower)
        log_density[~normal] = kernel + log(abs(shape)) - log_scale - log_time[~normal]
    return log_cdf, log_survival, log_density


def _baseline_quantile(log_cdf, log_survival, log_hazard, parameters, distribution):
    if distribution == "exponential":
        return parameters[0] + log_hazard
    if distribution == "weibull":
        return parameters[1] + log_hazard * np.exp(-parameters[0])
    if distribution == "loglogistic":
        return parameters[0] + (log_cdf - log_survival) * np.exp(-parameters[1])
    if distribution == "gamma":
        return parameters[1] + _gamma_inverse_log(log_cdf, log_survival, np.exp(parameters[0]))
    normal = np.where(log_cdf < -log(2), ndtri_exp(log_cdf), -ndtri_exp(log_survival))
    if distribution == "generalgamma" and abs(parameters[2]) > _FLOAT_EPS:
        shape = parameters[2]
        limit = _normal_limit(normal, shape)
        adjusted = np.asarray(normal).copy()
        if np.any(limit):
            z = normal[limit]
            adjusted[limit] = z - shape * (z**2 + 2)/6 + shape**2 * z * (z**2 + 5)/36
        if np.any(~limit):
            lower, upper = (log_cdf, log_survival) if shape > 0 else (log_survival, log_cdf)
            size = shape**-2
            adjusted[~limit] = (_gamma_inverse_log(lower[~limit], upper[~limit], size) - log(size)) / shape
        normal = adjusted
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
    elif distribution == "lnorm":
        location, log_scale = parameters
        z = (log_time - location) * np.exp(-log_scale)
        log_cdf, log_survival = log_ndtr(z), log_ndtr(-z)
        log_cumulative = _log_cumulative(log_cdf, log_survival)
        log_mills = np.where(z > 0, log(2 / pi) / 2 - np.log(erfcx(z / np.sqrt(2))),
                             -0.5 * z * z - _LOG_TWO_PI_HALF - log_survival)
        log_hazard = log_mills - log_scale - log_time
    else:
        if distribution == "gamma":
            log_cdf, log_survival, kernel = _gamma_logs(log_time - parameters[1], np.exp(parameters[0]))
            log_density = kernel - log_time
        else:
            log_cdf, log_survival, log_density = _general_gamma_logs(log_time, parameters)
        log_cumulative = _log_cumulative(log_cdf, log_survival)
        log_hazard = log_density - log_survival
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


def _window_probability(before, after):
    lower_cdf, lower_survival = before[:2]
    upper_cdf, upper_survival = after[:2]
    return np.where(upper_cdf < lower_survival, _log_difference(upper_cdf, lower_cdf),
                    _log_difference(lower_survival, upper_survival))


def _log_observations(log_left, log_right, exact, effect, parameters, distribution, model):
    before = _log_values(log_left, effect, parameters, distribution, model)
    after = _log_values(log_right, effect, parameters, distribution, model)
    return np.where(exact, before[2], _window_probability(before, after))


def _information(objective, coefficients):
    # Richardson extrapolation cancels the leading quadratic stencil error.
    value = objective(coefficients)
    steps = _FLOAT_EPS**(1/6) * np.maximum(1.0, np.abs(coefficients))

    def stencil(steps):
        moves = np.diag(steps)
        matrix = np.empty((len(steps), len(steps)))
        for i, dx in enumerate(moves):
            matrix[i, i] = (objective(coefficients + dx) + objective(coefficients - dx) - 2 * value) / steps[i]**2
            for j in range(i):
                dy = moves[j]
                cross = (objective(coefficients + dx + dy) + objective(coefficients - dx - dy)
                         - objective(coefficients + dx - dy) - objective(coefficients - dx + dy))
                matrix[i, j] = matrix[j, i] = cross / (4 * steps[i] * steps[j])
        return matrix

    with np.errstate(invalid="ignore"):
        information = (4 * stencil(steps / 2) - stencil(steps)) / 3
    if not np.isfinite(information).all():
        information = stencil(_FLOAT_EPS**0.25 * np.maximum(1.0, np.abs(coefficients)))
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
    positive_shape: bool = False,
    entry: ArrayLike | None = None,
    right_truncation: ArrayLike | None = None,
) -> IntervalParametricFit:
    """Fit an unpenalized PH, PO, or AFT model by interval likelihood.

    Use zero on the left for left censoring and infinity or NaN on the
    right for right censoring. Exact times must be positive. Finite intervals
    narrower than 1e-6 are evaluated at their midpoint as in icenReg.
    ``moderators`` is a finite numeric design without an intercept.
    For ``generalgamma``, allow signed Q by default or constrain Q to be
    positive as in icenReg. Both modes report parameters on the raw Q scale.
    Optional truncation bounds condition each observation on an event
    after its entry time and at or before its upper inclusion time.
    """
    if distribution not in _BASELINE_NAMES or model not in ("ph", "po", "aft"):
        raise ValueError("distribution must be exponential, weibull, loglogistic, lnorm, gamma, or generalgamma "
                         "and model ph, po, or aft")
    if not isinstance(positive_shape, (bool, np.bool_)) or (positive_shape and distribution != "generalgamma"):
        raise ValueError("positive_shape applies only to the generalgamma distribution")
    right = np.asarray(right)
    if right.dtype.kind in "biuf":
        right = np.where(np.isnan(right), np.inf, right)
    left, right, _, weighting, active = _observation_intervals(left, right, (0, 1), weights)
    design = np.zeros((len(active), 0)) if moderators is None else _real_design(moderators)
    if design.ndim != 2 or design.shape[0] != len(active):
        raise ValueError("moderators must be a matrix with one row per observation")
    exact = right - left < 1e-6
    if np.any(exact & (right == 0)):
        raise ValueError("exact event times must be positive")
    # Time and column rescaling keep numeric derivatives on comparable scales.
    left = np.where(exact, left + (right - left) * 0.5, left)
    right = np.where(exact, left, right)
    entry, truncation = _truncation_window(entry, right_truncation, rows=active.shape)
    entry = np.broadcast_to(entry, active.shape)[active]
    truncation = np.broadcast_to(truncation, active.shape)[active]
    if np.any(exact & ((left <= entry) | (right > truncation))):
        raise ValueError("exact events must fall inside their truncation windows")
    left, right = np.maximum(left, entry), np.minimum(right, truncation)
    if np.any(~exact & (left >= right)):
        raise ValueError("every observation interval must overlap its truncation window")
    if not (np.any(exact | (left > entry)) and np.any(exact | (right < truncation))):
        raise ValueError("constant censoring direction does not identify a finite location")
    informative = (left > entry) | (right < truncation)
    # An interval spanning the full inclusion window contributes probability one.
    left, right, exact = left[informative], right[informative], exact[informative]
    entry, truncation, weighting = entry[informative], truncation[informative], weighting[informative]
    truncated = (entry > 0) | np.isfinite(truncation)
    has_truncation = truncated.any()
    magnitude = np.max(np.abs(design), axis=0)
    magnitude[magnitude == 0] = 1
    design = design / magnitude
    relative_center = design.mean(axis=0)
    design = design[active][informative] - relative_center
    relative_scale = design.std(axis=0)
    if np.any(relative_scale == 0):
        raise ValueError("moderators must have full rank without an intercept on informative observations")
    design = design / relative_scale
    if np.linalg.matrix_rank(np.column_stack((np.ones(len(left)), design))) < design.shape[1] + 1:
        raise ValueError("moderators must have full rank without an intercept on informative observations")
    center, scale = relative_center * magnitude, relative_scale * magnitude
    if np.any(scale == 0):
        raise ValueError("moderators are below the supported numerical scale")
    with np.errstate(divide="ignore"):
        log_left, log_right = np.log(left), np.log(right)
    proxy = np.where(np.isfinite(log_left), log_left, log_right)
    anchor = float(np.median(proxy[np.isfinite(proxy)]))
    log_left -= anchor
    log_right -= anchor
    with np.errstate(divide="ignore"):
        log_entry = np.log(entry[truncated]) - anchor
        log_truncation = np.log(truncation[truncated]) - anchor
    with np.errstate(over="ignore"):
        total_weight = weighting.sum()
    if not np.isfinite(total_weight):
        raise ValueError("total weight is outside the supported numerical range")
    normalized = weighting / total_weight
    names = _BASELINE_NAMES[distribution]
    n_base = len(names)

    def baseline_parameters(parameters):
        baseline = parameters[:n_base].copy()
        if positive_shape:
            baseline[2] = np.exp(baseline[2])
        return baseline

    def objective(parameters):
        effect = np.einsum("ij,j->i", design, parameters[n_base:])
        baseline = baseline_parameters(parameters)
        log_obs = _log_observations(log_left, log_right, exact, effect, baseline, distribution, model)
        if has_truncation:
            before = _log_values(log_entry, effect[truncated], baseline, distribution, model)
            after = _log_values(log_truncation, effect[truncated], baseline, distribution, model)
            log_window = _window_probability(before, after)
            if not np.isfinite(log_window).all():
                return np.inf
            log_obs[truncated] -= log_window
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
    baseline = baseline_parameters(optimum.x)
    if positive_shape:
        covariance[2] *= baseline[2]
        covariance[:, 2] *= baseline[2]
    baseline[_LOCATION[distribution]] += anchor
    log_likelihood = -(optimum.fun * total_weight + anchor * weighting[exact].sum())
    return IntervalParametricFit(distribution, model, names, baseline, optimum.x[n_base:] / scale, covariance, center,
                                 float(log_likelihood))
