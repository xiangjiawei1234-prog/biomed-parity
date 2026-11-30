"""Semiparametric proportional hazards and survival odds with interval censoring."""

from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import expit, logit

from ._survival_inputs import _encode_labels
from .interval_censoring import (
    IntervalDistribution, _interval_probabilities, _maximal_intersections, _observation_intervals,
)


@dataclass(frozen=True)
class IntervalRegressionFit:
    """Fitted censoring likelihood and distribution at a zero covariate vector."""

    coefficients: NDArray[np.float64]
    baseline: IntervalDistribution
    model: str
    log_likelihood: float
    _reference: NDArray[np.float64]
    _centered_survival: NDArray[np.float64]

    def distribution(self, moderators: ArrayLike) -> IntervalDistribution:
        """Return a fitted interval distribution for one supplied covariate vector."""
        row = _real_design(moderators)
        if row.shape != self.coefficients.shape:
            raise ValueError("moderators must contain one value per fitted coefficient")
        linear = (row - self._reference) @ self.coefficients
        survival = _survival(self._centered_survival, linear, self.model)
        return IntervalDistribution(self.baseline.intervals, self.baseline.closed, -np.diff(survival))


@dataclass(frozen=True)
class StratifiedIntervalRegressionFit:
    """Shared slopes with an independently fitted baseline for each stratum."""

    coefficients: NDArray[np.float64]
    model: str
    log_likelihood: float
    _fits: dict[str | Real, IntervalRegressionFit]

    @property
    def baselines(self) -> dict[str | Real, IntervalDistribution]:
        """Each stratum's fitted distribution at the zero covariate vector."""
        return {level: fit.baseline for level, fit in self._fits.items()}

    def distribution(self, moderators: ArrayLike, *, stratum: str | Real) -> IntervalDistribution:
        """Return a fitted distribution for a profile in one observed stratum."""
        try:
            fit = self._fits[stratum]
        except (KeyError, TypeError):
            raise ValueError(f"unknown fitted stratum {stratum!r}") from None
        return fit.distribution(moderators)


def _real_design(value):
    result = np.asarray(value)
    if result.dtype.kind not in "biuf" or not np.isfinite(result).all():
        raise ValueError("moderators must contain finite real numbers")
    return result.astype(float)


def _survival(baseline, linear, model):
    if model == "ph":
        result = np.empty_like(baseline)
        result[baseline == 0] = 0
        result[baseline == 1] = 1
        inside = (baseline > 0) & (baseline < 1)
        with np.errstate(over="ignore", under="ignore"):
            result[inside] = np.exp(-np.exp(linear + np.log(-np.log(baseline[inside]))))
        return result
    return expit(logit(baseline) + linear)


def _ph_log_probability(left, width, linear):
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        ratio = np.exp(linear)
        cumulative = left * ratio
        scaled = width * ratio
        factor = -np.expm1(-scaled)
        log_probability = -cumulative + np.log(factor)
        inverse = np.exp(-scaled) / factor
        score_linear = -cumulative + np.where(np.isfinite(scaled), scaled * inverse, 0)
        score_width = ratio * inverse
    return log_probability, score_linear, -ratio, score_width


def _odds_log_probability(left, width, linear):
    # Positive coefficients increase log survival odds, as in icenReg.
    eta = -linear
    right = left + width
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        left_denominator = np.logaddexp(-left, eta + np.log(-np.expm1(-left)))
        right_denominator = np.logaddexp(-right, eta + np.log(-np.expm1(-right)))
        log_probability = eta - left + np.log(-np.expm1(-width)) - left_denominator - right_denominator
        log_survival_left, log_survival_right = -left - left_denominator, -right - right_denominator
        survival_left, survival_right = np.exp(log_survival_left), np.exp(log_survival_right)
        derivative_left = np.exp(eta + log_survival_left) - survival_left
        derivative_right = np.exp(eta + log_survival_right) - survival_right
        score_linear = 1 - survival_left - survival_right
        score_left = -1 - derivative_left - derivative_right
        score_width = np.exp(-width) / -np.expm1(-width) - derivative_right
    return log_probability, score_linear, score_left, score_width


def _loss(parameters, design, weights, first, stop, log_probability):
    n_predictors = design.shape[1]
    hazard = parameters[n_predictors:]
    after = stop == len(hazard) + 1
    past_hazard = np.r_[0, np.cumsum(hazard)][first]
    width = np.full_like(past_hazard, np.inf)
    width[~after] = _interval_probabilities(hazard, first[~after], stop[~after])
    values, linear_score, left_score, width_score = log_probability(
        past_hazard, width, design @ parameters[:n_predictors],
    )
    if not all(np.isfinite(part).all() for part in (values, linear_score, left_score, width_score)):
        return np.inf, np.zeros_like(parameters)
    # A baseline increment contributes to every later left boundary and to
    # every finite observation interval that contains that increment.
    size = len(hazard) + 1
    accumulated = np.zeros(size)
    accumulated[0] = weights @ left_score
    accumulated -= np.bincount(first, weights * left_score, minlength=size)
    local = weights[~after] * width_score[~after]
    accumulated += np.bincount(first[~after], local, minlength=size)
    accumulated -= np.bincount(stop[~after], local, minlength=size)
    score = np.r_[design.T @ (weights * linear_score), np.cumsum(accumulated)[:-1]]
    return -float(weights @ values), -score


def _stratified_loss(parameters, blocks, n_predictors, probability):
    value = 0.0
    score = np.zeros_like(parameters)
    for tail, inputs in blocks:
        local = np.r_[parameters[:n_predictors], parameters[tail]]
        loss, gradient = _loss(local, *inputs, probability)
        if not np.isfinite(loss):
            return np.inf, np.zeros_like(parameters)
        value += loss
        score[:n_predictors] += gradient[:n_predictors]
        score[tail] = gradient[n_predictors:]
    return value, score


def _optimize(loss, args, n_predictors, hazard):
    parameter_bounds = [(None, None)] * n_predictors + [(0.0, None)] * len(hazard)
    starts = [np.r_[np.zeros(n_predictors), multiplier * hazard] for multiplier in (1, 0.5, 2)]
    optimizers = (
        ("L-BFGS-B", {"maxiter": 3000, "ftol": 1e-15, "gtol": 1e-9, "maxls": 50}),
        ("SLSQP", {"maxiter": 2000, "ftol": 5e-14}),
    )
    best = None
    for optimizer, options in optimizers:
        for start in starts:
            result = minimize(
                loss, start, args=args, jac=True, method=optimizer, bounds=parameter_bounds, options=options,
            )
            gradient = result.jac.copy()
            inactive = result.x[n_predictors:] == 0
            gradient[n_predictors:][inactive] = np.minimum(gradient[n_predictors:][inactive], 0)
            if np.isfinite(result.fun) and np.max(np.abs(gradient)) < 1e-6:
                if best is None or result.fun < best.fun:
                    best = result
        if best is not None:
            return best
    raise ValueError("interval regression likelihood optimization did not converge")


def _initial_hazard(size):
    return -np.diff(np.log(np.arange(size, 0, -1, dtype=float) / size))


def _fitted_baseline(coefficients, center, hazard, intervals, closed, model, likelihood):
    centered_survival = np.r_[1, np.exp(-np.cumsum(hazard)), 0]
    survival = _survival(centered_survival, -center @ coefficients, model)
    baseline = IntervalDistribution(intervals, closed, -np.diff(survival))
    return IntervalRegressionFit(coefficients, baseline, model, likelihood, center, centered_survival)


def _scale_design(design, informative):
    active = design[informative]
    scale = np.max(np.abs(active), axis=0, initial=0)
    if np.any(scale == 0) or np.linalg.matrix_rank(active / scale) != design.shape[1]:
        raise ValueError("moderators must form a full-rank design without an intercept within the fitted strata")
    return scale


def fit_interval_regression(
    left: ArrayLike,
    right: ArrayLike,
    moderators: ArrayLike,
    *,
    model: Literal["ph", "po"] = "ph",
    bounds: tuple[bool, bool] = (False, True),
    weights: ArrayLike | None = None,
    strata: ArrayLike | None = None,
) -> IntervalRegressionFit | StratifiedIntervalRegressionFit:
    """Estimate shared coefficients and a Turnbull baseline in each stratum.

    When omitted, strata gives a single baseline. Otherwise, positive-weight
    rows in each observed group have their own baseline and support. The
    covariate contrasts within the informative strata must identify the slopes.
    """
    if model not in ("ph", "po"):
        raise ValueError("model must be 'ph' or 'po'")
    left, right, closed, weights, positive = _observation_intervals(left, right, bounds, weights)
    design = _real_design(moderators)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or len(design) != len(positive) or design.shape[1] == 0:
        raise ValueError("moderators require one design row per observation and at least one column")
    design = design[positive]
    with np.errstate(over="ignore"):
        total = float(weights.sum())
    if not np.isfinite(total):
        raise ValueError("total weight exceeds the supported numerical range")
    weights /= total
    if np.any(weights == 0):
        raise ValueError("relative weights exceed the supported numerical range")
    probability = _ph_log_probability if model == "ph" else _odds_log_probability

    if strata is not None:
        levels, codes = _encode_labels(strata, None, len(positive), "strata")
        return _fit_stratified(left, right, closed, design, weights, levels, codes[positive], model, probability, total)

    center = design.mean(axis=0)
    design -= center
    scale = _scale_design(design, slice(None))
    design /= scale
    intervals, closed, first, stop = _maximal_intersections(left, right, closed)
    if len(intervals) < 2:
        raise ValueError("at least two maximal intersections are needed for regression")
    n_predictors = design.shape[1]
    best = _optimize(_loss, (design, weights, first, stop, probability), n_predictors, _initial_hazard(len(intervals)))
    return _fitted_baseline(
        best.x[:n_predictors] / scale, center, best.x[n_predictors:], intervals, closed, model, -total * float(best.fun),
    )


def _fit_stratified(left, right, closed, design, weights, levels, codes, model, probability, total):
    n_predictors = design.shape[1]
    offset = n_predictors
    groups, starts = [], []
    informative = np.zeros(len(design), dtype=bool)
    for code in np.unique(codes):
        rows = np.flatnonzero(codes == code)
        intervals, endpoint_closed, first, stop = _maximal_intersections(left[rows], right[rows], closed)
        center = design[rows].mean(axis=0)
        design[rows] -= center
        start = _initial_hazard(len(intervals))
        informative[rows] = bool(start.size)
        tail = slice(offset, offset + start.size)
        groups.append((levels[code], rows, center, tail, intervals, endpoint_closed, first, stop))
        starts.append(start)
        offset += start.size

    scale = _scale_design(design, informative)
    design /= scale
    blocks = [(tail, (design[rows], weights[rows], first, stop))
              for _, rows, _, tail, _, _, first, stop in groups]
    best = _optimize(_stratified_loss, (blocks, n_predictors, probability), n_predictors, np.concatenate(starts))
    coefficients = best.x[:n_predictors] / scale
    fits = {}
    for (level, _, center, tail, intervals, closed, _, _), (_, inputs) in zip(groups, blocks):
        loss, _ = _loss(np.r_[best.x[:n_predictors], best.x[tail]], *inputs, probability)
        fits[level] = _fitted_baseline(coefficients, center, best.x[tail], intervals, closed, model, -total * loss)
    return StratifiedIntervalRegressionFit(coefficients, model, -total * float(best.fun), fits)
