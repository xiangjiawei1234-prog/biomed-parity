"""Parametric ROC smoothing with separately fitted class distributions."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import log, pi, sqrt
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from .roc import _binary_inputs
from .roc_bootstrap import Focus, RocDirection, _AreaSpec
from .roc_smoothing import _auc
from .roc_thresholds import _resolve_direction

_LOG_SQRT_TWO_PI = log(2 * pi) / 2


@dataclass(frozen=True)
class ParametricDensityModel:
    """Vectorized log-density, start values and constraints for one class."""

    name: str
    logpdf: Callable[..., ArrayLike]
    start: Mapping[str, float]
    fixed: Mapping[str, float] | None = None
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None


ParametricDistribution = Literal["normal", "lognormal", "log-normal", "exponential"] | ParametricDensityModel


@dataclass(frozen=True)
class ParametricDensityFit:
    """Maximum-likelihood fit for one class."""

    distribution: str
    parameter_names: tuple[str, ...]
    estimates: tuple[float, ...]
    standard_errors: tuple[float, ...] | None
    covariance: NDArray[np.float64] | None
    log_likelihood: float
    n_observations: int


@dataclass(frozen=True)
class ParametricROCResult:
    """Smoothed ROC rates, area, and the fitted distribution for each class."""

    specificity: NDArray[np.float64]
    sensitivity: NDArray[np.float64]
    auc: float
    direction: RocDirection
    percent: bool
    control_fit: ParametricDensityFit
    case_fit: ParametricDensityFit


def _normal_log_density(x, location, spread):
    with np.errstate(over="ignore"):
        standardized = (x - location) / spread
        return -0.5 * standardized**2 - log(spread) - _LOG_SQRT_TWO_PI


def _custom_log_density(x, model, names, estimates):
    parameters = {**(model.fixed or {}), **dict(zip(names, estimates, strict=True))}
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        result = np.asarray(model.logpdf(x, **parameters))
    if result.shape != x.shape or result.dtype.kind not in "iuf":
        raise ValueError("logpdf must return one real value per score")
    return result.astype(float, copy=False)


def _model_parameters(model):
    if not isinstance(model.name, str) or not model.name or not callable(model.logpdf):
        raise ValueError("a parametric density model needs a name and callable logpdf")
    if not isinstance(model.start, Mapping) or not model.start:
        raise ValueError("start must give at least one named parameter")
    fixed = {} if model.fixed is None else model.fixed
    if not isinstance(fixed, Mapping) or model.start.keys() & fixed.keys():
        raise ValueError("fixed parameters must be separate from start parameters")
    for name, value in (*model.start.items(), *fixed.items()):
        if not isinstance(name, str) or not name or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("start and fixed parameters must have names and finite real values")
    names = tuple(model.start)
    start = np.array(tuple(model.start.values()), dtype=float)
    supplied = {} if model.bounds is None else model.bounds
    if not isinstance(supplied, Mapping) or supplied.keys() - model.start.keys():
        raise ValueError("bounds must refer only to parameters in start")
    numerical_bounds = np.tile([-np.inf, np.inf], (len(names), 1))
    for i, name in enumerate(names):
        bounds = supplied.get(name, (None, None))
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("each parameter bound must contain a lower and upper value")
        for j, bound in enumerate(bounds):
            if bound is not None:
                if not isinstance(bound, Real) or np.isnan(bound):
                    raise ValueError("bounds must be numeric or None")
                numerical_bounds[i, j] = bound
        lower, upper = numerical_bounds[i]
        if lower >= upper or not lower <= start[i] <= upper:
            raise ValueError(f"start for {name!r} must lie within increasing bounds")
    return names, start, numerical_bounds


def _information_covariance(objective, point, bounds, scale, count):
    distance = np.minimum(point - bounds[:, 0], bounds[:, 1] - point)
    magnitude = np.maximum(np.abs(point), 1)
    eps = np.finfo(float).eps
    if np.any(distance <= eps**0.5 * magnitude):
        return None
    steps = np.minimum(eps**0.25 * magnitude, 0.25 * distance)
    offsets = np.diag(steps)
    origin = objective(point)
    size = len(point)
    information = np.empty((size, size))
    for i in range(size):
        first = offsets[i]
        plus, minus = objective(point + first), objective(point - first)
        information[i, i] = (plus - 2 * origin + minus) / steps[i]**2
        for j in range(i):
            second = offsets[j]
            cross = (objective(point + first + second) - objective(point + first - second)
                - objective(point - first + second) + objective(point - first - second))
            information[i, j] = information[j, i] = cross / (4 * steps[i] * steps[j])
    if not np.isfinite(information).all():
        return None
    try:
        np.linalg.cholesky(information)
        covariance = np.linalg.solve(information, np.eye(size))
    except np.linalg.LinAlgError:
        return None
    covariance = (covariance * 0.5 + covariance.T * 0.5) * np.outer(scale / sqrt(count), scale / sqrt(count))
    return covariance if np.isfinite(covariance).all() else None


def _fit_custom_density(values, model):
    names, start, bounds = _model_parameters(model)
    count = len(values)
    scale = np.maximum(np.abs(start), 1)
    bounds = bounds / scale[:, None]

    def objective(point):
        log_density = _custom_log_density(values, model, names, point * scale)
        if not np.isfinite(log_density).all():
            return np.inf
        # Accumulate after dividing to keep large but finite log densities usable.
        return -float(np.sum(log_density / count))

    initial = start / scale
    if not np.isfinite(objective(initial)):
        raise ValueError("starting parameters must give finite logpdf on all class scores")
    bounded = np.isfinite(bounds).any()
    options = {"gtol": 2e-8, "maxiter": 500}
    if bounded:
        options["ftol"] = 2e-15
    with np.errstate(invalid="ignore", over="ignore"):
        fit = minimize(
            objective, initial, jac="3-point", method="L-BFGS-B" if bounded else "BFGS",
            bounds=bounds if bounded else None, options=options,
        )
    if (not np.isfinite(fit.fun)
            or (not fit.success and (not np.isfinite(fit.jac).all() or np.max(np.abs(fit.jac)) > 3e-7))):
        raise ValueError(f"{model.name} maximum likelihood optimization did not converge")
    with np.errstate(invalid="ignore", over="ignore"):
        covariance = _information_covariance(objective, fit.x, bounds, scale, count)
    errors = None if covariance is None else tuple(np.sqrt(covariance.diagonal()))
    estimates = tuple(fit.x * scale)
    return ParametricDensityFit(model.name, names, estimates, errors, covariance, -fit.fun * count, count)


def _log_density(x, distribution, estimates):
    if distribution == "normal":
        return _normal_log_density(x, *estimates)
    result = np.full_like(x, -np.inf)
    if distribution in ("lognormal", "log-normal"):
        support = x > 0
        log_x = np.log(x[support])
        result[support] = _normal_log_density(log_x, *estimates) - log_x
    else:
        support = x >= 0
        rate = estimates[0]
        with np.errstate(over="ignore"):
            result[support] = log(rate) - rate * x[support]
    return result


def _fit_distribution(values, distribution):
    if isinstance(distribution, ParametricDensityModel):
        return _fit_custom_density(values, distribution)
    if distribution not in ("normal", "lognormal", "log-normal", "exponential"):
        raise ValueError("distribution must be normal, lognormal, log-normal, exponential, or a ParametricDensityModel")
    count = len(values)
    if distribution == "exponential":
        if np.any(values < 0) or not np.any(values > 0):
            raise ValueError("exponential fitting requires nonnegative scores with a positive mean")
        maximum = float(values.max())
        with np.errstate(over="ignore", divide="ignore"):
            rate = float(np.divide(1, np.mean(values / maximum) * maximum))
        if not np.isfinite(rate):
            raise ValueError("exponential fitting requires a finite rate")
        names, estimates, errors = ("rate",), (rate,), (rate / sqrt(count),)
    else:
        if distribution in ("lognormal", "log-normal"):
            if np.any(values <= 0):
                raise ValueError("lognormal fitting requires strictly positive scores")
            sample, names = np.log(values), ("meanlog", "sdlog")
        else:
            sample, names = values, ("mean", "sd")
        with np.errstate(over="ignore", invalid="ignore"):
            location = float(np.mean(sample))
            spread = float(np.std(sample, ddof=0))
        if (count < 2 or np.all(sample == sample[0])
            or not np.isfinite(location) or not np.isfinite(spread) or spread <= 0):
            raise ValueError(f"{distribution} fitting requires finite, positive variation")
        estimates = (location, spread)
        errors = (spread / sqrt(count), spread / sqrt(2 * count))
    with np.errstate(over="ignore"):
        covariance = np.diag(np.square(errors))
        log_likelihood = float(_log_density(values, distribution, estimates).sum())
    return ParametricDensityFit(distribution, names, estimates, errors, covariance, log_likelihood, count)


def _fitted_log_density(grid, distribution, fit):
    if isinstance(distribution, ParametricDensityModel):
        log_density = _custom_log_density(grid, distribution, fit.parameter_names, fit.estimates)
        if np.isnan(log_density).any() or np.isposinf(log_density).any():
            raise ValueError("logpdf must return finite values or negative infinity on the score grid")
        return log_density
    return _log_density(grid, fit.distribution, fit.estimates)


def _cumulative_density(log_mass, *, reverse=False):
    peak = np.max(log_mass)
    if not np.isfinite(peak):
        raise ValueError("score grid must have positive density for both fitted distributions")
    mass = np.exp(log_mass - peak)
    total = np.r_[0.0, np.cumsum(mass[::-1] if reverse else mass)]
    return total / total[-1]


def _rates(grid, control, case, direction):
    # Equal-valued grid entries all share one threshold comparison.
    _, starts, counts = np.unique(grid, return_index=True, return_counts=True)
    if direction == "<":
        specificity = _cumulative_density(control)[starts]
        sensitivity = _cumulative_density(case, reverse=True)[grid.size - starts]
    else:
        ends = starts + counts
        specificity = _cumulative_density(control, reverse=True)[grid.size - ends]
        sensitivity = _cumulative_density(case)[ends]
    specificity, sensitivity = np.repeat(specificity, counts), np.repeat(sensitivity, counts)
    if np.any(np.diff(specificity) < 0):
        return specificity[::-1], sensitivity[::-1]
    return specificity, sensitivity


def smooth_parametric_roc(
    labels: ArrayLike,
    scores: ArrayLike,
    *,
    control_distribution: ParametricDistribution = "normal",
    case_distribution: ParametricDistribution = "normal",
    direction: RocDirection = "<",
    n: int = 512,
    partial_auc: tuple[float, float] | None = None,
    focus: Focus = "specificity",
    standardize: bool = False,
    allow_below_chance: bool = False,
    percent: bool = False,
) -> ParametricROCResult:
    """Fit a distribution per class and integrate the pROC fitdistr-style grid.

    Labels use 0 for controls and 1 for cases. Rates use n fitted values on
    the pooled score range plus the two ROC anchors. Normal, lognormal,
    and exponential families are built in. Each class may instead supply
    a ParametricDensityModel. Its logpdf accepts scores followed by named
    parameters and returns a log-density at each score. Standard errors
    and covariance are reported when the observed information is usable.
    """
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")
    labels, scores = _binary_inputs(labels, scores)
    controls, cases = labels == 0, labels == 1
    if not controls.any() or not cases.any():
        raise ValueError("ROC requires at least one case and one control")
    scores = scores.astype(float, copy=False)
    direction = _resolve_direction(cases, scores, direction)
    area = _AreaSpec.create(partial_auc, focus, standardize, percent)
    control_fit = _fit_distribution(scores[controls], control_distribution)
    case_fit = _fit_distribution(scores[cases], case_distribution)
    start, stop = float(scores.min()), float(scores.max())
    if not np.isfinite(stop - start):
        raise ValueError("score range must be finite")
    grid = np.linspace(start, stop, int(n))
    control_log_mass = _fitted_log_density(grid, control_distribution, control_fit)
    case_log_mass = _fitted_log_density(grid, case_distribution, case_fit)
    sp, se = _rates(grid, control_log_mass, case_log_mass, direction)
    sp, se = np.r_[0.0, sp, 1.0], np.r_[1.0, se, 0.0]
    auc = _auc(sp, se, None, area, allow_below_chance)
    return ParametricROCResult(sp * area.scale, se * area.scale, auc, direction, percent, control_fit, case_fit)
