"""Generalized linear models with replicate-weight survey covariance."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit, logit, ndtr, ndtri, stdtr, stdtrit, xlogy
from scipy.stats import t as student_t

from .survey_replicates import SurveyReplicateDesign, _replicate_covariance


_DEFAULT_LINKS = {
    "gaussian": "identity", "binomial": "logit", "quasibinomial": "logit", "poisson": "log",
    "quasipoisson": "log", "gamma": "log", "inverse.gaussian": "1/mu^2", "quasi": "identity",
    "negative_binomial": "log",
}
_BINOMIAL = {"binomial", "quasibinomial"}
_POISSON = {"poisson", "quasipoisson"}
_POSITIVE_RESPONSE = {"gamma", "inverse.gaussian"}
_LINKS = {
    "gaussian": ("identity", "log", "inverse"),
    "binomial": ("logit", "probit", "cauchit", "log", "identity", "cloglog"),
    "poisson": ("log", "identity", "sqrt"),
    "gamma": ("log", "identity", "inverse"),
    "inverse.gaussian": ("1/mu^2", "inverse", "identity", "log"),
    "quasi": ("identity", "log", "inverse", "logit", "probit", "cauchit", "cloglog", "sqrt", "1/mu^2"),
    "negative_binomial": ("log", "identity", "sqrt"),
}
_QUASI_VARIANCES = {"constant": "gaussian", "mu(1-mu)": "binomial", "mu": "poisson",
                    "mu^2": "gamma", "mu^3": "inverse.gaussian"}
_EPS = np.finfo(float).eps
_PROBIT_LIMIT = -ndtri(_EPS)
_CAUCHIT_LIMIT = -stdtrit(1, _EPS)


@dataclass(frozen=True)
class SurveyGLMResult:
    """Full-sample GLM coefficients, replicate inference, and model diagnostics."""

    coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64]
    naive_covariance: NDArray[np.float64]
    standard_errors: NDArray[np.float64]
    t_statistics: NDArray[np.float64]
    pvalues: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    design_df: float
    residual_df: float
    inference_df: float
    deviance: float
    dispersion: float
    fitted_values: NDArray[np.float64]
    replicate_estimates: NDArray[np.float64]
    variance_center: NDArray[np.float64]
    included: NDArray[np.bool_]


class _FitError(ValueError):
    """A weighted fit cannot produce a full-rank, finite coefficient vector."""


def _numeric(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "buif":
        raise ValueError(f"{name} must be numeric")
    return array.astype(float)


def _model_link(family, link):
    if not isinstance(family, str) or family not in _DEFAULT_LINKS:
        raise ValueError(f"family must be one of {', '.join(_DEFAULT_LINKS)}")
    default = _DEFAULT_LINKS[family]
    if link is None:
        return default
    acceptable = _LINKS[family if family in _LINKS else family.removeprefix("quasi")]
    if not isinstance(link, str) or link not in acceptable:
        raise ValueError(f"link for {family} must be {', '.join(acceptable)}")
    return link


def _model_variance(family, variance, theta):
    if family == "quasi":
        variance = "constant" if variance is None else variance
        if not isinstance(variance, str) or variance not in _QUASI_VARIANCES:
            raise ValueError(f"variance must be one of {', '.join(_QUASI_VARIANCES)}")
        variance_family = _QUASI_VARIANCES[variance]
    else:
        if variance is not None:
            raise ValueError("variance applies only to the quasi family")
        variance_family = family
    if family == "negative_binomial":
        if not isinstance(theta, Real) or isinstance(theta, (bool, np.bool_)) or not np.isfinite(theta) or theta <= 0:
            raise ValueError("negative_binomial requires a finite positive theta")
    elif theta is not None:
        raise ValueError("theta applies only to the negative_binomial family")
    return variance_family


def _model_start(start, size):
    if start is None:
        return None
    values = _numeric(start, "start")
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError("start must have one finite value per model coefficient")
    return values


def _weighted_least_squares(matrix, target, weights, tolerance):
    root_weight = np.sqrt(weights)
    weighted = matrix * root_weight[:, None]
    column_norms = np.linalg.norm(weighted, axis=0)
    if np.any(column_norms == 0):
        raise _FitError("the positive-weight model matrix is rank deficient")
    left, singular, right = np.linalg.svd(weighted / column_norms, full_matrices=False)
    if singular.size != matrix.shape[1] or singular[-1] <= tolerance * singular[0]:
        raise _FitError("the positive-weight model matrix is rank deficient")
    axes = right.T / column_norms[:, None] / singular
    weighted_target = root_weight * target
    coordinates = np.einsum("ij,i->j", left, weighted_target)
    coefficients = np.einsum("ij,j->i", axes, coordinates)
    if not np.isfinite(coefficients).all():
        raise _FitError("weighted fit produced nonfinite coefficients")
    return coefficients, axes @ axes.T


def _linear_predictor(matrix, coefficients, offset):
    return np.einsum("ij,j->i", matrix, coefficients) + offset


def _binary_deviance(response, eta, weights):
    loss = (
        response * np.logaddexp(0, -eta) + (1 - response) * np.logaddexp(0, eta)
        + xlogy(response, response) + xlogy(1 - response, 1 - response)
    )
    return 2 * np.sum(weights * loss)


def _log_mean(eta):
    with np.errstate(over="ignore", under="ignore"):
        return np.maximum(np.exp(eta), np.finfo(float).eps)


def _inverse_with_derivative(eta, link):
    """Evaluate a standard R inverse link and its first derivative."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        if link == "identity":
            return eta, np.ones_like(eta)
        if link == "log":
            mean = _log_mean(eta)
            return mean, mean
        if link == "logit":
            return expit(eta), expit(eta) * expit(-eta)
        if link == "probit":
            return ndtr(np.clip(eta, -_PROBIT_LIMIT, _PROBIT_LIMIT)), np.maximum(
                np.exp(-0.5 * eta**2) / np.sqrt(2 * np.pi), _EPS,
            )
        if link == "cauchit":
            return stdtr(1, np.clip(eta, -_CAUCHIT_LIMIT, _CAUCHIT_LIMIT)), np.maximum(
                (1 / np.pi) / (1 + eta**2), _EPS,
            )
        if link == "cloglog":
            capped = np.minimum(eta, 700)
            mean = np.clip(-np.expm1(-np.exp(capped)), _EPS, 1 - _EPS)
            return mean, np.maximum(np.exp(capped - np.exp(capped)), _EPS)
        if link == "sqrt":
            return eta**2, 2 * eta
        if link == "1/mu^2":
            mean = 1 / np.sqrt(eta)
            return mean, -0.5 * mean**3
        mean = 1 / eta
        return mean, -mean**2


def _link_start(mean, link):
    if link == "identity":
        return mean
    if link == "log":
        return np.log(mean)
    if link == "logit":
        return logit(mean)
    if link == "probit":
        return ndtri(mean)
    if link == "cauchit":
        return stdtrit(1, mean)
    if link == "cloglog":
        return np.log(-np.log1p(-mean))
    if link == "sqrt":
        return np.sqrt(mean)
    inverse = 1 / mean
    return inverse**2 if link == "1/mu^2" else inverse


def _family_variance(mean, family, theta=None):
    if family in _BINOMIAL:
        return mean * (1 - mean)
    if family in _POISSON:
        return mean
    if family == "gamma":
        return mean**2
    if family == "inverse.gaussian":
        return mean**3
    if family == "negative_binomial":
        return mean * (1 + mean / theta)
    return np.ones_like(mean)


def _standard_deviance(y, mean, weights, family, theta):
    if family in _POISSON:
        return _log_deviance(y, mean, weights, False)
    if family in _BINOMIAL:
        terms = xlogy(y, y) - xlogy(y, mean) + xlogy(1 - y, 1 - y) - xlogy(1 - y, 1 - mean)
        return 2 * np.sum(weights * terms)
    if family == "inverse.gaussian":
        return np.sum(weights * ((y - mean) / mean)**2 / y)
    if family == "gamma":
        log_ratio = np.log(np.where(y == 0, 1, y)) - np.log(mean)
        return 2 * np.sum(weights * np.maximum(0.0, (y - mean) / mean - log_ratio))
    if family == "negative_binomial":
        change = (y - mean) / (mean + theta)
        with np.errstate(divide="ignore"):
            log_ratio = np.where(np.abs(change) < .5, np.log1p(change), np.log(y + theta) - np.log(mean + theta))
        return 2 * np.sum(weights * (y * (np.log(np.maximum(1, y)) - np.log(mean)) - (y + theta) * log_ratio))
    return np.sum(weights * (y - mean)**2)


def _valid_mean(eta, mean, family, link):
    if not np.isfinite(eta).all() or not np.isfinite(mean).all():
        return False
    if link == "sqrt" and np.any(eta <= 0):
        return False
    if family in _BINOMIAL:
        return np.all((mean > 0) & (mean < 1))
    if family in _POSITIVE_RESPONSE or family in _POISSON or family == "negative_binomial":
        return np.all(mean > 0)
    return True


def _weighted_standard_fit(matrix, response, weights, offset, family, link, epsilon, maxit, tolerance,
                           start, initial_trials, variance_family, theta):
    rows = weights > 0
    x, y, w, off = matrix[rows], response[rows], weights[rows], offset[rows]
    previous = start
    if start is None:
        if family == "quasi":
            if variance_family in _BINOMIAL:
                mean = np.clip(response, .001, .999)
            elif variance_family == "gaussian":
                mean = response
            else:
                mean = response + .1 * (response == 0)
        elif family in _BINOMIAL:
            trials = weights if initial_trials is None else initial_trials
            mean = (trials * response + 0.5) / (trials + 1)
        elif family == "negative_binomial":
            mean = response + (response == 0) / 6
        else:
            mean = response + 0.1 if family in _POISSON else response
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            eta = _link_start(mean, link)
    else:
        eta = _linear_predictor(matrix, start, offset)
    mean, derivative = _inverse_with_derivative(eta, link)
    label = f"{family} {link}-link"
    if not _valid_mean(eta, mean, variance_family, link):
        raise _FitError(f"{label} requires valid starting means")
    with np.errstate(over="ignore", invalid="ignore"):
        deviance = _standard_deviance(y, mean[rows], w, variance_family, theta)
    for _ in range(maxit):
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            variance = _family_variance(mean[rows], variance_family, theta)
            target = eta[rows] - off + (y - mean[rows]) / derivative[rows]
            working = w * (derivative[rows] / np.sqrt(variance))**2
        if not np.isfinite(target).all() or not np.isfinite(working).all():
            raise _FitError(f"{label} working values are nonfinite")
        coefficients, naive = _weighted_least_squares(x, target, working, tolerance)
        for _ in range(maxit + 1):
            eta = _linear_predictor(matrix, coefficients, offset)
            mean, derivative = _inverse_with_derivative(eta, link)
            if _valid_mean(eta, mean, variance_family, link):
                with np.errstate(over="ignore", invalid="ignore"):
                    current = _standard_deviance(y, mean[rows], w, variance_family, theta)
                if np.isfinite(current):
                    break
            if previous is None:
                raise _FitError(f"{label} first step is infeasible; supply start")
            coefficients = 0.5 * coefficients + 0.5 * previous
        else:
            raise _FitError(f"{label} fit could not recover a feasible step")
        if abs(current - deviance) / (0.1 + abs(current)) < epsilon:
            residual = y - mean[rows]
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                pearson = np.sum(w * (residual / np.sqrt(_family_variance(mean[rows], variance_family, theta)))**2)
                score = working * (residual / derivative[rows])
            if not np.isfinite(pearson) or not np.isfinite(score).all():
                raise _FitError(f"{label} fit produced nonfinite diagnostics")
            working_score = np.zeros_like(response)
            working_score[rows] = score
            return coefficients, naive, mean, current, pearson, working_score
        previous, deviance = coefficients, current
    raise _FitError(f"{label} fit did not converge")


def _log_deviance(response, means, weights, gamma):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if gamma:
            ratio = response / means
            terms = (ratio - 1) - (np.log(response) - np.log(means))
        else:
            terms = xlogy(response, response) - response * np.log(means) - (response - means)
        return 2 * np.sum(weights * terms)


def _weighted_log_fit(x, y, w, off, gamma, epsilon, maxit, tolerance, start):
    if not gamma and not np.any(y > 0):
        intercept = np.linalg.lstsq(x, np.ones(len(x)), rcond=tolerance)[0]
        if np.allclose(_linear_predictor(x, intercept, 0.), 1., rtol=0, atol=tolerance):
            raise _FitError("log-link count fit with an intercept requires a positive-weight positive response")
    previous = start
    means = y if gamma else y + 0.1
    eta = np.log(means) if start is None else _linear_predictor(x, start, off)
    means = _log_mean(eta)
    deviance = _log_deviance(y, means, w, gamma)
    family = "Gamma log-link" if gamma else "Poisson log-link"
    for _ in range(maxit):
        with np.errstate(over="ignore", invalid="ignore"):
            target = eta - off + (y - means) / means
            working_weight = w if gamma else w * means
        if not np.isfinite(target).all() or not np.isfinite(working_weight).all():
            raise _FitError(f"{family} working values are nonfinite")
        coefficients, naive = _weighted_least_squares(x, target, working_weight, tolerance)
        for _ in range(maxit):
            eta = _linear_predictor(x, coefficients, off)
            means = _log_mean(eta)
            current = _log_deviance(y, means, w, gamma)
            if np.isfinite(current):
                break
            if previous is None:
                raise _FitError(f"{family} fit produced nonfinite deviance")
            coefficients = 0.5 * coefficients + 0.5 * previous
        else:
            raise _FitError(f"{family} fit could not recover a finite step")
        if abs(current - deviance) / (0.1 + abs(current)) < epsilon:
            with np.errstate(over="ignore", invalid="ignore"):
                residual = (y - means) / (means if gamma else np.sqrt(means))
                pearson = np.sum(w * residual**2)
            if not np.isfinite(pearson):
                raise _FitError(f"{family} fit produced a nonfinite Pearson statistic")
            return coefficients, naive, current, pearson
        previous = coefficients
        deviance = current
    raise _FitError(f"{family} fit did not converge")


def _gamma_nonlog_mean(eta, link):
    if link == "identity":
        return eta
    with np.errstate(divide="ignore", over="ignore"):
        return np.reciprocal(eta)


def _weighted_gamma_nonlog_fit(matrix, response, weights, offset, link, epsilon, maxit, tolerance, start):
    rows = weights > 0
    x, y, w, off = matrix[rows], response[rows], weights[rows], offset[rows]
    previous = start
    with np.errstate(over="ignore", invalid="ignore"):
        eta = _gamma_nonlog_mean(response, link) if start is None else _linear_predictor(matrix, start, offset)
    means = _gamma_nonlog_mean(eta, link)
    if not np.isfinite(eta).all() or not np.isfinite(means).all() or np.any(means <= 0):
        raise _FitError(f"Gamma {link}-link start must produce finite positive means")
    deviance = _log_deviance(y, means[rows], w, True)

    for _ in range(maxit):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            fitted = means[rows]
            relative_error = (y - fitted) / fitted
            if link == "identity":
                correction = y - fitted
                root_weight = np.sqrt(w) / fitted
            else:
                correction = -relative_error * eta[rows]
                root_weight = np.sqrt(w) * fitted
            target = eta[rows] - off + correction
            working_weight = root_weight**2
        if not np.isfinite(target).all() or not np.isfinite(working_weight).all():
            raise _FitError(f"Gamma {link}-link working values are nonfinite")
        coefficients, naive = _weighted_least_squares(x, target, working_weight, tolerance)
        for _ in range(maxit + 1):
            with np.errstate(over="ignore", invalid="ignore"):
                eta = _linear_predictor(matrix, coefficients, offset)
            means = _gamma_nonlog_mean(eta, link)
            if np.isfinite(eta).all() and np.isfinite(means).all() and np.all(means > 0):
                current = _log_deviance(y, means[rows], w, True)
                if np.isfinite(current):
                    break
            if previous is None:
                raise _FitError(f"Gamma {link}-link first step is infeasible; supply start with positive means")
            coefficients = 0.5 * coefficients + 0.5 * previous
        else:
            raise _FitError(f"Gamma {link}-link fit could not recover a feasible step")
        if abs(current - deviance) / (0.1 + abs(current)) < epsilon:
            residual = y - means[rows]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                relative_error = residual / means[rows]
                pearson = np.sum(w * relative_error**2)
                # Survey linearizes with the final working residuals and the
                # WLS weights stored from the last Fisher-scoring iteration.
                score = working_weight * residual if link == "identity" else (
                    -(working_weight / means[rows]) * relative_error
                )
            if not np.isfinite(pearson):
                raise _FitError(f"Gamma {link}-link fit produced a nonfinite Pearson statistic")
            if not np.isfinite(score).all():
                raise _FitError(f"Gamma {link}-link fit produced a nonfinite working score")
            working_score = np.zeros_like(response)
            working_score[rows] = score
            return coefficients, naive, means, current, pearson, working_score
        previous = coefficients
        deviance = current
    raise _FitError(f"Gamma {link}-link fit did not converge")


def _weighted_fit(matrix, response, weights, offset, family, epsilon, maxit, start=None, initial_trials=None, link=None,
                  variance_family=None, theta=None):
    if not np.isfinite(weights).all():
        raise _FitError("prior model weights must be finite")
    inform = weights > 0
    if np.count_nonzero(inform) < matrix.shape[1]:
        raise _FitError("too few positive-weight rows for the model")
    tolerance = min(1e-7, epsilon / 1000)
    link = _DEFAULT_LINKS[family] if link is None else link
    if family == "gamma" and link in ("identity", "inverse"):
        return _weighted_gamma_nonlog_fit(matrix, response, weights, offset, link, epsilon, maxit, tolerance, start)
    if family in ("inverse.gaussian", "quasi", "negative_binomial") or link != _DEFAULT_LINKS[family]:
        variance_family = family if variance_family is None else variance_family
        return _weighted_standard_fit(matrix, response, weights, offset, family, link, epsilon, maxit, tolerance,
                                      start, initial_trials, variance_family, theta)

    x, y, w, off = matrix[inform], response[inform], weights[inform], offset[inform]
    if family == "gaussian":
        coefficients, naive = _weighted_least_squares(x, y - off, w, tolerance)
        fitted = _linear_predictor(matrix, coefficients, offset)
        deviance = np.sum(w * (y - fitted[inform]) ** 2)
        return coefficients, naive, fitted, deviance, deviance, None

    if family not in _BINOMIAL:
        coefficients, naive, deviance, pearson = _weighted_log_fit(
            x, y, w, off, family == "gamma", epsilon, maxit, tolerance, start,
        )
        fitted = _log_mean(_linear_predictor(matrix, coefficients, offset))
        if not np.isfinite(fitted).all():
            raise _FitError("log-link fit produced nonfinite fitted means")
        return coefficients, naive, fitted, deviance, pearson, None

    if start is None:
        # The grouped response starts from row trial counts; the binary
        # vector starts from the prior weights used in the model.
        prior = w if initial_trials is None else initial_trials[inform]
        means = (prior * y + 0.5) / (prior + 1)
        eta = logit(np.clip(means, np.finfo(float).eps, 1 - np.finfo(float).eps))
    else:
        eta = _linear_predictor(x, start, off)
    deviance = _binary_deviance(y, eta, w)
    for _ in range(maxit):
        variance = expit(eta) * expit(-eta)
        if np.any(variance <= np.finfo(float).eps):
            raise _FitError("binary logistic fit reached a numerical boundary")
        difference = y * expit(-eta) - (1 - y) * expit(eta)
        target = eta - off + difference / variance
        coefficients, naive = _weighted_least_squares(x, target, w * variance, tolerance)
        eta = _linear_predictor(x, coefficients, off)
        current = _binary_deviance(y, eta, w)
        if not np.isfinite(current):
            raise _FitError("binary logistic fit produced nonfinite deviance")
        if abs(current - deviance) / (0.1 + current) < epsilon:
            full_eta = _linear_predictor(matrix, coefficients, offset)
            fitted = expit(full_eta)
            variance = expit(eta) * expit(-eta)
            if np.any(variance <= np.finfo(float).eps):
                raise _FitError("binary logistic fit reached a numerical boundary")
            difference = y * expit(-eta) - (1 - y) * expit(eta)
            pearson = np.sum(w * (difference**2 / variance))
            return coefficients, naive, fitted, current, pearson, None
        deviance = current
    raise _FitError("binary logistic fit did not converge")


def _model_inputs(values, covariates, offset, n, intercept, family):
    values = _numeric(values, "values")
    matrix = np.empty((n, 0)) if covariates is None else _numeric(covariates, "covariates")
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    offsets = np.zeros(n) if offset is None else _numeric(offset, "offset")
    allowed = ((n,), (n, 2)) if family in _BINOMIAL else ((n,),)
    if values.shape not in allowed or matrix.ndim != 2 or matrix.shape[0] != n or offsets.shape != (n,):
        raise ValueError("values, covariates and offset must have one row per design observation")
    if intercept:
        matrix = np.column_stack((np.ones(n), matrix))
    if matrix.shape[1] == 0:
        raise ValueError("the model must have at least one coefficient")
    return values, matrix, offsets


def _response_and_trials(y, family, variance_family):
    if y.ndim == 2:
        with np.errstate(over="ignore"):
            trials = y.sum(axis=1)
        if np.any(y < 0) or not np.isfinite(trials).all():
            raise ValueError("grouped binomial counts must be nonnegative with finite trial totals")
        return np.divide(y[:, 0], trials, out=np.zeros_like(trials), where=trials > 0), trials
    if variance_family in _BINOMIAL and np.any((y < 0) | (y > 1)):
        raise ValueError("binomial response proportions must lie in [0, 1]")
    count_response = variance_family in _POISSON or family == "negative_binomial" or (
        family == "quasi" and variance_family == "gamma"
    )
    if count_response and np.any(y < 0):
        label = "Poisson" if family in _POISSON else family
        raise ValueError(f"{label} responses must be nonnegative")
    if not count_response and variance_family in _POSITIVE_RESPONSE and np.any(y <= 0):
        label = "Gamma" if variance_family == "gamma" else variance_family
        raise ValueError(f"{label} responses must be strictly positive")
    return y, None


def svyglm(
    values: ArrayLike,
    covariates: ArrayLike | None,
    design: SurveyReplicateDesign,
    *,
    family: str = "gaussian",
    intercept: bool = True,
    offset: ArrayLike | None = None,
    subset: ArrayLike | None = None,
    na_rm: bool = True,
    rescale: bool | None = None,
    df_resid: float | None = None,
    confidence_level: float = 0.95,
    epsilon: float = 1e-8,
    maxit: int = 25,
    grouped_replication: str = "trials",
    link: str | None = None,
    start: ArrayLike | None = None,
    variance: str | None = None,
    theta: float | None = None,
) -> SurveyGLMResult:
    """Fit a replicate-weight generalized linear model.

    Outcomes and numeric covariates are aligned with the design's rows.
    An intercept is added first unless disabled. Use ``covariates=None``
    for an intercept-only fit, ``subset`` for a Boolean domain mask, and
    ``offset`` for known contributions on the linear-predictor scale.
    Missing model rows are dropped unless ``na_rm=False``. Coefficient
    inference uses survey's residual degrees of freedom or ``df_resid``.
    ``rescale`` controls the full-sample prior weights used in diagnostics.
    Gamma models default to the log link and can use the identity or
    inverse link. Supply an initial coefficient vector via ``start``.
    For ``family="quasi"`` specify the variance function by name. For
    ``family="negative_binomial"`` supply the fixed shape ``theta``.
    Replicates start at the converged full-sample fit.
    A binomial or quasibinomial response gives proportions or a two-column
    matrix of successes and failures.
    Its replicates retain the trial totals by default. Set
    ``grouped_replication="survey"`` to reproduce survey 4.5's use of
    response proportions alone in the replicate refits.
    """
    if not isinstance(design, SurveyReplicateDesign):
        raise TypeError("design must be a SurveyReplicateDesign")
    link = _model_link(family, link)
    variance_family = _model_variance(family, variance, theta)
    if grouped_replication not in ("trials", "survey"):
        raise ValueError("grouped_replication must be 'trials' or 'survey'")
    if not all(isinstance(flag, (bool, np.bool_)) for flag in (intercept, na_rm)) or (
        rescale is not None and not isinstance(rescale, (bool, np.bool_))
    ):
        raise ValueError("intercept, na_rm and rescale must be Boolean when supplied")
    if not isinstance(maxit, Integral) or isinstance(maxit, (bool, np.bool_)) or maxit < 1:
        raise ValueError("maxit must be a positive integer")
    if not isinstance(epsilon, Real) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and strictly positive")
    if not isinstance(confidence_level, Real) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if df_resid is not None and (not isinstance(df_resid, Real) or np.isnan(df_resid) or df_resid <= 0):
        raise ValueError("df_resid must be positive or infinity")

    n = design.sampling_weights.size
    y, x, off = _model_inputs(values, covariates, offset, n, intercept, family)
    start = _model_start(start, x.shape[1])
    selected = np.ones(n, dtype=bool)
    if subset is not None:
        selected = np.asarray(subset)
        design = design.subset(selected)
        y, x, off = y[selected], x[selected], off[selected]
    if np.isinf(y).any() or np.isinf(x).any() or np.isinf(off).any():
        raise ValueError("values, covariates and offset must not contain infinities")
    missing_y = np.isnan(y) if y.ndim == 1 else np.isnan(y).any(axis=1)
    present = ~(missing_y | np.isnan(x).any(axis=1) | np.isnan(off))
    if not present.all() and not na_rm:
        raise ValueError("model inputs contain missing values; use na_rm=True to remove incomplete rows")
    if not present.any():
        raise ValueError("no complete rows remain for the model")
    y, x, off = y[present], x[present], off[present]
    included = np.zeros(n, dtype=bool)
    included[np.flatnonzero(selected)[present]] = True
    y, trials = _response_and_trials(y, family, variance_family)

    raw_weights = design.sampling_weights
    replicate_weights = design.analysis_weights[present]
    if np.any(raw_weights < 0) or np.any(replicate_weights < 0):
        raise ValueError("sampling and replicate analysis weights must be nonnegative")
    full_weights = raw_weights[present]
    if not np.any(full_weights > 0):
        raise ValueError("the full sample must have positive weight on some complete rows")
    if rescale is None:
        full_weights = full_weights / raw_weights.mean()
    elif rescale:
        full_weights = full_weights / raw_weights.sum()

    with np.errstate(over="ignore"):
        prior = full_weights if trials is None else full_weights * trials
    coefficients, naive, fitted, deviance, pearson, _ = _weighted_fit(
        x, y, prior, off, family, epsilon, maxit, start=start, initial_trials=trials, link=link,
        variance_family=variance_family, theta=theta,
    )
    # R resets zero-prior rows only with a one-dimensional binomial input.
    replicate_response = np.where(full_weights == 0, 0, y) if family in _BINOMIAL and trials is None else y
    replicates = np.full((replicate_weights.shape[1], coefficients.size), np.nan)
    for i, weights in enumerate(replicate_weights.T):
        if np.any(weights > 0):
            try:
                prior = weights / weights.sum()
                if trials is not None and grouped_replication == "trials":
                    with np.errstate(over="ignore"):
                        prior *= trials
                replicates[i] = _weighted_fit(
                    x, replicate_response, prior, off, family, epsilon, maxit, start=coefficients, link=link,
                    variance_family=variance_family, theta=theta,
                )[0]
            except _FitError:
                continue
    valid = np.isfinite(replicates).all(axis=1)
    if not valid.any():
        raise ValueError("no replicate produced a finite full-rank fit")
    if not valid.all():
        warnings.warn(
            f"{np.count_nonzero(~valid)} invalid replicate fits were discarded", RuntimeWarning, stacklevel=2,
        )
    covariance, center = _replicate_covariance(
        replicates[valid], coefficients, design.scale, design.rscales[valid], design.mse,
    )
    standard_errors = np.sqrt(np.diag(covariance))
    with np.errstate(divide="ignore", invalid="ignore"):
        statistics = coefficients / standard_errors
    design_df = design.design_df
    residual_df = design_df + 1 - coefficients.size
    inference_df = residual_df if df_resid is None else float(df_resid)
    pvalues = 2 * student_t.sf(np.abs(statistics), inference_df)
    margin = student_t.isf((1 - confidence_level) / 2, inference_df) * standard_errors
    # In summary.svrepglm, the survey weights cancel the Pearson residual scaling.
    dispersion = pearson / y.size
    return SurveyGLMResult(
        coefficients, covariance, naive, standard_errors, statistics, pvalues, coefficients - margin,
        coefficients + margin, design_df, residual_df, inference_df, float(deviance), float(dispersion),
        fitted, replicates, center, included,
    )
