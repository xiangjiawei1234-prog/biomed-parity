"""Gaussian mixed-effects Cox regression with cluster covariance kernels."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar

from ._cox import _RiskSets
from ._survival_inputs import _encode_labels, _event_vector, _numeric_vector


@dataclass(frozen=True)
class CoxCovarianceFit:
    """Mixed Cox model estimates for a specified set of covariance kernels."""

    coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64]
    cluster_ids: tuple
    random_effects: NDArray[np.float64]
    kernel_scales: NDArray[np.float64]
    random_covariance: NDArray[np.float64]
    linear_predictor: NDArray[np.float64]
    integrated_log_likelihood: float
    partial_log_likelihood: float
    penalized_log_likelihood: float
    null_log_likelihood: float
    offset: NDArray[np.float64] | None = None

    @property
    def risk_linear_predictor(self) -> NDArray[np.float64]:
        """Log-risk predictor including the supplied offsets."""
        return self.linear_predictor if self.offset is None else self.linear_predictor + self.offset


def _kernels(covariance_kernels, cluster_count, scales):
    kernels = np.asarray(covariance_kernels)
    if kernels.ndim == 2:
        kernels = kernels[None, :, :]
    if (kernels.ndim != 3 or not len(kernels) or kernels.shape[1:] != (cluster_count, cluster_count)
            or kernels.dtype.kind not in "buif" or not np.isfinite(kernels).all()):
        raise ValueError("covariance_kernels must contain finite square matrices in cluster order")
    if not np.allclose(kernels, kernels.swapaxes(1, 2), atol=1e-12, rtol=1e-12):
        raise ValueError("each covariance kernel must be symmetric")
    kernels = (kernels.astype(float) + kernels.swapaxes(1, 2)) / 2
    norms = np.linalg.norm(kernels.reshape(len(kernels), -1), axis=1)
    if np.any(norms == 0.) or np.any(np.linalg.eigvalsh(kernels)[:, 0] < -1e-11 * norms):
        raise ValueError("each covariance kernel must be nonzero and positive semidefinite")
    scales = [None] * len(kernels) if scales is None else list(scales)
    if len(scales) != len(kernels):
        raise ValueError("kernel_scales must give one value or None per kernel")
    if any(value is not None and (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                                  or not np.isfinite(value) or value < 0) for value in scales):
        raise ValueError("fixed kernel scales must be finite nonnegative numbers")
    estimate = np.array([value is None for value in scales])
    values = np.asarray([1. if value is None else value for value in scales], dtype=float)
    if estimate.any():
        normalized = kernels[estimate] / norms[estimate, None, None]
        if np.linalg.matrix_rank(normalized.reshape(estimate.sum(), -1)) != estimate.sum():
            raise ValueError("the estimated covariance kernels must be linearly independent")
    total = np.einsum("g,gij->ij", values, kernels)
    try:
        np.linalg.cholesky(total)
    except np.linalg.LinAlgError as error:
        raise ValueError("the combined covariance of the active kernels must be positive definite") from error
    return kernels, values, estimate


def _mode(risk_sets, prior, start, dimension, ties):
    def evaluate(beta):
        partial = 0.
        score = np.zeros_like(beta)
        information = np.zeros((len(beta), len(beta)))
        for risk in risk_sets:
            value, gradient, curvature = risk.evaluate(beta, ties)
            partial += value
            score += gradient
            information += curvature
        effect = beta[dimension:]
        gradient = np.einsum("ij,j->i", prior, effect)
        score[dimension:] -= gradient
        information[dimension:, dimension:] += prior
        return partial - .5 * np.dot(effect, gradient), partial, score, information

    coefficients = start.copy()
    value, partial, score, information = evaluate(coefficients)
    for _ in range(65):
        try:
            direction = cho_solve(cho_factor(information, lower=True), score)
        except np.linalg.LinAlgError as error:
            raise ValueError("the penalized Cox model has insufficient rank") from error
        if np.max(np.abs(direction)) < 1e-9:
            return coefficients, value, partial, information
        for fraction in 2. ** -np.arange(25):
            candidate = coefficients + fraction * direction
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                proposed, proposed_partial, proposed_score, proposed_information = evaluate(candidate)
            if np.isfinite(proposed) and proposed >= value - 1e-11:
                break
        else:
            raise ArithmeticError("the Cox mode search failed to improve the penalized likelihood")
        coefficients, value, partial = candidate, proposed, proposed_partial
        score, information = proposed_score, proposed_information
    raise ArithmeticError("the penalized Cox mode did not converge")


def coxme_covariance(
    time: ArrayLike,
    event: ArrayLike,
    covariates: ArrayLike,
    cluster: ArrayLike,
    covariance_kernels: ArrayLike,
    *,
    cluster_order: Sequence | None = None,
    kernel_scales: Sequence[float | None] | None = None,
    start: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    ties: Literal["breslow", "efron"] = "efron",
) -> CoxCovarianceFit:
    """Fit a Cox model with correlated Gaussian cluster intercepts.

    Supply one or more covariance kernels in sorted cluster order, or
    supply their cluster order explicitly. A scale of ``None`` is estimated
    by the integrated partial likelihood with a Laplace approximation.
    ``start`` supplies the open entry times of counting-process records.
    Fixed covariates exclude the intercept. Case weights must be positive.
    ``offset`` contains fixed contributions to the log risks.
    """
    if ties not in ("breslow", "efron"):
        raise ValueError("ties must be breslow or efron")
    time, event = _numeric_vector(time, "time"), _event_vector(event)
    n = len(time)
    if event.shape != time.shape or not event.any():
        raise ValueError("event must match time and contain at least one event")
    if start is not None:
        start = _numeric_vector(start, "start")
        if start.shape != time.shape or np.any(start >= time):
            raise ValueError("start must supply one entry time before each stop")
    labels, group = _encode_labels(cluster, cluster_order, n, "cluster")
    count = len(labels)
    if count < 2:
        raise ValueError("a covariance-kernel Cox model needs at least two observed clusters")
    x = np.asarray(covariates)
    if x.ndim != 2 or len(x) != n or x.dtype.kind not in "buif" or not np.isfinite(x).all():
        raise ValueError("covariates must be a finite numeric design with one row per time")
    dimension = x.shape[1]
    if np.linalg.matrix_rank(np.column_stack((x, np.ones(n)))) != dimension + 1:
        raise ValueError("fixed covariates must have full rank and omit the intercept")
    kernels, scales, estimate = _kernels(covariance_kernels, count, kernel_scales)
    design = np.column_stack((x, np.eye(count)[group]))
    codes = np.zeros(n, dtype=int) if strata is None else _encode_labels(strata, None, n, "strata")[1]
    weights = np.ones(n) if weights is None else _numeric_vector(weights, "weights")
    if weights.shape != time.shape or np.any(weights <= 0):
        raise ValueError("weights must supply one positive case weight per time")
    if offset is not None:
        offset = _numeric_vector(offset, "offset")
        if offset.shape != time.shape:
            raise ValueError("offset must supply one log-risk contribution per time")
    sets = [_RiskSets.build(time, event, design, weights, np.flatnonzero(codes == code), entry=start, offset=offset)
            for code in np.unique(codes)]
    initial = np.zeros(dimension + count)
    null = sum(risk.evaluate(initial, ties)[0] for risk in sets)
    identity = np.eye(count)
    average_variance = kernels[estimate].diagonal(axis1=1, axis2=2).mean(axis=1)

    def profile(log_scales, *, return_fit=False):
        current_scales = scales.copy()
        current_scales[estimate] = np.exp(log_scales) / average_variance
        covariance = np.einsum("g,gij->ij", current_scales, kernels)
        root, _ = cho_factor(covariance, lower=True)
        prior = cho_solve((root, True), identity)
        beta, penalized, partial, information = _mode(sets, prior, initial, dimension, ties)
        initial[:] = beta
        determinant = np.log(root.diagonal()).sum()
        random_information = information[dimension:, dimension:]
        integrated = penalized - determinant - .5 * np.linalg.slogdet(random_information)[1]
        if return_fit:
            joint_inverse = cho_solve(cho_factor(information, lower=True), np.eye(len(beta)))
            linear = np.einsum("ni,i->n", design, beta)
            return CoxCovarianceFit(beta[:dimension], joint_inverse[:dimension, :dimension], labels, beta[dimension:],
                                    current_scales, covariance, linear, integrated, partial, penalized, null, offset)
        return -integrated

    parameters = np.zeros(estimate.sum())
    bounds = (-16., 10.)
    if len(parameters) == 1:
        result = minimize_scalar(lambda value: profile([value]), bounds=bounds, method="bounded",
                                 options={"xatol": 1e-7})
        if not result.success:
            raise ArithmeticError("the Cox kernel scale did not converge")
        parameters = [result.x]
    elif len(parameters) > 1:
        result = minimize(profile, parameters, jac="3-point", method="L-BFGS-B", bounds=[bounds] * len(parameters),
                          options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 150})
        if not result.success:
            raise ArithmeticError("the Cox kernel scales did not converge")
        parameters = result.x
    return profile(parameters, return_fit=True)
