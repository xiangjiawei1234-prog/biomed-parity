"""Regularized log transformation with supplied DESeq2 dispersion trends."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import betaln, expit, gammaln, logsumexp, ndtri

from .vst import _counts_matrix, _finite_real


_LN2 = np.log(2.0)
_INTERCEPT_LOG_PRECISION = np.log(1e-6) - 2 * np.log(_LN2)
_MIN_LOG_MEAN = np.log(0.5)
_MAX_ITERATIONS = 100


@dataclass(frozen=True)
class RLogResult:
    """Transformed log2 values, reusable feature intercepts, and fit status."""

    transformed: NDArray[np.float64]
    intercept: NDArray[np.float64]
    beta_prior_variance: float
    converged: NDArray[np.bool_]


def _feature_vector(values, n, name):
    result = np.asarray(values)
    if result.shape != (n,) or result.dtype.kind not in "buif":
        raise ValueError(f"{name} must contain one real value per feature")
    return result.astype(float)


def _log_normalization(counts, size_factors, normalization_factors):
    if size_factors is not None:
        size_factors = _finite_real(size_factors, "size_factors")
        if size_factors.shape != (counts.shape[1],) or np.any(size_factors <= 0):
            raise ValueError("size_factors must have one positive value per sample column")
    if normalization_factors is not None:
        normalization_factors = _finite_real(normalization_factors, "normalization_factors")
        if normalization_factors.shape != counts.shape or np.any(normalization_factors <= 0):
            raise ValueError("normalization_factors must match counts and have positive values")
        return np.log(normalization_factors)
    return np.broadcast_to(0.0 if size_factors is None else np.log(size_factors), counts.shape)


def _estimate_prior(log_normalized, dispersion, frozen_intercept):
    # DESeq2 saves the base mean before applying the frozen intercept offset.
    log_mean = logsumexp(log_normalized, axis=1) - np.log(log_normalized.shape[1])
    with np.errstate(divide="ignore"):
        log_weights = -np.logaddexp(-log_mean, np.log(dispersion))
    if not np.isfinite(log_weights).any():
        raise ValueError("estimating beta_prior_variance requires positive normalized counts")
    weights = np.exp(log_weights - log_weights.max())
    adjusted = log_normalized if frozen_intercept is None else log_normalized - frozen_intercept[:, None] * _LN2
    log_half = -_LN2
    values = np.abs(np.logaddexp(adjusted, log_half) - np.logaddexp(log_mean[:, None], log_half)) / _LN2
    mass = np.broadcast_to(weights[:, None], values.shape)
    keep = mass > 0
    values, mass = values[keep], mass[keep]
    order = np.argsort(values)
    # Use the order statistics of weights normalized to the number of entries.
    cumulative = np.cumsum(mass[order] * (len(values) / mass.sum()))
    rank = 1 + (len(values) - 1) * .95
    lower = np.floor(rank)
    indexes = np.minimum(np.searchsorted(cumulative, [lower, lower + 1]), len(values) - 1)
    pair = values[order[indexes]]
    quantile = pair[0] + (rank - lower) * (pair[1] - pair[0])
    if not np.isfinite(quantile) or quantile <= 8 * np.finfo(float).eps:
        raise ValueError("automatic beta_prior_variance is zero or undefined; supply a positive value")
    return float((quantile / ndtri(.975)) ** 2)


def _deviance_terms(counts, dispersion):
    poisson = dispersion < np.finfo(float).tiny
    size = np.empty_like(dispersion)
    size[poisson] = 0
    size[~poisson] = 1 / dispersion[~poisson]
    nb = size[~poisson, None]
    comb = -gammaln(counts + 1)
    comb[~poisson] = -betaln(nb, counts[~poisson] + 1) - np.log(nb + counts[~poisson])
    return poisson, size, comb


def _deviance(counts, log_mean, log_dispersion, poisson, size, comb):
    nb = ~poisson
    log_odds = log_dispersion[nb] + log_mean[nb]
    log_probability = comb.copy()
    log_probability[nb] -= size[nb, None] * np.logaddexp(0, log_odds) + counts[nb] * np.logaddexp(0, -log_odds)
    with np.errstate(over="ignore"):
        log_probability[poisson] += counts[poisson] * log_mean[poisson] - np.exp(log_mean[poisson])
    return -2 * log_probability.sum(axis=1)


def _fit_rlog(counts, log_offset, dispersion, log_normalized, prior_variance, frozen):
    log_precision = -np.log(prior_variance) - 2 * np.log(_LN2)
    with np.errstate(divide="ignore"):
        log_dispersion = np.log(dispersion)[:, None]
    poisson, size, comb = _deviance_terms(counts, dispersion)
    if frozen:
        fitted = np.logaddexp(log_normalized, np.log(0.1))
        intercept = None
    else:
        intercept = logsumexp(log_normalized, axis=1) - np.log(counts.shape[1])
        fitted = np.broadcast_to(intercept[:, None], counts.shape).copy()

    previous = np.zeros(len(counts))
    converged = np.zeros(len(counts), dtype=bool)
    active = np.arange(len(counts))
    for iteration in range(_MAX_ITERATIONS):
        offset = log_offset[active]
        log_mean = np.maximum(offset + fitted[active], _MIN_LOG_MEAN)
        log_weight = -np.logaddexp(-log_mean, log_dispersion[active])
        working = log_mean - offset + counts[active] * np.exp(-log_mean) - 1
        shrink = expit(log_weight - log_precision)
        if frozen:
            coefficients = shrink * working
            fitted[active] = coefficients
            largest = np.max(np.abs(coefficients), axis=1)
        else:
            # Eliminate the diagonal sample effects from the penalized
            # least-squares equations, leaving one equation for the intercept.
            log_effective = log_weight - np.logaddexp(0, log_weight - log_precision)
            log_total = np.logaddexp(logsumexp(log_effective, axis=1), _INTERCEPT_LOG_PRECISION)
            base = (np.exp(log_effective - log_total[:, None]) * working).sum(axis=1)
            coefficients = shrink * (working - base[:, None])
            intercept[active] = base
            fitted[active] = base[:, None] + coefficients
            largest = np.maximum(np.abs(base), np.max(np.abs(coefficients), axis=1))
        active = active[largest <= 30]
        if not len(active):
            break
        deviance = _deviance(
            counts[active], np.maximum(log_offset[active] + fitted[active], _MIN_LOG_MEAN),
            log_dispersion[active], poisson[active], size[active], comb[active],
        )
        finite = np.isfinite(deviance)
        change = np.full_like(deviance, np.inf)
        change[finite] = np.abs(deviance[finite] - previous[active[finite]]) / (np.abs(deviance[finite]) + 0.1)
        done = (iteration > 0) & (change < 1e-4)
        converged[active[done]] = iteration < _MAX_ITERATIONS - 1
        previous[active] = deviance
        active = active[finite & ~done]
        if not len(active):
            break
    return fitted, intercept, converged


def rlog(
    counts: ArrayLike,
    dispersion_fit: ArrayLike,
    beta_prior_variance: float | None = None,
    *,
    size_factors: ArrayLike | None = None,
    normalization_factors: ArrayLike | None = None,
    intercept: ArrayLike | None = None,
) -> RLogResult:
    """Apply the DESeq2 regularized logarithm using supplied dispersions.

    Rows are features and columns are samples. Supply multiplicative factors
    by sample or by matrix entry. The matrix takes precedence and the default
    is unit offsets. Dispersion values correspond to DESeq2's ``dispFit``.
    Omitting beta_prior_variance estimates it by weighted upper-quantile matching.
    Omitting intercept fits it jointly with the sample effects, using at least
    two samples. Supplied log2 intercepts freeze the transform for new samples.
    In fitted mode all-zero features are skipped. In frozen mode nonfinite
    intercepts mark skipped features. Their transformed values are zero and
    their returned intercepts are negative infinity.
    """
    counts = _counts_matrix(counts)
    if np.any(counts != np.floor(counts)) or np.any(counts > np.iinfo(np.int32).max):
        raise ValueError("counts must be integers in the nonnegative 32-bit range")
    prior = None
    if beta_prior_variance is not None:
        supplied = _finite_real(beta_prior_variance, "beta_prior_variance")
        if supplied.ndim or supplied <= 0:
            raise ValueError("beta_prior_variance must be a positive scalar")
        prior = float(supplied)
    frozen = intercept is not None
    n, n_samples = counts.shape
    if not frozen and n_samples < 2:
        raise ValueError("fitting an intercept requires at least two samples")
    dispersion = _feature_vector(dispersion_fit, n, "dispersion_fit")
    offsets = _log_normalization(counts, size_factors, normalization_factors)
    bases = _feature_vector(intercept, n, "intercept") if frozen else np.full(n, -np.inf)
    included = np.isfinite(bases) if frozen else counts.any(axis=1)
    if not np.isfinite(dispersion[included]).all() or np.any(dispersion[included] < 0):
        raise ValueError("dispersion_fit must be finite and nonnegative for every fitted feature")
    bases[~included] = -np.inf
    transformed = np.zeros_like(counts)
    converged = np.zeros(n, dtype=bool)
    if not included.any():
        if prior is None:
            raise ValueError("estimating beta_prior_variance requires at least one fitted feature")
        return RLogResult(transformed, bases, prior, converged)

    y = counts[included]
    offset = offsets[included]
    with np.errstate(divide="ignore"):
        log_normalized = np.log(y) - offset
    if prior is None:
        prior = _estimate_prior(log_normalized, dispersion[included], bases[included] if frozen else None)
    if frozen and n_samples == 1 and prior >= 1e6:
        # DESeq2's single-column shortcut for effectively unpenalized fits.
        transformed[included] = log_normalized / _LN2
        converged[included] = True
    else:
        if frozen:
            offset = offset + bases[included, None] * _LN2
            log_normalized = log_normalized - bases[included, None] * _LN2
        fitted, estimated, converged[included] = _fit_rlog(y, offset, dispersion[included], log_normalized, prior, frozen)
        if frozen:
            transformed[included] = fitted / _LN2 + bases[included, None]
        else:
            transformed[included] = fitted / _LN2
            bases[included] = estimated / _LN2
    return RLogResult(transformed, bases, prior, converged)
