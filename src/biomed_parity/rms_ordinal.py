"""Penalized cumulative-probability modeling for ordered outcomes."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve, cho_solve_banded, cholesky_banded
from scipy.optimize import minimize
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from scipy.special import log_ndtr, logit, ndtri

from ._survival_inputs import _encode_labels
from .ordinal_censoring import CensoredOrdinalEncoding
from .rms_logistic import _finite_array, _slope_penalty


OrdinalFamily = Literal["logistic", "probit", "loglog", "cloglog", "cauchit"]
_FAMILIES = ("logistic", "probit", "loglog", "cloglog", "cauchit")


def _link(eta, family):
    """Log CDF, log survival, log derivative, and log-derivative score."""
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if family == "logistic":
            low, high = -np.logaddexp(0, -eta), -np.logaddexp(0, eta)
            return low, high, low + high, -np.tanh(eta / 2)
        if family == "probit":
            return log_ndtr(eta), log_ndtr(-eta), -.5 * (eta**2 + np.log(2 * np.pi)), -eta
        if family == "cauchit":
            radius = np.hypot(1, eta)
            return (np.log(np.arctan2(1, -eta) / np.pi), np.log(np.arctan2(1, eta) / np.pi),
                    -np.log(np.pi) - 2 * np.log(radius), -2 * (eta / radius) / radius)
        x = eta if family == "cloglog" else -eta
        intensity = np.exp(x)
        low = np.where(x < -36, x, np.log(-np.expm1(-intensity)))
        high = -intensity
        density = x - intensity
        derivative = 1 - intensity
        return (low, high, density, derivative) if family == "cloglog" else (high, low, density, -derivative)


def _inverse_link(probability, family):
    if family == "logistic":
        return logit(probability)
    if family == "probit":
        return ndtri(probability)
    if family == "loglog":
        return -np.log(-np.log(probability))
    if family == "cloglog":
        return np.log(-np.log1p(-probability))
    return np.tan(np.pi * (probability - .5))


def _log_interval(left_cdf, right_cdf, left_survival, right_survival):
    from_cdf = left_cdf <= right_survival
    high = np.where(from_cdf, left_cdf, right_survival)
    low = np.where(from_cdf, right_cdf, left_survival)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isneginf(high), -np.inf, high + np.log(-np.expm1(low - high)))


def _offset(values, n):
    array = _finite_array(values, "offset")
    if array.shape not in ((), (1,), (n,)):
        raise ValueError("offset must be a scalar or contain one value per row")
    return np.broadcast_to(array, (n,))


def _outcome_intervals(lower, upper, levels, convention):
    if upper is None:
        labels, codes = _encode_labels(lower, levels, len(lower), "outcome")
        return labels, codes, codes
    upper = np.asarray(upper)
    if upper.shape != lower.shape:
        raise ValueError("upper must provide one upper outcome bound per row")
    if lower.dtype.kind in "biuf" and upper.dtype.kind in "biuf":
        a, b = lower, upper
        if (np.isnan(a).any() or np.isnan(b).any() or np.any(a > b) or np.isposinf(a).any()
            or np.isneginf(b).any() or np.any(np.isneginf(a) & np.isposinf(b))):
            raise ValueError("numeric outcome intervals must be ordered and have at least one finite bound")
        support = np.unique(a[a == b]) if levels is None else np.asarray(levels)
        if (support.ndim != 1 or len(support) < 2 or support.dtype.kind not in "biuf"
            or not np.isfinite(support).all() or (support[1:] <= support[:-1]).any()):
            raise ValueError("numeric outcome intervals need increasing levels or at least two exact outcome values")
        left = np.searchsorted(support, a, side="left")
        right = np.searchsorted(support, b, side="right") - 1
        open_left = np.isposinf(b)
        open_right = np.isneginf(a)
        left[open_left] = np.searchsorted(support, a[open_left], side="right")
        right[open_right] = np.searchsorted(support, b[open_right], side="left") - 1
        if np.any(left > right):
            raise ValueError("every outcome interval must contain a supported level")
        if convention == "rms_8.2-1":
            left[open_left] = np.minimum(left[open_left] + 1, len(support) - 1)
            right[open_right] = np.maximum(right[open_right] - 1, 0)
        labels = tuple(support.tolist())
    else:
        endpoints = np.r_[lower, upper]
        if endpoints.dtype.kind not in "USO" or any(not isinstance(x, str) for x in endpoints):
            raise ValueError("outcome bounds must both be numeric or both be category labels")
        support = np.unique(endpoints) if levels is None else np.asarray(levels)
        if support.ndim != 1 or any(not isinstance(x, str) for x in support):
            raise ValueError("levels must be a sequence of category labels")
        labels = tuple(support.tolist())
        lookup = {label: i for i, label in enumerate(labels)}
        if len(lookup) != len(labels) or set(endpoints) - lookup.keys():
            raise ValueError("levels must be unique and include all bounds")
        left = np.array([lookup[item] for item in lower])
        right = np.array([lookup[item] for item in upper])
    if np.any(left > right):
        raise ValueError("every outcome interval must contain a supported level")
    return labels, left, right


@dataclass(frozen=True)
class OrdinalRegressionFit:
    levels: tuple
    family: OrdinalFamily
    intercepts: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64] | None
    slope_covariance: NDArray[np.float64]
    penalty_matrix: NDArray[np.float64]
    log_likelihood: float
    penalized_log_likelihood: float

    def _prediction_links(self, x, offset):
        if x is None:
            offsets = np.atleast_1d(_finite_array(offset, "offset"))
            predictor = _offset(offsets, len(offsets))
        else:
            design = np.atleast_2d(_finite_array(x, "x"))
            if design.ndim != 2 or design.shape[1] != len(self.coefficients):
                raise ValueError("x must have one column per fitted slope")
            with np.errstate(over="ignore", invalid="ignore"):
                predictor = design @ self.coefficients + _offset(offset, len(design))
            if np.isnan(predictor).any():
                raise ValueError("prediction design gives an undefined linear predictor")
        return _link(predictor[:, None] + self.intercepts, self.family)

    def predict_exceedance(self, x: ArrayLike | None = None, *, offset: ArrayLike = 0) -> NDArray[np.float64]:
        """Return P(Y >= level) for each level above the first."""
        return np.exp(self._prediction_links(x, offset)[0])

    def predict_proba(self, x: ArrayLike | None = None, *, offset: ArrayLike = 0) -> NDArray[np.float64]:
        """Return category probabilities in the fitted level order."""
        cdf, survival, _, _ = self._prediction_links(x, offset)
        interior = _log_interval(cdf[:, :-1], cdf[:, 1:], survival[:, :-1], survival[:, 1:])
        return np.exp(np.column_stack((survival[:, 0], interior, cdf[:, -1])))

    def predict_mean(self, x: ArrayLike | None = None, *, offset: ArrayLike = 0,
                     scores: ArrayLike | None = None) -> NDArray[np.float64]:
        """Average numeric outcome levels or supplied scores under fitted probabilities."""
        values = _finite_array(self.levels if scores is None else scores, "outcome scores")
        if values.shape != (len(self.levels),):
            raise ValueError("scores must have one value per fitted outcome level")
        return self.predict_proba(x, offset=offset) @ values


def _interval_terms(eta, alpha, lower, upper, has_lower, has_upper, family):
    c1, s1, f1, derivative1 = _link(alpha[lower] + eta, family)
    c2, s2, f2, derivative2 = _link(alpha[upper] + eta, family)
    log_p = np.where(has_lower, c1, np.where(has_upper, s2, 0.))
    middle = has_lower & has_upper
    log_p[..., middle] = _log_interval(c1[..., middle], c2[..., middle], s1[..., middle], s2[..., middle])
    with np.errstate(over="ignore", invalid="ignore"):
        r1 = np.exp(np.subtract(f1, log_p, out=np.full_like(f1, -np.inf), where=has_lower))
        r2 = -np.exp(np.subtract(f2, log_p, out=np.full_like(f2, -np.inf), where=has_upper))
    return log_p, r1, r2, derivative1, derivative2


class _OrdinalLikelihood:
    def __init__(self, x, lower, upper, offset, weights, count, family, penalty):
        self.x, self.offset, self.weights, self.family = x, offset, weights, family
        self.count, self.penalty = count, penalty
        self.has_lower = lower > 0
        self.has_upper = upper < count
        self.middle = self.has_lower & self.has_upper
        self.lower = np.maximum(lower - 1, 0)
        self.upper = np.minimum(upper, count - 1)

    def _terms(self, alpha, beta):
        eta = np.einsum("ij,j->i", self.x, beta) + self.offset
        return _interval_terms(eta, alpha, self.lower, self.upper, self.has_lower, self.has_upper, self.family)

    def _threshold_sum(self, left, right):
        return (np.bincount(self.lower, weights=left, minlength=self.count)
                + np.bincount(self.upper, weights=right, minlength=self.count))

    def loss(self, parameters):
        alpha, beta, gaps = self.unpack(parameters)
        if not np.isfinite(alpha).all() or np.any(np.diff(alpha) >= 0):
            return np.inf, np.zeros_like(parameters)
        log_p, r1, r2, _, _ = self._terms(alpha, beta)
        if not all(np.isfinite(x).all() for x in (log_p, r1, r2)):
            return np.inf, np.zeros_like(parameters)
        grad = self._threshold_sum(-self.weights * r1, -self.weights * r2)
        beta_penalty = self.penalty @ beta
        slope = -np.einsum("i,ij->j", self.weights * (r1 + r2), self.x) + beta_penalty
        gradients = np.r_[grad.sum(), -gaps * np.cumsum(grad[:0:-1])[::-1], slope]
        return float(-self.weights @ log_p + .5 * beta @ beta_penalty), gradients

    def unpack(self, parameters):
        with np.errstate(over="ignore"):
            gaps = np.exp(parameters[1:self.count])
            alpha = parameters[0] - np.r_[0., np.cumsum(gaps)]
        return alpha, parameters[self.count:], gaps

    def _information(self, alpha, beta):
        log_p, r1, r2, derivative1, derivative2 = self._terms(alpha, beta)
        a = self.weights * (r1**2 - r1 * derivative1)
        b = self.weights * (r2**2 - r2 * derivative2)
        cross = self.weights * r1 * r2
        diagonal = self._threshold_sum(a, b)
        distance = self.upper[self.middle] - self.lower[self.middle]
        lower, upper = self.lower[self.middle], self.upper[self.middle]
        coupling = cross[self.middle]
        if distance.max(initial=0) <= 1:
            band = np.vstack((diagonal, np.bincount(lower, coupling, minlength=self.count)))
            solve_thresholds = partial(cho_solve_banded, (cholesky_banded(band, lower=True), True))
        else:
            diagonal_index = np.arange(self.count)
            information = csc_matrix((np.r_[diagonal, coupling, coupling],
                                      (np.r_[diagonal_index, lower, upper], np.r_[diagonal_index, upper, lower])),
                                     shape=(self.count, self.count))
            factor = splu(information, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                          options={"SymmetricMode": True})
            if not np.array_equal(factor.perm_r, factor.perm_c) or (factor.U.diagonal() <= 0).any():
                raise np.linalg.LinAlgError("threshold information is not positive definite")
            solve_thresholds = factor.solve
        mixed = np.zeros((self.count, len(beta)))
        np.add.at(mixed, self.lower, (a + cross)[:, None] * self.x)
        np.add.at(mixed, self.upper, (b + cross)[:, None] * self.x)
        slopes = np.einsum("ni,n,nj->ij", self.x, a + b + 2 * cross, self.x) + self.penalty
        solved = solve_thresholds(mixed) if len(beta) else mixed
        schur = slopes - np.einsum("ki,kj->ij", mixed, solved)
        slope_cov = cho_solve(cho_factor(schur), np.eye(len(beta))) if len(beta) else schur
        return solve_thresholds, solved, slope_cov, log_p, r1, r2

    def refine(self, parameters, value, gradient):
        alpha, beta, _ = self.unpack(parameters)
        solve_thresholds, solved, slope_cov, _, r1, r2 = self._information(alpha, beta)
        cut_gradient = self._threshold_sum(-self.weights * r1, -self.weights * r2)
        slope_gradient = gradient[self.count:]
        slope_rhs = slope_gradient - np.einsum("ki,k->i", solved, cut_gradient)
        slope_step = np.einsum("ij,j->i", slope_cov, slope_rhs)
        cut_step = solve_thresholds(cut_gradient) - np.einsum("ki,i->k", solved, slope_step)
        updated_cuts = alpha - cut_step
        gaps = -np.diff(updated_cuts)
        if not np.isfinite(updated_cuts).all() or np.any(gaps <= 0):
            return alpha, beta, value
        candidate = np.r_[updated_cuts[0], np.log(gaps), beta - slope_step]
        update, updated_gradient = self.loss(candidate)
        # Near a flat optimum the loss can round up while the score improves.
        rounding = 8 * np.finfo(float).eps * max(1., abs(value))
        if update <= value + rounding and np.max(np.abs(updated_gradient)) < np.max(np.abs(gradient)):
            return updated_cuts, beta - slope_step, update
        return alpha, beta, value

    def covariance(self, alpha, beta, full):
        solve_thresholds, solved, slope_cov, log_p, _, _ = self._information(alpha, beta)
        if not full:
            return None, slope_cov, log_p
        negative_cross = -solved @ slope_cov
        cut_cov = solve_thresholds(np.eye(self.count)) - negative_cross @ solved.T
        return np.block([[cut_cov, negative_cross], [negative_cross.T, slope_cov]]), slope_cov, log_p


def _ordinal_response(y, upper, levels, convention):
    if convention not in ("open", "rms_8.2-1"):
        raise ValueError("censoring_convention must be 'open' or 'rms_8.2-1'")
    if isinstance(y, CensoredOrdinalEncoding):
        if levels is not None or upper is not None:
            raise ValueError("an encoded outcome already specifies its levels and observation bounds")
        labels = tuple(y.support_lower.tolist())
        lower_code, upper_code = y.lower_codes, y.upper_codes
        if convention == "rms_8.2-1":
            lower_code = np.minimum(lower_code + y.right_censored, len(labels) - 1)
            upper_code = np.maximum(upper_code - y.left_censored, 0)
        return labels, lower_code, upper_code, True
    y = np.asarray(y)
    if y.ndim != 1 or len(y) < 2:
        raise ValueError("y must contain at least two ordered observations")
    codes = _outcome_intervals(y, upper, levels, convention)
    return *codes, upper is not None


def fit_ordinal(
    x: ArrayLike | None,
    y: ArrayLike | CensoredOrdinalEncoding,
    *,
    family: OrdinalFamily = "logistic",
    levels: ArrayLike | None = None,
    upper: ArrayLike | None = None,
    censoring_convention: Literal["open", "rms_8.2-1"] = "open",
    offset: ArrayLike = 0,
    weights: ArrayLike | None = None,
    normwt: bool = False,
    penalty: ArrayLike = 0,
    penalty_matrix: ArrayLike | None = None,
    categorical_blocks: Sequence[Sequence[int]] = (),
    full_covariance: bool = True,
) -> OrdinalRegressionFit:
    """Fit a fixed-effect model for exceedance of ordered response thresholds.

    With upper supplied, y is the lower outcome bound. Finite intervals are
    closed. Infinite numeric endpoints give open one-sided censoring. Select
    'rms_8.2-1' to replay that version's further shift of one-sided thresholds.
    Numeric levels specify the supported values; their default
    is the set of exact outcomes. Pass an encoding from
    `ordinal_censoring.encode_censored_ordinal` for estimated support instead.
    Penalties apply only to slopes. Setting
    full_covariance=False avoids allocating a dense threshold covariance.
    """
    labels, lower_code, upper_code, intervals = _ordinal_response(y, upper, levels, censoring_convention)
    n = len(lower_code)
    if n < 2:
        raise ValueError("y must contain at least two ordered observations")
    count = len(labels) - 1
    if count < 1 or family not in _FAMILIES:
        raise ValueError("fit requires two or more levels and a supported ordinal family")
    if not all(isinstance(flag, (bool, np.bool_)) for flag in (normwt, full_covariance)):
        raise ValueError("normwt and full_covariance must be boolean")
    raw = np.empty((n, 0)) if x is None else _finite_array(x, "x")
    supplied = np.ones(n) if weights is None else _finite_array(weights, "weights")
    if raw.ndim != 2 or len(raw) != n or supplied.shape != (n,) or np.any(supplied < 0):
        raise ValueError("design and nonnegative weights must align with outcomes")
    if normwt and supplied.max() > 0:
        supplied /= supplied.max()
        supplied *= n / supplied.sum()
    offset = _offset(offset, n)
    keep = supplied > 0
    total = supplied.sum()
    if not intervals:
        totals = np.bincount(lower_code, weights=supplied, minlength=len(labels))
    else:
        shares = supplied / (upper_code - lower_code + 1)
        begin = np.bincount(lower_code, weights=shares, minlength=len(labels) + 1)
        end = np.bincount(upper_code + 1, weights=shares, minlength=len(labels) + 1)
        totals = np.cumsum((begin - end)[:-1])
    if not np.isfinite(total) or np.any(totals <= 0):
        raise ValueError("every outcome level must have positive compatible weight and the total must be finite")

    p = raw.shape[1]
    matrix = _slope_penalty(raw, raw.std(axis=0), penalty, penalty_matrix, categorical_blocks)
    x, weight = raw[keep], supplied[keep]
    center = x.mean(axis=0)
    spread = x.std(axis=0)
    scale = np.where(spread > 0, spread, 1)
    offset_center = (weight / total) @ offset[keep]
    scaled_penalty = matrix / np.outer(scale, scale)
    loss = _OrdinalLikelihood((x - center) / scale, lower_code[keep], upper_code[keep], offset[keep] - offset_center,
                              weight / total, count, family, scaled_penalty / total)
    exceedance = np.cumsum(totals[:0:-1])[::-1] / total
    if np.any((exceedance <= 0) | (exceedance >= 1)) or np.any(np.diff(exceedance) >= 0):
        raise ValueError("outcome weights cannot resolve distinct empirical thresholds")
    alpha = _inverse_link(exceedance, family)
    initial = np.r_[alpha[0], np.log(-np.diff(alpha)), np.zeros(p)]
    fit = minimize(loss.loss, initial, jac=True, method="L-BFGS-B",
                   options={"ftol": 5e-16, "gtol": 2e-9, "maxiter": 2000, "maxls": 40})
    if not np.isfinite(fit.fun) or not np.isfinite(fit.jac).all() or np.max(np.abs(fit.jac)) > 2e-6:
        raise ValueError("ordinal likelihood optimization did not converge")
    alpha, beta, _ = loss.unpack(fit.x)
    final_loss = fit.fun
    try:
        if np.max(np.abs(fit.jac)) > 1e-11:
            alpha, beta, final_loss = loss.refine(fit.x, fit.fun, fit.jac)
        covariance, slopes, log_p = loss.covariance(alpha, beta, full_covariance)
    except (np.linalg.LinAlgError, ValueError, RuntimeError) as error:
        raise ValueError("ordinal observed information is not positive definite") from error
    coefficients = beta / scale
    slope_cov = slopes / total / np.outer(scale, scale)
    intercepts = alpha - offset_center - center @ coefficients
    if covariance is not None:
        cross = covariance[:count, count:]
        center_scale = center / scale
        adjust = cross @ center_scale
        covariance[:count, :count] += center_scale @ slopes @ center_scale - adjust[:, None] - adjust
        cross[:] = (cross - center_scale @ slopes) / scale
        covariance[count:, :count] = cross.T
        covariance /= total
        covariance[count:, count:] = slope_cov
    return OrdinalRegressionFit(labels, family, intercepts, coefficients, covariance, slope_cov, matrix,
                                float(weight @ log_p), -float(total * final_loss))
