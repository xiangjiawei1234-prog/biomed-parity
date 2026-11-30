"""Marginal cumulative-probability models with one latent effect per cluster."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad_vec
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from ._ordinal_mixed_likelihood import _ClusteredOrdinalLikelihood
from ._survival_inputs import _encode_labels
from .ordinal_censoring import CensoredOrdinalEncoding
from .rms_logistic import _finite_array
from .rms_ordinal import OrdinalFamily, _link, _log_interval, _offset, _ordinal_response, fit_ordinal


@dataclass(frozen=True)
class ClusteredOrdinalFit:
    """Marginal likelihood estimates and posterior latent modes for training clusters."""

    levels: tuple
    family: OrdinalFamily
    intercepts: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    random_scale: float
    second_random_scale: float | None
    covariance: NDArray[np.float64] | None
    clusters: tuple
    latent_modes: NDArray[np.float64]
    latent_conditional_sd: NDArray[np.float64]
    log_likelihood: float
    penalized_log_likelihood: float
    quadrature_order: int
    quadrature_converged: bool

    def predict_proba(
        self,
        x: ArrayLike | None = None,
        *,
        offset: ArrayLike = 0,
        mixture: ArrayLike | None = None,
        latent: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Predict marginal probabilities, or condition on given standard-normal latent values."""
        if x is None:
            supplied = (offset, mixture, latent)
            n = max(1 if value is None else np.size(value) for value in supplied)
            linear = np.zeros(n)
        else:
            design = np.atleast_2d(_finite_array(x, "x"))
            if design.ndim != 2 or design.shape[1] != len(self.coefficients):
                raise ValueError("x must have one column per fitted slope")
            n = len(design)
            linear = np.einsum("ij,j->i", design, self.coefficients)
        linear += _offset(offset, n)
        if self.second_random_scale is None:
            if mixture is not None:
                raise ValueError("mixture requires a fitted mixed loading")
            loading = self.random_scale
        else:
            if mixture is None:
                raise ValueError("prediction requires mixture values for the fitted mixed loading")
            mix = _offset(mixture, n)
            if np.any((mix < 0) | (mix > 1)):
                raise ValueError("mixture values must be between zero and one")
            loading = self.random_scale * (1 - mix) + self.second_random_scale * mix
        def conditional(z):
            eta = linear + z * loading
            cdf, survival, _, _ = _link(eta[:, None] + self.intercepts, self.family)
            middle = _log_interval(cdf[:, :-1], cdf[:, 1:], survival[:, :-1], survival[:, 1:])
            return np.exp(np.column_stack((survival[:, 0], middle, cdf[:, -1])))

        if latent is not None:
            return conditional(_offset(latent, n))
        if not np.any(loading) or not n:
            return conditional(0.)
        return quad_vec(lambda z: conditional(z) * np.exp(-z**2 / 2) / np.sqrt(2 * np.pi),
                        -10., 10., epsabs=1e-10, epsrel=1e-10)[0]

    def predict_exceedance(self, x=None, **options):
        """Return P(Y >= level) above the first level."""
        probability = self.predict_proba(x, **options)
        return np.cumsum(probability[:, :0:-1], axis=1)[:, ::-1]

    def predict_mean(self, x=None, *, scores=None, **options):
        """Average numeric outcome levels or supplied scores."""
        values = _finite_array(self.levels if scores is None else scores, "outcome scores")
        if values.shape != (len(self.levels),):
            raise ValueError("scores must have one value per fitted outcome level")
        return self.predict_proba(x, **options) @ values


def _quadrature_grid(orders):
    try:
        values = (orders,) if isinstance(orders, Integral) else tuple(orders)
    except TypeError:
        raise ValueError("quadrature_orders must be an integer or sequence") from None
    if not values or any(not isinstance(n, Integral) or isinstance(n, (bool, np.bool_)) or n < 1 for n in values):
        raise ValueError("quadrature_orders must be a positive integer or increasing sequence of positive integers")
    if any(right <= left for left, right in zip(values[:-1], values[1:], strict=True)):
        raise ValueError("quadrature orders must be strictly increasing")
    return values


def _covariance(model, parameters, spread, center):
    dim = len(parameters)
    k, p = model.n_thresholds, len(spread)
    curvature = np.empty((dim, dim))
    for j, value in enumerate(parameters):
        step = np.cbrt(np.finfo(float).eps) * max(1, abs(value))
        a, b = parameters.copy(), parameters.copy()
        a[j] -= step
        b[j] += step
        curvature[:, j] = (model.objective(b)[1] - model.objective(a)[1]) / (2 * step)
    hessian = model.weight.sum() * (curvature + curvature.T) / 2
    try:
        covariance = cho_solve(cho_factor(hessian), np.eye(dim))
    except (ValueError, np.linalg.LinAlgError) as error:
        raise ValueError("clustered ordinal observed information is not positive definite") from error
    transform = np.eye(dim)
    transform[:k, 0] = 1
    lower = np.tri(k, dtype=bool)
    transform[:k, 1:k] = lower[:, 1:] * -np.exp(parameters[1:k])
    transform[:k, k:k + p] = -center / spread
    transform[k:k + p, k:k + p] = np.diag(1 / spread)
    transform[k + p, k + p] = np.exp(parameters[k + p])
    return transform @ covariance @ transform.T


def fit_clustered_ordinal(
    x: ArrayLike | None,
    y: ArrayLike | CensoredOrdinalEncoding,
    cluster: ArrayLike,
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
    mixture: ArrayLike | None = None,
    quadrature_orders: int | Sequence[int] = (7, 11, 15, 21, 31, 45, 63),
    quadrature_tolerance: float = 1e-5,
    compute_covariance: bool = True,
) -> ClusteredOrdinalFit:
    """Fit marginal maximum likelihood using adaptive Gauss–Hermite quadrature.

    The optional mixture supplies rowwise values in [0, 1] and estimates a
    signed second loading on the same standard-normal cluster effect.
    Quadrature refits at successively larger orders until the total penalized
    log likelihood stabilizes. Use one order for a fixed-order fit.
    """
    grid = _quadrature_grid(quadrature_orders)
    if not isinstance(quadrature_tolerance, Real) or not np.isfinite(quadrature_tolerance) or quadrature_tolerance <= 0:
        raise ValueError("quadrature_tolerance must be finite and positive")
    if not isinstance(compute_covariance, (bool, np.bool_)):
        raise ValueError("compute_covariance must be Boolean")
    labels, lower, upper_code, _ = _ordinal_response(y, upper, levels, censoring_convention)
    n = len(lower)
    _, unfiltered = _encode_labels(cluster, None, n, "cluster")
    source = np.asarray(cluster, dtype=object)
    if mixture is not None:
        mixture = _offset(mixture, n)
        if np.any((mixture < 0) | (mixture > 1)):
            raise ValueError("mixture values must be between zero and one")
    baseline = fit_ordinal(
        x, y, family=family, levels=levels, upper=upper, censoring_convention=censoring_convention,
        offset=offset, weights=weights, normwt=normwt, penalty=penalty, penalty_matrix=penalty_matrix,
        categorical_blocks=categorical_blocks, full_covariance=compute_covariance,
    )
    prior = np.ones(n) if weights is None else _finite_array(weights, "weights")
    keep = prior > 0
    if normwt:
        prior /= prior.max()
        prior *= n / prior.sum()
    subset = np.flatnonzero(keep)
    subset = subset[np.argsort(unfiltered[subset], kind="stable")]
    groups, codes = _encode_labels(source[subset], None, len(subset), "cluster")
    if not 2 <= len(groups) < len(subset):
        raise ValueError("clustered ordinal fitting requires at least two clusters and repeated observations")
    raw = np.empty((len(subset), 0)) if x is None else _finite_array(x, "x")[subset]
    ordered_weights = prior[subset]
    total = ordered_weights.sum()
    ordered_offset = _offset(offset, n)[subset]
    offset_center = (ordered_weights / total) @ ordered_offset
    center, spread = raw.mean(axis=0), raw.std(axis=0)
    spread = np.where(spread > 0, spread, 1)
    design = (raw - center) / spread
    lower, upper_code = lower[subset], upper_code[subset]
    starts = np.r_[0, np.flatnonzero(np.diff(codes)) + 1]
    k, p = len(labels) - 1, design.shape[1]
    alpha = baseline.intercepts + center @ baseline.coefficients + offset_center
    initial = np.r_[alpha[0], np.log(-np.diff(alpha)), baseline.coefficients * spread]
    mixed = mixture is not None
    if mixed:
        mixture = mixture[subset]
        if np.ptp(mixture) == 0:
            raise ValueError("a mixed loading requires more than one observed mixture value")
    starts_at = [np.r_[initial, np.log(s), s * np.array([sign]) if mixed else []]
                 for s in (.45, 1.5) for sign in ((1, -1) if mixed else (1,))]
    bounds = [(None, None)] * (k + p) + [(-14., 8.)] + ([(None, None)] if mixed else [])
    scaled_penalty = baseline.penalty_matrix / np.outer(spread, spread)
    previous = None
    state = None
    converged = len(grid) == 1
    for order in grid:
        model = _ClusteredOrdinalLikelihood(
            design, ordered_offset - offset_center, ordered_weights, np.maximum(0, lower - 1),
            np.minimum(upper_code, k - 1), lower > 0, upper_code < k, codes, starts, k, family,
            scaled_penalty, mixture, order,
        )
        candidates = []
        for start in starts_at:
            result = minimize(model.objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                              options={"ftol": 2e-14, "gtol": 1e-9, "maxiter": 600})
            if result.success and np.isfinite(result.fun) and np.isfinite(result.jac).all():
                candidates.append(result)
        if not candidates:
            continue
        best = min(candidates, key=lambda result: result.fun)
        state = best, model
        if previous is not None and abs(best.fun - previous) * total <= quadrature_tolerance:
            converged = True
            break
        previous = best.fun
        starts_at = [best.x]
    if state is None:
        raise ValueError("clustered ordinal likelihood optimization did not converge")
    best, model = state
    if not mixed and -best.fun * total <= baseline.penalized_log_likelihood + 1e-8:
        covariance = None
        if baseline.covariance is not None:
            covariance = np.full((k + p + 1, k + p + 1), np.nan)
            covariance[:-1, :-1] = baseline.covariance
        return ClusteredOrdinalFit(
            labels, family, baseline.intercepts, baseline.coefficients, 0., None, covariance, groups,
            np.zeros(len(groups)), np.ones(len(groups)), baseline.log_likelihood, baseline.penalized_log_likelihood,
            model.order, converged,
        )
    a, b, _, loading, _ = model.unpack(best.x)
    predictor = np.einsum("ij,j->i", design, b) + model.offset
    mode, precision, *_ = model.mode(a, predictor, loading)
    coefficients = b / spread
    intercepts = a - offset_center - center @ coefficients
    sigma = float(np.exp(best.x[k + p]))
    sigma2 = float(best.x[-1]) if mixed else None
    covariance = _covariance(model, best.x, spread, center) if compute_covariance else None
    penalized = -float(best.fun * total)
    likelihood = penalized + .5 * float(b @ scaled_penalty @ b)
    return ClusteredOrdinalFit(
        labels, family, intercepts, coefficients, sigma, sigma2, covariance, groups, mode, 1 / np.sqrt(precision),
        likelihood, penalized, model.order, converged,
    )
