"""Gaussian mixed-effects Cox regression with cluster covariance kernels."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import chdtrc, ndtr, ndtri

from ._covariance_kernels import _kernel_components
from ._cox import _RiskSets
from ._coxme_laplace import CoxLaplaceRefinement, _check_refinement, _refine_laplace
from ._coxme_profile import CoxKernelProfile, _optimize_scales, _profile_intervals
from ._coxme_survival import (
    CoxCovarianceBaseline, CoxCovariancePrediction, _fit_baseline, _predict_marginal_survival, _predict_survival,
)
from ._survival_inputs import _encode_labels, _event_vector, _numeric_vector


@dataclass(frozen=True)
class CoxFixedContrast:
    log_hazard_ratio: NDArray[np.float64]
    hazard_ratio: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    z: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]


@dataclass(frozen=True)
class CoxLikelihoodTest:
    statistic: float
    df: float
    pvalue: float
    aic_gain: float
    bic_gain: float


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
    refinement: CoxLaplaceRefinement | None = None
    baseline: tuple[CoxCovarianceBaseline, ...] = ()
    joint_covariance: NDArray[np.float64] | None = None
    integrated_df: int | None = None
    effective_df: float | None = None
    event_count: int | None = None
    kernel_profile: CoxKernelProfile | None = None
    slope_covariance: NDArray[np.float64] | None = None

    def contrast(self, contrasts: ArrayLike | None = None, *, confidence_level: float = .95) -> CoxFixedContrast:
        """Fixed log hazard contrasts and pointwise hazard ratio intervals."""
        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be between zero and one")
        width = len(self.coefficients)
        matrix = np.eye(width) if contrasts is None else np.atleast_2d(np.asarray(contrasts, dtype=float))
        if (matrix.ndim != 2 or matrix.shape[1] != width or not np.isfinite(matrix).all()
                or np.any(~matrix.any(axis=1))):
            raise ValueError("each contrast must be finite, nonzero and match the fixed effects")
        log_ratio = np.einsum("ni,i->n", matrix, self.coefficients)
        se = np.sqrt(np.einsum("ni,ij,nj->n", matrix, self.covariance, matrix))
        z = log_ratio / se
        radius = -ndtri((1 - confidence_level) / 2) * se
        with np.errstate(over="ignore", under="ignore"):
            return CoxFixedContrast(log_ratio, np.exp(log_ratio), se, z, 2 * ndtr(-np.abs(z)),
                                    np.exp(log_ratio - radius), np.exp(log_ratio + radius))

    def likelihood_test(self, kind: Literal["integrated", "penalized"] = "integrated") -> CoxLikelihoodTest:
        """Compare with the null model using coxme summary conventions."""
        if kind == "integrated":
            likelihood, df = self.integrated_log_likelihood, self.integrated_df
        elif kind == "penalized":
            likelihood, df = self.partial_log_likelihood, self.effective_df
        else:
            raise ValueError("kind must be integrated or penalized")
        if df is None or not self.event_count:
            raise ValueError("the fit lacks degrees of freedom or event count")
        statistic = 2 * (likelihood - self.null_log_likelihood)
        probability = float(chdtrc(df, max(statistic, 0.))) if df > 0 else float(statistic <= 0)
        return CoxLikelihoodTest(statistic, df, probability, statistic - 2 * df,
                                 statistic - np.log(self.event_count) * df)

    @property
    def risk_linear_predictor(self) -> NDArray[np.float64]:
        """Log-risk predictor including the supplied offsets."""
        return self.linear_predictor if self.offset is None else self.linear_predictor + self.offset

    @property
    def random_effect_ids(self) -> tuple:
        """Labels in the random design and kernel order."""
        return self.cluster_ids

    def predict_survival(
        self,
        times: ArrayLike,
        covariates: ArrayLike,
        *,
        cluster: ArrayLike | None = None,
        random_design: ArrayLike | None = None,
        strata: ArrayLike | None = None,
        offset: ArrayLike = 0.,
        entry: ArrayLike | None = None,
        confidence_level: float | None = None,
    ) -> CoxCovariancePrediction:
        """Predict conditional on the requested fitted random effects.

        Specify one cluster label or random design row per profile. The default
        random contribution is zero. Entry conditions survival on reaching the
        supplied follow-up time. Set confidence_level for model-based pointwise
        log-minus-log intervals with the fitted kernel scales held fixed.
        Outputs have profiles on rows and times on columns.
        """
        return _predict_survival(self, times, covariates, cluster, random_design, strata, offset, entry, confidence_level)

    def predict_marginal_survival(
        self,
        times: ArrayLike,
        covariates: ArrayLike,
        *,
        random_variance: ArrayLike | None = None,
        cluster: ArrayLike | None = None,
        random_design: ArrayLike | None = None,
        strata: ArrayLike | None = None,
        offset: ArrayLike = 0.,
        entry: ArrayLike | None = None,
        quadrature_order: int = 192,
        confidence_level: float | None = None,
    ) -> CoxCovariancePrediction:
        """Integrate the prior Gaussian random contribution for each profile.

        A cluster label or random design row determines a marginal variance
        from the fitted covariance; a new random contribution can instead
        specify its variance directly. Entry uses the ratio of marginal
        survival at each time to marginal survival at entry. Pointwise
        intervals keep the supplied or fitted random variance fixed.
        """
        return _predict_marginal_survival(
            self, times, covariates, random_variance, cluster, random_design, strata, offset, entry, quadrature_order,
            confidence_level,
        )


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
    profile_level: float | None = None,
    refine_samples: int = 0,
    refine_method: Literal["direct", "control"] = "control",
    refine_df: float = 4.,
    random_state: int | np.random.Generator | None = None,
) -> CoxCovarianceFit:
    """Fit a Cox model with correlated Gaussian cluster intercepts.

    Supply one or more covariance kernels in sorted cluster order, or
    supply their cluster order explicitly. A scale of ``None`` is estimated
    by the integrated partial likelihood with a Laplace approximation.
    ``start`` supplies the open entry times of counting-process records.
    Fixed covariates exclude the intercept. Case weights must be positive.
    ``offset`` contains fixed contributions to the log risks.
    ``profile_level`` requests profile likelihood intervals for estimated kernel scales.
    ``refine_samples`` optionally estimates Laplace error after fitting.
    """
    time = _numeric_vector(time, "time")
    labels, group = _encode_labels(cluster, cluster_order, len(time), "cluster")
    count = len(labels)
    if count < 2:
        raise ValueError("a covariance-kernel Cox model needs at least two observed clusters")
    return _fit_covariance_design(time, event, covariates, np.eye(count)[group], labels, covariance_kernels,
                                  kernel_scales, start, strata, weights, offset, ties,
                                  refine_samples, refine_method, refine_df, random_state, profile_level)


def coxme_covariance_design(
    time: ArrayLike,
    event: ArrayLike,
    covariates: ArrayLike,
    random_design: ArrayLike,
    covariance_kernels: ArrayLike,
    *,
    random_effect_ids: Sequence | None = None,
    kernel_scales: Sequence[float | None] | None = None,
    start: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    offset: ArrayLike | None = None,
    ties: Literal["breslow", "efron"] = "efron",
    profile_level: float | None = None,
    refine_samples: int = 0,
    refine_method: Literal["direct", "control"] = "control",
    refine_df: float = 4.,
    random_state: int | np.random.Generator | None = None,
) -> CoxCovarianceFit:
    """Fit a Cox model with an explicit design for correlated Gaussian effects.

    Rows of ``random_design`` correspond to survival records. Its columns
    correspond to the rows and columns of each covariance kernel and can
    encode random slopes and crossed effects. ``random_effect_ids`` labels
    the columns in their supplied order. Fixed covariates omit the intercept.
    ``profile_level`` requests profile likelihood intervals for estimated kernel scales.
    """
    time = _numeric_vector(time, "time")
    random_design = np.asarray(random_design)
    if (random_design.ndim != 2 or len(random_design) != len(time) or not random_design.shape[1]
            or random_design.dtype.kind not in "buif" or not np.isfinite(random_design).all()):
        raise ValueError("random_design must be a finite numeric matrix with one row per time and at least one column")
    count = random_design.shape[1]
    labels = tuple(range(count)) if random_effect_ids is None else tuple(random_effect_ids)
    labels, _ = _encode_labels(labels, labels, count, "random_effect_ids")
    return _fit_covariance_design(time, event, covariates, random_design, labels, covariance_kernels,
                                  kernel_scales, start, strata, weights, offset, ties,
                                  refine_samples, refine_method, refine_df, random_state, profile_level)


def coxme_random_slopes(time, event, covariates, cluster, slopes, *, start=None, strata=None,
                        weights=None, offset=None, ties="efron", cluster_order=None):
    """Estimate a common unstructured intercept/slope covariance across independent clusters.

    Pass slopes without the random intercept. The random effects are arranged by
    coefficient, then by cluster. The fitted covariance is in slope_covariance.
    """
    t = _numeric_vector(time, "time")
    z = np.asarray(slopes, float)
    if z.ndim == 1:
        z = z[:, None]
    if z.ndim != 2 or len(z) != len(t) or not z.shape[1] or not np.isfinite(z).all():
        raise ValueError("slopes must contain finite values aligned with time")
    basis = np.column_stack((np.ones(len(t)), z))
    q = basis.shape[1]
    levels, groups = _encode_labels(cluster, cluster_order, len(t), "cluster")
    if len(levels) <= q or np.linalg.matrix_rank(basis) != q:
        raise ValueError("need independent slopes and more clusters than random coefficients")
    # Optimize the covariance on centered unit-variance slope coordinates.
    # Return to the original basis before evaluating the risk set, so the
    # baseline moments and conditional predictions share the caller's units.
    spread = z.std(axis=0)
    transform = np.diag(np.r_[1., 1/spread])
    transform[0, 1:] = -z.mean(axis=0)/spread
    indicators = np.eye(len(levels))[groups]
    random = np.column_stack([indicators*v[:, None] for v in basis.T])
    labels = tuple(f"{j}:{level}" for j in range(q) for level in levels)
    return _fit_covariance_design(t, event, covariates, random, labels, np.eye(len(labels)), [1.],
                                  start, strata, weights, offset, ties, 0, "control", 4., None, None,
                                  slope_transform=transform)


def _unstructured(parameters, transform):
    q = len(transform)
    lower = np.zeros((q, q))
    lower[np.tril_indices(q)] = parameters
    np.fill_diagonal(lower, np.exp(lower.diagonal()))
    root = np.einsum("ij,jk->ik", transform, lower)
    return np.einsum("ik,jk->ij", root, root)


def _fit_covariance_design(time, event, covariates, random_design, labels, covariance_kernels,
                           kernel_scales, start, strata, weights, offset, ties,
                           refine_samples, refine_method, refine_df, random_state, profile_level, slope_transform=None):
    _check_refinement(refine_samples, refine_method, refine_df)
    if ties not in ("breslow", "efron"):
        raise ValueError("ties must be breslow or efron")
    event = _event_vector(event)
    n = len(time)
    if event.shape != time.shape or not event.any():
        raise ValueError("event must match time and contain at least one event")
    if start is not None:
        start = _numeric_vector(start, "start")
        if start.shape != time.shape or np.any(start >= time):
            raise ValueError("start must supply one entry time before each stop")
    count = len(labels)
    x = np.asarray(covariates)
    if x.ndim != 2 or len(x) != n or x.dtype.kind not in "buif" or not np.isfinite(x).all():
        raise ValueError("covariates must be a finite numeric design with one row per time")
    dimension = x.shape[1]
    if np.linalg.matrix_rank(np.column_stack((x, np.ones(n)))) != dimension + 1:
        raise ValueError("fixed covariates must have full rank and omit the intercept")
    kernels, scales, estimate = _kernel_components(covariance_kernels, count, kernel_scales)
    if profile_level is not None:
        if not 0 < profile_level < 1:
            raise ValueError("profile_level must be between zero and one")
        if not estimate.any():
            raise ValueError("profile_level requires at least one estimated kernel scale")
    combined = np.einsum("g,gij->ij", scales, kernels)
    try:
        cho_factor(combined, lower=True)
    except np.linalg.LinAlgError as error:
        raise ValueError("the combined covariance of the active kernels must be positive definite") from error
    design = np.column_stack((x, random_design))
    strata_labels, codes = ((None,), np.zeros(n, dtype=int)) if strata is None else _encode_labels(strata, None, n, "strata")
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
        if slope_transform is None:
            current_scales[estimate] = np.exp(log_scales) / average_variance
            covariance = np.einsum("g,gij->ij", current_scales, kernels)
        else:
            block = _unstructured(log_scales, slope_transform)
            covariance = np.kron(block, np.eye(count//len(slope_transform)))
        root, _ = cho_factor(covariance, lower=True)
        prior = cho_solve((root, True), identity)
        beta, penalized, partial, information = _mode(sets, prior, initial, dimension, ties)
        initial[:] = beta
        random_information = information[dimension:, dimension:]
        random_root, _ = cho_factor(random_information, lower=True)
        integrated = penalized - np.log(root.diagonal()).sum() - np.log(random_root.diagonal()).sum()
        if return_fit:
            joint_inverse = cho_solve(cho_factor(information, lower=True), np.eye(len(beta)))
            effective_df = len(beta) - np.einsum("ij,ji->", prior, joint_inverse[dimension:, dimension:])
            linear = np.einsum("ni,i->n", design, beta)
            baseline = _fit_baseline(time, linear if offset is None else linear + offset, sets, strata_labels, ties)
            refinement = None
            if refine_samples:
                refinement = _refine_laplace(
                    sets, beta, dimension, root, random_root, integrated, ties,
                    refine_samples, refine_method, refine_df, random_state,
                )
            return CoxCovarianceFit(beta[:dimension], joint_inverse[:dimension, :dimension], labels, beta[dimension:],
                                    current_scales, covariance, linear, integrated, partial, penalized, null, offset,
                                    refinement, baseline, joint_inverse, dimension + int(estimate.sum()),
                                    float(effective_df), int(event.sum()))
        return -integrated

    if slope_transform is not None:
        diagonal = np.equal(*np.tril_indices(len(slope_transform)))
        solution = minimize(profile, np.zeros(len(diagonal)), method="L-BFGS-B", jac="3-point",
                            bounds=[(-6, 4) if diag else (None, None) for diag in diagonal],
                            options={"ftol": 1e-13, "gtol": 1e-6, "maxiter": 120})
        if not solution.success:
            raise ArithmeticError("random slope covariance failed to converge")
        if np.any((solution.x[diagonal] <= -6) | (solution.x[diagonal] >= 4)):
            raise ArithmeticError("random slope covariance reached a Cholesky parameter boundary")
        fit = profile(solution.x, return_fit=True)
        return replace(fit, slope_covariance=_unstructured(solution.x, slope_transform),
                       integrated_df=dimension+len(solution.x), kernel_scales=np.empty(0))
    parameters = _optimize_scales(profile, np.zeros(estimate.sum()))
    fit = profile(parameters, return_fit=True)
    if profile_level is None:
        return fit
    intervals = _profile_intervals(profile, parameters, fit.integrated_log_likelihood,
                                   average_variance, estimate, profile_level)
    return replace(fit, kernel_profile=intervals)
