"""Joint imputation compatible with Gaussian and binomial substantive models."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import log_ndtr

from ._multivariate_random_effects import _prior_scale
from .multilevel_imputation import _inverse_wishart, _positive_integer
from .multilevel_mixed_jomo import _AugmentedResponses, _category_levels, _ConstrainedResidual
from .multilevel_nominal import _truncated_normal


@dataclass(frozen=True)
class SubstantiveModelOptions:
    """Sampler settings for substantive-model-compatible joint imputation."""

    burn_in: int = 1000
    thin: int = 1000
    covariate_prior_scale: ArrayLike | None = None
    residual_prior_scale: float | None = None


@dataclass(frozen=True)
class SubstantiveModelImputations:
    """Completed draws and substantive parameter draws in sampling order."""

    outcomes: NDArray[np.float64]
    covariates: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    residual_variance: NDArray[np.float64]


def _design_rows(design, covariates, width=None):
    readonly = covariates.view()
    readonly.flags.writeable = False
    values = np.asarray(design(readonly))
    if (values.ndim != 2 or len(values) != len(covariates) or not values.shape[1]
            or values.dtype.kind not in "buif" or not np.isfinite(values).all()
            or width is not None and width != values.shape[1]):
        raise ValueError("design must return a finite numeric row-wise matrix with a fixed positive column count")
    return values.astype(float)


def _initialize_substantive(outcomes, covariates, design, prior_scale, binomial):
    eligible = np.isfinite(outcomes) & np.isfinite(covariates).all(axis=1)
    if not eligible.any():
        raise ValueError("the substantive model needs complete cases for initialization")
    matrix = _design_rows(design, covariates[eligible])
    observed = outcomes[eligible]
    response = (2 * observed - 1) * np.sqrt(2 / np.pi) if binomial else observed
    coefficient, _, rank, _ = np.linalg.lstsq(matrix, response, rcond=None)
    if rank < matrix.shape[1] or len(observed) <= rank:
        raise ValueError("complete cases must identify the substantive model and its residual variance")
    if binomial:
        return coefficient, 1., None
    errors = observed - np.einsum("ni,i->n", matrix, coefficient)
    variance = float(np.sum(errors ** 2) / (len(errors) - rank))
    if prior_scale is None:
        prior_scale = variance
    if variance <= 0 or prior_scale <= 0:
        raise ValueError("the substantive model needs a positive initial residual variance and prior scale")
    return coefficient, variance, prior_scale


def impute_substantive_linear(
    outcomes: ArrayLike,
    covariates: ArrayLike,
    design: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    category_levels: Mapping[int, Sequence[float]] | None = None,
    options: SubstantiveModelOptions = SubstantiveModelOptions(),
    m: int = 5,
    seed: int | None = None,
) -> SubstantiveModelImputations:
    """Impute covariates and outcomes under a specified Gaussian regression.

    ``design`` maps complete covariate rows to a regression design with the
    same columns on every invocation. Include the intercept, transformations
    and interaction terms in its output. The covariate model is multivariate
    Gaussian with optional latent utilities for declared nominal columns.
    NaN denotes missing outcomes and covariates.
    """
    return impute_substantive_glm(outcomes, covariates, design, family="gaussian", category_levels=category_levels,
                                   options=options, m=m, seed=seed)


def impute_substantive_glm(
    outcomes: ArrayLike,
    covariates: ArrayLike,
    design: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    family: Literal["gaussian", "binomial"] = "binomial",
    category_levels: Mapping[int, Sequence[float]] | None = None,
    options: SubstantiveModelOptions = SubstantiveModelOptions(),
    m: int = 5,
    seed: int | None = None,
) -> SubstantiveModelImputations:
    """Impute under a Gaussian model or jomo's probit regression for 0/1 outcomes."""
    m = _positive_integer(m, "m")
    if not callable(design) or not isinstance(options, SubstantiveModelOptions):
        raise ValueError("design must be callable and options must be SubstantiveModelOptions")
    if family not in ("gaussian", "binomial"):
        raise ValueError("family must be gaussian or binomial")
    binomial = family == "binomial"
    if (not isinstance(options.burn_in, Integral) or isinstance(options.burn_in, (bool, np.bool_))
            or options.burn_in < 0):
        raise ValueError("burn_in must be a nonnegative integer")
    thin = _positive_integer(options.thin, "thin")
    variance_scale = options.residual_prior_scale
    if binomial and variance_scale is not None:
        raise ValueError("residual_prior_scale applies to Gaussian substantive models")
    if variance_scale is not None and (not isinstance(variance_scale, Real) or isinstance(variance_scale, (bool, np.bool_))
                                       or not np.isfinite(variance_scale) or variance_scale <= 0):
        raise ValueError("residual_prior_scale must be finite and positive")
    outcomes, covariates = np.asarray(outcomes), np.asarray(covariates)
    if (outcomes.ndim != 1 or not len(outcomes) or outcomes.dtype.kind not in "buif" or np.isinf(outcomes).any()):
        raise ValueError("outcomes must be a numeric vector with no infinities")
    if (covariates.ndim != 2 or len(covariates) != len(outcomes) or not covariates.shape[1]
            or covariates.dtype.kind not in "buif" or np.isinf(covariates).any()):
        raise ValueError("covariates must be a numeric matrix with one row per outcome and no infinities")
    if binomial and not np.array_equal(np.unique(outcomes[np.isfinite(outcomes)]), [0, 1]):
        raise ValueError("binomial outcomes must have both classes coded 0 and 1")
    levels = _category_levels({} if category_levels is None else category_levels, covariates.shape[1])
    return _sample_substantive(outcomes.astype(float), covariates.astype(float), design, levels, options, m, thin,
                               binomial, np.random.default_rng(seed))


def _sample_substantive(y, x, design, levels, options, m, thin, binomial, rng):
    n = len(y)
    coefficient, variance, variance_scale = _initialize_substantive(y, x, design, options.residual_prior_scale, binomial)
    responses = _AugmentedResponses(x, np.ones((n, 1)), levels, -np.inf, np.inf)
    size, values, categorical = responses.size, responses.values, responses.categorical
    if not categorical and n <= size:
        raise ValueError("continuous covariates need more rows than covariate columns")
    model = _ConstrainedResidual(size, [block.indices for block in categorical], n)
    covariance = model.initial
    scale = _prior_scale(options.covariate_prior_scale, size, "covariate_prior_scale")
    for j, known in enumerate(responses.expanded.T):
        values[~known, j] = values[known, j].mean()
    unknown = [(j, np.flatnonzero(~known)) for j, known in enumerate(responses.expanded.T) if not known.all()]
    design_matrix = _design_rows(design, responses.decode(values), len(coefficient))
    missing_y, missing_x = np.isnan(y), np.isnan(x)
    outcome = y.copy()
    outcome[missing_y] = np.einsum("ni,i->n", design_matrix[missing_y], coefficient)
    if binomial:
        outcome[missing_y] = outcome[missing_y] > 0
    output = SubstantiveModelImputations(np.empty((m, n)), np.empty((m, *x.shape)),
                                         np.empty((m, len(coefficient))), np.empty(m))
    identity = np.eye(size)
    for iteration in range(options.burn_in + m * thin):
        root = np.linalg.cholesky(covariance)
        location = values.mean(axis=0) + np.einsum("ij,j->i", root, rng.standard_normal(size)) / np.sqrt(n)
        precision = cho_solve((root, True), identity)
        for block in categorical:
            block.update(values, np.broadcast_to(location, values.shape), precision, rng)
        residual = values - location
        cross = np.einsum("ni,nj->ij", residual, residual)
        if categorical:
            model.draw(covariance, cross, rng)
        else:
            covariance = _inverse_wishart(scale + cross, n - 1, rng)
        precision = cho_solve((np.linalg.cholesky(covariance), True), identity)
        fitted = np.einsum("ni,i->n", design_matrix, coefficient)
        for j, rows in unknown:
            candidates = values[rows]
            delta = rng.normal(scale=np.sqrt(covariance[j, j] / 10), size=len(rows))
            joint_difference = -delta * (np.einsum("ni,i->n", candidates - location, precision[:, j])
                                         + .5 * delta * precision[j, j])
            candidates[:, j] += delta
            candidate_design = _design_rows(design, responses.decode(candidates), len(coefficient))
            candidate_fit = np.einsum("ni,i->n", candidate_design, coefficient)
            if binomial:
                signs = 2 * outcome[rows] - 1
                likelihood_difference = log_ndtr(signs * candidate_fit) - log_ndtr(signs * fitted[rows])
            else:
                likelihood_difference = ((candidate_fit - fitted[rows]) * (2 * outcome[rows] - fitted[rows] - candidate_fit)
                                         / (2 * variance))
            accept = -rng.exponential(size=len(rows)) < joint_difference + likelihood_difference
            selected = rows[accept]
            values[selected, j] = candidates[accept, j]
            design_matrix[selected] = candidate_design[accept]
            fitted[selected] = candidate_fit[accept]
        basis, factor = np.linalg.qr(design_matrix, mode="reduced")
        response = outcome
        if binomial:
            lower = np.where(outcome == 1, 0., -np.inf)
            upper = np.where(outcome == 0, 0., np.inf)
            response = _truncated_normal(fitted, 1., lower, upper, rng)
        score = np.einsum("ni,n->i", basis, response) + np.sqrt(variance) * rng.standard_normal(len(coefficient))
        coefficient = solve_triangular(factor, score)
        fitted = np.einsum("ni,i->n", design_matrix, coefficient)
        if not binomial:
            error = outcome - fitted
            variance = (np.sum(error ** 2) + variance_scale) / rng.chisquare(n + 1)
        prediction = fitted[missing_y] + rng.normal(scale=np.sqrt(variance), size=missing_y.sum())
        outcome[missing_y] = prediction > 0 if binomial else prediction
        step = iteration + 1 - options.burn_in
        if step > 0 and step % thin == 0:
            index = step // thin - 1
            output.outcomes[index] = outcome
            output.covariates[index] = np.where(missing_x, responses.decode(values), x)
            output.coefficients[index] = coefficient
            output.residual_variance[index] = variance
    return output
