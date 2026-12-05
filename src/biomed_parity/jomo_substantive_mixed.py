"""Substantive-model-compatible imputation for Gaussian and probit mixed models."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import log_ndtr

from ._jomo_heterogeneous import _ClusterResidual
from ._jomo_ordinal_mixed import _complete_case_ordinal
from ._jomo_smc_cluster_covariates import _ClusterCovariates
from ._multilevel_logistic import _LaplaceMixedLogistic
from ._multivariate_random_effects import _group_cross, _MultivariateRandomEffects, _prior_scale
from .jomo_substantive import SubstantiveModelOptions, _design_rows, _ordinal_log_probability, _ordinal_threshold_draw
from .multilevel_imputation import _inverse_wishart, _positive_integer, _precision_normal
from .multilevel_mixed_jomo import TwoLevelMixedJomoOptions, _AugmentedResponses, _category_levels, _ConstrainedResidual
from .multilevel_nominal import _truncated_normal


@dataclass(frozen=True)
class SubstantiveMixedOptions(SubstantiveModelOptions):
    """Chain controls and prior scales for the separate random effects models."""

    covariate_random_prior_scale: ArrayLike | None = None
    substantive_random_prior_scale: ArrayLike | None = None
    covariate_residual_covariance: Literal["common", "random", "fixed"] = "common"
    covariate_residual_df_start: float | None = None
    covariate_residual_df_prior: float | None = None
    restart_covariate_residual_df: bool = False
    cluster_coefficient_update: Literal["marginal", "conditional"] = "marginal"
    record_covariate_parameters: bool = False
    covariate_residual_scale_update: Literal["updated_df", "previous_df"] = "updated_df"


@dataclass(frozen=True)
class SubstantiveCovariateTrace:
    """Covariate model draws on the continuous and latent utility scale."""

    row_coefficients: NDArray[np.float64]
    cluster_coefficients: NDArray[np.float64] | None
    random_effects: NDArray[np.float64]
    random_covariance: NDArray[np.float64]
    latent_rows: NDArray[np.float64]
    latent_clusters: NDArray[np.float64] | None


@dataclass(frozen=True)
class SubstantiveMixedImputations:
    """Completed draws and substantive mixed model draws."""

    outcomes: NDArray[np.float64]
    covariates: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    residual_variance: NDArray[np.float64]
    random_covariance: NDArray[np.float64]
    random_effects: NDArray[np.float64]
    cluster_ids: NDArray
    thresholds: NDArray[np.float64] | None = None
    covariate_residual_covariance: NDArray[np.float64] | None = None
    covariate_residual_degrees: NDArray[np.float64] | None = None
    cluster_covariates: NDArray[np.float64] | None = None
    covariate_trace: SubstantiveCovariateTrace | None = None


def _complete_case_reml(y, fixed, random, groups):
    """Profile a common residual scale from a grouped Gaussian REML fit."""
    width = random.shape[1]
    df = len(y) - fixed.shape[1]
    if df <= 0 or np.linalg.matrix_rank(fixed) != fixed.shape[1]:
        raise ValueError("complete cases must identify the substantive mixed regression")
    _, group = np.unique(groups, return_inverse=True)
    group_count = int(group.max()) + 1
    design = np.column_stack((fixed, y))
    cross = np.einsum("ni,nj->ij", design, design)
    random_cross = _group_cross(random, group, group_count)
    random_design_cross = np.zeros((group_count, width, design.shape[1]))
    np.add.at(random_design_cross, group, random[:, :, None] * design[:, None, :])
    triangle = np.tril_indices(width)
    diagonal = triangle[0] == triangle[1]
    identity = np.eye(width)

    def profile(parameters, *, return_fit=False):
        scale = np.zeros_like(identity)
        scale[triangle] = parameters
        inner = identity + scale.T @ random_cross @ scale
        kernel = scale @ np.linalg.solve(inner, np.broadcast_to(scale.T, inner.shape))
        adjust = kernel @ random_design_cross
        weighted = cross - np.einsum("gij,gik->jk", random_design_cross, adjust)
        information, score = weighted[:-1, :-1], weighted[:-1, -1]
        coef = np.linalg.solve(information, score)
        variance = (weighted[-1, -1] - score @ coef) / df
        if variance <= 0:
            raise ValueError("the complete-case fit needs a positive residual variance")
        if return_fit:
            return coef, variance, variance * (scale @ scale.T)
        loss = .5 * (df * np.log(variance) + np.linalg.slogdet(inner)[1].sum() + np.linalg.slogdet(information)[1])
        rz = random_design_cross - random_cross @ adjust
        fixed_cross = rz[:, :, :-1]
        fixed_adjust = np.linalg.solve(information, fixed_cross.transpose(0, 2, 1)).transpose(0, 2, 1)
        group_score = rz[:, :, -1] - np.einsum("gip,p->gi", fixed_cross, coef)
        residual_cross = random_cross - (random_cross @ kernel @ random_cross)
        trace_term = residual_cross.sum(axis=0) - np.einsum("gip,gjp->ij", fixed_adjust, fixed_cross)
        gradient = (trace_term - group_score.T @ group_score / variance) @ scale
        return loss, gradient[triangle]

    initial = diagonal.astype(float)
    result = minimize(profile, initial, jac=True, method="L-BFGS-B",
                      bounds=[(0., None) if is_diagonal else (None, None) for is_diagonal in diagonal],
                      options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 250, "maxls": 60})
    active = diagonal & (result.x <= np.finfo(float).eps) & (result.jac > 0)
    gradient = np.where(active, 0., result.jac)
    if not result.success and np.max(np.abs(gradient)) > 1e-5:
        raise ArithmeticError(f"complete-case mixed REML failed: {result.message}")
    return profile(result.x, return_fit=True)


def _complete_case_logit(y, fixed, random, groups):
    """Fit the Laplace logit model used for jomo.glmer's prior scale."""
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("complete cases must contain both levels of the substantive binomial outcome")
    coefficient, _, rank, _ = np.linalg.lstsq(fixed, (2 * y - 1) * np.sqrt(2 / np.pi), rcond=None)
    if rank < fixed.shape[1] or len(y) <= rank:
        raise ValueError("complete cases must identify the substantive mixed regression")
    _, group = np.unique(groups, return_inverse=True)
    order = np.argsort(group, kind="stable")
    ordered = group[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1]
    model = _LaplaceMixedLogistic(fixed[order], random[order], y[order], ordered, starts)
    width = len(coefficient)
    triangle = np.tril_indices(random.shape[1])
    diagonal = triangle[0] == triangle[1]
    bounds = [(None, None)] * width + [(0., None) if entry else (None, None) for entry in diagonal]
    best = None
    for scale in (.5, 1.5):
        try:
            result = minimize(model.objective, np.r_[coefficient, scale * diagonal], jac=True,
                              method="L-BFGS-B", bounds=bounds,
                              options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 600})
        except ArithmeticError:
            continue
        if result.success and (best is None or result.fun < best.fun):
            best = result
    if best is None or np.max(abs(best.x[:width])) > 40:
        raise ValueError("the complete-case logit mixed model needs a stable finite fit")
    factor = np.zeros((random.shape[1], random.shape[1]))
    factor[triangle] = best.x[width:]
    return best.x[:width], factor @ factor.T


def _mixed_inputs(y, x, cluster, options, m):
    m = _positive_integer(m, "m")
    if not isinstance(options, SubstantiveMixedOptions):
        raise ValueError("options must be SubstantiveMixedOptions")
    if (not isinstance(options.burn_in, Integral) or isinstance(options.burn_in, (bool, np.bool_))
            or options.burn_in < 0):
        raise ValueError("burn_in must be a nonnegative integer")
    thin = _positive_integer(options.thin, "thin")
    prior = options.residual_prior_scale
    if prior is not None and (not isinstance(prior, Real) or isinstance(prior, (bool, np.bool_))
                              or not np.isfinite(prior) or prior <= 0):
        raise ValueError("residual_prior_scale must be finite and positive")
    y, x, cluster = np.asarray(y), np.asarray(x), np.asarray(cluster)
    if y.ndim != 1 or not len(y) or y.dtype.kind not in "buif" or np.isinf(y).any():
        raise ValueError("outcomes must be a numeric vector with no infinities")
    if (x.ndim != 2 or len(x) != len(y) or not x.shape[1] or x.dtype.kind not in "buif" or np.isinf(x).any()):
        raise ValueError("covariates must be a numeric matrix with one row per outcome and no infinities")
    if (cluster.shape != y.shape or cluster.dtype.kind not in "buifUS"
            or cluster.dtype.kind in "buif" and not np.isfinite(cluster).all()):
        raise ValueError("cluster must contain complete numeric or string IDs, one per outcome")
    ids, group = np.unique(cluster, return_inverse=True)
    if len(ids) < 2:
        raise ValueError("a substantive mixed model needs at least two clusters")
    return y.astype(float), x.astype(float), ids, group, m, thin


def impute_substantive_mixed(
    outcomes: ArrayLike,
    covariates: ArrayLike,
    cluster: ArrayLike,
    design: Callable[[NDArray[np.float64]], ArrayLike],
    random_design: Callable[[NDArray[np.float64]], ArrayLike],
    *,
    family: Literal["gaussian", "binomial", "ordinal"] = "gaussian",
    outcome_levels: Sequence[float] | None = None,
    category_levels: Mapping[int, Sequence[float]] | None = None,
    cluster_covariates: ArrayLike | None = None,
    cluster_category_levels: Mapping[int, Sequence[float]] | None = None,
    options: SubstantiveMixedOptions = SubstantiveMixedOptions(),
    m: int = 5,
    seed: int | None = None,
) -> SubstantiveMixedImputations:
    """Impute under a Gaussian, binomial or ordinal probit mixed model.

    ``design`` and ``random_design`` return the substantive model's fixed
    and random designs for complete candidate rows, including any intercepts.
    The covariate model includes random intercepts and common or hierarchical
    cluster-specific residual covariance. For binomial outcomes use codes 0 and 1. For
    ordinal outcomes declare ordered numeric ``outcome_levels`` and omit
    the fixed intercept. NaN marks missing outcomes or covariates.

    Optional ``cluster_covariates`` supplies one row per sorted cluster ID.
    The analysis designs receive those columns appended to the row covariates.
    """
    if not callable(design) or not callable(random_design):
        raise ValueError("design and random_design must be callable")
    y, x, ids, group, m, thin = _mixed_inputs(outcomes, covariates, cluster, options, m)
    if options.covariate_residual_covariance not in ("common", "random", "fixed"):
        raise ValueError("covariate_residual_covariance must be common, random or fixed")
    if options.cluster_coefficient_update not in ("marginal", "conditional"):
        raise ValueError("cluster_coefficient_update must be marginal or conditional")
    if not isinstance(options.restart_covariate_residual_df, (bool, np.bool_)):
        raise ValueError("restart_covariate_residual_df must be Boolean")
    if options.covariate_residual_scale_update not in ("updated_df", "previous_df"):
        raise ValueError("covariate_residual_scale_update must be updated_df or previous_df")
    if not isinstance(options.record_covariate_parameters, (bool, np.bool_)):
        raise ValueError("record_covariate_parameters must be Boolean")
    if options.covariate_residual_covariance == "common" and (
            options.covariate_residual_df_start is not None or options.covariate_residual_df_prior is not None
            or options.restart_covariate_residual_df or options.covariate_residual_scale_update != "updated_df"):
        raise ValueError("covariate residual degrees of freedom and scale update require cluster-specific covariance")
    if family not in ("gaussian", "binomial", "ordinal"):
        raise ValueError("family must be gaussian, binomial or ordinal")
    binomial = family == "binomial"
    if binomial and not np.array_equal(np.unique(y[np.isfinite(y)]), [0, 1]):
        raise ValueError("binomial outcomes must have both classes coded 0 and 1")
    if family != "gaussian" and options.residual_prior_scale is not None:
        raise ValueError("residual_prior_scale applies to Gaussian substantive models")
    ordinal_levels = None
    if family == "ordinal":
        if outcome_levels is None:
            raise ValueError("ordinal outcomes require ordered outcome_levels")
        ordinal_levels = _category_levels({0: outcome_levels}, 1)[0]
        if len(ordinal_levels) < 3:
            raise ValueError("an ordinal model requires at least three outcome levels")
        known = np.isfinite(y)
        if not np.array_equal(np.unique(y[known]), np.sort(ordinal_levels)):
            raise ValueError("observed ordinal outcomes must cover the declared levels")
        y[known] = (y[known, None] == ordinal_levels).argmax(axis=1)
    elif outcome_levels is not None:
        raise ValueError("outcome_levels applies to ordinal substantive models")
    levels = _category_levels({} if category_levels is None else category_levels, x.shape[1])
    cluster_levels = {}
    if cluster_covariates is not None:
        cluster_covariates = np.asarray(cluster_covariates)
        if (cluster_covariates.ndim != 2 or len(cluster_covariates) != len(ids) or not cluster_covariates.shape[1]
                or cluster_covariates.dtype.kind not in "buif" or np.isinf(cluster_covariates).any()):
            raise ValueError("cluster_covariates must be a numeric matrix with one row per sorted cluster and no infinities")
        cluster_covariates = cluster_covariates.astype(float)
        cluster_levels = _category_levels({} if cluster_category_levels is None else cluster_category_levels,
                                          cluster_covariates.shape[1])
    elif cluster_category_levels is not None or options.cluster_coefficient_update == "conditional":
        raise ValueError("cluster-specific options require cluster_covariates")
    return _sample_mixed(y, x, ids, group, design, random_design, levels, options, m, thin,
                         np.random.default_rng(seed), binomial, ordinal_levels, cluster_covariates, cluster_levels)


def _outcome_difference(fitted, proposed, outcome, variance, binomial, edges):
    if binomial:
        signs = 2 * outcome - 1
        return log_ndtr(signs * proposed) - log_ndtr(signs * fitted)
    if edges is not None:
        codes = outcome.astype(int)
        return _ordinal_log_probability(proposed, codes, edges) - _ordinal_log_probability(fitted, codes, edges)
    return (proposed - fitted) * (2 * outcome - fitted - proposed) / (2 * variance)


def _sample_mixed(y, x, ids, group, design, random_design, levels, options, m, thin, rng, binomial, ordinal_levels,
                  x2, levels2):
    n, group_count = len(y), len(ids)
    ordinal = ordinal_levels is not None
    analysis = x if x2 is None else np.column_stack((x, x2[group]))
    eligible = np.isfinite(y) & np.isfinite(analysis).all(axis=1)
    if not eligible.any() or np.unique(group[eligible]).size < 2:
        raise ValueError("the substantive mixed model needs complete cases in at least two clusters")
    fixed_initial = _design_rows(design, analysis[eligible], allow_empty=ordinal)
    random_initial = _design_rows(random_design, analysis[eligible])
    observed = y[eligible]
    thresholds = None
    if binomial:
        coefficient, random_covariance = _complete_case_logit(observed, fixed_initial, random_initial, group[eligible])
        variance = 1.
    elif ordinal:
        coefficient, thresholds, random_covariance = _complete_case_ordinal(
            observed, fixed_initial, random_initial, group[eligible], len(ordinal_levels),
        )
        variance = 1.
    else:
        coefficient, variance, random_covariance = _complete_case_reml(observed, fixed_initial, random_initial, group[eligible])
    if np.linalg.cond(random_covariance) > 1e8:
        random_covariance = np.eye(random_initial.shape[1])
    if options.substantive_random_prior_scale is None:
        random_prior = random_covariance.copy()
    else:
        random_prior = _prior_scale(options.substantive_random_prior_scale, len(random_covariance), "substantive_random_prior_scale")
    variance_scale = variance if options.residual_prior_scale is None else options.residual_prior_scale
    random_width = random_initial.shape[1]
    random_effects = np.zeros((group_count, random_width))
    random_identity = np.eye(random_width)
    responses = _AugmentedResponses(x, np.ones((n, 1)), levels, -np.inf, np.inf)
    size, values, categorical = responses.size, responses.values, responses.categorical
    if not categorical and n <= size:
        raise ValueError("continuous covariates need more rows than covariate columns")
    model = _ConstrainedResidual(size, [block.indices for block in categorical], n)
    covariance = model.initial
    scale = _prior_scale(options.covariate_prior_scale, size, "covariate_prior_scale")
    cluster_model = None
    cluster_targets = []
    if x2 is None:
        covariate_random_prior = _prior_scale(options.covariate_random_prior_scale, size, "covariate_random_prior_scale")
        covariate_random_cov = covariate_random_prior.copy()
    else:
        cluster_model = _ClusterCovariates(x2, levels2, size, options.covariate_random_prior_scale)
        for column, clusters in cluster_model.unknown:
            rows = np.flatnonzero(np.isin(group, clusters))
            cluster_targets.append((column, clusters, rows, np.searchsorted(clusters, group[rows])))
    covariate_effects = _MultivariateRandomEffects(np.ones((n, 1)), group, np.ones(n, dtype=bool),
                                                   np.zeros(n, dtype=bool), size)
    residual_groups = None
    if options.covariate_residual_covariance != "common":
        df_start = (max(size, x.shape[1] + 50) if options.covariate_residual_df_start is None
                    else options.covariate_residual_df_start)
        df_prior = df_start if options.covariate_residual_df_prior is None else options.covariate_residual_df_prior
        settings = TwoLevelMixedJomoOptions(residual_covariance="random", residual_prior_scale=scale,
                                            residual_df_start=df_start, residual_df_prior=df_prior)
        residual_groups = _ClusterResidual(covariance, model.entries, bool(categorical), covariate_effects, settings)
    covariate_b = covariate_effects.zeros()
    identity = np.eye(size)
    for j, known in enumerate(responses.expanded.T):
        values[~known, j] = values[known, j].mean()
    unknown = [(j, np.flatnonzero(~known)) for j, known in enumerate(responses.expanded.T) if not known.all()]
    completed = responses.decode(values)
    if cluster_model is not None:
        completed = np.column_stack((completed, cluster_model.completed()[group]))
    fixed_matrix = _design_rows(design, completed, len(coefficient))
    random_matrix = _design_rows(random_design, completed, random_width)
    missing_y, missing_x = np.isnan(y), np.isnan(x)
    outcome = y.copy()
    outcome[missing_y] = np.einsum("ni,i->n", fixed_matrix[missing_y], coefficient)
    edges = None
    if binomial:
        outcome[missing_y] = outcome[missing_y] > 0
    elif ordinal:
        outcome[missing_y] = np.searchsorted(thresholds, outcome[missing_y])
        edges = np.r_[-np.inf, thresholds, np.inf]
    trace = None
    residual_draws = None
    if options.record_covariate_parameters:
        width2 = 0 if cluster_model is None else cluster_model.responses.size
        trace = SubstantiveCovariateTrace(
            np.empty((m, size)), np.empty((m, width2)) if cluster_model is not None else None,
            np.empty((m, group_count, size)), np.empty((m, size + width2, size + width2)),
            np.empty((m, n, size)), np.empty((m, group_count, width2)) if cluster_model is not None else None,
        )
        residual_draws = np.empty((m, size, size))
    if residual_groups is not None:
        residual_draws = np.empty((m, group_count, size, size))
    output = SubstantiveMixedImputations(
        np.empty((m, n)), np.empty((m, *x.shape)), np.empty((m, len(coefficient))), np.empty(m),
        np.empty((m, random_width, random_width)), np.empty((m, group_count, random_width)), ids,
        np.empty((m, len(thresholds))) if ordinal else None,
        residual_draws,
        np.empty(m) if residual_groups is not None else None,
        np.empty((m, *x2.shape)) if cluster_model is not None else None,
        trace,
    )
    for iteration in range(options.burn_in + m * thin):
        covariate_location = covariate_effects.location(covariate_b)
        centered = values - covariate_location
        if residual_groups is None:
            root = np.linalg.cholesky(covariance)
            precision = cho_solve((root, True), identity)
            mean = centered.mean(axis=0) + np.einsum("ij,j->i", root, rng.standard_normal(size)) / np.sqrt(n)
            categorical_group = None
        else:
            precision = np.linalg.inv(residual_groups.covariance)
            mean_precision = np.einsum("g,gij->ij", residual_groups.n, precision)
            mean_score = np.einsum("ni,nij->j", centered, precision[group])
            mean = _precision_normal(mean_precision, mean_score, rng)
            categorical_group = group
        for block in categorical:
            block.update(values, mean + covariate_location, precision, rng, group=categorical_group)
        group_precision = covariate_effects.group_precision(precision)
        if cluster_model is None:
            covariate_b = covariate_effects.draw(values - mean, precision, group_precision, covariate_random_cov, rng)
            stacked = covariate_b.reshape(group_count, size)
            covariate_random_cov = _inverse_wishart(covariate_random_prior + stacked.T @ stacked, group_count + size, rng)
        else:
            cluster_model.update_observed(covariate_b[:, :, 0], options.cluster_coefficient_update, rng)
            covariate_b = cluster_model.draw_effects(values - mean, precision, group_precision, covariate_effects, rng)
            completed2 = cluster_model.completed()
        location = mean + covariate_effects.location(covariate_b)
        residual = values - location
        if residual_groups is not None:
            since_burn = iteration - options.burn_in
            if options.restart_covariate_residual_df and since_burn >= 0 and since_burn % thin == 0:
                residual_groups.hyperprior.df = df_start
            residual_groups.draw(residual, precision, rng,
                                 scale_before_df=options.covariate_residual_scale_update == "previous_df")
            covariance = residual_groups.covariance
            precision = np.linalg.inv(covariance)
        else:
            cross = np.einsum("ni,nj->ij", residual, residual)
            if categorical:
                model.draw(covariance, cross, rng)
            else:
                covariance = _inverse_wishart(scale + cross, n - 1, rng)
            precision = cho_solve((np.linalg.cholesky(covariance), True), identity)
        fitted = np.einsum("ni,i->n", fixed_matrix, coefficient) + np.einsum("ni,ni->n", random_matrix, random_effects[group])
        for j, rows in unknown:
            candidates = values[rows]
            if residual_groups is None:
                score = np.einsum("ni,i->n", candidates - location[rows], precision[:, j])
                diagonal_precision = precision[j, j]
                diagonal_covariance = covariance[j, j]
            else:
                score = np.einsum("ni,ni->n", candidates - location[rows], precision[group[rows], :, j])
                diagonal_precision = precision[group[rows], j, j]
                diagonal_covariance = covariance[group[rows], j, j]
            if iteration % 2:
                # The covariate density cancels the forward and reverse proposal densities.
                delta = rng.normal(-score / diagonal_precision, np.sqrt(1 / diagonal_precision))
                joint_difference = 0.
            else:
                delta = rng.normal(scale=np.sqrt(diagonal_covariance / 10), size=len(rows))
                joint_difference = -delta * (score + .5 * delta * diagonal_precision)
            candidates[:, j] += delta
            decoded = responses.decode(candidates)
            if cluster_model is not None:
                decoded = np.column_stack((decoded, completed2[group[rows]]))
            proposed_fixed = _design_rows(design, decoded, len(coefficient))
            proposed_random = _design_rows(random_design, decoded, random_width)
            current_effects = random_effects[group[rows]]
            proposed_fit = np.einsum("ni,i->n", proposed_fixed, coefficient) + np.einsum("ni,ni->n", proposed_random, current_effects)
            difference = _outcome_difference(fitted[rows], proposed_fit, outcome[rows], variance, binomial, edges)
            accept = -rng.exponential(size=len(rows)) < joint_difference + difference
            selected = rows[accept]
            values[selected, j] = candidates[accept, j]
            fixed_matrix[selected] = proposed_fixed[accept]
            random_matrix[selected] = proposed_random[accept]
            fitted[selected] = proposed_fit[accept]
        if cluster_targets:
            cluster_location, _, cluster_precision = cluster_model.conditional(covariate_b[:, :, 0])
            completed1 = responses.decode(values)
            cluster_covariance = cluster_model.covariance[size:, size:]
            for column, clusters, rows, link in cluster_targets:
                candidates = cluster_model.values[clusters]
                score = np.einsum("ni,i->n", candidates - cluster_location[clusters], cluster_precision[:, column])
                diagonal = cluster_precision[column, column]
                if iteration % 2:
                    delta = rng.normal(-score / diagonal, np.sqrt(1 / diagonal))
                    joint_difference = 0.
                else:
                    delta = rng.normal(scale=np.sqrt(cluster_covariance[column, column] / 10), size=len(clusters))
                    joint_difference = -delta * (score + .5 * delta * diagonal)
                candidates[:, column] += delta
                decoded = cluster_model.responses.decode(candidates)
                design_values = np.column_stack((completed1[rows], decoded[link]))
                proposed_fixed = _design_rows(design, design_values, len(coefficient))
                proposed_random = _design_rows(random_design, design_values, random_width)
                proposed_fit = np.einsum("ni,i->n", proposed_fixed, coefficient)
                proposed_fit += np.einsum("ni,ni->n", proposed_random, random_effects[group[rows]])
                difference = _outcome_difference(fitted[rows], proposed_fit, outcome[rows], variance, binomial, edges)
                by_cluster = np.bincount(link, weights=difference, minlength=len(clusters))
                accept = -rng.exponential(size=len(clusters)) < joint_difference + by_cluster
                cluster_model.values[clusters[accept], column] = candidates[accept, column]
                affected = accept[link]
                fixed_matrix[rows[affected]] = proposed_fixed[affected]
                random_matrix[rows[affected]] = proposed_random[affected]
                fitted[rows[affected]] = proposed_fit[affected]
        response = outcome
        if binomial:
            lower = np.where(outcome == 1, 0., -np.inf)
            upper = np.where(outcome == 1, np.inf, 0.)
            response = _truncated_normal(fitted, 1., lower, upper, rng)
        elif ordinal:
            codes = outcome.astype(int)
            response = _truncated_normal(fitted, 1., edges[codes], edges[codes + 1], rng)
            thresholds = _ordinal_threshold_draw(codes, response, len(ordinal_levels), rng)
            edges = np.r_[-np.inf, thresholds, np.inf]
        if coefficient.size:
            random_location = np.einsum("ni,ni->n", random_matrix, random_effects[group])
            basis, factor = np.linalg.qr(fixed_matrix, mode="reduced")
            score = np.einsum("ni,n->i", basis, response - random_location)
            coefficient = solve_triangular(factor, score + np.sqrt(variance) * rng.standard_normal(len(coefficient)))
        fixed_location = np.einsum("ni,i->n", fixed_matrix, coefficient)
        residual = response - fixed_location
        prior_precision = cho_solve((np.linalg.cholesky(random_covariance), True), random_identity)
        random_precision = prior_precision + _group_cross(random_matrix, group, group_count) / variance
        random_score = np.zeros_like(random_effects)
        np.add.at(random_score, group, random_matrix * (residual / variance)[:, None])
        random_effects = _precision_normal(random_precision, random_score, rng)
        random_covariance = _inverse_wishart(random_prior + random_effects.T @ random_effects, group_count + random_width, rng)
        random_location = np.einsum("ni,ni->n", random_matrix, random_effects[group])
        fitted = fixed_location + random_location
        if binomial:
            outcome[missing_y] = fitted[missing_y] + rng.standard_normal(missing_y.sum()) > 0
        elif ordinal:
            prediction = fitted[missing_y] + rng.standard_normal(missing_y.sum())
            outcome[missing_y] = np.searchsorted(thresholds, prediction)
        else:
            error = outcome - fitted
            variance = (np.sum(error ** 2) + variance_scale) / rng.chisquare(n + 1)
            outcome[missing_y] = fitted[missing_y] + rng.normal(scale=np.sqrt(variance), size=missing_y.sum())
        step = iteration + 1 - options.burn_in
        if step > 0 and step % thin == 0:
            index = step // thin - 1
            output.outcomes[index] = ordinal_levels[outcome.astype(int)] if ordinal else outcome
            output.covariates[index] = np.where(missing_x, responses.decode(values), x)
            output.coefficients[index] = coefficient
            output.residual_variance[index] = variance
            output.random_covariance[index] = random_covariance
            output.random_effects[index] = random_effects
            if ordinal:
                output.thresholds[index] = thresholds
            if residual_draws is not None:
                output.covariate_residual_covariance[index] = covariance
            if residual_groups is not None:
                output.covariate_residual_degrees[index] = residual_groups.hyperprior.df
            if cluster_model is not None:
                output.cluster_covariates[index] = cluster_model.completed()
            if trace is not None:
                trace.row_coefficients[index] = mean
                trace.random_effects[index] = covariate_b[:, :, 0]
                trace.latent_rows[index] = values
                if cluster_model is None:
                    trace.random_covariance[index] = covariate_random_cov
                else:
                    trace.random_covariance[index] = cluster_model.covariance
                    trace.cluster_coefficients[index] = cluster_model.mean
                    trace.latent_clusters[index] = cluster_model.values
    return output
