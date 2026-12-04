"""Joint multilevel continuous and nominal imputation via latent responses."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve, solve_triangular

from ._jomo_heterogeneous import _ClusterResidual
from ._multivariate_random_effects import _MultivariateRandomEffects, _group_cross, _prior_scale
from .multilevel_gaussian_block import _patterns, _update_cells
from .multilevel_imputation import _inverse_wishart, _positive_integer, _precision_normal
from .multilevel_nominal import TwoLevelNominalOptions, _sampler_settings, _update_utilities


@dataclass(frozen=True)
class TwoLevelMixedJomoOptions(TwoLevelNominalOptions):
    """Control the common or cluster-specific level-one covariance model."""

    residual_covariance: Literal["common", "fixed", "random"] = "common"
    residual_prior_scale: ArrayLike | None = None
    residual_df_start: float | None = None
    residual_df_prior: float | None = None
    residual_missing_pattern: Literal["cluster", "jomo-2.7-6"] = "cluster"


def _residual_log_likelihood(covariance, cross, n):
    root = np.linalg.cholesky(covariance)
    return -n * np.log(root.diagonal()).sum() - .5 * np.trace(cho_solve((root, True), cross))


class _ConstrainedResidual:
    def __init__(self, size, categorical, n):
        self.n = n
        self.initial = np.eye(size)
        free = np.triu(np.ones((size, size), dtype=bool))
        for indices in categorical:
            selection = np.ix_(indices, indices)
            self.initial[selection] = (np.eye(len(indices)) + 1) / 2
            free[selection] = False
        self.entries = tuple(zip(*np.nonzero(free), strict=True))
        self.relative_diagonal_sd = np.sqrt(11.6 / n)

    def draw(self, covariance, cross, rng):
        current = _residual_log_likelihood(covariance, cross, self.n)
        for i, j in self.entries:
            old = covariance[i, j]
            sd = old * self.relative_diagonal_sd if i == j else .1 * np.sqrt(covariance[i, i] * covariance[j, j])
            for _ in range(100):
                covariance[i, j] = covariance[j, i] = rng.normal(old, sd)
                try:
                    proposed = _residual_log_likelihood(covariance, cross, self.n)
                except np.linalg.LinAlgError:
                    continue
                if -rng.exponential() < proposed - current:
                    current = proposed
                else:
                    covariance[i, j] = covariance[j, i] = old
                break
            else:
                covariance[i, j] = covariance[j, i] = old


class _LatentCategory:
    def __init__(self, column, y, levels, indices, size, lower, upper):
        self.levels = levels
        self.column = column
        self.rows = np.flatnonzero(np.isfinite(y[:, column]))
        self.indices = indices
        self.locations = np.ix_(self.rows, indices)
        self.outside = np.setdiff1d(np.arange(size), indices, assume_unique=True)
        self.other_locations = np.ix_(self.rows, self.outside)
        self.within = np.ix_(indices, indices)
        self.across = np.ix_(indices, self.outside)
        self.categories = (y[self.rows, column, None] == levels).argmax(axis=1)
        self.lower, self.upper = lower, upper

    def initialize(self, values):
        values[self.locations] = max(-.5, self.lower / 2)
        nonreference = self.categories != len(self.indices)
        values[self.rows[nonreference], self.indices[self.categories[nonreference]]] = min(.5, self.upper / 2)

    def update(self, values, location, precision, rng, *, group=None, bound_reference_only=False):
        other = self.other_locations
        difference = values[other] - location[other]
        if group is None:
            within = precision[self.within]
            deviation = difference @ np.linalg.solve(within, precision[self.across]).T
        else:
            covariance_group = group[self.rows]
            within = precision[np.ix_(covariance_group, self.indices, self.indices)]
            across = precision[np.ix_(covariance_group, self.indices, self.outside)]
            deviation = np.einsum("ni,nji->nj", difference, np.linalg.solve(within, across))
        conditional = location[self.locations] - deviation
        utilities = values[self.locations]
        lower, upper = self.lower, self.upper
        if bound_reference_only:
            reference = self.categories == len(self.indices)
            lower, upper = np.where(reference, lower, -np.inf), np.where(reference, upper, np.inf)
        _update_utilities(utilities, conditional, self.categories, within, lower, upper, rng)
        values[self.locations] = utilities

    def decode(self, values):
        latent = values[:, self.indices]
        category = np.where(latent.max(axis=1) > 0, latent.argmax(axis=1), len(self.indices))
        return self.levels[category]


def _category_levels(category_levels, width):
    if not isinstance(category_levels, Mapping):
        raise ValueError("category_levels must map outcome columns to their nominal levels")
    levels = {}
    for column, labels in category_levels.items():
        if not isinstance(column, Integral) or isinstance(column, (bool, np.bool_)) or not 0 <= column < width:
            raise ValueError("category_levels keys must be valid zero-based column indices")
        labels = np.asarray(labels)
        if (labels.ndim != 1 or labels.dtype.kind not in "buif"
                or not 2 <= len(labels) <= 50 or not np.isfinite(labels).all()
                or len(np.unique(labels)) != len(labels)):
            raise ValueError("each nominal response needs 2 to 50 distinct finite labels")
        levels[column] = labels
    return levels


class _AugmentedResponses:
    def __init__(self, training, design, levels, lower, upper):
        self.widths = [len(levels[j]) - 1 if j in levels else 1 for j in range(training.shape[1])]
        offsets = np.r_[0, np.cumsum(self.widths)]
        self.columns = offsets[:-1]
        self.size = offsets[-1]
        self.values = np.zeros((len(training), self.size))
        self.categorical = []
        known = np.isfinite(training)
        self.expanded = np.repeat(known, self.widths, axis=1)
        self.patterns = _patterns(self.expanded, ~self.expanded)
        for j, eligible in enumerate(known.T):
            if not eligible.any() or (design.shape[1] and np.linalg.matrix_rank(design[eligible]) < design.shape[1]):
                raise ValueError("each response needs eligible observations identifying its fixed effects")
            if j in levels:
                if not np.array_equal(np.unique(training[eligible, j]), np.sort(levels[j])):
                    raise ValueError("observed categories must cover the declared levels")
                block = _LatentCategory(j, training, levels[j], np.arange(offsets[j], offsets[j + 1]), self.size, lower, upper)
                block.initialize(self.values)
                self.categorical.append(block)
            else:
                self.values[eligible, offsets[j]] = training[eligible, j]

    def decode(self, values):
        decoded = values[:, self.columns].copy()
        for block in self.categorical:
            decoded[:, block.column] = block.decode(values)
        return decoded


def impute_two_level_mixed_jomo(
    y: ArrayLike,
    predictors: ArrayLike,
    types: ArrayLike,
    *,
    category_levels: Mapping[int, Sequence[float]],
    observed: ArrayLike | None = None,
    where: ArrayLike | None = None,
    options: TwoLevelNominalOptions = TwoLevelMixedJomoOptions(),
    m: int = 5,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Jointly impute continuous and nominal responses under a jomo mixed model.

    Numeric category labels use the last declared level as reference. Use
    design codes -2 for cluster, -1 for random only, 1 for fixed only, 2 for
    fixed and random, and 0 for ignored. Optional masks control which cells
    enter the fit and which missing cells are filled. An empty category map
    selects a joint Gaussian model. Returns draws × rows × responses.
    """
    m = _positive_integer(m, "m")
    return _sample_mixed(y, predictors, types, category_levels, observed, where, options,
                         m, np.random.default_rng(seed))


def _mixed_options(options):
    if not isinstance(options, TwoLevelMixedJomoOptions):
        options = TwoLevelMixedJomoOptions(options.burn_in, options.thin, options.intercept,
                                          options.latent_bounds, options.random_prior_scale)
    if options.residual_covariance not in ("common", "fixed", "random"):
        raise ValueError("residual_covariance must be common, fixed or random")
    if options.residual_missing_pattern not in ("cluster", "jomo-2.7-6"):
        raise ValueError("residual_missing_pattern must be cluster or jomo-2.7-6")
    if options.residual_missing_pattern == "jomo-2.7-6" and options.residual_covariance == "common":
        raise ValueError("the jomo-2.7-6 cache applies to cluster-specific residual covariance")
    if options.residual_covariance != "random" and (options.residual_df_start is not None or options.residual_df_prior is not None):
        raise ValueError("residual degrees of freedom settings require random covariance")
    return options


def _sample_mixed(y, predictors, types, category_levels, observed, where, options, m, rng):
    thin, lower, upper = _sampler_settings(options)
    options = _mixed_options(options)
    legacy_patterns = options.residual_missing_pattern == "jomo-2.7-6"
    y, x, codes = np.asarray(y), np.asarray(predictors), np.asarray(types)
    if y.ndim != 2 or not all(y.shape) or y.dtype.kind not in "buif" or np.isinf(y).any():
        raise ValueError("y must be a nonempty numeric response matrix with no infinities")
    if x.ndim != 2 or len(x) != len(y) or x.dtype.kind not in "buif" or np.isinf(x).any():
        raise ValueError("predictors must be a numeric design matching y rows with no infinities")
    if (codes.shape != (x.shape[1],) or codes.dtype.kind not in "buif"
            or not np.isin(codes, (-2, -1, 0, 1, 2)).all()):
        raise ValueError("types must code each predictor as -2, -1, 0, 1 or 2")
    levels = _category_levels(category_levels, y.shape[1])
    y, x = y.astype(float), x.astype(float)
    observed = np.isfinite(y) if observed is None else np.asarray(observed)
    if observed.shape != y.shape or observed.dtype.kind != "b" or not np.isfinite(y[observed]).all():
        raise ValueError("observed must identify finite responses with a boolean matrix matching y")
    target = ~observed if where is None else np.asarray(where)
    if target.shape != y.shape or target.dtype.kind != "b":
        raise ValueError("where must be a boolean matrix matching y")
    if np.any(target & observed):
        raise ValueError("jomo mixed-block targets must be excluded from observed")
    complete = np.isfinite(x[:, codes != 0]).all(axis=1)
    rows = target.any(axis=1)
    if np.any(rows & ~complete):
        raise ValueError("target rows require complete selected predictors")
    cluster = x[:, codes == -2]
    if cluster.shape[1] != 1 or not np.isfinite(cluster).all() or np.unique(cluster).size < 2:
        raise ValueError("exactly one complete cluster column coded -2 with at least two clusters is required")
    if not rows.any():
        return np.broadcast_to(y, (m, *y.shape)).copy()
    observed = observed & complete[:, None]
    train = complete if legacy_patterns else observed.any(axis=1)
    fixed = x[:, (codes == 1) | (codes == 2)]
    random = x[:, (codes == -1) | (codes == 2)]
    if options.intercept:
        fixed = np.column_stack((np.ones(len(x)), fixed))
        random = np.column_stack((np.ones(len(x)), random))
    if not random.shape[1]:
        raise ValueError("the model requires at least one random effect")
    return _draw_mixed(y, observed, target, train, rows, fixed, random, cluster[:, 0], levels,
                       options, thin, lower, upper, m, rng)


def _draw_fixed_coefficients(design, by_group, group, precision, response, rng):
    width, size = design.shape[1], response.shape[1]
    joint_precision = np.einsum("gij,gkl->ikjl", precision, by_group).reshape(size * width, size * width)
    weighted = np.einsum("ni,nij->nj", response, precision[group])
    score = (weighted.T @ design).ravel()
    return _precision_normal(joint_precision, score, rng).reshape(size, width).T


def _legacy_cache_groups(patterns, expanded, predict_patterns, predict_known, train_group):
    train_cache = [int(train_group[selected[0]]) for selected, _, _ in patterns]
    groups = {mask.tobytes(): group for mask, group in zip(expanded[::-1], train_group[::-1], strict=True)}
    predict_cache = [groups.get(predict_known[selected[0]].tobytes()) for selected, _, _ in predict_patterns]
    return train_cache, predict_cache


def _draw_mixed(y, observed, target, train, rows, fixed, random, cluster, levels, options, thin, lower, upper, m, rng):
    training = np.where(observed[train], y[train], np.nan)
    design = fixed[train]
    responses = _AugmentedResponses(training, design, levels, lower, upper)
    size, values, blocks = responses.size, responses.values, responses.categorical
    predict_known = np.repeat(observed[rows], responses.widths, axis=1)
    missing = target[rows]
    expanded, patterns = responses.expanded, responses.patterns
    predict_missing = np.repeat(missing, responses.widths, axis=1)
    predict_patterns = _patterns(predict_known, predict_missing)
    residual_model = _ConstrainedResidual(size, [block.indices for block in blocks], len(values))
    sigma = residual_model.initial
    identity = np.eye(size)
    basis, factor = np.linalg.qr(design, mode="reduced")
    coefficients = np.zeros((design.shape[1], size))
    groups = _MultivariateRandomEffects(random, cluster, train, rows, size)
    heterogeneous = options.residual_covariance != "common"
    residual_groups = None
    train_group = target_group = train_cache = predict_cache = None
    if heterogeneous:
        residual_groups = _ClusterResidual(sigma, residual_model.entries, bool(blocks), groups, options)
        train_group, target_group = residual_groups.train_group, residual_groups.target_group
        design_cross = _group_cross(design, train_group, groups.n_groups)
        if options.residual_missing_pattern == "jomo-2.7-6":
            train_cache, predict_cache = _legacy_cache_groups(patterns, expanded, predict_patterns, predict_known, train_group)
    elif not blocks:
        if len(values) <= size:
            raise ValueError("common continuous residual covariance needs more training rows than responses")
        residual_scale = _prior_scale(options.residual_prior_scale, size, "residual_prior_scale")
    effects = groups.zeros()
    prior = _prior_scale(options.random_prior_scale, groups.dimension, "random_prior_scale")
    psi = prior.copy()
    complete_draws = np.broadcast_to(y, (m, *y.shape)).copy()
    train_at_target = train[rows]
    training_index = np.searchsorted(np.flatnonzero(train), np.flatnonzero(rows & train))
    predict_design = fixed[rows]
    for iteration in range(options.burn_in + m * thin):
        group_location = groups.location(effects)
        location = design @ coefficients + group_location
        if residual_groups is None:
            root = np.linalg.cholesky(sigma)
            precision = cho_solve((root, True), identity)
            train_covariance = sigma
        else:
            train_covariance = residual_groups.covariance[:groups.n_groups]
            precision = np.linalg.inv(train_covariance)
        for block in blocks:
            block.update(values, location, precision, rng, group=train_group)
        _update_cells(values, location, train_covariance, patterns, rng, group=train_group, pattern_groups=train_cache)
        if factor.size:
            if residual_groups is None:
                score = basis.T @ (values - group_location)
                noise = rng.standard_normal(score.shape) @ root.T
                coefficients = solve_triangular(factor, score + noise)
            else:
                coefficients = _draw_fixed_coefficients(design, design_cross, train_group, precision,
                                                       values - group_location, rng)
        residual = values - design @ coefficients
        effects = groups.draw(residual, precision, groups.group_precision(precision), psi, rng)
        stacked = effects.reshape(groups.n_groups, groups.dimension)
        psi = _inverse_wishart(prior + stacked.T @ stacked, groups.dimension + groups.n_groups, rng)
        error = residual - groups.location(effects)
        if residual_groups is not None:
            residual_groups.draw(error, precision, rng)
        elif blocks:
            residual_model.draw(sigma, error.T @ error, rng)
        else:
            sigma = _inverse_wishart(residual_scale + error.T @ error, len(values) - 1, rng)
        step = iteration + 1 - options.burn_in
        if step > 0 and step % thin == 0:
            predicted = np.zeros((len(missing), size))
            predicted[train_at_target] = values[training_index]
            location = predict_design @ coefficients + groups.predict_location(effects, psi, rng)
            covariance = sigma if residual_groups is None else residual_groups.covariance
            _update_cells(predicted, location, covariance, predict_patterns, rng,
                          group=target_group, pattern_groups=predict_cache)
            complete_draws[step // thin - 1, rows] = np.where(missing, responses.decode(predicted), y[rows])
    return complete_draws
