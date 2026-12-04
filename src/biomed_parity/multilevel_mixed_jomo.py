"""Joint multilevel continuous and nominal imputation via latent responses."""

from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve, solve_triangular

from ._multivariate_random_effects import _MultivariateRandomEffects, _prior_scale
from .multilevel_gaussian_block import _patterns, _update_cells
from .multilevel_imputation import _inverse_wishart, _positive_integer
from .multilevel_nominal import TwoLevelNominalOptions, _sampler_settings, _update_utilities


def _residual_log_likelihood(covariance, cross, n):
    root = np.linalg.cholesky(covariance)
    return -n * np.log(root.diagonal()).sum() - .5 * np.trace(cho_solve((root, True), cross))


class _ConstrainedResidual:
    def __init__(self, size, blocks, n):
        self.n = n
        self.initial = np.eye(size)
        free = np.triu(np.ones((size, size), dtype=bool))
        for block in blocks:
            selection = np.ix_(block.indices, block.indices)
            self.initial[selection] = (np.eye(len(block.indices)) + 1) / 2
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
        outside = np.setdiff1d(np.arange(size), indices, assume_unique=True)
        self.other_locations = np.ix_(self.rows, outside)
        self.within = np.ix_(indices, indices)
        self.across = np.ix_(indices, outside)
        self.categories = (y[self.rows, column, None] == levels).argmax(axis=1)
        self.lower, self.upper = lower, upper

    def initialize(self, values):
        values[self.locations] = max(-.5, self.lower / 2)
        nonreference = self.categories != len(self.indices)
        values[self.rows[nonreference], self.indices[self.categories[nonreference]]] = min(.5, self.upper / 2)

    def update(self, values, location, precision, rng):
        within = precision[self.within]
        other = self.other_locations
        deviation = (values[other] - location[other]) @ np.linalg.solve(within, precision[self.across]).T
        conditional = location[self.locations] - deviation
        utilities = values[self.locations]
        _update_utilities(utilities, conditional, self.categories, within, self.lower, self.upper, rng)
        values[self.locations] = utilities

    def decode(self, values):
        latent = values[:, self.indices]
        category = np.where(latent.max(axis=1) > 0, latent.argmax(axis=1), len(self.indices))
        return self.levels[category]


def impute_two_level_mixed_jomo(
    y: ArrayLike,
    predictors: ArrayLike,
    types: ArrayLike,
    *,
    category_levels: Mapping[int, Sequence[float]],
    observed: ArrayLike | None = None,
    where: ArrayLike | None = None,
    options: TwoLevelNominalOptions = TwoLevelNominalOptions(),
    m: int = 5,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Jointly impute continuous and nominal responses under a jomo mixed model.

    Numeric category labels use the last declared level as reference. Use
    design codes -2 for cluster, -1 for random only, 1 for fixed only, 2 for
    fixed and random, and 0 for ignored. Optional masks control which cells
    enter the fit and which missing cells are filled. Returns draws × rows × responses.
    """
    m = _positive_integer(m, "m")
    return _sample_mixed(y, predictors, types, category_levels, observed, where, options,
                         m, np.random.default_rng(seed))


def _sample_mixed(y, predictors, types, category_levels, observed, where, options, m, rng):
    thin, lower, upper = _sampler_settings(options)
    y, x, codes = np.asarray(y), np.asarray(predictors), np.asarray(types)
    if y.ndim != 2 or not all(y.shape) or y.dtype.kind not in "buif" or np.isinf(y).any():
        raise ValueError("y must be a nonempty numeric response matrix with no infinities")
    if x.ndim != 2 or len(x) != len(y) or x.dtype.kind not in "buif" or np.isinf(x).any():
        raise ValueError("predictors must be a numeric design matching y rows with no infinities")
    if (codes.shape != (x.shape[1],) or codes.dtype.kind not in "buif"
            or not np.isin(codes, (-2, -1, 0, 1, 2)).all()):
        raise ValueError("types must code each predictor as -2, -1, 0, 1 or 2")
    if not isinstance(category_levels, Mapping) or not len(category_levels):
        raise ValueError("category_levels must identify at least one nominal response")
    levels = {}
    for column, labels in category_levels.items():
        if not isinstance(column, Integral) or isinstance(column, (bool, np.bool_)) or not 0 <= column < y.shape[1]:
            raise ValueError("category_levels keys must be valid zero-based column indices")
        labels = np.asarray(labels)
        if (labels.ndim != 1 or labels.dtype.kind not in "buif"
                or not 2 <= len(labels) <= 50 or not np.isfinite(labels).all()
                or len(np.unique(labels)) != len(labels)):
            raise ValueError("each nominal response needs 2 to 50 distinct finite labels")
        levels[column] = labels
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
    train = observed.any(axis=1)
    fixed = x[:, (codes == 1) | (codes == 2)]
    random = x[:, (codes == -1) | (codes == 2)]
    if options.intercept:
        fixed = np.column_stack((np.ones(len(x)), fixed))
        random = np.column_stack((np.ones(len(x)), random))
    if not random.shape[1]:
        raise ValueError("the model requires at least one random effect")
    return _draw_mixed(y, observed, target, train, rows, fixed, random, cluster[:, 0], levels,
                       options, thin, lower, upper, m, rng)


def _draw_mixed(y, observed, target, train, rows, fixed, random, cluster, levels, options, thin, lower, upper, m, rng):
    width = [len(levels[j]) - 1 if j in levels else 1 for j in range(y.shape[1])]
    offsets = np.r_[0, np.cumsum(width)]
    size = offsets[-1]
    training = np.where(observed[train], y[train], np.nan)
    design = fixed[train]
    predict_known = np.repeat(observed[rows], width, axis=1)
    training_known = np.isfinite(training)
    missing = target[rows]
    expanded = np.repeat(training_known, width, axis=1)
    patterns = _patterns(expanded, ~expanded)
    predict_missing = np.repeat(missing, width, axis=1)
    predict_patterns = _patterns(predict_known, predict_missing)
    values = np.zeros((train.sum(), size))
    blocks = []
    for j in range(y.shape[1]):
        known = training_known[:, j]
        if not known.any() or (design.shape[1] and np.linalg.matrix_rank(design[known]) < design.shape[1]):
            raise ValueError("each response needs eligible observations identifying its fixed effects")
        if j in levels:
            if not np.array_equal(np.unique(training[known, j]), np.sort(levels[j])):
                raise ValueError("observed categories must cover the declared levels")
            block = _LatentCategory(j, training, levels[j], np.arange(offsets[j], offsets[j + 1]), size, lower, upper)
            block.initialize(values)
            blocks.append(block)
        else:
            values[known, offsets[j]] = training[known, j]

    residual_model = _ConstrainedResidual(size, blocks, len(values))
    sigma = residual_model.initial
    identity = np.eye(size)
    basis, factor = np.linalg.qr(design, mode="reduced")
    coefficients = np.zeros((design.shape[1], size))
    groups = _MultivariateRandomEffects(random, cluster, train, rows, size)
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
        root = np.linalg.cholesky(sigma)
        precision = cho_solve((root, True), identity)
        for block in blocks:
            block.update(values, location, precision, rng)
        _update_cells(values, location, sigma, patterns, rng)
        if factor.size:
            score = basis.T @ (values - group_location)
            noise = rng.standard_normal(score.shape) @ root.T
            coefficients = solve_triangular(factor, score + noise)
        residual = values - design @ coefficients
        effects = groups.draw(residual, precision, groups.group_precision(precision), psi, rng)
        stacked = effects.reshape(groups.n_groups, groups.dimension)
        psi = _inverse_wishart(prior + stacked.T @ stacked, groups.dimension + groups.n_groups, rng)
        error = residual - groups.location(effects)
        residual_model.draw(sigma, error.T @ error, rng)
        step = iteration + 1 - options.burn_in
        if step > 0 and step % thin == 0:
            predicted = np.zeros((len(missing), size))
            predicted[train_at_target] = values[training_index]
            location = predict_design @ coefficients + groups.predict_location(effects, psi, rng)
            _update_cells(predicted, location, sigma, predict_patterns, rng)
            completed = predicted[:, offsets[:-1]].copy()
            for block in blocks:
                completed[:, block.column] = block.decode(predicted)
            complete_draws[step // thin - 1, rows] = np.where(missing, completed, y[rows])
    return complete_draws
