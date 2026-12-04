"""Two-level nominal imputation with a latent Gaussian response."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import log_ndtr, ndtri_exp

from .multilevel_imputation import _inputs, _inverse_wishart, _positive_integer, _precision_normal


@dataclass(frozen=True)
class TwoLevelNominalOptions:
    """Sampler settings for one nominal response with clustered effects."""

    burn_in: int = 1000
    thin: int = 1000
    intercept: bool = True
    latent_bounds: tuple[float, float] | None = (-3., 4.)
    random_prior_scale: ArrayLike | None = None


def _sampler_settings(options):
    if not isinstance(options, TwoLevelNominalOptions):
        raise ValueError("options must be a TwoLevelNominalOptions")
    if (not isinstance(options.burn_in, Integral) or isinstance(options.burn_in, (bool, np.bool_))
            or options.burn_in < 0):
        raise ValueError("burn_in must be a nonnegative integer")
    thin = _positive_integer(options.thin, "thin")
    if not isinstance(options.intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    if options.latent_bounds is None:
        return thin, -np.inf, np.inf
    bounds = np.asarray(options.latent_bounds)
    if (bounds.shape != (2,) or bounds.dtype.kind not in "uif" or not np.isfinite(bounds).all()
            or not bounds[0] < 0 < bounds[1]):
        raise ValueError("latent_bounds must contain two finite bounds straddling zero, or be None")
    return thin, float(bounds[0]), float(bounds[1])


def _truncated_normal(mean, sd, lower, upper, rng):
    a, b = (lower - mean) / sd, (upper - mean) / sd
    reflect = a > 0
    a, b = np.where(reflect, -b, a), np.where(reflect, -a, b)
    weight = rng.random(len(mean))
    log_probability = np.logaddexp(log_ndtr(a) + np.log1p(-weight),
                                   log_ndtr(b) + np.log(np.maximum(weight, np.finfo(float).tiny)))
    deviation = ndtri_exp(log_probability)
    draw = mean + sd * np.where(reflect, -deviation, deviation)
    return np.clip(draw, lower, upper)


def _update_utilities(latent, location, categories, precision, lower, upper, rng):
    dimension = latent.shape[1]
    for j in range(dimension):
        winner = categories == j
        other = np.arange(dimension) != j
        weights = precision[j, other] / precision[j, j]
        conditional = location[:, j] - (latent[:, other] - location[:, other]) @ weights
        competing = np.maximum(0., latent[:, other].max(axis=1, initial=0.))
        lo = np.where(winner, competing, lower)
        observed_winner = latent[np.arange(len(latent)), np.minimum(categories, dimension - 1)]
        hi = np.where(winner, upper, np.where(categories == dimension, 0., observed_winner))
        latent[:, j] = _truncated_normal(conditional, 1 / np.sqrt(precision[j, j]), lo, hi, rng)


def _prior_matrix(options, dimension):
    if options.random_prior_scale is None:
        return np.eye(dimension)
    prior = np.asarray(options.random_prior_scale)
    if (prior.shape != (dimension, dimension) or prior.dtype.kind not in "uif"
            or not np.isfinite(prior).all() or not np.allclose(prior, prior.T, rtol=1e-12, atol=0.)):
        raise ValueError("random_prior_scale must be finite, symmetric and match the random effect dimension")
    prior = (prior.astype(float) + prior.T) / 2
    try:
        np.linalg.cholesky(prior)
    except np.linalg.LinAlgError as error:
        raise ValueError("random_prior_scale must be positive definite") from error
    return prior


class _NominalSampler:
    def __init__(self, y, predictors, codes, observed, target, levels, options):
        self.thin, self.lower, self.upper = _sampler_settings(options)
        if not np.isin(codes, (-2, 0, 1, 2)).all():
            raise ValueError("two-level nominal imputation supports predictor codes -2, 0, 1 and 2")
        clusters = predictors[:, codes == -2]
        if clusters.shape[1] != 1 or not np.isfinite(clusters).all():
            raise ValueError("exactly one complete cluster column must be coded -2")
        cluster = clusters[:, 0]
        if np.unique(cluster).size < 2:
            raise ValueError("the two-level model requires at least two clusters")
        fixed = predictors[:, codes > 0]
        random = predictors[:, codes == 2]
        complete = np.isfinite(fixed).all(axis=1)
        if np.any(target & ~complete):
            raise ValueError("a requested row has an incomplete predictor")
        observed = observed & complete
        if not observed.any():
            raise ValueError("no eligible observed outcomes")
        if options.intercept:
            fixed = np.column_stack((np.ones(len(y)), fixed))
            random = np.column_stack((np.ones(len(y)), random))
        if not fixed.shape[1] or not random.shape[1]:
            raise ValueError("fixed and random designs must contain at least one column each")
        if np.linalg.matrix_rank(fixed[observed]) < fixed.shape[1]:
            raise ValueError("fixed effects in the two-level model must have full observed rank")

        self.levels = np.unique(y[observed]) if levels is None else np.asarray(levels)
        if (self.levels.ndim != 1 or self.levels.dtype.kind not in "buif" or not np.isfinite(self.levels).all()
                or not 2 <= len(self.levels) <= 50 or len(np.unique(self.levels)) != len(self.levels)):
            raise ValueError("levels must contain 2 to 50 distinct finite numeric labels")
        matching = y[observed, None] == self.levels
        if not matching.any(axis=1).all():
            raise ValueError("observed outcomes must use the declared labels")
        if not matching.any(axis=0).all():
            raise ValueError("the nominal model requires eligible observations for every level")
        self.categories = matching.argmax(axis=1)
        self.dimension = len(self.levels) - 1
        self.random_width = random.shape[1]
        self.random_dimension = self.dimension * self.random_width
        self.prior = _prior_matrix(options, self.random_dimension)
        residual = (np.eye(self.dimension) + 1) / 2
        self.residual_root = np.linalg.cholesky(residual)
        self.residual_precision = np.linalg.inv(residual)

        groups, self.group = np.unique(cluster[observed], return_inverse=True)
        self.n_groups = len(groups)
        self.fixed, self.random = fixed[observed], random[observed]
        self.predict_fixed, self.predict_random = fixed[target], random[target]
        target_groups, self.predict_group = np.unique(cluster[target], return_inverse=True)
        self.target_seen = np.isin(target_groups, groups)
        self.target_locations = np.searchsorted(groups, target_groups[self.target_seen])
        self.target_count = len(target_groups)
        self.fixed_basis, self.fixed_factor = np.linalg.qr(self.fixed, mode="reduced")
        crossproducts = np.zeros((self.n_groups, self.random_width, self.random_width))
        np.add.at(crossproducts, self.group, self.random[:, :, None] * self.random[:, None, :])
        self.group_precision = np.stack([np.kron(self.residual_precision, product) for product in crossproducts])

    def draw(self, m, burn_in, rng):
        latent = np.full((len(self.group), self.dimension), max(-.5, self.lower / 2))
        foreground = self.categories != self.dimension
        latent[np.flatnonzero(foreground), self.categories[foreground]] = min(.5, self.upper / 2)
        effects = np.zeros((self.n_groups, self.dimension, self.random_width))
        coefficients = np.zeros((self.fixed.shape[1], self.dimension))
        covariance = self.prior.copy()
        draws = np.empty((m, len(self.predict_group)), dtype=float)
        identity = np.eye(self.random_dimension)
        for iteration in range(burn_in + m * self.thin):
            group_location = np.einsum("nij,nj->ni", effects[self.group], self.random)
            _update_utilities(latent, self.fixed @ coefficients + group_location, self.categories,
                              self.residual_precision, self.lower, self.upper, rng)
            score = self.fixed_basis.T @ (latent - group_location)
            noise = rng.standard_normal(score.shape) @ self.residual_root.T
            coefficients = solve_triangular(self.fixed_factor, score + noise)
            residual = (latent - self.fixed @ coefficients) @ self.residual_precision
            right = np.zeros_like(effects)
            np.add.at(right, self.group, residual[:, :, None] * self.random[:, None, :])
            precision = self.group_precision + cho_solve((np.linalg.cholesky(covariance), True), identity)
            group_draw = _precision_normal(precision, right.reshape(self.n_groups, -1), rng)
            effects = group_draw.reshape(effects.shape)
            covariance = _inverse_wishart(self.prior + group_draw.T @ group_draw,
                                          self.n_groups + self.random_dimension, rng)
            if iteration >= burn_in and (iteration - burn_in + 1) % self.thin == 0:
                draws[(iteration - burn_in) // self.thin] = self.predict(coefficients, effects, covariance, rng)
        return draws

    def predict(self, coefficients, effects, covariance, rng):
        target_effects = np.empty((self.target_count, self.dimension, self.random_width))
        target_effects[self.target_seen] = effects[self.target_locations]
        unseen = self.target_count - self.target_seen.sum()
        if unseen:
            new_effects = rng.standard_normal((unseen, self.random_dimension)) @ np.linalg.cholesky(covariance).T
            target_effects[~self.target_seen] = new_effects.reshape(unseen, self.dimension, self.random_width)
        mean = (self.predict_fixed @ coefficients
                + np.einsum("nij,nj->ni", target_effects[self.predict_group], self.predict_random))
        latent = mean + rng.standard_normal(mean.shape) @ self.residual_root.T
        category = np.where(latent.max(axis=1) > 0, latent.argmax(axis=1), self.dimension)
        return self.levels[category]


def impute_two_level_nominal(
    y: ArrayLike,
    predictors: ArrayLike,
    types: ArrayLike,
    *,
    levels: ArrayLike | None = None,
    observed: ArrayLike | None = None,
    where: ArrayLike | None = None,
    options: TwoLevelNominalOptions = TwoLevelNominalOptions(),
    m: int = 5,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Impute one clustered nominal outcome with a latent multilevel probit model.

    Type -2 identifies the cluster, 1 a fixed effect, and 2 a random slope
    with a population mean. The last supplied level is the reference. With
    no level order, increasing observed codes are used. Returns draws by
    requested rows, in original row order.
    """
    m = _positive_integer(m, "m")
    _sampler_settings(options)
    y, predictors, codes, observed, target = _inputs(y, predictors, types, observed, where)
    if not target.any():
        return np.empty((m, 0))
    sampler = _NominalSampler(y, predictors, codes, observed, target, levels, options)
    return sampler.draw(m, options.burn_in, np.random.default_rng(seed))


def _draw_nominal_for_chain(y, predictors, codes, observed, target, levels, options, rng):
    sampler = _NominalSampler(y, predictors, codes, observed, target, levels, options)
    return sampler.draw(1, options.burn_in, rng)[0]
