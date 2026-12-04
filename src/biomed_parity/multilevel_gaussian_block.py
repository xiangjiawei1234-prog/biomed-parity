"""Joint two-level Gaussian imputation with unstructured covariances."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve, solve_triangular

from ._multivariate_random_effects import _MultivariateRandomEffects, _prior_scale
from .multilevel_imputation import _inverse_wishart, _positive_integer


@dataclass(frozen=True)
class TwoLevelGaussianBlockOptions:
    """Gibbs controls and independent inverse-Wishart priors for the two covariances."""

    burn_in: int = 1000
    thin: int = 100
    intercept: bool = True
    residual_prior_scale: ArrayLike | None = None
    residual_prior_df: float | None = None
    random_prior_scale: ArrayLike | None = None
    random_prior_df: float | None = None


def _prior_df(value, dimension, name):
    if value is None:
        return dimension
    if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
            or not np.isfinite(value) or value <= dimension - 1):
        raise ValueError(f"{name} must be finite and greater than dimension - 1")
    return float(value)


def _patterns(observed, target):
    patterns, index = np.unique(np.stack((observed, target), axis=1), axis=0, return_inverse=True)
    return [(np.flatnonzero(index == position), np.flatnonzero(known), np.flatnonzero(missing))
            for position, (known, missing) in enumerate(patterns) if missing.any()]


def _update_cells(values, location, covariance, patterns, rng):
    for rows, known, target in patterns:
        columns = np.r_[known, target]
        root = np.linalg.cholesky(covariance[np.ix_(columns, columns)])
        boundary = len(known)
        missing = np.ix_(rows, target)
        noise = rng.standard_normal((len(rows), len(target))) @ root[boundary:, boundary:].T
        draw = location[missing] + noise
        if boundary:
            observed = np.ix_(rows, known)
            standardized = solve_triangular(root[:boundary, :boundary], (values[observed] - location[observed]).T,
                                            lower=True)
            draw += standardized.T @ root[boundary:, :boundary].T
        values[missing] = draw


class _GaussianBlockSampler:
    def __init__(self, y, x, codes, observed, target, options):
        cluster = x[:, codes == -2]
        if cluster.shape[1] != 1 or not np.isfinite(cluster).all() or np.unique(cluster).size < 2:
            raise ValueError("exactly one complete cluster column coded -2 with at least two clusters is required")
        fixed = x[:, (codes == 1) | (codes == 2)]
        random = x[:, (codes == -1) | (codes == 2)]
        complete = np.isfinite(fixed).all(axis=1) & np.isfinite(random).all(axis=1)
        rows = target.any(axis=1)
        if np.any(rows & ~complete):
            raise ValueError("target rows require complete selected predictors")
        if options.intercept:
            fixed = np.column_stack((np.ones(len(x)), fixed))
            random = np.column_stack((np.ones(len(x)), random))
        if not random.shape[1]:
            raise ValueError("the model requires at least one random effect")
        observed = observed & complete[:, None]
        train = observed.any(axis=1)
        if not train.any():
            raise ValueError("the model requires eligible observations")
        self.coefficients = np.empty((fixed.shape[1], y.shape[1]))
        for column, known in enumerate(observed.T):
            if not known.any():
                raise ValueError("each response requires eligible observations")
            coefficient, _, rank, _ = np.linalg.lstsq(fixed[known], y[known, column], rcond=None)
            if rank != fixed.shape[1]:
                raise ValueError("observations for each response must identify all fixed effects")
            self.coefficients[:, column] = coefficient
        self.train, self.rows = fixed[train], rows
        self.basis, self.factor = np.linalg.qr(self.train, mode="reduced")
        self.predictors = fixed[rows]
        self.effects = _MultivariateRandomEffects(random, cluster[:, 0], train, rows, y.shape[1])
        self.residual_prior = _prior_scale(options.residual_prior_scale, y.shape[1], "residual_prior_scale")
        self.random_prior = _prior_scale(options.random_prior_scale, self.effects.dimension, "random_prior_scale")
        self.residual_df = _prior_df(options.residual_prior_df, y.shape[1], "residual_prior_df")
        self.random_df = _prior_df(options.random_prior_df, self.effects.dimension, "random_prior_df")
        self.residual_identity = np.eye(y.shape[1])
        self.values = y[train].copy()
        self.training_patterns = _patterns(observed[train], ~observed[train])
        self.target_patterns = _patterns((observed & ~target)[rows], target[rows])

    def draws(self, y, m, burn_in, thin, rng):
        coefficients = self.coefficients
        random_effects = self.effects.zeros()
        sigma = self.residual_prior / self.residual_df
        psi = self.random_prior / self.random_df
        values = self.values.copy()
        completed = np.broadcast_to(y, (m, *y.shape)).copy()
        for iteration in range(burn_in + m * thin):
            random_location = self.effects.location(random_effects)
            location = self.train @ coefficients + random_location
            _update_cells(values, location, sigma, self.training_patterns, rng)

            root = np.linalg.cholesky(sigma)
            if self.factor.size:
                right = self.basis.T @ (values - random_location)
                noise = rng.standard_normal(right.shape) @ root.T
                coefficients = solve_triangular(self.factor, right + noise)
            residual = values - self.train @ coefficients
            precision = cho_solve((root, True), self.residual_identity)
            random_effects = self.effects.draw(residual, precision, self.effects.group_precision(precision), psi, rng)

            error = residual - self.effects.location(random_effects)
            sigma = _inverse_wishart(self.residual_prior + error.T @ error, self.residual_df + len(values), rng)
            stacked = random_effects.reshape(self.effects.n_groups, self.effects.dimension)
            psi = _inverse_wishart(self.random_prior + stacked.T @ stacked,
                                   self.random_df + len(stacked), rng)
            step = iteration + 1 - burn_in
            if step > 0 and step % thin == 0:
                prediction = y[self.rows].copy()
                location = self.predictors @ coefficients + self.effects.predict_location(random_effects, psi, rng)
                _update_cells(prediction, location, sigma, self.target_patterns, rng)
                completed[step // thin - 1, self.rows] = prediction
        return completed


def impute_two_level_gaussian_block(
    y: ArrayLike,
    predictors: ArrayLike,
    types: ArrayLike,
    *,
    observed: ArrayLike | None = None,
    where: ArrayLike | None = None,
    options: TwoLevelGaussianBlockOptions = TwoLevelGaussianBlockOptions(),
    m: int = 5,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Impute a numeric response block, returning draws × rows × responses.

    Design codes are -2 for cluster, -1 for random only, 0 for ignored,
    1 for fixed only and 2 for both. Observed and target masks match y.
    The residual and random-effect covariances may both be unstructured.
    """
    m = _positive_integer(m, "m")
    return _draw_gaussian_block(y, predictors, types, observed, where, options, m, np.random.default_rng(seed))


def _draw_gaussian_block(y, predictors, types, observed, where, options, m, rng):
    if not isinstance(options, TwoLevelGaussianBlockOptions):
        raise ValueError("options must be a TwoLevelGaussianBlockOptions")
    if (not isinstance(options.burn_in, Integral) or isinstance(options.burn_in, (bool, np.bool_))
            or options.burn_in < 0):
        raise ValueError("burn_in must be a nonnegative integer")
    thin = _positive_integer(options.thin, "thin")
    if not isinstance(options.intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    y, x, codes = np.asarray(y), np.asarray(predictors), np.asarray(types)
    if y.ndim != 2 or not all(y.shape) or y.dtype.kind not in "buif" or np.isinf(y).any():
        raise ValueError("y must be a nonempty numeric response matrix with no infinities")
    if x.ndim != 2 or len(x) != len(y) or x.dtype.kind not in "buif" or np.isinf(x).any():
        raise ValueError("predictors must be a numeric design matching y rows with no infinities")
    if (codes.shape != (x.shape[1],) or codes.dtype.kind not in "buif"
            or not np.isin(codes, (-2, -1, 0, 1, 2)).all()):
        raise ValueError("types must code each predictor as -2, -1, 0, 1 or 2")
    observed = np.isfinite(y) if observed is None else np.asarray(observed)
    if observed.shape != y.shape or observed.dtype.kind != "b" or not np.isfinite(y[observed]).all():
        raise ValueError("observed must identify finite responses with a boolean matrix matching y")
    target = ~observed if where is None else np.asarray(where)
    if target.shape != y.shape or target.dtype.kind != "b":
        raise ValueError("where must be a boolean matrix matching y")
    y = y.astype(float)
    if not target.any():
        return np.broadcast_to(y, (m, *y.shape)).copy()
    sampler = _GaussianBlockSampler(y, x.astype(float), codes, observed, target, options)
    return sampler.draws(y, m, int(options.burn_in), thin, rng)
