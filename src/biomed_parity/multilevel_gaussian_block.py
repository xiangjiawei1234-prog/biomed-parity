"""Joint two-level Gaussian imputation with unstructured covariances."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import block_diag, cho_solve, solve_triangular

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
    random_prior_df: float | ArrayLike | None = None
    random_covariance: Literal["unstructured", "block-diagonal"] = "unstructured"


@dataclass(frozen=True)
class GaussianBlockDraws:
    """Completed data and retained parameter draws, with draw as the first axis."""

    completed: NDArray[np.float64]
    beta: NDArray[np.float64]
    sigma: NDArray[np.float64]
    psi: NDArray[np.float64]


def _prior_df(value, dimension, name):
    if value is None:
        return dimension
    if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
            or not np.isfinite(value) or value <= dimension - 1):
        raise ValueError(f"{name} must be finite and greater than dimension - 1")
    return float(value)


class _RandomCovariancePrior:
    def __init__(self, options, outcomes, width):
        self.block_diagonal = options.random_covariance == "block-diagonal"
        scale, df = options.random_prior_scale, options.random_prior_df
        if not self.block_diagonal:
            self.scale = _prior_scale(scale, outcomes * width, "random_prior_scale")
            self.df = _prior_df(df, outcomes * width, "random_prior_df")
            self.initial = self.scale / self.df
            return
        matrix = np.broadcast_to(np.eye(width), (outcomes, width, width)) if scale is None else np.asarray(scale)
        if matrix.shape != (outcomes, width, width):
            raise ValueError("block-diagonal random_prior_scale must provide one square matrix per response")
        self.scale = [_prior_scale(block, width, "random_prior_scale") for block in matrix]
        degrees = np.asarray(width if df is None else df)
        if degrees.ndim == 0:
            degrees = np.repeat(degrees, outcomes)
        if degrees.shape != (outcomes,):
            raise ValueError("block-diagonal random_prior_df must be scalar or have one value per response")
        self.df = [_prior_df(value, width, "random_prior_df") for value in degrees]
        self.initial = block_diag(*(block / value for block, value in zip(self.scale, self.df, strict=True)))

    def draw(self, effects, rng):
        if self.block_diagonal:
            blocks = effects.transpose(1, 0, 2)
            return block_diag(*(_inverse_wishart(scale + group.T @ group, df + len(group), rng)
                                for scale, df, group in zip(self.scale, self.df, blocks, strict=True)))
        stacked = effects.reshape(len(effects), -1)
        return _inverse_wishart(self.scale + stacked.T @ stacked, self.df + len(stacked), rng)


def _patterns(observed, target):
    patterns, index = np.unique(np.stack((observed, target), axis=1), axis=0, return_inverse=True)
    return [(np.flatnonzero(index == position), np.flatnonzero(known), np.flatnonzero(missing))
            for position, (known, missing) in enumerate(patterns) if missing.any()]


def _update_cells(values, location, covariance, patterns, rng, *, group=None, pattern_groups=None):
    for index, (rows, known, target) in enumerate(patterns):
        columns = np.r_[known, target]
        covariance_group = None if pattern_groups is None else pattern_groups[index]
        by_row = covariance_group is None and group is not None
        if by_row:
            covariance_group = group[rows]
        shape = np.ix_(columns, columns)
        if by_row:
            root = np.linalg.cholesky(covariance[np.ix_(covariance_group, columns, columns)])
        else:
            matrix = covariance if covariance_group is None else covariance[covariance_group]
            root = np.broadcast_to(np.linalg.cholesky(matrix[shape]), (len(rows), len(columns), len(columns)))
        boundary = len(known)
        missing = np.ix_(rows, target)
        noise = np.einsum("nij,nj->ni", root[:, boundary:, boundary:], rng.standard_normal((len(rows), len(target))))
        draw = location[missing] + noise
        if boundary:
            observed = np.ix_(rows, known)
            difference = values[observed] - location[observed]
            observed_root = root[..., :boundary, :boundary]
            if by_row:
                standardized = np.linalg.solve(observed_root, difference[..., None])[..., 0]
            else:
                standardized = solve_triangular(observed_root[0], difference.T, lower=True).T
            draw += np.einsum("nij,nj->ni", root[:, boundary:, :boundary], standardized)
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
        self.residual_df = _prior_df(options.residual_prior_df, y.shape[1], "residual_prior_df")
        self.random_prior = _RandomCovariancePrior(options, y.shape[1], random.shape[1])
        self.residual_identity = np.eye(y.shape[1])
        self.values = y[train].copy()
        self.training_patterns = _patterns(observed[train], ~observed[train])
        self.target_patterns = _patterns((observed & ~target)[rows], target[rows])

    def draws(self, y, m, burn_in, thin, rng, *, return_parameters):
        coefficients = self.coefficients
        random_effects = self.effects.zeros()
        sigma = self.residual_prior / self.residual_df
        psi = self.random_prior.initial
        values = self.values.copy()
        completed = np.broadcast_to(y, (m, *y.shape)).copy()
        if return_parameters:
            draws = GaussianBlockDraws(completed, np.empty((m, *coefficients.shape)),
                                       np.empty((m, *sigma.shape)), np.empty((m, *psi.shape)))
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
            psi = self.random_prior.draw(random_effects, rng)
            step = iteration + 1 - burn_in
            if step > 0 and step % thin == 0:
                index = step // thin - 1
                if len(self.target_patterns):
                    prediction = y[self.rows].copy()
                    location = self.predictors @ coefficients + self.effects.predict_location(random_effects, psi, rng)
                    _update_cells(prediction, location, sigma, self.target_patterns, rng)
                    completed[index, self.rows] = prediction
                if return_parameters:
                    draws.beta[index], draws.sigma[index], draws.psi[index] = coefficients, sigma, psi
        return draws if return_parameters else completed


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
    return_parameters: bool = False,
) -> NDArray[np.float64] | GaussianBlockDraws:
    """Impute a numeric response block, returning draws × rows × responses.

    Design codes are -2 for cluster, -1 for random only, 0 for ignored,
    1 for fixed only and 2 for both. Observed and target masks match y.
    The random-effect covariance may be unstructured or block diagonal by
    response. ``return_parameters`` also retains beta, sigma and psi.
    """
    m = _positive_integer(m, "m")
    if not isinstance(return_parameters, (bool, np.bool_)):
        raise ValueError("return_parameters must be boolean")
    return _draw_gaussian_block(y, predictors, types, observed, where, options, m, np.random.default_rng(seed),
                                return_parameters=return_parameters)


def _draw_gaussian_block(y, predictors, types, observed, where, options, m, rng, *, return_parameters=False):
    if not isinstance(options, TwoLevelGaussianBlockOptions):
        raise ValueError("options must be a TwoLevelGaussianBlockOptions")
    if (not isinstance(options.burn_in, Integral) or isinstance(options.burn_in, (bool, np.bool_))
            or options.burn_in < 0):
        raise ValueError("burn_in must be a nonnegative integer")
    thin = _positive_integer(options.thin, "thin")
    if not isinstance(options.intercept, (bool, np.bool_)):
        raise ValueError("intercept must be boolean")
    if options.random_covariance not in ("unstructured", "block-diagonal"):
        raise ValueError("random_covariance must be unstructured or block-diagonal")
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
    if not target.any() and not return_parameters:
        return np.broadcast_to(y, (m, *y.shape)).copy()
    sampler = _GaussianBlockSampler(y, x.astype(float), codes, observed, target, options)
    return sampler.draws(y, m, int(options.burn_in), thin, rng, return_parameters=return_parameters)
