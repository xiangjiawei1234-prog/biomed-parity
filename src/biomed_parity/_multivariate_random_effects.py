"""Random effects for vector-valued two-level imputation models."""

import numpy as np
from scipy.linalg import cho_solve

from .multilevel_imputation import _precision_normal


def _prior_scale(value, dimension, name):
    if value is None:
        return np.eye(dimension)
    matrix = np.asarray(value)
    if (matrix.shape != (dimension, dimension) or matrix.dtype.kind not in "uif"
            or not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0.)):
        raise ValueError(f"{name} must be finite, symmetric and match its covariance dimension")
    matrix = (matrix.astype(float) + matrix.T) / 2
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name} must be positive definite") from error
    return matrix


def _group_cross(values, group, n_groups):
    width = values.shape[1]
    cross = np.zeros((n_groups, width, width))
    np.add.at(cross, group, values[:, :, None] * values[:, None, :])
    return cross


class _MultivariateRandomEffects:
    def __init__(self, random, cluster, observed, target, outcomes):
        groups, self.group = np.unique(cluster[observed], return_inverse=True)
        self.n_groups = len(groups)
        self.design = random[observed]
        self.predictors = random[target]
        self.width = random.shape[1]
        self.outcomes = outcomes
        self.dimension = outcomes * self.width
        self.identity = np.eye(self.dimension)
        self.cross = _group_cross(self.design, self.group, self.n_groups)

        target_groups, self.predict_group = np.unique(cluster[target], return_inverse=True)
        self.target_seen = np.isin(target_groups, groups)
        self.target_locations = np.searchsorted(groups, target_groups[self.target_seen])
        self.target_count = len(target_groups)

    def zeros(self):
        return np.zeros((self.n_groups, self.outcomes, self.width))

    def group_precision(self, residual_precision):
        shape = (self.n_groups, self.outcomes, self.outcomes)
        return np.einsum("gpq,gij->gpiqj", np.broadcast_to(residual_precision, shape), self.cross).reshape(
            self.n_groups, self.dimension, self.dimension,
        )

    def draw(self, residual, residual_precision, group_precision, covariance, rng):
        if residual_precision.ndim == 2:
            weighted = np.einsum("np,pq->nq", residual, residual_precision)
        else:
            weighted = np.einsum("np,npq->nq", residual, residual_precision[self.group])
        right = self.zeros()
        np.add.at(right, self.group, weighted[:, :, None] * self.design[:, None, :])
        precision = group_precision + cho_solve((np.linalg.cholesky(covariance), True), self.identity)
        return _precision_normal(precision, right.reshape(self.n_groups, -1), rng).reshape(right.shape)

    def location(self, effects):
        return np.einsum("nij,nj->ni", effects[self.group], self.design)

    def predict_location(self, effects, covariance, rng):
        target_effects = np.empty((self.target_count, self.outcomes, self.width))
        target_effects[self.target_seen] = effects[self.target_locations]
        unseen = self.target_count - self.target_seen.sum()
        if unseen:
            draws = rng.standard_normal((unseen, self.dimension)) @ np.linalg.cholesky(covariance).T
            target_effects[~self.target_seen] = draws.reshape(unseen, self.outcomes, self.width)
        return np.einsum("nij,nj->ni", target_effects[self.predict_group], self.predictors)
