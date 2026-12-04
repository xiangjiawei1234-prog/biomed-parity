"""Joint imputation of row- and cluster-level outcomes with jomo."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve, solve_triangular

from ._jomo_heterogeneous import _ClusterResidual
from ._multivariate_random_effects import _group_cross, _MultivariateRandomEffects, _prior_scale
from .multilevel_gaussian_block import _patterns, _update_cells
from .multilevel_imputation import _inverse_wishart, _positive_integer, _precision_normal
from .multilevel_mixed_jomo import (
    TwoLevelMixedJomoOptions,
    _AugmentedResponses,
    _category_levels,
    _ConstrainedResidual,
    _draw_fixed_coefficients,
    _legacy_cache_groups,
    _mixed_options,
)
from .multilevel_nominal import _sampler_settings


@dataclass(frozen=True)
class JomoClusterImputations:
    """Completed draws with row-level and cluster-level inputs in their original orders."""

    level1: NDArray[np.float64]
    level2: NDArray[np.float64]
    cluster_ids: NDArray


def _response_matrix(values, name):
    matrix = np.asarray(values)
    if matrix.ndim != 2 or not all(matrix.shape) or matrix.dtype.kind not in "buif" or np.isinf(matrix).any():
        raise ValueError(f"{name} must be a nonempty numeric response matrix with no infinities")
    return matrix.astype(float)


def _design_matrix(values, count, intercept, name):
    if values is None:
        return np.ones((count, int(intercept)))
    matrix = np.asarray(values)
    if matrix.ndim != 2 or len(matrix) != count or matrix.dtype.kind not in "buif" or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite numeric matrix with {count} rows")
    return matrix.astype(float)


def _targets(values, where, name):
    missing = np.isnan(values)
    if where is None:
        return missing
    mask = np.asarray(where)
    if mask.shape != values.shape or mask.dtype.kind != "b" or np.any(mask & ~missing):
        raise ValueError(f"{name} must be a boolean matrix targeting missing cells only")
    return mask


def _group_indices(cluster, cluster_ids, n_rows, n_groups):
    keys = np.asarray(cluster)
    if (keys.shape != (n_rows,) or keys.dtype.kind not in "buifUS"
            or keys.dtype.kind in "buif" and not np.isfinite(keys).all()):
        raise ValueError("cluster must contain complete numeric or string IDs, one per level1 row")
    unique = np.unique(keys)
    if len(unique) != n_groups or n_groups < 2:
        raise ValueError("level2 must have one row per cluster and at least two clusters")
    ids = unique if cluster_ids is None else np.asarray(cluster_ids)
    if ids.shape != unique.shape or ids.dtype.kind not in "buifUS" or not np.array_equal(np.sort(ids), unique):
        raise ValueError("cluster_ids must match the distinct level1 cluster IDs exactly once")
    order = np.argsort(ids)
    return ids.copy(), order[np.searchsorted(ids[order], keys)]


def _coefficient_draw(basis, factor, response, root, rng):
    score = basis.T @ response
    noise = rng.standard_normal(score.shape) @ root.T
    return solve_triangular(factor, score + noise)


class _JomoClusterSampler:
    def __init__(self, y1, y2, group, fixed, random, fixed2, levels1, levels2, options, bounds, coefficient_update,
                 target1, target2):
        known1, known2 = np.isfinite(y1), np.isfinite(y2)
        legacy = options.residual_missing_pattern == "jomo-2.7-6"
        train1 = np.ones(len(y1), dtype=bool) if legacy else known1.any(axis=1)
        train_group = known2.any(axis=1)
        train_group[group[train1]] = True
        if not legacy and options.residual_covariance == "random":
            train1 = train_group[group]
        elif not legacy and options.residual_covariance == "fixed":
            train1 = np.isin(group, group[train1])
        self.train_group = train_group
        self.groups = int(train_group.sum())
        self.coefficient_update = coefficient_update
        group_ranks = np.cumsum(train_group) - 1
        self.train_cluster = group_ranks[group[train1]]
        self.fixed1, self.fixed2 = fixed[train1], fixed2[train_group]
        self.random, self.random_width = random[train1], random.shape[1]
        self.responses = _AugmentedResponses(y1[train1], self.fixed1, levels1, *bounds)
        self.cluster_responses = _AugmentedResponses(y2[train_group], self.fixed2, levels2, *bounds)
        self.width1, self.width2 = self.responses.size, self.cluster_responses.size
        self.width_b = self.width1 * self.random_width
        self.cross_random = _group_cross(self.random, self.train_cluster, self.groups)
        self.basis1, self.factor1 = np.linalg.qr(self.fixed1, mode="reduced")
        self.basis2, self.factor2 = np.linalg.qr(self.fixed2, mode="reduced")
        if options.residual_covariance == "common" and not self.responses.categorical and train1.sum() <= self.width1:
            raise ValueError("continuous level1 covariance needs more training rows than responses")
        self.residual_model = _ConstrainedResidual(
            self.width1, [block.indices for block in self.responses.categorical], len(self.responses.values),
        )
        self.joint_model = _ConstrainedResidual(
            self.width_b + self.width2, [self.width_b + block.indices for block in self.cluster_responses.categorical],
            self.groups,
        )
        self.residual_prior = _prior_scale(options.residual_prior_scale, self.width1, "residual_prior_scale")
        self.joint_prior = _prior_scale(options.random_prior_scale, self.width_b + self.width2, "random_prior_scale")

        self.predicted_rows = target1.any(axis=1)
        self.requested1, self.requested2 = target1[self.predicted_rows], target2
        self.predict_fixed = fixed[self.predicted_rows]
        self.predict_random = random[self.predicted_rows]
        self.predict_group = group[self.predicted_rows]
        self.fixed2_all = fixed2
        self.train_at_target = train1[self.predicted_rows]
        self.training_index = np.searchsorted(np.flatnonzero(train1), np.flatnonzero(self.predicted_rows & train1))
        expanded = np.repeat(known1[self.predicted_rows], self.responses.widths, axis=1)
        self.predict_patterns = _patterns(expanded, np.repeat(self.requested1, self.responses.widths, axis=1))
        self.residual_groups = None
        self.train_cache = self.predict_cache = None
        if options.residual_covariance != "common":
            geometry = _MultivariateRandomEffects(random, group, train1, self.predicted_rows, self.width1)
            self.residual_groups = _ClusterResidual(self.residual_model.initial, self.residual_model.entries,
                                                    bool(self.responses.categorical), geometry, options)
            self.residual_in_joint = np.unique(self.train_cluster)
            self.fixed_cross = _group_cross(self.fixed1, geometry.group, geometry.n_groups)
            if legacy:
                self.train_cache, self.predict_cache = _legacy_cache_groups(
                    self.responses.patterns, self.responses.expanded, self.predict_patterns, expanded, geometry.group,
                )

    def sample(self, y1, y2, m, burn_in, thin, rng):
        sigma, joint = self.residual_model.initial, self.joint_model.initial
        response, cluster_response = self.responses.values, self.cluster_responses.values
        beta = np.zeros((self.fixed1.shape[1], self.width1))
        beta2 = np.zeros((self.fixed2.shape[1], self.width2))
        b = np.zeros((self.groups, self.width_b))
        level1 = np.broadcast_to(y1, (m, *y1.shape)).copy()
        level2 = np.broadcast_to(y2, (m, *y2.shape)).copy()
        residual_identity = np.eye(self.width1)
        for iteration in range(burn_in + m * thin):
            if self.residual_groups is None:
                root = np.linalg.cholesky(sigma)
                precision = cho_solve((root, True), residual_identity)
                residual_covariance, covariance_group = sigma, None
            else:
                residual_covariance = self.residual_groups.covariance[:self.residual_groups.n_train]
                precision = np.linalg.inv(residual_covariance)
                covariance_group = self.residual_groups.train_group
            joint_precision = np.linalg.inv(joint)
            conditional_precision = joint_precision[self.width_b:, self.width_b:]
            conditional_covariance = np.linalg.inv(conditional_precision)
            relationship = np.linalg.solve(conditional_precision, joint_precision[self.width_b:, :self.width_b])
            location1 = self._random_location(b, self.train_cluster, self.random)
            location2 = b @ relationship.T
            self._augment(self.responses, self.fixed1 @ beta + location1, residual_covariance, precision, rng,
                          group=covariance_group, pattern_groups=self.train_cache)
            self._augment(self.cluster_responses, self.fixed2 @ beta2 - location2,
                          conditional_covariance, conditional_precision, rng,
                          bound_reference_only=self.residual_groups is not None)
            if self.factor1.size:
                if covariance_group is None:
                    beta = _coefficient_draw(self.basis1, self.factor1, response - location1, root, rng)
                else:
                    beta = _draw_fixed_coefficients(self.fixed1, self.fixed_cross, covariance_group,
                                                    precision, response - location1, rng)
            if self.factor2.size:
                if self.coefficient_update == "marginal":
                    cluster_root = np.linalg.cholesky(joint[self.width_b:, self.width_b:])
                    beta2 = _coefficient_draw(self.basis2, self.factor2, cluster_response, cluster_root, rng)
                else:
                    cluster_root = np.linalg.cholesky(conditional_covariance)
                    beta2 = _coefficient_draw(self.basis2, self.factor2, cluster_response + location2, cluster_root, rng)
            residual1 = response - self.fixed1 @ beta
            residual2 = cluster_response - self.fixed2 @ beta2
            b = self._draw_random_effects(residual1, residual2, precision, joint_precision, rng)
            residual1 -= self._random_location(b, self.train_cluster, self.random)
            if self.residual_groups is not None:
                self.residual_groups.draw(residual1, precision, rng)
            elif self.responses.categorical:
                self.residual_model.draw(sigma, residual1.T @ residual1, rng)
            else:
                sigma = _inverse_wishart(self.residual_prior + residual1.T @ residual1, len(response) - 1, rng)
            stacked = np.column_stack((b, residual2))
            cross = stacked.T @ stacked
            if self.cluster_responses.categorical:
                self.joint_model.draw(joint, cross, rng)
            else:
                joint = _inverse_wishart(self.joint_prior + cross, self.groups + len(joint), rng)
            step = iteration + 1 - burn_in
            if step > 0 and step % thin == 0:
                index = step // thin - 1
                self._save(level1[index], level2[index], beta, beta2, b, sigma, joint, rng)
        return level1, level2

    @staticmethod
    def _augment(responses, location, covariance, precision, rng, *, group=None, pattern_groups=None,
                 bound_reference_only=False):
        for block in responses.categorical:
            block.update(responses.values, location, precision, rng, group=group,
                         bound_reference_only=bound_reference_only)
        _update_cells(responses.values, location, covariance, responses.patterns, rng,
                      group=group, pattern_groups=pattern_groups)

    def _random_location(self, b, group, design):
        effects = b.reshape(len(b), self.width1, self.random_width)
        return np.einsum("nri,ni->nr", effects[group], design)

    def _draw_random_effects(self, residual1, residual2, precision, joint_precision, rng):
        if self.residual_groups is None:
            group_precision = np.einsum("pq,gij->gpiqj", precision, self.cross_random)
            weighted = np.einsum("np,pq->nq", residual1, precision)
        else:
            precisions = np.zeros((self.groups, self.width1, self.width1))
            precisions[self.residual_in_joint] = precision
            group_precision = np.einsum("gpq,gij->gpiqj", precisions, self.cross_random)
            weighted = np.einsum("np,npq->nq", residual1, precision[self.residual_groups.train_group])
        group_precision = group_precision.reshape(self.groups, self.width_b, self.width_b)
        group_precision += joint_precision[:self.width_b, :self.width_b]
        score = np.zeros((self.groups, self.width1, self.random_width))
        np.add.at(score, self.train_cluster, weighted[:, :, None] * self.random[:, None, :])
        right = score.reshape(self.groups, self.width_b) - residual2 @ joint_precision[:self.width_b, self.width_b:].T
        return _precision_normal(group_precision, right, rng)

    def _save(self, y1, y2, beta, beta2, b, sigma, joint, rng):
        group_count = len(self.train_group)
        effects = np.empty((group_count, self.width_b))
        effects[self.train_group] = b
        cluster_latent = np.empty((group_count, self.width2))
        cluster_latent[self.train_group] = self.cluster_responses.values
        unseen = ~self.train_group
        if unseen.any():
            sample = rng.standard_normal((unseen.sum(), len(joint))) @ np.linalg.cholesky(joint).T
            effects[unseen] = sample[:, :self.width_b]
            cluster_latent[unseen] = self.fixed2_all[unseen] @ beta2 + sample[:, self.width_b:]
        y2[self.requested2] = self.cluster_responses.decode(cluster_latent)[self.requested2]
        latent = np.zeros((len(self.predict_group), self.width1))
        latent[self.train_at_target] = self.responses.values[self.training_index]
        location = self.predict_fixed @ beta + self._random_location(effects, self.predict_group, self.predict_random)
        if self.residual_groups is None:
            covariance, covariance_group = sigma, None
        else:
            covariance, covariance_group = self.residual_groups.covariance, self.residual_groups.target_group
        _update_cells(latent, location, covariance, self.predict_patterns, rng,
                      group=covariance_group, pattern_groups=self.predict_cache)
        y1[self.predicted_rows] = np.where(self.requested1, self.responses.decode(latent), y1[self.predicted_rows])


def impute_jomo_cluster_responses(
    level1: ArrayLike,
    level2: ArrayLike,
    cluster: ArrayLike,
    *,
    cluster_ids: ArrayLike | None = None,
    fixed: ArrayLike | None = None,
    random: ArrayLike | None = None,
    cluster_fixed: ArrayLike | None = None,
    category_levels: Mapping[int, Sequence[float]] | None = None,
    cluster_category_levels: Mapping[int, Sequence[float]] | None = None,
    where: ArrayLike | None = None,
    cluster_where: ArrayLike | None = None,
    cluster_coefficient_update: Literal["conditional", "marginal"] | None = None,
    options: TwoLevelMixedJomoOptions = TwoLevelMixedJomoOptions(),
    m: int = 5,
    seed: int | None = None,
) -> JomoClusterImputations:
    """Impute continuous or nominal outcomes at both levels under a jomo model.

    ``level2`` has one row per cluster, in sorted ID order or in the order
    given by ``cluster_ids``. Explicit designs are complete and contain their
    own intercepts. Omitted designs use the intercept setting in ``options``.
    Category maps use zero-based indices at their respective levels.
    Optional masks select the missing cells to fill at either level.
    ``cluster_coefficient_update`` defaults to a conditional update for a
    common residual covariance and jomo2hr's marginal update otherwise.
    """
    m = _positive_integer(m, "m")
    thin, lower, upper = _sampler_settings(options)
    options = _mixed_options(options)
    coefficient_update = cluster_coefficient_update
    if coefficient_update is None:
        coefficient_update = "conditional" if options.residual_covariance == "common" else "marginal"
    if coefficient_update not in ("conditional", "marginal"):
        raise ValueError("cluster_coefficient_update must be conditional or marginal")
    y1, y2 = _response_matrix(level1, "level1"), _response_matrix(level2, "level2")
    ids, group = _group_indices(cluster, cluster_ids, len(y1), len(y2))
    fixed = _design_matrix(fixed, len(y1), options.intercept, "fixed")
    random = _design_matrix(random, len(y1), options.intercept, "random")
    cluster_fixed = _design_matrix(cluster_fixed, len(y2), options.intercept, "cluster_fixed")
    if not random.shape[1]:
        raise ValueError("at least one random effect is required")
    labels1 = _category_levels({} if category_levels is None else category_levels, y1.shape[1])
    labels2 = _category_levels({} if cluster_category_levels is None else cluster_category_levels, y2.shape[1])
    target1, target2 = _targets(y1, where, "where"), _targets(y2, cluster_where, "cluster_where")
    if not (target1.any() or target2.any()):
        return JomoClusterImputations(np.broadcast_to(y1, (m, *y1.shape)).copy(),
                                      np.broadcast_to(y2, (m, *y2.shape)).copy(), ids)
    sampler = _JomoClusterSampler(y1, y2, group, fixed, random, cluster_fixed, labels1, labels2,
                                  options, (lower, upper), coefficient_update, target1, target2)
    draws1, draws2 = sampler.sample(y1, y2, m, int(options.burn_in), thin, np.random.default_rng(seed))
    return JomoClusterImputations(draws1, draws2, ids)
