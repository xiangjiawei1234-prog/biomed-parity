"""Joint Gaussian covariate state for row and cluster levels in SMC imputation."""

import numpy as np

from ._multivariate_random_effects import _prior_scale
from .multilevel_imputation import _inverse_wishart, _precision_normal
from .multilevel_mixed_jomo import _AugmentedResponses, _ConstrainedResidual


class _ClusterCovariates:
    def __init__(self, values, levels, row_width, prior_scale):
        self.observed = values
        groups = len(values)
        self.responses = _AugmentedResponses(values, np.ones((groups, 1)), levels, -np.inf, np.inf)
        self.values = self.responses.values
        self.unknown = []
        for column, known in enumerate(self.responses.expanded.T):
            self.values[~known, column] = self.values[known, column].mean()
            if not known.all():
                self.unknown.append((column, np.flatnonzero(~known)))
        size = row_width + self.responses.size
        categorical = [row_width + block.indices for block in self.responses.categorical]
        self.model = _ConstrainedResidual(size, categorical, groups)
        self.covariance = self.model.initial
        self.precision = np.linalg.inv(self.covariance)
        self.prior = _prior_scale(prior_scale, size, "covariate_random_prior_scale")
        self.row_width = row_width
        self.mean = np.zeros(self.responses.size)

    def completed(self):
        return np.where(np.isnan(self.observed), self.responses.decode(self.values), self.observed)

    def conditional(self, effects):
        block = self.precision[self.row_width:, self.row_width:]
        cross = self.precision[self.row_width:, :self.row_width]
        shift = np.einsum("gi,ji->gj", effects, np.linalg.solve(block, cross))
        return self.mean - shift, shift, block

    def update_observed(self, effects, coefficient_update, rng):
        location, shift, block = self.conditional(effects)
        for category in self.responses.categorical:
            category.update(self.values, location, block, rng)
        groups = len(effects)
        if coefficient_update == "marginal":
            root = np.linalg.cholesky(self.covariance[self.row_width:, self.row_width:])
            noise = np.einsum("ij,j->i", root, rng.standard_normal(len(root))) / np.sqrt(groups)
            self.mean = self.values.mean(axis=0) + noise
        else:
            mean_score = np.einsum("i,ij->j", (self.values + shift).sum(axis=0), block)
            self.mean = _precision_normal(groups * block, mean_score, rng)

    def draw_effects(self, response, precision, group_precision, groups, rng):
        if precision.ndim == 2:
            weighted = np.einsum("ni,ij->nj", response, precision)
        else:
            weighted = np.einsum("ni,nij->nj", response, precision[groups.group])
        score = np.zeros((groups.n_groups, self.row_width))
        np.add.at(score, groups.group, weighted)
        group_precision += self.precision[:self.row_width, :self.row_width]
        cross = self.precision[:self.row_width, self.row_width:]
        score -= np.einsum("gj,ij->gi", self.values - self.mean, cross)
        effects = _precision_normal(group_precision, score, rng)
        joint = np.column_stack((effects, self.values - self.mean))
        scatter = np.einsum("gi,gj->ij", joint, joint)
        if self.responses.categorical:
            self.model.draw(self.covariance, scatter, rng)
        else:
            self.covariance = _inverse_wishart(self.prior + scatter, len(effects) + len(self.covariance), rng)
        self.precision = np.linalg.inv(self.covariance)
        return effects[..., None]
