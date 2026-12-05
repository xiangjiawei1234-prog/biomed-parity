"""Residual covariance updates for heterogeneous two-level jomo models."""

from numbers import Real

import numpy as np
from scipy.special import gammaln
from ._multivariate_random_effects import _group_cross, _prior_scale
from .multilevel_imputation import _inverse_wishart


def _degrees(value, default, minimum, name):
    if value is None:
        return default
    if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
            or not np.isfinite(value) or value < minimum):
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return float(value)


class _ResidualHyperprior:
    def __init__(self, dimension, options):
        self.dimension = dimension
        self.gamma = dimension + 1
        self.initial_scale = _prior_scale(options.residual_prior_scale, dimension, "residual_prior_scale")
        self.inverse_scale = np.linalg.inv(self.initial_scale)
        self.df = _degrees(options.residual_df_start, dimension + 50, dimension, "residual_df_start")
        self.eta = _degrees(options.residual_df_prior, dimension, np.finfo(float).tiny, "residual_df_prior")
        self.offsets = np.arange(dimension) / 2

    def draw(self, precision, rng, *, scale_before_df=False):
        count = len(precision)
        rate = self.inverse_scale + precision.sum(axis=0)
        previous_scale = self._draw_scale(rate, count, rng) if scale_before_df else None
        log_rate = np.linalg.slogdet(rate)[1]
        slope = .5 * (np.linalg.slogdet(precision)[1].sum() - count * log_rate - 1)
        lower = np.log(2 * self.dimension)

        def log_density(transformed):
            if transformed < lower or transformed > 500:
                return -np.inf
            df = np.exp(transformed) - self.dimension
            prior = (self.eta / 2 - 1) * np.log(df) + df * slope
            normalizer = gammaln((count * df + self.gamma) / 2 - self.offsets).sum()
            conditional = gammaln(df / 2 - self.offsets).sum() * count
            return prior + normalizer - conditional + transformed

        # The default refreshes the scale after drawing the collapsed degrees of freedom.
        transformed = np.log(self.df + self.dimension)
        height = log_density(transformed) - rng.exponential()
        width = .35
        left = transformed - width * rng.random()
        right = left + width
        left_steps = rng.integers(32)
        right_steps = 31 - left_steps
        for _ in range(left_steps):
            if log_density(left) <= height:
                break
            left -= width
        for _ in range(right_steps):
            if log_density(right) <= height:
                break
            right += width
        while True:
            proposal = rng.uniform(left, right)
            if log_density(proposal) >= height:
                self.df = np.exp(proposal) - self.dimension
                break
            if proposal < transformed:
                left = proposal
            else:
                right = proposal
        return self._draw_scale(rate, count, rng) if previous_scale is None else previous_scale

    def _draw_scale(self, rate, count, rng):
        factor = np.linalg.cholesky(rate)
        triangular = np.zeros_like(rate)
        off_diagonal = np.tril_indices(self.dimension, -1)
        triangular[off_diagonal] = rng.standard_normal(len(off_diagonal[0]))
        np.fill_diagonal(triangular, np.sqrt(rng.chisquare(count * self.df + self.gamma - 2 * self.offsets)))
        root = np.linalg.solve(factor.T, triangular)
        return root @ root.T


def _log_conditional(covariance, cross, exponent, log_det):
    trace = np.trace(np.linalg.solve(covariance, cross), axis1=-2, axis2=-1)
    return -.5 * (trace + exponent * log_det)


class _ClusterResidual:
    def __init__(self, initial, entries, constrained, groups, options):
        self.entries = entries
        self.constrained = constrained
        self.train_group = groups.group
        self.n_train = groups.n_groups
        unseen = ~groups.target_seen
        count = self.n_train + unseen.sum()
        self.covariance = np.broadcast_to(initial, (count, *initial.shape)).copy()
        self.n = np.bincount(self.train_group, minlength=count)
        self.relative_diagonal_sd = np.sqrt(11.6 / np.where(self.n > 0, self.n, initial.shape[0]))
        self.hyperprior = None
        self.scale = None
        if options.residual_covariance == "random":
            self.hyperprior = _ResidualHyperprior(initial.shape[0], options)
        elif unseen.any() and entries:
            raise ValueError("fixed residual covariance requires eligible observations in each target cluster")
        elif not constrained:
            if np.any(self.n < initial.shape[0]):
                raise ValueError("fixed continuous residual covariance requires at least as many training rows as responses in each cluster")
            self.scale = _prior_scale(options.residual_prior_scale, initial.shape[0], "residual_prior_scale")
        target = np.empty(groups.target_count, dtype=np.intp)
        target[groups.target_seen] = groups.target_locations
        target[unseen] = np.arange(self.n_train, count)
        self.target_group = target[groups.predict_group]

    def draw(self, error, precision, rng, *, scale_before_df=False):
        cross = _group_cross(error, self.train_group, len(self.n))
        df = self.n
        if self.hyperprior is not None:
            cross += self.hyperprior.draw(precision, rng, scale_before_df=scale_before_df)
            df = df + self.hyperprior.df
        elif self.scale is not None:
            cross += self.scale
        if self.constrained:
            exponent = df if self.hyperprior is None else df + self.covariance.shape[-1] + 1
            self._draw_constrained(cross, exponent, rng)
        else:
            for group, (scale, degrees) in enumerate(zip(cross, df, strict=True)):
                self.covariance[group] = _inverse_wishart(scale, degrees, rng)

    def _draw_constrained(self, cross, exponent, rng):
        covariance = self.covariance
        _, log_det = np.linalg.slogdet(covariance)
        current = _log_conditional(covariance, cross, exponent, log_det)
        for i, j in self.entries:
            old = covariance[:, i, j].copy()
            sd = old * self.relative_diagonal_sd if i == j else .1 * np.sqrt(covariance[:, i, i] * covariance[:, j, j])
            remaining = np.arange(len(old))
            for _ in range(100):
                candidate = rng.normal(old[remaining], sd[remaining])
                covariance[remaining, i, j] = covariance[remaining, j, i] = candidate
                sign, log_det = np.linalg.slogdet(covariance[remaining])
                # A symmetric change to one unique entry can add at most one nonpositive eigenvalue.
                positive = sign > 0
                eligible = remaining[positive]
                if eligible.size:
                    proposal = _log_conditional(covariance[eligible], cross[eligible], exponent[eligible], log_det[positive])
                    accept = -rng.exponential(size=len(eligible)) < proposal - current[eligible]
                    current[eligible[accept]] = proposal[accept]
                    rejected = eligible[~accept]
                    covariance[rejected, i, j] = covariance[rejected, j, i] = old[rejected]
                remaining = remaining[~positive]
                if not remaining.size:
                    break
            covariance[remaining, i, j] = covariance[remaining, j, i] = old[remaining]
