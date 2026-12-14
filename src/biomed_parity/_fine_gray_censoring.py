"""Breslow censoring weights and their score correction for Fine-Gray."""

import numpy as np

from ._cox import _RiskSets, _fit_likelihood


class CoxCensoring:
    """Common censoring slopes and separate baseline hazards by group."""

    def __init__(self, time, censored, competing, groups, design):
        if len(design) != len(time):
            raise ValueError("censoring_covariates must have one row per observation")
        scale = design.std(axis=0)
        if np.any(scale == 0):
            raise ValueError("censoring_covariates must omit constant columns")
        design = (design - design.mean(axis=0)) / scale
        if not censored.any():
            raise ValueError("Cox censoring requires observed censoring events")
        size, dimension = design.shape
        partitions = np.split(np.argsort(groups, kind="stable"), np.cumsum(np.bincount(groups))[:-1])
        unit = np.ones(size)
        sets = [_RiskSets.build(time, censored, design, unit, rows) for rows in partitions]
        beta, _, _, inverse = _fit_likelihood(sets, dimension, "breslow")
        self.coefficients = beta / scale
        self.strata = [_Baseline(time, censored, competing, design, beta, rows) for rows in partitions]
        self.influence = np.empty_like(design)
        for group in self.strata:
            self.influence[group.rows] = np.einsum("ij,jk->ik", group.scores, inverse)


class _Baseline:
    def __init__(self, time, censored, competing, design, beta, rows):
        self.rows = rows
        self.times, idx = np.unique(time[rows], return_inverse=True)
        self.idx = idx.reshape(-1)
        self.censor = censored[rows]
        self.design = design[rows]
        self.prior = np.flatnonzero(competing[rows])
        eta = np.einsum("ij,j->i", self.design, beta)
        self.risk = np.exp(eta - eta.max())
        if not np.all(self.risk > 0):
            raise ValueError("censoring risk underflow")
        mass = np.bincount(self.idx, weights=self.risk)
        self.denominator = mass[::-1].cumsum()[::-1]
        weighted = np.zeros((len(mass), len(beta)))
        np.add.at(weighted, self.idx, self.risk[:, None] * self.design)
        mean = weighted[::-1].cumsum(axis=0)[::-1] / self.denominator[:, None]
        self.jump = np.bincount(self.idx[self.censor], minlength=len(mass)) / self.denominator
        self.hazard = self.jump.cumsum()
        self.integrated_mean = (mean * self.jump[:, None]).cumsum(axis=0)
        self.scores = (self.design - mean[self.idx]) * self.censor[:, None] - self.risk[:, None] * (
            self.design * self.hazard[self.idx, None] - self.integrated_mean[self.idx]
        )

    def interval(self, time):
        # wtcrsk evaluates censoring survival after jumps at both endpoints.
        end = np.searchsorted(self.times, time, side="right") - 1
        prior = self.prior[self.times[self.idx[self.prior]] < time]
        start = self.idx[prior]
        return prior, start, end, self.hazard[end] - self.hazard[start]

    def apply(self, log_weight, time):
        prior, _, _, increment = self.interval(time)
        log_weight[self.rows[prior]] -= self.risk[prior] * increment

    def accumulate(self, time, terms, changes, derivative):
        prior, start, end, increment = self.interval(time)
        if not prior.size:
            return
        contribution = terms[self.rows[prior]] * self.risk[prior, None]
        # The baseline perturbation applies over (competing time, target time].
        np.add.at(changes, start + 1, contribution)
        changes[end + 1] -= contribution.sum(axis=0)
        gradient = self.design[prior] * increment[:, None] - (
            self.integrated_mean[end] - self.integrated_mean[start])
        derivative += np.einsum("ij,ik->jk", gradient, contribution)

    def correction(self, changes):
        exposure = changes[:-1].cumsum(axis=0) / self.denominator[:, None]
        drift = (exposure * self.jump[:, None]).cumsum(axis=0)
        return self.censor[:, None] * exposure[self.idx] - self.risk[:, None] * drift[self.idx]


class KaplanMeierCensoring:
    """Case-weight derivatives of group-specific product-limit estimates."""

    def __init__(self, model):
        self.strata = [_ProductLimit(model, g) for g in model.strata if len(g.competitors)]
        self.coefficients = np.empty(0)
        self.influence = np.empty((len(model.x), 0))


class _ProductLimit:
    def __init__(self, model, group):
        self.rows = group.rows
        self.idx = group.local
        self.times = model.times[group.positions]
        self.censor = model.censor[self.rows]
        self.risk = group.risk
        self.censored = group.censored
        self.competitors = group.competitors
        self.observed = self.times[group.competing_local]
        self.denominator = group.at_observation[group.competing_local]
        self.knots = model.times
        self.steps = group.steps
        self.values = group.values
        self.start = self._limit(self.observed)

    def _limit(self, time):
        return np.searchsorted(self.times, time * (1 - 100 * np.finfo(float).eps), side="right")

    def apply(self, log_weight, time):
        knot = np.searchsorted(self.knots, time)
        survival = self.values[np.searchsorted(self.steps, knot, side="right") - 1]
        mask = self.observed < time
        rows = self.competitors[mask]
        if survival == 0:
            log_weight[rows] = -np.inf
        else:
            log_weight[rows] += np.log(survival / self.denominator[mask])

    def accumulate(self, time, terms, changes, derivative):
        # G(t-)/G(s-) contains the jumps at s but excludes those at t.
        mask = self.observed < time
        contribution = terms[self.competitors[mask]]
        np.add.at(changes, self.start[mask], contribution)
        changes[self._limit(time)] -= contribution.sum(axis=0)

    def correction(self, changes):
        # Differentiate -log(1 - d/Y) including tied censoring jumps.
        exposure = changes[:-1].cumsum(axis=0)
        remaining = (self.risk - self.censored)[:, None]
        impact = np.divide(exposure, remaining, where=remaining > 0, out=np.zeros_like(exposure))
        drift = np.cumsum(impact * (self.censored / self.risk)[:, None], axis=0)
        return self.censor[:, None] * impact[self.idx] - drift[self.idx]
