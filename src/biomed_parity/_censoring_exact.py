"""Analytic derivative of the weighted Efron reverse Cox censoring model."""

from dataclasses import dataclass

import numpy as np

from ._censoring import _CensoringCox, _CensoringCoxStratum, _reverse_sum
from ._cox import _RiskSets, _fit_likelihood


@dataclass(frozen=True)
class _EfronHazardDerivative:
    event_average: np.ndarray
    risk_decay: np.ndarray
    tied_event_discount: np.ndarray
    hazard_covariate: np.ndarray

    @classmethod
    def build(cls, baseline):
        count = len(baseline.knots)
        position = baseline.time_index
        event = baseline.censored
        risk = baseline.relative_risk
        deaths = np.bincount(position[event], minlength=count)
        death_risk = np.bincount(position[event], weights=risk[event], minlength=count)
        death_covariates = np.zeros_like(baseline.risk_mean)
        np.add.at(death_covariates, position[event], risk[event, None] * baseline.design[event])

        event_average = np.where(deaths > 0, baseline.inverse_risk_set, 0.)
        risk_decay = event_average**2
        tied_event_discount = np.zeros(count)
        hazard_covariate = event_average[:, None] * baseline.risk_mean
        for knot in np.flatnonzero(deaths > 1):
            fraction = np.arange(deaths[knot]) / deaths[knot]
            inverse = baseline.inverse_risk_set[knot]
            retained = 1 - fraction * (death_risk[knot] * inverse)
            increment = inverse / retained
            means = (baseline.risk_mean[knot] - fraction[:, None] *
                     (death_covariates[knot] * inverse)) / retained[:, None]
            # Multipliers on the average event weight and on the two risk-sum derivatives.
            event_average[knot] = increment.mean()
            squared = increment**2
            risk_decay[knot] = squared.sum()
            tied_event_discount[knot] = np.dot(fraction, squared)
            hazard_covariate[knot] = np.einsum("i,ij->j", increment, means)
        return cls(event_average, risk_decay, tied_event_discount, hazard_covariate)

    def propagate(self, baseline, sensitivity, indices):
        risk = baseline.relative_risk
        position = baseline.time_index
        row_weight = sensitivity * risk
        end_mass = np.bincount(indices, weights=row_weight, minlength=len(baseline.knots) + 1)
        tail = _reverse_sum(end_mass[1:])
        directly = baseline.censored * (tail[position] * (
            self.event_average[position] + risk * self.tied_event_discount[position]
        ))
        directly -= risk * np.cumsum(tail * self.risk_decay)[position]
        gradient = np.einsum("i,ij->j", row_weight * baseline.cumulative_hazard[indices], baseline.design)
        gradient -= np.einsum("i,ij->j", tail, self.hazard_covariate)
        return directly, gradient


@dataclass(frozen=True)
class _ExactCensoringCox(_CensoringCox):
    """Reverse Cox predictions and their derivatives under Efron case weights."""

    hazard_derivatives: tuple[_EfronHazardDerivative, ...]

    @classmethod
    def fit(cls, times, censored, covariates, strata):
        rows_by_stratum = tuple(np.flatnonzero(strata == level) for level in np.unique(strata))
        scale = covariates.std(axis=0)
        if np.any(scale == 0):
            raise ValueError("censoring_covariates must be nonconstant and omit an intercept")
        design = (covariates - covariates.mean(axis=0)) / scale
        dimension = design.shape[1]
        if dimension and np.linalg.matrix_rank(design) != dimension:
            raise ValueError("censoring_covariates must have full column rank")
        coefficient_influence = np.zeros((len(times), dimension))
        beta = np.zeros(dimension)
        if dimension and censored.any():
            weights = np.ones(len(times))
            sets = [_RiskSets.build(times, censored, design, weights, rows) for rows in rows_by_stratum]
            beta, _, _, inverse_information = _fit_likelihood(sets, dimension, "efron")
            for subset in sets:
                score = subset.evaluate(beta, "efron", linearize=True)
                coefficient_influence[subset.order] = np.einsum("ij,kj->ik", score, inverse_information)

        baselines = tuple(_CensoringCoxStratum.fit(times, censored, design, beta, rows)
                          for rows in rows_by_stratum)
        derivatives = tuple(_EfronHazardDerivative.build(baseline) for baseline in baselines)
        return cls(baselines, coefficient_influence, derivatives)

    def sampling_influence(self, sensitivity, query_indices):
        """Return the per-case derivative of a linear combination of log IPCWs."""
        direct = np.empty(len(sensitivity))
        gradient = np.zeros(self.coefficient_influence.shape[1])
        for baseline, derivative, query in zip(self.strata, self.hazard_derivatives, query_indices, strict=True):
            direct[baseline.rows], local_gradient = derivative.propagate(baseline, sensitivity[baseline.rows], query)
            gradient += local_gradient
        return direct + np.einsum("ij,j->i", self.coefficient_influence, gradient)
