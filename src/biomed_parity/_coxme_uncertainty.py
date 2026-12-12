"""Model-based pointwise uncertainty for conditional Cox survival."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp, ndtri


@dataclass(frozen=True)
class _BaselineMoments:
    log_jumps: NDArray[np.float64]
    log_variances: NDArray[np.float64]
    risk_means: NDArray[np.float64]
    log_cumulative_variance: NDArray[np.float64]
    cumulative_risk_mean: NDArray[np.float64]

    @classmethod
    def from_jumps(cls, log_jumps, log_variances, risk_means, log_cumulative):
        cumulative_mean = risk_means.copy()
        for i in range(1, len(log_jumps)):
            fraction = np.exp(log_jumps[i] - log_cumulative[i])
            cumulative_mean[i] = (1 - fraction) * cumulative_mean[i - 1] + fraction * risk_means[i]
        return cls(log_jumps, log_variances, risk_means, np.logaddexp.accumulate(log_variances), cumulative_mean)

    def interval_statistics(self, log_cumulative, start, stops):
        """Return log variance and averaged risk design for nonempty event intervals."""
        end = stops - 1
        prior = start - 1
        log_variance = self.log_cumulative_variance[end].copy()
        risk_mean = self.cumulative_risk_mean[end].copy()
        if not start:
            return log_variance, risk_mean

        hazard_gap = log_cumulative[end] - log_cumulative[prior]
        var_gap = log_variance - self.log_cumulative_variance[prior]
        stable = (hazard_gap > 1e-3) & (var_gap > 1e-3)
        gap = -hazard_gap[stable]
        share = np.exp(gap) / -np.expm1(gap)
        risk_mean[stable] += (risk_mean[stable] - self.cumulative_risk_mean[prior]) * share[:, None]
        log_variance[stable] += np.log(-np.expm1(-var_gap[stable]))
        for i in np.flatnonzero(~stable):
            interval = slice(start, stops[i])
            jumps = self.log_jumps[interval]
            log_variance[i] = logsumexp(self.log_variances[interval])
            risk_mean[i] = np.einsum("i,ij->j", np.exp(jumps - logsumexp(jumps)), self.risk_means[interval])
        return log_variance, risk_mean


def _event_moments(risk, log_risk, ties):
    """Yield each baseline jump, variance jump, and its risk-weighted design."""
    design = risk.design
    log_weights = log_risk[:, 0]
    shift = np.max(log_weights)
    row_weights = np.exp(log_weights - shift)
    first_moments = row_weights[:, None] * design
    cumulative = np.cumsum(first_moments, axis=0)
    if risk.entry is not None:
        removed = risk.entry.descending_rows
        leaving = np.cumsum(first_moments[removed], axis=0)
        cumulative_mass = np.cumsum(row_weights)
    for index, deaths, log_denominators in risk.event_log_denominators(log_risk, ties):
        end = risk.starts[index + 1]
        denominators = log_denominators[:, 0]
        log_death_weight = np.log(risk.weights[deaths].sum()) - np.log(len(denominators))
        inverse_total = logsumexp(-denominators)
        log_jump = log_death_weight + inverse_total
        log_variance = log_death_weight + logsumexp(-2 * denominators)

        removed_count = 0 if risk.entry is None else risk.entry.removed_offsets[index + 1]
        centered = denominators - shift
        if centered[0] < -600 or (removed_count and centered[0] < np.log(cumulative_mass[end - 1]) - 6.9):
            active = slice(end) if not removed_count else np.flatnonzero(risk.entry.first_excluded_group[:end] > index)
            center = denominators[0]
            first = np.einsum("i,ij->j", np.exp(log_weights[active] - center), design[active])
            death_first = np.einsum("i,ij->j", np.exp(log_weights[deaths] - center), design[deaths])
            centered = denominators - center
        else:
            first = cumulative[end - 1]
            if removed_count:
                first = first - leaving[removed_count - 1]
            death_first = first_moments[deaths].sum(axis=0)
        fractions = np.arange(len(denominators)) / len(denominators)
        means = (first - fractions[:, None] * death_first) * np.exp(-centered[:, None])
        mean = np.einsum("i,ij->j", np.exp(-denominators - inverse_total), means)
        yield risk.order[risk.starts[index]], log_jump, log_variance, mean


def _curve_intervals(fit, grid, codes, left, design, log_baseline, log_hazard, level, sensitivities=None):
    if not np.isfinite(level) or not 0 < level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    covariance = fit.joint_covariance
    if covariance is None:
        raise ValueError("the fitted model has no covariance for survival intervals")
    log_relative_se = np.full_like(log_hazard, -np.inf)
    for code in np.unique(codes):
        base = fit.baseline[code]
        stops = np.searchsorted(base.times, grid, side="right")
        for row in np.flatnonzero(codes == code):
            start = 0 if left is None else np.searchsorted(base.times, left[row], side="right")
            positive = stops > start
            log_variance, mean = base._moments.interval_statistics(base.log_cumulative_hazard, start, stops[positive])
            gradient = design[row] - mean
            log_noise = log_variance - 2 * log_baseline[row, positive]
            if sensitivities is not None:
                post, pre = (weights[row, positive] for weights in sensitivities)
                gradient *= post[:, None]
                with np.errstate(divide="ignore"):
                    log_noise += 2 * np.log(post)
                if start:
                    # Entry and follow-up share the same pre-entry baseline jumps.
                    prior_mean = base._moments.cumulative_risk_mean[start - 1]
                    gradient += pre[:, None] * (design[row] - prior_mean)
                    prior_noise = (base._moments.log_cumulative_variance[start - 1]
                                   - 2 * base.log_cumulative_hazard[start - 1])
                    with np.errstate(divide="ignore"):
                        log_noise = np.logaddexp(log_noise, prior_noise + 2 * np.log(np.abs(pre)))
            coefficient_variance = np.maximum(0., np.einsum("ni,ij,nj->n", gradient, covariance, gradient))
            with np.errstate(divide="ignore"):
                log_relative_se[row, positive] = .5 * np.logaddexp(log_noise, np.log(coefficient_variance))
    return _curve_limits(log_hazard, log_relative_se, level)


def _curve_limits(log_hazard, log_relative_se, level):
    critical = -ndtri((1 - level) / 2)
    with np.errstate(over="ignore", under="ignore"):
        radius = np.exp(log_relative_se + np.log(critical))
        cumulative = np.exp(log_hazard)
        log_se = log_hazard + log_relative_se
        hazard_se = np.exp(log_se)
        survival_se = np.exp(np.where(np.isposinf(cumulative), -np.inf, log_se) - cumulative)
        lower = np.exp(-np.exp(log_hazard + radius))
        upper = np.exp(-np.exp(log_hazard - radius))
    return hazard_se, survival_se, lower, upper
