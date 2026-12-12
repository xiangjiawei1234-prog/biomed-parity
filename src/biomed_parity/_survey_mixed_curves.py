"""Design linearization for mixed Cox survival at fixed covariance scales."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from ._coxme_survival import _predict_marginal_survival, _predict_survival
from ._coxme_uncertainty import _curve_limits
from ._survey_taylor import _recursive_variance


def _multistage_variance(block, *, rows, sampling, brewer):
    padded = np.zeros((len(rows), block.shape[1]))
    padded[rows] = block
    return _recursive_variance(padded, *sampling, brewer_pps=brewer)


def _two_phase_variance(block, *, units, sample):
    first, second = sample.covariances(block, units=units)
    return first + second


def _pps_variance(block, *, units, factors):
    aggregate = np.zeros((len(factors), block.shape[1]))
    np.add.at(aggregate, units, block)
    return np.einsum("ip,ij,jq->pq", aggregate, factors, aggregate)


def _approximate_pps(units, marginal, strata, labels, method, psum, variance):
    """Apply one-stage Overton or Hartley-Rao factors without a dense PSU matrix."""
    if psum is not None:
        if method != "HR":
            raise ValueError("hr_psum requires the HR approximation")
        if isinstance(psum, Mapping):
            if set(psum) != set(labels):
                raise ValueError("hr_psum must cover each sampling stratum")
            psum = [psum[label] for label in labels]
        else:
            psum = [psum]
        psum = np.asarray(psum)
        if (psum.shape != (len(labels),) or psum.dtype.kind not in "iuf" or
                not np.isfinite(psum).all() or np.any((psum <= 0) | (psum > 1))):
            raise ValueError("hr_psum requires a value in (0, 1] per stratum")

    parts = []
    order = np.lexsort((marginal, strata))
    for g, rows in enumerate(np.split(order, np.cumsum(np.bincount(strata))[:-1])):
        prob = marginal[rows]
        n = len(prob)
        lo = hi = None
        if method == "overton":
            # Off-diagonal D_ij = a_i + a_j.
            a = (prob - 1) / (2 * max(n - 1, 1))
        else:
            bar = prob.mean() if psum is None else psum[g]
            a = (prob - (1 + bar) / 2) / max(n - 1, 1)
            # survey 4.5 sets off-diagonal factors to zero when pi_i + pi_j
            # rounds to exactly one. Bracket ties using the same addition.
            lo = np.array([bisect_left(prob, 1., key=lambda q: q + v) for v in prob])
            hi = np.array([bisect_right(prob, 1., key=lambda q: q + v) for v in prob])
        parts.append((rows, prob, a, lo, hi))

    def covariance(block):
        aggregate = np.zeros((len(marginal), block.shape[1]))
        np.add.at(aggregate, units, block)
        result = np.zeros((block.shape[1], block.shape[1]))
        for rows, prob, a, lo, hi in parts:
            x = aggregate[rows]
            # Include row sums in the same pass for Yates-Grundy centering.
            y = np.column_stack((x, np.ones(len(rows))))
            weighted = y * a[:, None]
            product = a[:, None] * y.sum(axis=0) + weighted.sum(axis=0)
            diagonal = 1 - prob - 2 * a
            if lo is not None and np.any(hi > lo):
                prefix = np.vstack((np.zeros(y.shape[1]), np.cumsum(y, axis=0)))
                sums = np.vstack((np.zeros(y.shape[1]), np.cumsum(weighted, axis=0)))
                product -= a[:, None] * (prefix[hi] - prefix[lo]) + (sums[hi] - sums[lo])
                diagonal[prob == .5] = .5
            product += diagonal[:, None] * y
            transformed = product[:, :-1]
            if variance == "YG":
                transformed = transformed - product[:, -1:] * x
            result += np.einsum("ni,nj->ij", x, transformed)
        return result

    return covariance


def _jump_gradients(risk, linear, ties):
    """Log jump derivatives with respect to log weights at fixed coefficients."""
    log_risk = linear[risk.order] + np.log(risk.weights)
    for index, deaths, denominators in risk.event_log_denominators(log_risk[:, None], ties):
        end = risk.starts[index + 1]
        active = np.arange(end)
        if risk.entry is not None:
            active = active[risk.entry.first_excluded_group[:end] > index]
        log_d = denominators[:, 0]
        # Each tied substep contributes in proportion to its inverse denominator.
        weights = -2 * log_d - logsumexp(-log_d)
        gradient = np.zeros(len(risk.order))
        gradient[active] = -np.exp(log_risk[active] + logsumexp(weights))
        gradient[deaths] += risk.weights[deaths] / risk.weights[deaths].sum()
        if len(weights) > 1:
            fractions = np.arange(1, len(weights)) / len(weights)
            discount = logsumexp(weights[1:] + np.log(fractions))
            gradient[deaths] += np.exp(log_risk[deaths] + discount)
        yield gradient


@dataclass(frozen=True)
class _TaylorCurves:
    risks: tuple
    ties: str
    joint: np.ndarray
    covariance: Callable[[np.ndarray], np.ndarray]

    def predict(self, fit, method, times, covariates, level, *, cluster=None, random_design=None,
                strata=None, offset=0., entry=None, **options):
        if method == "predict_survival":
            return _predict_survival(fit, times, covariates, cluster, random_design, strata, offset, entry,
                                     level, interval_fn=self.intervals, **options)
        return _predict_marginal_survival(
            fit, times, covariates, options.pop("random_variance", None), cluster, random_design, strata,
            offset, entry, options.pop("quadrature_order", 192), level, interval_fn=self.intervals, **options,
        )

    def intervals(self, fit, grid, codes, left, design, log_baseline, log_hazard, level, sensitivities=None):
        log_se = np.full_like(log_hazard, -np.inf)
        for code in np.unique(codes):
            base = fit.baseline[code]
            risk = self.risks[code]
            stops = np.searchsorted(base.times, grid, side="right")
            selected = np.flatnonzero(codes == code)
            starts = np.zeros(len(codes), dtype=int) if left is None else np.searchsorted(base.times, left, side="right")
            # Retain only requested endpoints. Work backwards so even a very
            # small post-entry increment is accumulated without subtraction.
            for row in selected:
                start = starts[row]
                ends = np.unique(stops[stops > start])
                if not len(ends):
                    continue
                gradients = _jump_gradients(risk, fit.risk_linear_predictor, self.ties)
                prior = np.zeros(len(risk.order))
                follow = np.zeros((len(risk.order), len(ends)))
                first = np.array([np.flatnonzero(stops == end)[0] for end in ends])
                log_total = log_baseline[row, first]
                for j, derivative in zip(range(len(base.times) - 1, -1, -1), gradients, strict=True):
                    jump = base._moments.log_jumps[j]
                    if j < start:
                        prior += derivative * np.exp(jump - base.log_cumulative_hazard[start - 1])
                    else:
                        column = np.searchsorted(ends, j, side="right")
                        if column < len(ends):
                            follow[:, column] += derivative * np.exp(jump - log_total[column])
                for column in range(1, len(ends)):
                    share = np.exp(log_total[column - 1] - log_total[column])
                    follow[:, column] += follow[:, column - 1] * share
                _, mean = base._moments.interval_statistics(base.log_cumulative_hazard, start, ends)
                influence = np.einsum("ni,ki->nk", self.joint, design[row] - mean)
                influence[risk.order] += follow
                if sensitivities is not None:
                    post, pre = sensitivities
                    influence *= post[row, first]
                    if start:
                        contrast = design[row] - base._moments.cumulative_risk_mean[start - 1]
                        initial = np.einsum("ni,i->n", self.joint, contrast)
                        initial[risk.order] += prior
                        influence += initial[:, None] * pre[row, first]
                for i in range(0, len(ends), 32):
                    block = influence[:, i:i + 32]
                    variance = self.covariance(block)
                    if np.any(variance.diagonal() < -1e-12):
                        raise ArithmeticError("negative sampling variance for mixed Cox survival")
                    with np.errstate(divide="ignore"):
                        values = .5 * np.log(np.maximum(0., variance.diagonal()))
                    for end, value in zip(ends[i:i + 32], values, strict=True):
                        log_se[row, stops == end] = value
        return _curve_limits(log_hazard, log_se, level)
