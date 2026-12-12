"""Baseline hazards and survival prediction for fitted mixed Cox models."""

from dataclasses import dataclass, field
from functools import lru_cache
from math import exp, expm1, log
from numbers import Integral

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.special import logsumexp, roots_hermitenorm, wrightomega

from ._coxme_uncertainty import _BaselineMoments, _curve_intervals, _event_moments
from ._survival_inputs import _numeric_vector


@dataclass(frozen=True)
class CoxCovarianceBaseline:
    """Estimated log cumulative baseline hazard at stratum event times."""

    stratum: object
    times: NDArray[np.float64]
    log_cumulative_hazard: NDArray[np.float64]
    _moments: _BaselineMoments | None = field(default=None, repr=False)

    @property
    def cumulative_hazard(self) -> NDArray[np.float64]:
        with np.errstate(over="ignore", under="ignore"):
            return np.exp(self.log_cumulative_hazard)

    def _at(self, times):
        position = np.searchsorted(self.times, times, side="right")
        return np.r_[-np.inf, self.log_cumulative_hazard][position]

    def _between(self, times, entry):
        after = np.broadcast_to(self._at(times), (len(entry), len(times)))
        before = self._at(entry)
        result = _interval_log_hazard(after, before)
        if self._moments is not None:
            stops = np.searchsorted(self.times, times, side="right")
            starts = np.searchsorted(self.times, entry, side="right")
            short = (stops > starts[:, None]) & (after <= before[:, None] + 1e-3)
            for row, column in zip(*np.nonzero(short)):
                result[row, column] = logsumexp(self._moments.log_jumps[starts[row]:stops[column]])
        return result


@dataclass(frozen=True)
class CoxCovariancePrediction:
    """Survival and cumulative hazard for each profile and time."""

    times: NDArray[np.float64]
    survival: NDArray[np.float64]
    cumulative_hazard: NDArray[np.float64]
    linear_predictor: NDArray[np.float64]
    cumulative_hazard_se: NDArray[np.float64] | None = None
    survival_se: NDArray[np.float64] | None = None
    lower: NDArray[np.float64] | None = None
    upper: NDArray[np.float64] | None = None


def _fit_baseline(time, eta, risk_sets, labels, ties):
    baseline = []
    for label, risk in zip(labels, risk_sets, strict=True):
        log_risk = eta[risk.order, None] + np.log(risk.weights[:, None])
        jumps = list(_event_moments(risk, log_risk, ties))[::-1]
        indices, log_jumps, log_variances, means = zip(*jumps) if jumps else ((), (), (), ())
        log_jumps = np.asarray(log_jumps, dtype=float)
        log_cumulative = np.logaddexp.accumulate(log_jumps)
        moments = _BaselineMoments.from_jumps(
            log_jumps, np.asarray(log_variances, dtype=float),
            np.asarray(means).reshape(-1, risk.design.shape[1]), log_cumulative,
        )
        baseline.append(CoxCovarianceBaseline(label, time[np.asarray(indices, dtype=np.intp)], log_cumulative, moments))
    return tuple(baseline)


def _profile_codes(values, known, size, name):
    mapping = {label: index for index, label in enumerate(known)}
    values = np.asarray(values, dtype=object)
    if values.shape == ():
        values = np.broadcast_to(values, (size,))
    if values.shape != (size,):
        raise ValueError(f"{name} must have one value per profile")
    try:
        return np.fromiter((mapping[value] for value in values), dtype=np.intp, count=size)
    except (KeyError, TypeError) as error:
        raise ValueError(f"{name} contains an unknown label") from error


def _profile_vector(values, size, name):
    result = _numeric_vector(np.atleast_1d(values), name)
    if result.shape not in ((1,), (size,)):
        raise ValueError(f"{name} must be a scalar or have one value per profile")
    return np.broadcast_to(result, (size,))


def _profile_design(values, columns, name, size=None):
    result = np.atleast_2d(np.asarray(values))
    if (result.ndim != 2 or result.shape[1] != columns or not len(result)
            or (size is not None and len(result) != size)
            or result.dtype.kind not in "buif" or not np.isfinite(result).all()):
        raise ValueError(f"{name} must be a finite design with one column per fitted coefficient and aligned rows")
    return result


def _profiles(fit, times, covariates, strata, offset, entry):
    if not fit.baseline:
        raise ValueError("the fitted model has no baseline hazard")
    grid = _numeric_vector(np.atleast_1d(times), "times")
    x = _profile_design(covariates, len(fit.coefficients), "covariates")
    size = len(x)
    eta = np.einsum("ij,j->i", x, fit.coefficients) + _profile_vector(offset, size, "offset")
    if not np.isfinite(eta).all():
        raise ValueError("profiles must give finite log-risk predictors")
    if strata is None:
        if len(fit.baseline) > 1:
            raise ValueError("strata are required for a stratified model")
        strata = fit.baseline[0].stratum
    codes = _profile_codes(strata, tuple(base.stratum for base in fit.baseline), size, "strata")
    left = None if entry is None else _profile_vector(entry, size, "entry")
    return grid, x, eta, codes, left


def _interval_log_hazard(after, before):
    prior = np.broadcast_to(before[:, None], after.shape)
    positive = after > prior
    increment = np.full(after.shape, -np.inf)
    increment[positive] = after[positive] + np.log(-np.expm1(prior[positive] - after[positive]))
    return increment


def _predict_survival(fit, times, covariates, cluster, random_design, strata, offset, entry, level, *, interval_fn=_curve_intervals):
    if cluster is not None and random_design is not None:
        raise ValueError("cluster and random_design are alternative descriptions of the random contributions")
    grid, x, eta, codes, left = _profiles(fit, times, covariates, strata, offset, entry)
    size = len(eta)
    random_codes = z = None
    if cluster is not None:
        random_codes = _profile_codes(cluster, fit.cluster_ids, size, "cluster")
        eta += fit.random_effects[random_codes]
    if random_design is not None:
        z = _profile_design(random_design, len(fit.random_effects), "random_design", size)
        eta += np.einsum("ij,j->i", z, fit.random_effects)
    if not np.isfinite(eta).all():
        raise ValueError("profiles must give finite log-risk predictors")
    log_baseline = np.empty((size, len(grid)))
    for code in np.unique(codes):
        rows = codes == code
        base = fit.baseline[code]
        log_baseline[rows] = base._at(grid) if left is None else base._between(grid, left[rows])
    log_hazard = log_baseline + eta[:, None]
    with np.errstate(over="ignore", under="ignore"):
        cumulative = np.exp(log_hazard)
        survival = np.exp(-cumulative)
    if level is None:
        return CoxCovariancePrediction(grid, survival, cumulative, eta)
    if z is None:
        z = np.zeros((size, len(fit.random_effects)))
        if random_codes is not None:
            z[np.arange(size), random_codes] = 1.
    intervals = interval_fn(fit, grid, codes, left, np.column_stack((x, z)),
                                 log_baseline, log_hazard, level)
    return CoxCovariancePrediction(grid, survival, cumulative, eta, *intervals)


@lru_cache(maxsize=8)
def _normal_quadrature(order):
    nodes, weights = roots_hermitenorm(order)
    with np.errstate(divide="ignore"):
        return nodes, np.log(weights) - .5 * np.log(2 * np.pi)


def _adaptive_normal_integral(log_at_mode, at_mode, sigma, spread):
    def relative_density(displacement):
        shift = sigma * displacement
        if abs(shift) < 1e-4:
            penalty = at_mode * shift**2 * (.5 + shift * (1 / 6 + shift / 24))
        elif shift < 40:
            penalty = at_mode * (expm1(shift) - shift)
        else:
            log_risk = log_at_mode + shift
            if log_risk > 8:
                return 0.
            penalty = exp(log_risk) - at_mode * (1 + shift)
        return exp(-.5 * displacement**2 - penalty)

    # Split around the mode and the falling edge of the survival term.
    # Outside twelve normal standard deviations the relative density is negligible.
    edges = [-12., -spread, 0., spread, 12.]
    edges.extend(edge for level in (-30., 0., 8.)
                 if 0 < (edge := (level - log_at_mode) / sigma) < 12)
    edges = sorted(set(edges))
    mass = sum(quad(relative_density, start, stop, epsabs=1e-14, epsrel=1e-12)[0]
               for start, stop in zip(edges, edges[1:]))
    return log(mass) - .5 * log(2 * np.pi)


def _marginal_log_survival(log_risk, variance, order):
    """Integrate a lognormal hazard multiplier in the log-survival domain."""
    nodes, log_weights = _normal_quadrature(order)
    values = log_risk.ravel()
    variance = np.broadcast_to(variance[:, None], log_risk.shape).ravel()
    output = np.zeros_like(values, dtype=float)
    output[np.isposinf(values)] = -np.inf
    for start in range(0, len(values), 8192):
        stop = start + 8192
        section = values[start:stop]
        finite = np.isfinite(section)
        v = variance[start:stop][finite]
        # Solve w exp(w) = variance * cumulative risk on the log scale.
        # The normal integral's mode is -w / sqrt(v), and curvature is 1+w.
        risks = section[finite]
        mode = wrightomega(risks + np.log(v))
        spread = 1 / np.sqrt(1 + mode)
        with np.errstate(over="ignore", under="ignore"):
            at_mode = mode / v
            subnormal = mode < np.finfo(float).tiny
            at_mode[subnormal] = np.exp(risks[subnormal] - mode[subnormal])
        sigma = np.sqrt(v)
        adaptive = sigma * spread > 1.5
        smooth = ~adaptive & np.isfinite(at_mode)
        movement = (sigma[smooth] * spread[smooth])[:, None] * nodes
        small = np.abs(movement) < 1e-4
        with np.errstate(over="ignore", under="ignore"):
            remainder = np.expm1(movement) - movement
            delta = movement[small]
            remainder[small] = delta**2 * (.5 + delta * (1 / 6 + delta / 24))
            ratio = .5 * (1 - spread[smooth, None]**2) * nodes**2 - at_mode[smooth, None] * remainder
            integral = -at_mode * (1 + mode / 2)
            integral[smooth] += np.log(spread[smooth]) + logsumexp(ratio + log_weights, axis=1)
        for i in np.flatnonzero(adaptive):
            integral[i] += _adaptive_normal_integral(risks[i] - mode[i], at_mode[i], sigma[i], spread[i])
        block = output[start:stop]
        block[finite] = np.minimum(0., integral)
    return output.reshape(log_risk.shape)


def _marginal_curve(log_before, log_increment, variance, order, intervals):
    """Log cumulative hazard and elasticities for two disjoint baseline intervals."""
    log_total = np.logaddexp(log_before, log_increment)
    absolute = _marginal_log_survival(log_total, variance, order)
    prior = _marginal_log_survival(log_before, variance, order)
    if not np.isfinite(prior).all():
        raise ArithmeticError("marginal survival at entry is outside numerical precision")
    active = np.isfinite(log_increment)
    difference = np.maximum(0., prior - absolute)
    with np.errstate(divide="ignore"):
        log_hazard = np.where(active, np.log(difference), -np.inf)
    close = active & (difference < 1e-9 * np.maximum(1., -prior))
    if not intervals and not close.any():
        return log_hazard, None, None
    # Exponential tilting of N(0,v) shifts the normal mean by v. This
    # computes the conditional mean multiplier among survivors.
    v = variance[:, None]
    mean = v / 2 + _marginal_log_survival(log_total + v, variance, order) - absolute
    previous = v / 2 + _marginal_log_survival(log_before + v, variance, order) - prior
    # Use a local integral only if the mean multiplier is nearly constant.
    close &= np.abs(mean - previous) < 1e-6
    midpoint = log_increment + np.logaddexp(mean, previous) - np.log(2.)
    log_hazard[close] = midpoint[close]
    if not intervals:
        return log_hazard, None, None
    post = np.zeros_like(log_total)
    pre = np.zeros_like(log_total)
    valid = active & np.isfinite(log_hazard)
    post[valid] = np.exp(log_increment[valid] + mean[valid] - log_hazard[valid])
    shared = valid & np.isfinite(log_before)
    if shared.any():
        # The derivative of a survivor-weighted mean is minus its variance.
        with np.errstate(divide="ignore"):
            log_drop = previous + np.log(-np.expm1(np.minimum(mean - previous, 0.)))
        if np.any(close & shared):
            second = 2 * v + _marginal_log_survival(log_before + 2 * v, variance, order) - prior
            with np.errstate(divide="ignore"):
                log_var = second + np.log(-np.expm1(np.minimum(2 * previous - second, 0.)))
            log_drop[close] = (log_increment + log_var)[close]
        scale = (log_before + log_drop)[shared] - log_hazard[shared]
        pre[shared] = -np.exp(scale)
    return log_hazard, post, pre


def _predict_marginal_survival(fit, times, covariates, variance, cluster, random_design, strata, offset, entry,
                               order, level, *, interval_fn=_curve_intervals):
    if sum(value is not None for value in (variance, cluster, random_design)) != 1:
        raise ValueError("provide exactly one of random_variance, cluster or random_design")
    if not isinstance(order, Integral) or isinstance(order, (bool, np.bool_)) or order < 1:
        raise ValueError("quadrature_order must be a positive integer")
    grid, x, eta, codes, left = _profiles(fit, times, covariates, strata, offset, entry)
    size = len(eta)
    if cluster is not None:
        indices = _profile_codes(cluster, fit.cluster_ids, size, "cluster")
        variance = fit.random_covariance.diagonal()[indices]
    elif random_design is not None:
        z = _profile_design(random_design, len(fit.random_effects), "random_design", size)
        variance = np.einsum("ni,ij,nj->n", z, fit.random_covariance, z)
    else:
        variance = _profile_vector(variance, size, "random_variance")
    if not np.isfinite(variance).all() or np.any(variance < 0):
        raise ValueError("random variances must be finite and nonnegative")

    log_baseline = np.empty((size, len(grid)))
    log_hazard = np.empty_like(log_baseline)
    if level is not None:
        post, pre = np.ones_like(log_hazard), np.zeros_like(log_hazard)
    for code in np.unique(codes):
        base = fit.baseline[code]
        rows = codes == code
        log_baseline[rows] = base._at(grid) if left is None else base._between(grid, left[rows])
        fixed = rows & (variance == 0)
        random = rows & (variance > 0)
        log_hazard[fixed] = log_baseline[fixed] + eta[fixed, None]
        if random.any():
            before = -np.inf if left is None else base._at(left[random])[:, None]
            shift = eta[random, None]
            curve, after_weight, before_weight = _marginal_curve(
                before + shift, log_baseline[random] + shift, variance[random], order, level is not None,
            )
            log_hazard[random] = curve
            if level is not None:
                post[random], pre[random] = after_weight, before_weight
    with np.errstate(over="ignore", under="ignore"):
        cumulative = np.exp(log_hazard)
        survival = np.exp(-cumulative)
    if level is None:
        return CoxCovariancePrediction(grid, survival, cumulative, eta)
    design = np.column_stack((x, np.zeros((size, len(fit.random_effects)))))
    intervals = interval_fn(fit, grid, codes, left, design, log_baseline, log_hazard, level, (post, pre))
    return CoxCovariancePrediction(grid, survival, cumulative, eta, *intervals)
