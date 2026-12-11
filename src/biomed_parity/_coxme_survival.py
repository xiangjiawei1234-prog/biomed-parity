"""Baseline hazards and survival prediction for fitted mixed Cox models."""

from dataclasses import dataclass
from functools import lru_cache
from math import exp, expm1, log
from numbers import Integral

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.special import logsumexp, roots_hermitenorm, wrightomega

from ._survival_inputs import _numeric_vector


@dataclass(frozen=True)
class CoxCovarianceBaseline:
    """Estimated log cumulative baseline hazard at stratum event times."""

    stratum: object
    times: NDArray[np.float64]
    log_cumulative_hazard: NDArray[np.float64]

    @property
    def cumulative_hazard(self) -> NDArray[np.float64]:
        with np.errstate(over="ignore", under="ignore"):
            return np.exp(self.log_cumulative_hazard)

    def _at(self, times):
        position = np.searchsorted(self.times, times, side="right")
        return np.r_[-np.inf, self.log_cumulative_hazard][position]


@dataclass(frozen=True)
class CoxCovariancePrediction:
    """Conditional survival and cumulative hazard for each profile and time."""

    times: NDArray[np.float64]
    survival: NDArray[np.float64]
    cumulative_hazard: NDArray[np.float64]
    linear_predictor: NDArray[np.float64]


def _fit_baseline(time, eta, risk_sets, labels, ties):
    baseline = []
    for label, risk in zip(labels, risk_sets, strict=True):
        log_risk = eta[risk.order, None] + np.log(risk.weights[:, None])
        indices, increments = [], []
        for index, deaths, log_denominators in risk.event_log_denominators(log_risk, ties):
            indices.append(risk.order[risk.starts[index]])
            total = risk.weights[deaths].sum()
            increments.append(np.log(total) + logsumexp(-log_denominators[:, 0]) - np.log(len(log_denominators)))
        baseline.append(CoxCovarianceBaseline(
            label, time[np.array(indices[::-1], dtype=np.intp)],
            np.logaddexp.accumulate(np.asarray(increments[::-1], dtype=float)),
        ))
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
    return grid, eta, codes, left


def _interval_log_hazard(after, before):
    prior = np.broadcast_to(before[:, None], after.shape)
    positive = after > prior
    increment = np.full(after.shape, -np.inf)
    increment[positive] = after[positive] + np.log(-np.expm1(prior[positive] - after[positive]))
    return increment


def _predict_survival(fit, times, covariates, cluster, random_design, strata, offset, entry):
    if cluster is not None and random_design is not None:
        raise ValueError("cluster and random_design are alternative descriptions of the random contributions")
    grid, eta, codes, left = _profiles(fit, times, covariates, strata, offset, entry)
    size = len(eta)
    if cluster is not None:
        eta += fit.random_effects[_profile_codes(cluster, fit.cluster_ids, size, "cluster")]
    if random_design is not None:
        z = _profile_design(random_design, len(fit.random_effects), "random_design", size)
        eta += np.einsum("ij,j->i", z, fit.random_effects)
    if not np.isfinite(eta).all():
        raise ValueError("profiles must give finite log-risk predictors")
    log_hazard = np.empty((size, len(grid)))
    for code in np.unique(codes):
        rows = codes == code
        base = fit.baseline[code]
        after = np.broadcast_to(base._at(grid), (rows.sum(), len(grid)))
        if left is not None:
            after = _interval_log_hazard(after, base._at(left[rows]))
        log_hazard[rows] = after + eta[rows, None]
    with np.errstate(over="ignore", under="ignore"):
        cumulative = np.exp(log_hazard)
        survival = np.exp(-cumulative)
    return CoxCovariancePrediction(grid, survival, cumulative, eta)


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


def _predict_marginal_survival(fit, times, covariates, variance, cluster, random_design, strata, offset, entry, order):
    if sum(value is not None for value in (variance, cluster, random_design)) != 1:
        raise ValueError("provide exactly one of random_variance, cluster or random_design")
    if not isinstance(order, Integral) or isinstance(order, (bool, np.bool_)) or order < 1:
        raise ValueError("quadrature_order must be a positive integer")
    grid, eta, codes, left = _profiles(fit, times, covariates, strata, offset, entry)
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

    cumulative = np.empty((size, len(grid)))
    for code in np.unique(codes):
        base = fit.baseline[code]
        fixed = (codes == code) & (variance == 0)
        random = (codes == code) & (variance > 0)
        if fixed.any():
            hazard = np.broadcast_to(base._at(grid), (fixed.sum(), len(grid)))
            if left is not None:
                hazard = _interval_log_hazard(hazard, base._at(left[fixed]))
            with np.errstate(over="ignore", under="ignore"):
                cumulative[fixed] = np.exp(hazard + eta[fixed, None])
        if random.any():
            hazard = base._at(grid)
            absolute = _marginal_log_survival(hazard + eta[random, None], variance[random], order)
            if left is None:
                cumulative[random] = -absolute
            else:
                prior = base._at(left[random])[:, None]
                at_entry = _marginal_log_survival(prior + eta[random, None], variance[random], order)
                conditional = np.zeros_like(absolute)
                after = hazard > prior
                entry_log_survival = np.broadcast_to(at_entry, absolute.shape)[after]
                if not np.isfinite(entry_log_survival).all():
                    raise ArithmeticError("marginal survival at entry is outside numerical precision")
                conditional[after] = np.maximum(0., entry_log_survival - absolute[after])
                cumulative[random] = conditional
    with np.errstate(under="ignore"):
        survival = np.exp(-cumulative)
    return CoxCovariancePrediction(grid, survival, cumulative, eta)
