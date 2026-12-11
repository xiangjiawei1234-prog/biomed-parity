"""Conditional baseline hazards and prediction for fitted mixed Cox models."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp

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


def _predict_survival(fit, times, covariates, cluster, random_design, strata, offset, entry):
    if not fit.baseline:
        raise ValueError("the fitted model has no baseline hazard")
    if cluster is not None and random_design is not None:
        raise ValueError("cluster and random_design are alternative descriptions of the random contributions")
    grid = _numeric_vector(np.atleast_1d(times), "times")
    x = _profile_design(covariates, len(fit.coefficients), "covariates")
    size = len(x)
    eta = np.einsum("ij,j->i", x, fit.coefficients) + _profile_vector(offset, size, "offset")
    if cluster is not None:
        eta += fit.random_effects[_profile_codes(cluster, fit.cluster_ids, size, "cluster")]
    if random_design is not None:
        z = _profile_design(random_design, len(fit.random_effects), "random_design", size)
        eta += np.einsum("ij,j->i", z, fit.random_effects)
    if not np.isfinite(eta).all():
        raise ValueError("profiles must give finite log-risk predictors")
    if strata is None:
        if len(fit.baseline) > 1:
            raise ValueError("strata are required for a stratified model")
        strata = fit.baseline[0].stratum
    codes = _profile_codes(strata, tuple(base.stratum for base in fit.baseline), size, "strata")
    left = None if entry is None else _profile_vector(entry, size, "entry")
    log_hazard = np.empty((size, len(grid)))
    for code in np.unique(codes):
        rows = codes == code
        base = fit.baseline[code]
        after = np.broadcast_to(base._at(grid), (rows.sum(), len(grid)))
        if left is not None:
            prior = np.broadcast_to(base._at(left[rows])[:, None], after.shape)
            positive = after > prior
            increment = np.full(after.shape, -np.inf)
            increment[positive] = after[positive] + np.log(-np.expm1(prior[positive] - after[positive]))
            after = increment
        log_hazard[rows] = after + eta[rows, None]
    with np.errstate(over="ignore", under="ignore"):
        cumulative = np.exp(log_hazard)
        survival = np.exp(-cumulative)
    return CoxCovariancePrediction(grid, survival, cumulative, eta)
