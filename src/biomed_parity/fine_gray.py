"""Fine–Gray subdistribution hazards with grouped censoring distributions."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._survival_inputs import _encode_labels, _numeric_vector


@dataclass(frozen=True)
class FineGrayFit:
    coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64] | None
    information: NDArray[np.float64]
    event_times: NDArray[np.float64]
    residuals: NDArray[np.float64]
    log_jumps: NDArray[np.float64]
    score: NDArray[np.float64]
    loglik: float
    null_loglik: float
    converged: bool
    iterations: int

    @property
    def jumps(self):
        with np.errstate(over="ignore"):
            return np.exp(self.log_jumps)

    def predict(self, covariates: ArrayLike, times: ArrayLike | None = None):
        """Right-continuous cumulative incidence, one row per profile."""
        x = _matrix(covariates)
        if x.shape[1] != len(self.coefficients):
            raise ValueError("covariates must match the fitted columns")
        grid = self.event_times if times is None else _numeric_vector(np.atleast_1d(times), "times")
        indices = np.searchsorted(self.event_times, grid, side="right")
        log_hazard = np.r_[-np.inf, np.logaddexp.accumulate(self.log_jumps)][indices]
        with np.errstate(over="ignore"):
            return -np.expm1(-np.exp(np.einsum("ij,j->i", x, self.coefficients)[:, None] + log_hazard))


def _matrix(data):
    x = np.asarray(data)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.size or x.dtype.kind not in "biuf" or not np.isfinite(x).all():
        raise ValueError("covariates must be a finite nonempty numeric matrix")
    return x.astype(float, copy=False)


def _reverse(values):
    return np.cumsum(values[::-1], axis=0)[::-1]


def _before(values):
    result = np.zeros_like(values)
    result[1:] = np.cumsum(values[:-1], axis=0)
    return result


class _SubdistributionRisk:
    def __init__(self, time, status, x, groups, failure, censor):
        self.times, self.index = np.unique(time, return_inverse=True)
        self.x = x
        self.target = status == failure
        self.count = self.total(self.target.astype(float))
        self.events = self.count > 0
        self.deaths = self.total(self.target[:, None] * x)
        self.censor = status == censor
        self.strata = []
        for group in np.unique(groups):
            rows = np.flatnonzero(groups == group)
            indices = self.index[rows]
            competitors = rows[~(self.censor[rows] | self.target[rows])]
            risk = _reverse(np.bincount(indices, minlength=len(self.times))).astype(float)
            censored = np.bincount(indices[self.censor[rows]], minlength=len(self.times))
            # cmprsk queries the censoring step curve just left of each
            # observed time, including near-coincident floating point times.
            eps = np.finfo(float).eps
            query = self.times * (1 - 100 * eps)
            km = np.r_[1., np.cumprod(1 - censored / np.maximum(risk, 1))]
            survival = km[np.searchsorted(self.times, query, side="right")]
            survival[query >= self.times[indices.max()] * (1 + 10 * eps)] = 0
            if np.any(survival[self.index[competitors]] <= 0):
                raise ValueError("censoring survival must be positive at competing events")
            self.strata.append((rows, competitors, survival, risk, censored))

    def total(self, values, rows=None):
        totals = np.zeros((len(self.times), *values.shape[1:]))
        np.add.at(totals, self.index if rows is None else self.index[rows], values)
        return totals

    def moments(self, weighted):
        # Alive and event-free at t, plus competing events strictly before t.
        result = _reverse(self.total(weighted))
        for _, competitors, survival, _, _ in self.strata:
            earlier = weighted[competitors] / survival[self.index[competitors], None]
            result += survival[:, None] * _before(self.total(earlier, competitors))
        return result[self.events]

    def evaluate(self, beta, *, likelihood_only=False):
        eta = np.einsum("ni,i->n", self.x, beta)
        shift = eta.max()
        risk = np.exp(eta - shift)
        denominator = self.moments(risk[:, None])[:, 0]
        if np.any(denominator <= 0):
            if likelihood_only:
                return -np.inf
            raise ArithmeticError("risk totals underflowed in Fine–Gray regression")
        count = self.count[self.events]
        log_denominator = np.log(denominator) + shift
        value = eta[self.target].sum() - np.dot(count, log_denominator)
        if likelihood_only:
            return value
        weighted = risk[:, None] * self.x
        means = self.moments(weighted) / denominator[:, None]
        residuals = self.deaths[self.events] - count[:, None] * means
        jumps = count / denominator
        information = -np.einsum("n,ni,nj->ij", count, means, means)
        for k in range(len(beta)):
            second = self.moments(weighted * self.x[:, k, None])
            information[k] += np.einsum("n,ni->i", jumps, second)
        return value, residuals, information, np.log(count) - log_denominator, risk, means, jumps

    def sandwich(self, information, risk, means, jumps):
        # Integrate the compensator on each side of a competing event.
        p = self.x.shape[1]
        mean = np.zeros((len(self.times), p))
        mean[self.events] = means
        increments = np.zeros(len(self.times))
        increments[self.events] = jumps
        row = self.index
        exposure = np.column_stack((increments, increments[:, None] * mean))
        ordinary = np.cumsum(exposure, axis=0)[row]
        scores = self.target[:, None] * (self.x - mean[row])
        scores -= risk[:, None] * (self.x * ordinary[:, :1] - ordinary[:, 1:])
        for rows, competitors, survival, at_risk, censored in self.strata:
            positions = row[competitors]
            adjusted = risk[competitors] / survival[positions]
            future = exposure * survival[:, None]
            after = _reverse(future)[positions] - future[positions]
            scores[competitors] -= adjusted[:, None] * (self.x[competitors] * after[:, :1] - after[:, 1:])
            if not censored.any():
                continue
            # cmprsk's censoring correction pairs earlier competing events
            # with subsequent target events in the same censoring stratum.
            failures = self.total(self.target[rows].astype(float), rows)
            share = failures / np.maximum(1., self.count)
            tail = _reverse(future * share[:, None])
            prior = _before(self.total(adjusted[:, None] * np.column_stack(
                (np.ones(len(competitors)), self.x[competitors])), competitors))
            q = (prior[:, 1:] * tail[:, :1] - prior[:, :1] * tail[:, 1:]) / np.maximum(at_risk[:, None], 1.)
            compensator = np.cumsum(q * (censored / np.maximum(at_risk, 1.))[:, None], axis=0)
            scores[rows] += self.censor[rows, None] * q[row[rows]] - compensator[row[rows]]
        influence = np.linalg.solve(information, scores.T)
        return np.einsum("ik,jk->ij", influence, influence)


def fine_gray(time: ArrayLike, status: ArrayLike, covariates: ArrayLike, *,
              cengroup: ArrayLike | None = None, failcode=1, cencode=0, initial: ArrayLike | None = None,
              gtol: float = 1e-6, maxiter: int = 10, variance: bool = True) -> FineGrayFit:
    """Fit proportional subdistribution hazards with a separate censoring KM per group.

    Use one row per person and no intercept. A one-dimensional covariate is
    treated as one column. All codes except failcode and cencode compete.
    """
    time = _numeric_vector(time, "time")
    status = np.asarray(status)
    x = _matrix(covariates)
    if len(x) != len(time) or status.shape != time.shape or np.any(time < 0):
        raise ValueError("time must be nonnegative and all rows aligned")
    _encode_labels(status, None, len(time), "status")
    if failcode == cencode or not np.any(status == failcode):
        raise ValueError("failcode must identify an observed event distinct from cencode")
    if not isinstance(maxiter, Integral) or isinstance(maxiter, (bool, np.bool_)) or maxiter < 0:
        raise ValueError("maxiter must be a nonnegative integer")
    if not np.isfinite(gtol) or gtol <= 0:
        raise ValueError("gtol must be positive and finite")
    groups = np.zeros(len(x), dtype=int) if cengroup is None else _encode_labels(cengroup, None, len(x), "cengroup")[1]
    center = x.mean(axis=0)
    model = _SubdistributionRisk(time, status, x - center, groups, failcode, cencode)
    beta = np.zeros(x.shape[1]) if initial is None else _numeric_vector(initial, "initial")
    if len(beta) != x.shape[1]:
        raise ValueError("initial must supply one value per coefficient")
    null = model.evaluate(np.zeros_like(beta), likelihood_only=True)
    for iteration in range(maxiter + 1):
        value, residuals, information, log_jumps, risk, means, jumps = model.evaluate(beta)
        score = residuals.sum(axis=0)
        converged = bool(np.max(np.abs(score) * np.maximum(1., np.abs(beta))) < max(1., abs(value)) * gtol)
        if converged or iteration == maxiter:
            break
        step = np.linalg.solve(information, score)
        for _ in range(21):
            if model.evaluate(beta + step, likelihood_only=True) >= value + 1e-4 * np.dot(step, score):
                beta = beta + step
                break
            step *= .5
        else:
            break
    covariance = model.sandwich(information, risk, means, jumps) if variance else None
    return FineGrayFit(beta, covariance, information, model.times[model.events], residuals,
                       log_jumps - np.dot(center, beta), score, value, null, converged, iteration)
