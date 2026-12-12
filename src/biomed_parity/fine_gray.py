"""Fine–Gray subdistribution hazards with grouped censoring distributions."""

from copy import copy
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
    time_functions: NDArray[np.float64] | None = None

    @property
    def jumps(self):
        with np.errstate(over="ignore"):
            return np.exp(self.log_jumps)

    def predict(self, covariates=None, times: ArrayLike | None = None, *, cov2=None):
        """Right-continuous cumulative incidence, one row per profile."""
        x, width = _covariates(covariates, cov2)
        expected = 0 if self.time_functions is None else self.time_functions.shape[1]
        if x.shape[1] != len(self.coefficients) or width != expected:
            raise ValueError("covariates must match the fitted columns")
        grid = self.event_times if times is None else _numeric_vector(np.atleast_1d(times), "times")
        indices = np.searchsorted(self.event_times, grid, side="right")
        if width:
            result = np.empty((len(x), len(grid)))
            patterns = _time_patterns(self.time_functions)
            if patterns is not None and len(grid) * len(patterns[0]) < len(self.event_times):
                # Integrate each distinct basis once, then combine only at
                # requested horizons, including repeated and unsorted times.
                values, codes = patterns
                result.fill(-np.inf)
                for i, basis in enumerate(values):
                    positions = np.flatnonzero(codes == i)
                    upto = np.searchsorted(positions, indices)
                    hazard = np.r_[-np.inf, np.logaddexp.accumulate(self.log_jumps[positions])]
                    eta = _time_predictor(x, self.coefficients, basis[None, :])
                    np.logaddexp(result, eta + hazard[upto], out=result)
                with np.errstate(over="ignore"):
                    np.exp(result, out=result)
                    np.expm1(-result, out=result)
                return -result
            size = max(1, 1_000_000 // len(self.event_times))
            for start in range(0, len(x), size):
                block = x[start:start + size]
                eta = _time_predictor(block, self.coefficients, self.time_functions)
                cumulative = np.empty((len(block), len(self.log_jumps) + 1))
                cumulative[:, 0] = -np.inf
                np.logaddexp.accumulate(eta + self.log_jumps, axis=1, out=cumulative[:, 1:])
                with np.errstate(over="ignore"):
                    result[start:start + size] = -np.expm1(-np.exp(cumulative[:, indices]))
            return result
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
        # Exchange the event and person sums. Each covariate outer product
        # is constant across this block, so only its integrated weight varies.
        increments = np.zeros(len(self.times))
        increments[self.events] = jumps
        exposure = np.cumsum(increments)[self.index]
        for _, competitors, survival, _, _ in self.strata:
            indices = self.index[competitors]
            future = survival * increments
            after = _reverse(future)[indices] - future[indices]
            exposure[competitors] += after / survival[indices]
        information = np.einsum("ni,nj->ij", weighted * exposure[:, None], self.x)
        information -= np.einsum("ni,nj->ij", count[:, None] * means, means)
        return value, residuals, information, np.log(count) - log_denominator, risk, means, jumps

    def _scores(self, risk, means, jumps):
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
        return scores

    def sandwich(self, information, risk, means, jumps):
        scores = self._scores(risk, means, jumps)
        influence = np.linalg.solve(information, scores.T)
        return np.einsum("ik,jk->ij", influence, influence)


def _time_patterns(functions):
    # Avoid sorting a long, continuously varying time basis.
    limit = min(32, max(1, len(functions) // 4))
    if len(np.unique(functions[:128], axis=0)) <= limit:
        values, codes = np.unique(functions, axis=0, return_inverse=True)
        if len(values) <= limit:
            return values, codes.reshape(-1)
    return None


class _VaryingRisk(_SubdistributionRisk):
    """Stream event-specific designs without storing a person-by-time matrix."""

    def __init__(self, time, status, x, groups, failure, censor, tf, width):
        super().__init__(time, status, x, groups, failure, censor)
        self.functions = _matrix(tf(self.times[self.events].copy()))
        if self.functions.shape != (self.events.sum(), width):
            raise ValueError("tf must give one column per cov2 column and one row per distinct target time")
        self.width = width

        self.patterns = _time_patterns(self.functions)

    def _blocks(self):
        values, codes = self.patterns
        positions = np.flatnonzero(self.events)
        for i, values_i in enumerate(values):
            which = codes == i
            block = copy(self)
            block.events = np.zeros_like(self.events)
            block.events[positions[which]] = True
            block.target = self.target & block.events[self.index]
            # All blocks share the full risk sets and censoring distributions.
            scale = np.ones(self.x.shape[1])
            scale[-self.width:] = values_i
            block.x = self.x * scale
            block.deaths = self.deaths * scale
            yield which, block

    def _block_evaluate(self, beta, likelihood_only):
        value = 0.
        if not likelihood_only:
            residuals = np.empty((len(self.functions), len(beta)))
            information = np.zeros((len(beta), len(beta)))
            log_jumps = np.empty(len(self.functions))
            means = np.empty_like(residuals)
            jumps = np.empty_like(log_jumps)
        for which, block in self._blocks():
            result = _SubdistributionRisk.evaluate(block, beta, likelihood_only=likelihood_only)
            if likelihood_only:
                value += result
            else:
                value += result[0]
                residuals[which] = result[1]
                information += result[2]
                log_jumps[which] = result[3]
                means[which] = result[5]
                jumps[which] = result[6]
        if likelihood_only:
            return value
        return value, residuals, information, log_jumps, beta, means, jumps

    def _steps(self, beta):
        width = self.width
        fixed = np.einsum("ij,j->i", self.x[:, :-width], beta[:-width])
        slopes = self.x[:, -width:] * beta[-width:]
        for k, t in enumerate(np.flatnonzero(self.events)):
            eta = fixed + np.einsum("ij,j->i", slopes, self.functions[k])
            log_weight = np.where(self.index >= t, eta, -np.inf)
            for _, competing, survival, _, _ in self.strata:
                if survival[t] > 0:
                    past = competing[self.index[competing] < t]
                    log_weight[past] = eta[past] + np.log(survival[t]) - np.log(survival[self.index[past]])
            shift = log_weight.max()
            weight = np.exp(log_weight - shift)
            total = weight.sum()
            yield k, t, np.log(total) + shift, weight / total

    def evaluate(self, beta, *, likelihood_only=False):
        if self.patterns is not None:
            return self._block_evaluate(beta, likelihood_only)
        size, width = len(self.functions), self.width
        p = len(beta) - width
        log_total = np.empty(size)
        deaths = self.deaths[self.events]
        deaths[:, p:] *= self.functions
        count = self.count[self.events]
        if not likelihood_only:
            means = np.empty_like(deaths)
            exposure = np.zeros(len(self.x))
            cross = np.zeros((len(self.x), width))
            varying = np.zeros((width, width))
            z = self.x[:, p:]
        for k, _, denominator, weight in self._steps(beta):
            log_total[k] = denominator
            if likelihood_only:
                continue
            basis = self.functions[k]
            means[k] = np.einsum("n,ni->i", weight, self.x)
            means[k, p:] *= basis
            # Integrate the fixed and fixed-by-varying blocks before taking
            # products. Only the varying-by-varying block needs a time loop.
            mass = weight * count[k]
            exposure += mass
            if p:
                cross += mass[:, None] * basis
            second = np.einsum("ni,nj->ij", z * mass[:, None], z)
            varying += second * np.outer(basis, basis)
        value = np.dot(deaths.sum(axis=0), beta) - np.dot(count, log_total)
        if likelihood_only:
            return value
        fixed = self.x[:, :p]
        information = np.empty((len(beta), len(beta)))
        information[:p, :p] = np.einsum("ni,nj->ij", fixed * exposure[:, None], fixed)
        information[:p, p:] = np.einsum("ni,nj->ij", fixed, z * cross)
        information[p:, :p] = information[:p, p:].T
        information[p:, p:] = varying
        expectation = count[:, None] * means
        information -= np.einsum("ni,nj->ij", expectation, means)
        return value, deaths - expectation, information, np.log(count) - log_total, beta, means, None

    def sandwich(self, information, beta, means, jumps):
        scores = np.zeros_like(self.x)
        if self.patterns is not None:
            # Sum person-level scores before forming any outer products so
            # cross-period correlations contribute to the robust covariance.
            for which, block in self._blocks():
                eta = np.einsum("ni,i->n", block.x, beta)
                scores += block._scores(np.exp(eta - eta.max()), means[which], jumps[which])
            influence = np.linalg.solve(information, scores.T)
            return np.einsum("ik,jk->ij", influence, influence)
        changes = np.zeros((len(self.strata), len(self.times) + 1, len(beta)))
        for k, t, _, weight in self._steps(beta):
            deaths = self.target & (self.index == t)
            centered = self.x.copy()
            centered[:, -self.width:] *= self.functions[k]
            centered -= means[k]
            scores[deaths] += centered[deaths]
            weighted = centered * weight[:, None]
            scores -= self.count[t] * weighted
            for g, (rows, competitors, _, _, censored) in enumerate(self.strata):
                count = deaths[rows].sum()
                if count and censored.any():
                    # Each pair contributes only over (competing time, target time].
                    prior = competitors[self.index[competitors] < t]
                    terms = count * weighted[prior]
                    np.add.at(changes[g], self.index[prior] + 1, terms)
                    changes[g, t + 1] -= terms.sum(axis=0)
        for delta, (rows, _, _, risk, censored) in zip(changes, self.strata, strict=True):
            if censored.any():
                q = np.cumsum(delta[:-1], axis=0) / np.maximum(1., risk[:, None])
                compensation = np.cumsum(q * (censored / np.maximum(1., risk))[:, None], axis=0)
                scores[rows] += self.censor[rows, None] * q[self.index[rows]] - compensation[self.index[rows]]
        influence = np.linalg.solve(information, scores.T)
        return np.einsum("ik,jk->ij", influence, influence)


def _covariates(covariates, cov2):
    if cov2 is None:
        return _matrix(covariates), 0
    varying = _matrix(cov2)
    if covariates is None:
        return varying, varying.shape[1]
    return np.column_stack((_matrix(covariates), varying)), varying.shape[1]


def _time_predictor(x, beta, functions):
    width = functions.shape[1]
    fixed = np.einsum("ij,j->i", x[:, :-width], beta[:-width])
    return fixed[:, None] + np.einsum("ij,tj,j->it", x[:, -width:], functions, beta[-width:])


def fine_gray(time: ArrayLike, status: ArrayLike, covariates: ArrayLike | None = None, *,
              cov2: ArrayLike | None = None, tf=None,
              cengroup: ArrayLike | None = None, failcode=1, cencode=0, initial: ArrayLike | None = None,
              gtol: float = 1e-6, maxiter: int = 10, variance: bool = True) -> FineGrayFit:
    """Fit proportional subdistribution hazards with a separate censoring KM per group.

    Use one row per person and no intercept. A one-dimensional covariate is
    treated as one column. Optional cov2 columns multiply matching tf(event_times)
    columns for time-varying effects. All codes except failcode and cencode compete.
    """
    time = _numeric_vector(time, "time")
    status = np.asarray(status)
    x, width = _covariates(covariates, cov2)
    if (width and not callable(tf)) or (not width and tf is not None):
        raise ValueError("cov2 and a callable tf must be specified together")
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
    args = (time, status, x - center, groups, failcode, cencode)
    model = _VaryingRisk(*args, tf, width) if width else _SubdistributionRisk(*args)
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
    functions = model.functions if width else None
    adjustment = _time_predictor(center[None, :], beta, functions)[0] if width else np.dot(center, beta)
    return FineGrayFit(beta, covariance, information, model.times[model.events], residuals,
                       log_jumps - adjustment, score, value, null, converged, iteration, functions)
