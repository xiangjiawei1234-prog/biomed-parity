"""Fine–Gray subdistribution hazards with grouped censoring distributions."""

from copy import copy
from dataclasses import dataclass, field
from itertools import islice
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg.blas import dgemm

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
    censoring_coefficients: NDArray[np.float64] | None = None
    coefficient_influence: NDArray[np.float64] | None = None
    log_jump_influence: NDArray[np.float64] | None = None
    _stream: tuple | None = field(default=None, repr=False, compare=False)

    @property
    def baseline_influence(self):
        """Case derivatives of the cumulative baseline subdistribution hazard."""
        if self.log_jump_influence is None:
            raise ValueError("fit with influence=True to obtain baseline influence")
        return np.cumsum(self.log_jump_influence * self.jumps, axis=1)

    @property
    def baseline_se(self):
        if self._stream is None:
            return np.linalg.norm(self.baseline_influence, axis=0)
        return self.baseline_se_at(self.event_times)

    def _columns(self, stop):
        if self._stream is None:
            if self.log_jump_influence is None:
                raise ValueError("fit with influence=True or 'stream' to obtain standard errors")
            yield from self.log_jump_influence[:, :stop].T
        else:
            model, means, center = self._stream
            yield from islice(model.jump_columns(self.coefficients, means, center), stop)

    def baseline_se_at(self, times):
        """Cumulative baseline hazard standard errors in requested time order."""
        grid = _numeric_vector(np.atleast_1d(times), "times")
        indices = np.searchsorted(self.event_times, grid, side="right")
        positions, order = np.unique(indices, return_inverse=True)
        result = np.zeros(len(positions))
        if self.coefficient_influence is None:
            raise ValueError("fit with influence=True or 'stream' to obtain standard errors")
        cumulative = np.zeros(len(self.coefficient_influence))
        pos = int(positions[0] == 0)
        for k, column in enumerate(self._columns(positions[-1])):
            cumulative += np.exp(self.log_jumps[k]) * column
            if k + 1 == positions[pos]:
                result[pos] = np.linalg.norm(cumulative)
                pos += 1
        return result[order.reshape(-1)]

    def _stream_se(self, profiles, indices):
        # Aggregate derivatives of log cumulative hazard using normalized
        # jump weights. Log-space addition avoids loss at extreme profiles.
        positions, order = np.unique(indices, return_inverse=True)
        result = np.zeros((len(profiles), len(positions)))
        if positions[-1] == 0:
            return result[:, order.reshape(-1)]
        n = len(self.coefficient_influence)
        width = 0 if self.time_functions is None else self.time_functions.shape[1]
        batch = min(64, max(1, (8 << 20) // (8 * n)))
        for start in range(0, len(profiles), batch):
            x = profiles[start:start + batch]
            design = x.copy()
            average = np.zeros((len(x), n))
            cumulative = np.full(len(x), -np.inf)
            gradient = np.zeros_like(x)
            pos = int(positions[0] == 0)
            for k, column in enumerate(self._columns(positions[-1])):
                if width:
                    design[:, -width:] = x[:, -width:] * self.time_functions[k]
                jump = self.log_jumps[k] + np.einsum("ij,j->i", design, self.coefficients)
                updated = np.logaddexp(cumulative, jump)
                old = np.exp(cumulative - updated)[:, None]
                new = np.exp(jump - updated)[:, None]
                cumulative = updated
                average *= old
                average += new * column
                gradient *= old
                gradient += new * design
                if k + 1 == positions[pos]:
                    derivative = average + dgemm(1., gradient, self.coefficient_influence.T)
                    with np.errstate(over="ignore", under="ignore"):
                        factor = np.exp(cumulative - np.exp(cumulative))
                    result[start:start+len(x), pos] = factor * np.linalg.norm(derivative, axis=1)
                    pos += 1
        return result[:, order.reshape(-1)]

    def predict_se(self, covariates=None, times=None, *, cov2=None):
        """Pointwise standard errors of predicted cumulative incidence at fixed profiles."""
        if self.coefficient_influence is None:
            raise ValueError("fit with influence=True to obtain prediction standard errors")
        profiles, width = _covariates(covariates, cov2)
        expected = 0 if self.time_functions is None else self.time_functions.shape[1]
        if profiles.shape[1] != len(self.coefficients) or width != expected:
            raise ValueError("covariates must match the fitted columns")
        grid = self.event_times if times is None else _numeric_vector(np.atleast_1d(times), "times")
        indices = np.searchsorted(self.event_times, grid, side="right")
        if self._stream is not None:
            return self._stream_se(profiles, indices)
        result = np.empty((len(profiles), len(grid)))
        for i, profile in enumerate(profiles):
            design = np.broadcast_to(profile, (len(self.event_times), len(profile))).copy()
            if width:
                design[:, -width:] *= self.time_functions
            log_hazard = self.log_jumps + np.einsum("ij,j->i", design, self.coefficients)
            perturbation = self.log_jump_influence + dgemm(1., self.coefficient_influence, design.T)
            # Compute only the non-saturated part of each cumulative curve.
            with np.errstate(over="ignore", under="ignore"):
                increments = np.exp(log_hazard)
                cumulative = increments.cumsum()
                active = cumulative < 750.
                perturbation[:, ~active] = 0.
                perturbation[:, active] *= increments[active]
                perturbation = np.cumsum(perturbation, axis=1) * np.exp(-cumulative)
            result[i] = np.r_[0., np.linalg.norm(perturbation, axis=0)][indices]
        return result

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


class _CensorStratum:
    """Compress risk counts and censoring steps to this group's observed times."""

    def __init__(self, model, rows, query):
        self.rows = rows
        self.positions, self.local, counts = np.unique(model.index[rows], return_inverse=True, return_counts=True)
        self.local = self.local.reshape(-1)
        self.risk = _reverse(counts).astype(float)
        self.censored = np.bincount(self.local[model.censor[rows]], minlength=len(counts))
        competing = ~(model.censor[rows] | model.target[rows])
        self.competitors = rows[competing]
        self.competing_local = self.local[competing]
        times = model.times[self.positions]
        # Evaluate just to the left of an observation, matching near-ties
        # and terminating follow-up using cmprsk's two different tolerances.
        km = np.cumprod(1 - self.censored / self.risk)
        changed = self.censored > 0
        end = times[-1] * (1 + 10 * np.finfo(float).eps)
        breaks = np.searchsorted(query, np.r_[times[changed], end])
        self.steps = np.r_[0, breaks]
        self.values = np.r_[1., km[changed], 0.]
        self.at_observation = self.values[np.searchsorted(self.steps, self.positions, side="right") - 1]
        if np.any(self.at_observation[self.competing_local] <= 0):
            raise ValueError("censoring survival must be positive at competing events")

    def curve(self, size):
        return np.repeat(self.values, np.diff(np.r_[self.steps, size]))

    def correct(self, scores, censor, total):
        q = total / self.risk[:, None]
        adjustment = np.cumsum(q * (self.censored / self.risk)[:, None], axis=0)
        scores[self.rows] += censor[self.rows, None] * q[self.local] - adjustment[self.local]


class _SubdistributionRisk:
    def __init__(self, time, status, x, groups, failure, censor, *, build_km=True):
        self.times, self.index = np.unique(time, return_inverse=True)
        self.x = x
        self.target = status == failure
        self.count = self.total(self.target.astype(float))
        self.events = self.count > 0
        self.deaths = self.total(self.target[:, None] * x)
        self.censor = status == censor
        self.groups = groups
        if not build_km:
            return
        query = self.times * (1 - 100 * np.finfo(float).eps)
        order = np.argsort(groups, kind="stable")
        parts = np.split(order, np.cumsum(np.bincount(groups))[:-1])
        self.strata = [_CensorStratum(self, rows, query) for rows in parts]

    def total(self, values, rows=None):
        totals = np.zeros((len(self.times), *values.shape[1:]))
        np.add.at(totals, self.index if rows is None else self.index[rows], values)
        return totals

    def moments(self, weighted):
        # Alive and event-free at t, plus competing events strictly before t.
        result = _reverse(self.total(weighted))
        for group in self.strata:
            competitors = group.competitors
            if not len(competitors):
                continue
            survival = group.curve(len(self.times))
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
        for group in self.strata:
            competitors = group.competitors
            if not len(competitors):
                continue
            survival = group.curve(len(self.times))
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
        for group in self.strata:
            rows, competitors = group.rows, group.competitors
            if not len(competitors):
                continue
            survival = group.curve(len(self.times))
            positions = row[competitors]
            adjusted = risk[competitors] / survival[positions]
            future = exposure * survival[:, None]
            after = _reverse(future)[positions] - future[positions]
            scores[competitors] -= adjusted[:, None] * (self.x[competitors] * after[:, :1] - after[:, 1:])
            if not group.censored.any():
                continue
            # Only this stratum's failure times enter the censoring correction.
            failures = np.bincount(group.local, weights=self.target[rows], minlength=len(group.risk))
            share = failures / np.maximum(1., self.count[group.positions])
            tail = _reverse(future[group.positions] * share[:, None])
            prior = np.zeros_like(tail)
            np.add.at(prior, group.competing_local, adjusted[:, None] * np.column_stack(
                (np.ones(len(competitors)), self.x[competitors])))
            prior = _before(prior)
            group.correct(scores, self.censor, prior[:, 1:] * tail[:, :1] - prior[:, :1] * tail[:, 1:])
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


def _column_groups(matrix):
    # Stop as soon as the number of distinct pairs would outweigh the
    # savings. Compare complete columns, including late changes of basis.
    width = matrix.shape[1]
    if width < 4:
        return None
    groups = {}
    codes = np.empty(width, dtype=int)
    representatives = []
    for i, column in enumerate(matrix.T):
        code = groups.setdefault(column.tobytes(), len(groups))
        if len(groups) ** 2 > 2 * width:
            return None
        codes[i] = code
        if code == len(representatives):
            representatives.append(i)
    return matrix[:, representatives], codes


def _shared_basis(functions, fixed):
    """Index groups of columns sharing exactly the same time multiplier."""
    grouped = _column_groups(functions)
    if grouped is None:
        return None
    values, codes = grouped
    basis = values.T
    columns = [np.flatnonzero(codes == i) + fixed for i in range(len(basis))]
    if fixed:
        columns.append(np.arange(fixed))
        basis = np.vstack((basis, np.ones(len(functions))))
    return basis.T, columns


class _VaryingRisk(_SubdistributionRisk):
    """Stream event-specific designs without storing a person-by-time matrix."""

    def __init__(self, time, status, x, groups, failure, censor, tf, width):
        super().__init__(time, status, x, groups, failure, censor)
        self.functions = _matrix(tf(self.times[self.events].copy()))
        if self.functions.shape != (self.events.sum(), width):
            raise ValueError("tf must give one column per cov2 column and one row per distinct target time")
        self.width = width

        self.patterns = _time_patterns(self.functions)
        if self.patterns is None:
            self.shared = _shared_basis(self.functions, self.x.shape[1] - width)
            self.repeated = None if self.shared else _column_groups(self.x[:, -width:])
            # Precompute changes at target times only. Each group contributes
            # at most one update per censoring step and one at end of follow-up.
            self.updates = {}
            self.competitors = np.flatnonzero(~(self.target | self.censor))
            self.log_base = np.zeros(len(time))
            self.local = np.empty(len(time), dtype=int)
            self.failures = {}
            event_times = np.flatnonzero(self.events)
            for g, group in enumerate(self.strata):
                self.local[group.rows] = group.local
                self.log_base[group.competitors] = np.log(group.at_observation[group.competing_local])
                for k, value in zip(np.searchsorted(event_times, group.steps[1:]), group.values[1:]):
                    self.updates.setdefault(k, {})[g] = np.log(value) if value > 0 else -np.inf
                if group.censored.any() and len(group.competitors):
                    times_g, counts = np.unique(self.index[group.rows[self.target[group.rows]]], return_counts=True)
                    for t, count in zip(times_g, counts):
                        self.failures.setdefault(t, []).append((g, count))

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
        log_survival = np.zeros(len(self.strata))
        for k, t in enumerate(np.flatnonzero(self.events)):
            for g, value in self.updates.get(k, {}).items():
                log_survival[g] = value
            eta = fixed + np.einsum("ij,j->i", slopes, self.functions[k])
            log_weight = np.where(self.index >= t, eta, -np.inf)
            past = self.competitors[self.index[self.competitors] < t]
            log_weight[past] = eta[past] + log_survival[self.groups[past]] - self.log_base[past]
            shift = log_weight.max()
            weight = np.exp(log_weight - shift)
            total = weight.sum()
            yield k, t, np.log(total) + shift, weight / total

    def _batches(self, beta):
        # Bound scratch storage by both the number of rows and the byte budget.
        size = min(64, max(1, (8 << 20) // (8 * len(self.x))))
        weights = np.empty((size, len(self.x)))
        totals = np.empty(size)
        for k, _, denominator, weight in self._steps(beta):
            pos = k % size
            weights[pos] = weight
            totals[pos] = denominator
            if pos + 1 == size or k + 1 == len(self.functions):
                yield slice(k - pos, k + 1), totals[:pos + 1], weights[:pos + 1]

    def _shared_moments(self, beta, count, means, log_total):
        basis, columns = self.shared
        left, right = np.triu_indices(len(columns))
        exposure = np.zeros((len(self.x), len(left)))
        for rows, totals, weights in self._batches(beta):
            log_total[rows] = totals
            means[rows] = dgemm(1., weights, self.x)
            means[rows, -self.width:] *= self.functions[rows]
            # All pairs of covariates in these two groups share this product.
            multipliers = basis[rows, :][:, left] * basis[rows, :][:, right]
            exposure += dgemm(1., weights.T, count[rows, None] * multipliers)
        information = np.empty((len(beta), len(beta)))
        designs = [self.x[:, indices] for indices in columns]
        for j, (a, b) in enumerate(zip(left, right, strict=True)):
            block = dgemm(1., designs[a].T * exposure[:, j], designs[b])
            information[np.ix_(columns[a], columns[b])] = block
            if a != b:
                information[np.ix_(columns[b], columns[a])] = block.T
        return information

    def _repeated_moments(self, beta, count, means, log_total):
        # Many time functions applied to only a few baseline covariates.
        # Compute each baseline pair moment once per look and then expand.
        values, codes = self.repeated
        left, right = np.triu_indices(values.shape[1])
        products = values[:, left] * values[:, right]
        pair = np.empty((values.shape[1], values.shape[1]), dtype=int)
        pair[left, right] = pair[right, left] = np.arange(len(left))
        lookup = pair[np.ix_(codes, codes)]
        p = len(beta) - self.width
        integrated = np.zeros((len(self.x), self.width + 1)) if p else None
        information = np.zeros((len(beta), len(beta)))
        for rows, totals, weights in self._batches(beta):
            basis = self.functions[rows]
            log_total[rows] = totals
            means[rows] = dgemm(1., weights, self.x)
            means[rows, p:] *= basis
            weights *= count[rows, None]
            if p:
                integrated += dgemm(1., weights.T, np.column_stack((np.ones(len(weights)), basis)))
            moments = dgemm(1., weights, products)
            for j, row in enumerate(basis):
                information[p:, p:] += moments[j, lookup] * np.outer(row, row)
        if p:
            fixed = self.x[:, :p]
            information[:p, :p] = dgemm(1., fixed.T * integrated[:, 0], fixed)
            information[:p, p:] = dgemm(1., fixed.T, self.x[:, p:] * integrated[:, 1:])
            information[p:, :p] = information[:p, p:].T
        return information

    def _separate_moments(self, beta, count, means, log_total):
        width = self.width
        p = len(beta) - width
        exposure = np.zeros(len(self.x))
        cross = np.zeros((len(self.x), width))
        varying = np.zeros((width, width))
        z = self.x[:, p:]
        for k, _, denominator, weight in self._steps(beta):
            log_total[k] = denominator
            basis = self.functions[k]
            means[k] = np.einsum("n,ni->i", weight, self.x)
            means[k, p:] *= basis
            # Integrate the fixed and fixed-by-varying blocks before taking
            # products. Only the varying-by-varying block needs a time loop.
            mass = weight * count[k]
            exposure += mass
            if p:
                cross += mass[:, None] * basis
            second = dgemm(1., (z * mass[:, None]).T, z) if width >= 4 else np.einsum("ni,nj->ij", z * mass[:, None], z)
            varying += second * np.outer(basis, basis)
        fixed = self.x[:, :p]
        information = np.empty((len(beta), len(beta)))
        information[:p, :p] = np.einsum("ni,nj->ij", fixed * exposure[:, None], fixed)
        information[:p, p:] = np.einsum("ni,nj->ij", fixed, z * cross)
        information[p:, :p] = information[:p, p:].T
        information[p:, p:] = varying
        return information

    def evaluate(self, beta, *, likelihood_only=False):
        if self.patterns is not None:
            return self._block_evaluate(beta, likelihood_only)
        size, width = len(self.functions), self.width
        p = len(beta) - width
        log_total = np.empty(size)
        deaths = self.deaths[self.events]
        deaths[:, p:] *= self.functions
        count = self.count[self.events]
        if likelihood_only:
            for k, _, denominator, _ in self._steps(beta):
                log_total[k] = denominator
            return np.dot(deaths.sum(axis=0), beta) - np.dot(count, log_total)
        means = np.empty_like(deaths)
        if self.shared is not None:
            moments = self._shared_moments
        elif self.repeated is not None:
            moments = self._repeated_moments
        else:
            moments = self._separate_moments
        information = moments(beta, count, means, log_total)
        value = np.dot(deaths.sum(axis=0), beta) - np.dot(count, log_total)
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
        changes = [np.zeros((len(group.risk) + 1, len(beta))) for group in self.strata]
        event_times = np.flatnonzero(self.events)
        death_look = np.searchsorted(event_times, self.index[self.target])
        scores[self.target] = self.x[self.target]
        scores[self.target, -self.width:] *= self.functions[death_look]
        scores[self.target] -= means[death_look]
        for rows, _, weights in self._batches(beta):
            times = event_times[rows]
            # The group correction only uses competitors in groups with a
            # target event at this look. Avoid centering the entire cohort.
            for k, t, weight in zip(range(rows.start, rows.stop), times, weights, strict=True):
                for g, count in self.failures.get(t, ()):
                    group = self.strata[g]
                    prior = group.competitors[self.index[group.competitors] < t]
                    terms = self.x[prior]
                    terms[:, -self.width:] *= self.functions[k]
                    terms -= means[k]
                    terms *= (count * weight[prior])[:, None]
                    np.add.at(changes[g], self.local[prior] + 1, terms)
                    changes[g][np.searchsorted(group.positions, t) + 1] -= terms.sum(axis=0)
            # Sum the risk-set centering terms across a bounded batch of
            # looks before applying each person's baseline covariates.
            weights *= self.count[times, None]
            scores += dgemm(1., weights.T, means[rows])
            scores[:, :-self.width] -= weights.sum(axis=0)[:, None] * self.x[:, :-self.width]
            scores[:, -self.width:] -= dgemm(1., weights.T, self.functions[rows]) * self.x[:, -self.width:]
        for delta, group in zip(changes, self.strata, strict=True):
            if group.censored.any():
                group.correct(scores, self.censor, np.cumsum(delta[:-1], axis=0))
        influence = np.linalg.solve(information, scores.T)
        return np.einsum("ik,jk->ij", influence, influence)


class _IndividualWeightedRisk:
    """Stream individual censoring ratios on the target event grid."""

    def _steps(self, beta):
        p = len(beta) - self.width
        fixed = np.einsum("ij,j->i", self.x[:, :p], beta[:p])
        for k, t in enumerate(np.flatnonzero(self.events)):
            eta = fixed
            if self.width:
                eta = fixed + np.einsum("ij,j->i", self.x[:, p:], self.functions[k] * beta[p:])
            log_weight = np.where((self.index >= t) | self.competing, eta, -np.inf)
            for group in self.censoring.strata:
                group.apply(log_weight, self.times[t])
            shift = log_weight.max()
            weights = np.exp(log_weight - shift)
            total = weights.sum()
            yield k, t, np.log(total) + shift, weights / total

    def sandwich(self, information, beta, means, jumps):
        scores = np.zeros_like(self.x)
        p = len(beta) - self.width
        strata = self.censoring.strata
        if not self.conservative:
            changes = [np.zeros((len(g.times) + 1, len(beta))) for g in strata]
            derivative = np.zeros((len(self.censoring.coefficients), len(beta)))
        for k, t, _, weight in self._steps(beta):
            centered = self.x - means[k]
            if self.width:
                centered[:, p:] = self.x[:, p:] * self.functions[k] - means[k, p:]
            deaths = self.target & (self.index == t)
            scores[deaths] += centered[deaths]
            terms = centered * (self.count[t] * weight[:, None])
            scores -= terms
            if not self.conservative:
                for group, delta in zip(strata, changes, strict=True):
                    group.accumulate(self.times[t], terms, delta, derivative)
        if not self.conservative:
            for group, delta in zip(strata, changes, strict=True):
                scores[group.rows] += group.correction(delta)
            scores += np.einsum("ij,jk->ik", self.censoring.influence, derivative)
        influence = np.linalg.solve(information, scores.T)
        self.coefficient_influence = influence.T
        return np.einsum("ik,jk->ij", influence, influence)

    def log_jump_derivatives(self, beta, means, center):
        derivatives = np.empty((len(self.x), len(means)))
        for k, column in enumerate(self.jump_columns(beta, means, center)):
            derivatives[:, k] = column
        return derivatives

    def jump_columns(self, beta, means, center):
        for k, t, _, weight in self._steps(beta):
            average = means[k] + center
            if self.width:
                average[-self.width:] = means[k, -self.width:] + center[-self.width:] * self.functions[k]
            column = (self.target & (self.index == t)) / self.count[t] - weight
            column -= np.einsum("ij,j->i", self.coefficient_influence, average)
            if not self.conservative:
                # Censoring also perturbs the denominator directly, in
                # addition to its contribution through fitted coefficients.
                slope = np.zeros((len(self.censoring.coefficients), 1))
                for group in self.censoring.strata:
                    changes = np.zeros((len(group.times) + 1, 1))
                    group.accumulate(self.times[t], weight[:, None], changes, slope)
                    column[group.rows] += group.correction(changes)[:, 0]
                column += np.einsum("ij,j->i", self.censoring.influence, slope[:, 0])
            yield column


class _KMInference(_IndividualWeightedRisk):
    def __init__(self, fitted, width, conservative):
        from ._fine_gray_censoring import KaplanMeierCensoring

        self.width = width
        self.functions = fitted.functions if width else None
        self.x = fitted.x
        self.times, self.index = fitted.times, fitted.index
        self.events, self.target, self.count = fitted.events, fitted.target, fitted.count
        self.competing = ~(fitted.target | fitted.censor)
        self.censoring = KaplanMeierCensoring(fitted)
        self.conservative = conservative


class _CoxWeightedRisk(_IndividualWeightedRisk, _VaryingRisk):
    def __init__(self, time, status, x, groups, failure, censor, tf, width, design, conservative):
        from ._fine_gray_censoring import CoxCensoring

        _SubdistributionRisk.__init__(self, time, status, x, groups, failure, censor, build_km=False)
        self.width = width
        self.functions = (_matrix(tf(self.times[self.events].copy())) if width
                          else np.empty((self.events.sum(), 0)))
        if self.functions.shape != (self.events.sum(), width):
            raise ValueError("tf must give one column per cov2 column and one row per distinct target time")
        self.patterns = None
        self.shared = _shared_basis(self.functions, x.shape[1] - width)
        self.repeated = None if self.shared or not width else _column_groups(x[:, -width:])
        self.competing = ~(self.target | self.censor)
        self.censoring = CoxCensoring(time, self.censor, self.competing, groups, design)
        self.conservative = conservative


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
              censoring_covariates: ArrayLike | None = None, conservative: bool = False,
              cengroup: ArrayLike | None = None, failcode=1, cencode=0, initial: ArrayLike | None = None,
              gtol: float = 1e-6, maxiter: int = 10, variance: bool = True,
              influence: bool | Literal["stream"] = False,
              km_variance: Literal["cmprsk", "case_weight"] = "cmprsk") -> FineGrayFit:
    """Fit proportional subdistribution hazards with KM or Cox censoring weights.

    With censoring_covariates, fit a Breslow Cox censoring model with
    separate baselines by cengroup. Set conservative=True to hold those
    estimated weights fixed when computing the sandwich covariance.
    km_variance="case_weight" differentiates the KM product limit, including
    ties and contributions from other strata. With this or Cox weights,
    influence=True retains individual coefficient and
    log baseline jump derivatives for prediction standard errors.
    influence="stream" retains the fitted risk model and reconstructs
    jump derivatives up to the latest requested horizon on each query.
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
    stream = isinstance(influence, str) and influence == "stream"
    if not stream and not isinstance(influence, (bool, np.bool_)):
        raise ValueError("influence must be boolean or 'stream'")
    if km_variance not in ("cmprsk", "case_weight"):
        raise ValueError("km_variance must be cmprsk or case_weight")
    case_weight = km_variance == "case_weight"
    if case_weight and censoring_covariates is not None:
        raise ValueError("km_variance applies only to KM censoring")
    if influence and (not variance or (censoring_covariates is None and not case_weight)):
        raise ValueError("influence requires variance and either censoring_covariates or km_variance='case_weight'")
    if not isinstance(conservative, (bool, np.bool_)):
        raise ValueError("conservative must be boolean")
    if censoring_covariates is not None:
        model = _CoxWeightedRisk(*args, tf, width, _matrix(censoring_covariates), conservative)
    else:
        if conservative and not case_weight:
            raise ValueError("conservative requires censoring_covariates or km_variance='case_weight'")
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
    if variance and case_weight:
        model = _KMInference(model, width, conservative)
        risk = beta
    covariance = model.sandwich(information, risk, means, jumps) if variance else None
    functions = model.functions if width else None
    adjustment = _time_predictor(center[None, :], beta, functions)[0] if width else np.dot(center, beta)
    return FineGrayFit(beta, covariance, information, model.times[model.events], residuals,
                       log_jumps - adjustment, score, value, null, converged, iteration, functions,
                       model.censoring.coefficients if censoring_covariates is not None else None,
                       model.coefficient_influence if influence else None,
                       model.log_jump_derivatives(beta, means, center) if influence and not stream else None,
                       (model, means, center) if stream else None)
