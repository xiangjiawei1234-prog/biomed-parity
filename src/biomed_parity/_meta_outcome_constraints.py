"""Fixed variances and correlations of outcome covariance terms."""

from numbers import Real

import numpy as np


def _components(values, count, name):
    if values is None:
        return np.full(count, np.nan)
    entries = np.atleast_1d(values)
    if entries.shape != (count,):
        raise ValueError(f"{name} must provide {count} value(s)")
    if any(value is not None and not isinstance(value, Real) for value in entries):
        raise ValueError(f"{name} must contain real values or None")
    result = np.array([np.nan if value is None else value for value in entries], dtype=float)
    if np.any(np.isinf(result)):
        raise ValueError(f"{name} must be finite when fixed")
    return result


def constrain_outcome_structure(model, variances, correlations, scale):
    unstructured = model.structure == "UN"
    count = model.size * (model.size - 1) // 2 if unstructured else int(model.correlated)
    variance = _components(variances, model.scale_count, "variances")
    correlation = _components(correlations, count, "correlations")
    if np.isnan(variance).all() and np.isnan(correlation).all():
        return model
    if np.any(variance < 0):
        raise ValueError("fixed variances must be nonnegative")
    standard_deviations = np.sqrt(variance) / np.sqrt(scale)
    if unstructured:
        return _FixedUnstructured(model, standard_deviations, correlation)
    return _FixedStructure(model, standard_deviations, correlation)


class _FixedStructure:
    def __init__(self, model, sd, correlation):
        self.model = model
        self.rows, self.cols = model.rows, model.cols
        self.car_correlation = None
        self.active_levels = np.repeat(sd[0] != 0, model.size) if model.common_scale else sd != 0
        if model.correlated:
            lower, upper = model.bounds[-1]
            rho = correlation[0]
            if rho < lower or rho > upper:
                raise ValueError(f"fixed correlation for {model.structure} must be in [{lower}, {upper}]")
            active_count = np.count_nonzero(self.active_levels)
            if active_count < 2 and np.isnan(rho):
                rho = 0.0
            if model.structure == "CAR" and not np.isnan(rho):
                with np.errstate(under="ignore"):
                    self.car_correlation = rho ** model.car_distances
            self.fixed = np.r_[sd, rho]
        else:
            self.fixed = sd
        self.free = np.isnan(self.fixed)
        self.bounds = [bound for bound, free in zip(model.bounds, self.free, strict=True) if free]
        self.autoregressive = model.autoregressive and self.free[-1]

    def start(self, scale, correlation):
        return self.model.start(scale, correlation)[self.free]

    def evaluate(self, parameters):
        full = self.fixed.copy()
        full[self.free] = parameters
        if self.car_correlation is not None:
            sd = full[0]
            return sd**2 * self.car_correlation, (2 * sd * self.car_correlation)[None][:int(self.free[0])]
        covariance, derivatives = self.model.evaluate(full)
        return covariance, derivatives[self.free]


def _signed_clusters(correlation):
    """Perfect correlations identify signed copies of the same latent variable."""
    level = np.full(len(correlation), -1, dtype=np.intp)
    sign = np.ones(len(correlation))
    groups = 0
    for i in range(len(correlation)):
        if level[i] >= 0:
            continue
        level[i] = groups
        pending = [i]
        while pending:
            j = pending.pop()
            for k in np.flatnonzero(np.abs(correlation[j]) == 1):
                expected = sign[j] * correlation[j, k]
                if level[k] < 0:
                    level[k], sign[k] = groups, expected
                    pending.append(k)
                elif sign[k] != expected:
                    raise ValueError("fixed correlations are inconsistent with perfect correlation")
        groups += 1
    return level, sign, groups


def _feasible_correlation(fixed):
    """Find a PSD completion using projections onto the PSD cone and fixed cells."""
    known = ~np.isnan(fixed)
    current = np.where(known, fixed, 0.0)
    if not len(fixed):
        return current
    correction = np.zeros_like(current)
    for _ in range(2000):
        if np.linalg.eigvalsh(current)[0] >= -3e-12:
            return current
        if known.all():
            break
        residual = current - correction
        values, vectors = np.linalg.eigh(residual)
        projected = (vectors * np.maximum(values, 0.0)) @ vectors.T
        correction = projected - residual
        current = np.where(known, fixed, projected)
    raise ValueError("fixed correlations must admit a positive semidefinite completion")


class _FixedUnstructured:
    def __init__(self, model, sd, correlation):
        self.rows, self.cols = model.rows, model.cols
        self.size = model.size
        self.autoregressive = False
        self.sd = sd
        self.free_sd = np.flatnonzero(np.isnan(sd))
        self.active = np.flatnonzero(sd != 0)
        if np.any(np.abs(correlation) > 1):
            raise ValueError("fixed UN correlations must be in [-1, 1]")
        upper = np.triu_indices(self.size, 1)
        requested = np.eye(self.size)
        requested[upper] = requested[upper[::-1]] = correlation
        requested = requested[np.ix_(self.active, self.active)]
        self.level, sign, count = _signed_clusters(requested)
        self.sign_products = sign[:, None] * sign
        reduced = np.full((count, count), np.nan)
        np.fill_diagonal(reduced, 1.0)
        pairs = np.triu_indices(len(requested), 1)
        for i, j in zip(*pairs, strict=True):
            value = requested[i, j] * self.sign_products[i, j]
            if np.isnan(value):
                continue
            a, b = self.level[i], self.level[j]
            if not np.isnan(reduced[a, b]) and abs(reduced[a, b] - value) > 4e-15:
                raise ValueError("fixed correlations are inconsistent with perfect correlation")
            if a != b:
                reduced[a, b] = reduced[b, a] = value
        self.initial = _feasible_correlation(reduced)
        self.free_i, self.free_j = np.nonzero(np.triu(np.isnan(reduced), 1))
        self.bounds = [(0.0, None)] * len(self.free_sd) + [(-1.0, 1.0)] * len(self.free_i)
        self.needs_psd = count > 2 and bool(len(self.free_i))
        basis = np.zeros((len(self.free_i), count, count))
        k = np.arange(len(basis))
        basis[k, self.free_i, self.free_j] = basis[k, self.free_j, self.free_i] = 1.0
        self.derivatives = np.zeros((len(basis), self.size, self.size))
        self.derivatives[:, self.active[:, None], self.active] = (
            basis[:, self.level[:, None], self.level] * self.sign_products
        )

    def _correlation(self, parameters):
        correlation = self.initial.copy()
        values = parameters[len(self.free_sd):]
        correlation[self.free_i, self.free_j] = correlation[self.free_j, self.free_i] = values
        return correlation

    def psd_values(self, parameters):
        return np.linalg.eigvalsh(self._correlation(parameters))

    def start(self, scale, correlation):
        sd = scale * np.linspace(.8, 1.2, self.size)[self.free_sd]
        return np.r_[sd, self.initial[self.free_i, self.free_j]]

    def evaluate(self, parameters):
        sd = self.sd.copy()
        sd[self.free_sd] = parameters[:len(self.free_sd)]
        corr = np.eye(self.size)
        reduced = self._correlation(parameters)
        corr[np.ix_(self.active, self.active)] = reduced[self.level[:, None], self.level] * self.sign_products
        gradients = np.zeros((len(self.free_sd), self.size, self.size))
        gradients[np.arange(len(gradients)), self.free_sd, :] = corr[self.free_sd] * sd
        outer = np.outer(sd, sd)
        return corr * outer, np.concatenate((gradients + gradients.transpose(0, 2, 1), self.derivatives * outer))
