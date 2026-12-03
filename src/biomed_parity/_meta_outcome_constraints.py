"""Fixed variances and correlations of outcome covariance terms."""

from numbers import Integral, Real

import numpy as np
from scipy.linalg import null_space, orth
from scipy.optimize import minimize

from .meta_multilevel import _group_fixed_values


class InfeasibleOutcomeCorrelation(ValueError):
    """The specified correlations cannot define a covariance in this model."""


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


def outcome_parameter_groups(labels, count, kind):
    if labels is None:
        return np.arange(count, dtype=np.intp)
    groups = np.atleast_1d(np.asarray(labels, dtype=object))
    if groups.shape != (count,):
        raise ValueError(f"{kind}_groups must provide {count} label(s)")
    index = {}
    codes = []
    for position, label in enumerate(groups):
        if label is not None and (
            not isinstance(label, (str, Integral)) or isinstance(label, (bool, np.bool_)) or label == ""
        ):
            raise ValueError(f"{kind}_groups must contain nonempty strings, integers or None")
        key = (label is None, position if label is None else label)
        codes.append(index.setdefault(key, len(index)))
    return np.asarray(codes, dtype=np.intp)


def _relative_variance_scales(membership, count, scales):
    if scales is None:
        return np.ones(len(membership))
    maxima = np.zeros(count)
    np.maximum.at(maxima, membership, scales)
    relative = scales / maxima[membership]
    if np.any(relative**2 == 0):
        raise ValueError("tied variances exceed the supported design scale")
    return relative


def outcome_fixed_parameters(
    model, variances, correlations, *, variance_groups=None, correlation_groups=None, variance_scales=None,
):
    unstructured = model.structure == "UN"
    count = model.size * (model.size - 1) // 2 if unstructured else int(model.correlated)
    variance = _components(variances, model.scale_count, "variances")
    correlation = _components(correlations, count, "correlations")
    if np.any(variance < 0):
        raise ValueError("fixed variances must be nonnegative")
    if variance_groups is not None:
        membership = outcome_parameter_groups(variance_groups, model.scale_count, "variance")
        group_count = len(np.unique(membership))
        if variance_scales is None:
            variance = _group_fixed_values(variance, membership, group_count)[membership]
        else:
            relative = _relative_variance_scales(membership, group_count, variance_scales)
            with np.errstate(over="ignore", under="ignore"):
                equivalent = (np.sqrt(variance) / relative)**2
                variance = (np.sqrt(_group_fixed_values(equivalent, membership, group_count)[membership]) * relative)**2
            if np.any(np.isinf(equivalent)):
                raise ValueError("fixed tied variances exceed the supported design scale")
    if correlation_groups is not None:
        if np.any(np.abs(correlation) > 1):
            raise InfeasibleOutcomeCorrelation("fixed correlations must be in [-1, 1]")
        membership = outcome_parameter_groups(correlation_groups, count, "correlation")
        correlation = _group_fixed_values(correlation, membership, len(np.unique(membership)))[membership]
    return variance, correlation


def constrain_outcome_structure(
    model, variances, correlations, scale, *, variance_groups=None, correlation_groups=None,
    variance_scales=None, car_at_normalized_lag=False,
):
    variance, correlation = outcome_fixed_parameters(
        model, variances, correlations, variance_groups=variance_groups, correlation_groups=correlation_groups,
        variance_scales=variance_scales,
    )
    membership = outcome_parameter_groups(variance_groups, model.scale_count, "variance")
    free_groups = membership[np.isnan(variance)]
    tied = len(np.unique(free_groups)) < len(free_groups)
    paired = outcome_parameter_groups(correlation_groups, len(correlation), "correlation")
    tied_correlations = len(np.unique(paired)) < len(paired)
    if not (tied or tied_correlations) and np.isnan(variance).all() and np.isnan(correlation).all():
        return model
    standard_deviations = np.sqrt(variance) / np.sqrt(scale)
    if model.structure == "UN":
        constrained = _FixedUnstructured(model, standard_deviations, correlation, paired if tied_correlations else None)
    else:
        constrained = _FixedStructure(model, standard_deviations, correlation, car_at_normalized_lag)
    if not tied:
        return constrained
    offsets = _relative_variance_scales(membership, len(np.unique(membership)), variance_scales)[np.isnan(variance)]
    return _TiedVariances(constrained, free_groups, offsets**2 if model.linear_variance else offsets)


class _TiedVariances:
    def __init__(self, model, free_groups, scaling):
        self.model = model
        self.rows, self.cols = model.rows, model.cols
        self.autoregressive = model.autoregressive
        self.needs_psd = getattr(model, "needs_psd", False)
        if hasattr(model, "active_levels"):
            self.active_levels = model.active_levels
        codes = np.r_[free_groups, np.arange(len(model.bounds) - len(free_groups)) + max(free_groups) + 1]
        index = {}
        self.membership = np.array([index.setdefault(code, len(index)) for code in codes])
        self.multipliers = np.r_[scaling, np.ones(len(model.bounds) - len(scaling))]
        self.representatives = np.array([
            np.flatnonzero((self.membership == i) & (self.multipliers == 1))[0] for i in range(len(index))
        ])
        self.bounds = [model.bounds[i] for i in self.representatives]

    def start(self, scale, correlation):
        return self.model.start(scale, correlation)[self.representatives]

    def psd_values(self, parameters):
        return self.model.psd_values(parameters[self.membership] * self.multipliers)

    def evaluate(self, parameters):
        covariance, jacobian = self.model.evaluate(parameters[self.membership] * self.multipliers)
        derivatives = np.zeros((len(parameters), *jacobian.shape[1:]))
        np.add.at(derivatives, self.membership, jacobian * self.multipliers[:, None, None])
        return covariance, derivatives


class _FixedStructure:
    def __init__(self, model, sd, correlation, car_at_normalized_lag):
        self.model = model
        self.rows, self.cols = model.rows, model.cols
        self.car_correlation = None
        self.active_levels = np.repeat(sd[0] != 0, model.size) if model.common_scale else sd != 0
        scales = sd**2 if model.linear_variance else sd
        if model.correlated:
            lower, upper = model.bounds[-1]
            rho = correlation[0]
            if rho < lower or rho > upper:
                raise InfeasibleOutcomeCorrelation(
                    f"fixed correlation for {model.structure} must be in [{lower}, {upper}]"
                )
            active_count = np.count_nonzero(self.active_levels)
            if active_count < 2 and np.isnan(rho):
                rho = 0.0
            if model.structure == "CAR" and not car_at_normalized_lag and not np.isnan(rho):
                with np.errstate(under="ignore"):
                    self.car_correlation = rho ** model.car_distances
            self.fixed = np.r_[scales, rho]
        else:
            self.fixed = scales
        self.free = np.isnan(self.fixed)
        self.bounds = [bound for bound, free in zip(model.bounds, self.free, strict=True) if free]
        self.autoregressive = model.autoregressive and self.free[-1]

    def start(self, scale, correlation):
        return self.model.start(scale, correlation)[self.free]

    def evaluate(self, parameters):
        full = self.fixed.copy()
        full[self.free] = parameters
        if self.car_correlation is not None:
            return full[0] * self.car_correlation, self.car_correlation[None][:int(self.free[0])]
        covariance, derivatives = self.model.evaluate(full)
        return covariance, derivatives[self.free]


def _fixed_cliques(known):
    neighbors = [set(np.flatnonzero(row)) - {i} for i, row in enumerate(known)]

    def extend(clique, candidates, excluded):
        if not candidates and not excluded:
            yield sorted(clique)
            return
        pivot = max(candidates | excluded, key=lambda i: len(candidates & neighbors[i]))
        for i in sorted(candidates - neighbors[pivot]):
            yield from extend(clique | {i}, candidates & neighbors[i], excluded & neighbors[i])
            candidates.remove(i)
            excluded.add(i)

    if neighbors:
        yield from extend(set(), set(range(len(neighbors))), set())


def _implied_correlations(fixed):
    """Complete correlations forced by equality in angular triangle inequalities."""
    n = len(fixed)
    missing = np.count_nonzero(np.isnan(fixed))
    if n < 4 or missing in (0, n * (n - 1)):
        return fixed
    angles = np.arccos(fixed)
    # Distances to negated unit vectors also impose angular inequalities.
    directed = np.block([[angles, np.pi - angles], [np.pi - angles, angles]])
    shortest = np.where(np.isnan(directed), np.inf, directed)
    for i in range(len(shortest)):
        shortest = np.minimum(shortest, shortest[:, i, None] + shortest[i, :])
    tolerance = 64 * np.finfo(float).eps
    if np.any(directed > shortest + tolerance):
        raise InfeasibleOutcomeCorrelation("fixed correlations must admit a positive semidefinite completion")
    result = fixed.copy()
    rows, cols = np.nonzero(np.triu(directed < np.pi - tolerance, 1))
    for i, j in zip(rows, cols, strict=True):
        arc = np.flatnonzero(np.abs(shortest[i] + shortest[j] - directed[i, j]) <= tolerance)
        if len(arc) < 3:
            continue
        for k, left in enumerate(arc[:-1]):
            for right in arc[k + 1:]:
                a, b = left % n, right % n
                if np.isnan(result[a, b]):
                    sign = 1 if (left < n) == (right < n) else -1
                    value = sign * np.cos(shortest[i, left] - shortest[i, right])
                    result[a, b] = result[b, a] = value
    return result


def _correlation_space(fixed, groups=None):
    """Apply the linear relations implied by singular fixed principal blocks."""
    if groups is not None:
        fixed = fixed.copy()
        for group in np.unique(groups[np.triu_indices(len(groups), 1)]):
            peers = groups == group
            anchors = fixed[peers & np.isfinite(fixed)]
            if len(anchors):
                if np.ptp(anchors) > 5e-12:
                    raise InfeasibleOutcomeCorrelation("equal correlations must admit a positive semidefinite completion")
                fixed[peers] = anchors[0]
    known = ~np.isnan(fixed)
    base = np.where(known, fixed, 0.0)
    rows, cols = np.nonzero(np.triu(~known, 1))
    cells = np.arange(len(rows)) if groups is None else np.unique(groups[rows, cols], return_inverse=True)[1]
    size = 0 if not len(cells) else int(cells.max()) + 1
    basis = np.zeros((size, len(base), len(base)))
    basis[cells, rows, cols] = basis[cells, cols, rows] = 1.0
    if not len(cells):
        return base, basis, np.eye(len(base)), True
    nulls = []
    for indices in _fixed_cliques(known):
        values, vectors = np.linalg.eigh(base[np.ix_(indices, indices)])
        tolerance = 64 * np.finfo(float).eps * values[-1]
        if values[0] < -tolerance:
            raise InfeasibleOutcomeCorrelation("fixed correlations must admit a positive semidefinite completion")
        singular = values <= tolerance
        if singular.any():
            padded = np.zeros((len(base), np.count_nonzero(singular)))
            padded[indices] = vectors[:, singular]
            nulls.append(padded)
    if not nulls:
        return base, basis, np.eye(len(base)), True
    nulls = orth(np.concatenate(nulls, axis=1))
    equations = (basis @ nulls).reshape(len(basis), nulls.size).T
    residual = -(base @ nulls).ravel()
    shift = np.linalg.lstsq(equations, residual, rcond=1e-12)[0]
    if np.max(np.abs(equations @ shift - residual)) > 5e-12:
        raise InfeasibleOutcomeCorrelation("fixed correlations must admit a positive semidefinite completion")
    base += np.einsum("i,ijk->jk", shift, basis)
    directions = np.einsum("ij,jkl->ikl", null_space(equations, rcond=1e-12).T, basis)
    return base, directions, null_space(nulls.T), False


def _feasible_correlation(base, basis):
    """Maximize the smallest eigenvalue on the affine completion space."""
    start = np.zeros(len(basis))
    if not len(base):
        return start
    minimum = np.linalg.eigvalsh(base)[0]
    if minimum >= -3e-12:
        return start
    if len(basis):
        def spectrum(position):
            return np.linalg.eigvalsh(base + np.einsum("i,ijk->jk", position[:-1], basis)) - position[-1]

        def jacobian(position):
            _, vectors = np.linalg.eigh(base + np.einsum("i,ijk->jk", position[:-1], basis))
            gradient = np.einsum("ij,kil,lj->jk", vectors, basis, vectors)
            return np.column_stack((gradient, -np.ones(len(base))))

        objective = np.r_[start, -1.]
        result = minimize(
            lambda position: -position[-1], np.r_[start, minimum], method="SLSQP",
            jac=lambda _: objective, constraints=[{"type": "ineq", "fun": spectrum, "jac": jacobian}],
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        position = result.x[:-1]
        if np.linalg.eigvalsh(base + np.einsum("i,ijk->jk", position, basis))[0] >= -3e-12:
            return position
    raise InfeasibleOutcomeCorrelation("fixed correlations must admit a positive semidefinite completion")


class _FixedUnstructured:
    def __init__(self, model, sd, correlation, correlation_groups=None):
        self.rows, self.cols = model.rows, model.cols
        self.size = model.size
        self.autoregressive = False
        self.sd = sd
        self.free_sd = np.flatnonzero(np.isnan(sd))
        active = np.flatnonzero(sd != 0)
        if np.any(np.abs(correlation) > 1):
            raise InfeasibleOutcomeCorrelation("fixed UN correlations must be in [-1, 1]")
        upper = np.triu_indices(self.size, 1)
        requested = np.eye(self.size)
        requested[upper] = requested[upper[::-1]] = correlation
        requested = requested[np.ix_(active, active)]
        groups = None
        if correlation_groups is not None:
            groups = np.full((self.size, self.size), -1, dtype=np.intp)
            groups[upper] = groups[upper[::-1]] = correlation_groups
            groups = groups[np.ix_(active, active)]
        base, basis, space, direct = _correlation_space(_implied_correlations(requested), groups)
        self.psd_base = space.T @ base @ space
        self.psd_basis = space.T @ basis @ space
        self.initial = _feasible_correlation(self.psd_base, self.psd_basis)
        bounds = (-1.0, 1.0) if direct else (None, None)
        self.bounds = [(0.0, None)] * len(self.free_sd) + [bounds] * len(basis)
        self.needs_psd = bool(len(basis)) and (not direct or len(requested) > 2)
        self.derivatives = np.zeros((len(basis), self.size, self.size))
        self.derivatives[:, active[:, None], active] = basis
        self.correlation_base = np.eye(self.size)
        self.correlation_base[np.ix_(active, active)] = base

    def psd_values(self, parameters):
        values = parameters[len(self.free_sd):]
        return np.linalg.eigvalsh(self.psd_base + np.einsum("i,ijk->jk", values, self.psd_basis))

    def start(self, scale, correlation):
        sd = scale * np.linspace(.8, 1.2, self.size)[self.free_sd]
        return np.r_[sd, self.initial]

    def evaluate(self, parameters):
        sd = self.sd.copy()
        sd[self.free_sd] = parameters[:len(self.free_sd)]
        corr = self.correlation_base + np.einsum("i,ijk->jk", parameters[len(self.free_sd):], self.derivatives)
        gradients = np.zeros((len(self.free_sd), self.size, self.size))
        gradients[np.arange(len(gradients)), self.free_sd, :] = corr[self.free_sd] * sd
        outer = np.outer(sd, sd)
        return corr * outer, np.concatenate((gradients + gradients.transpose(0, 2, 1), self.derivatives * outer))
