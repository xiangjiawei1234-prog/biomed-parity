"""Estimate a structured outcome-level covariance in Gaussian meta-analysis."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from numbers import Real
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.sparse import csc_matrix, issparse, spmatrix

from ._meta_outcome_constraints import constrain_outcome_structure, outcome_fixed_parameters, outcome_parameter_groups
from ._meta_outcome_profiles import (
    MetaOutcomeInterval, OutcomeParameter, outcome_parameter_estimates, outcome_profile_intervals,
)
from ._meta_spatial_joint import _JointSpatial, joint_spatial_intervals
from .meta_multilevel import (
    Array, MetaMultilevelResult, _codes, _degrees_of_freedom, _design_matrix, _group_variance_components, _real_array,
    _structured_inputs, _require_estimable, _variance_objective, _variance_objective_base, meta_multilevel,
)
from .meta_spatial import MetaSpatialParameters, MetaSpatialTerm

if TYPE_CHECKING:
    from .meta_random_slopes import MetaRandomSlopeTerm, _SlopeRefit

OutcomeStructure = Literal["UN", "CS", "HCS", "ID", "DIAG", "AR", "HAR", "CAR"]
JointParameter = OutcomeParameter | tuple[Literal["range"], int]
_OUTCOME_STRUCTURES = ("UN", "CS", "HCS", "ID", "DIAG", "AR", "HAR", "CAR")


@dataclass(frozen=True)
class MetaMultivariateResult:
    """Between-study covariance and model-based fixed-effect inference."""

    outcome_levels: tuple[str | Real, ...]
    structure: str
    random_covariance: Array
    random_correlation: Array
    fit: MetaMultilevelResult
    parameter_intervals: dict[OutcomeParameter, MetaOutcomeInterval] | None = None


@dataclass(frozen=True)
class MetaOutcomeTerm:
    """One random-effect vector, indexed by outcome within each group."""

    studies: ArrayLike
    outcomes: ArrayLike
    structure: OutcomeStructure = "UN"
    outcome_levels: ArrayLike | None = None
    variances: ArrayLike | None = None
    correlations: ArrayLike | None = None
    variance_groups: ArrayLike | None = None
    correlation_groups: ArrayLike | None = None


@dataclass(frozen=True)
class _ReducedOutcomeTerm(MetaOutcomeTerm):
    original_correlation: float = 0.0


@dataclass(frozen=True)
class _OutcomeLayout:
    studies: NDArray[np.intp]
    outcomes: NDArray[np.intp]
    levels: tuple[str | Real, ...]

    sparse: bool = False

    def within(self):
        if self.sparse:
            from ._meta_sparse import sparse_group_kernel

            return sparse_group_kernel(self.studies).tocoo()
        return self.studies[:, None] == self.studies

    def kernel(self, covariance):
        mask = self.within()
        if not self.sparse:
            return mask * covariance[self.outcomes[:, None], self.outcomes]
        values = covariance[self.outcomes[mask.row], self.outcomes[mask.col]]
        return csc_matrix((values, (mask.row, mask.col)), shape=mask.shape)

    def components(self, mask, model):
        if self.sparse:
            # Assign only within-study pairs to lower-triangle covariance cells.
            r, c = mask.row, mask.col
            high = np.maximum(self.outcomes[r], self.outcomes[c])
            low = np.minimum(self.outcomes[r], self.outcomes[c])
            cells = high * (high + 1) // 2 + low
            order = np.argsort(cells, kind="stable")
            counts = np.bincount(cells, minlength=len(model.rows))
            return tuple(csc_matrix((np.ones(len(ix)), (r[ix], c[ix])), shape=mask.shape)
                         for ix in np.split(order, np.cumsum(counts)[:-1]))
        high = np.maximum(self.outcomes[:, None], self.outcomes)
        low = np.minimum(self.outcomes[:, None], self.outcomes)
        return (mask & (high[None] == model.rows[:, None, None])
                & (low[None] == model.cols[:, None, None])).astype(float)


@dataclass(frozen=True)
class _OutcomeRefit:
    layouts: dict[str, _OutcomeLayout]
    structures: dict[str, str]
    constraints: dict[str, tuple[Array, Array, ArrayLike | None, ArrayLike | None]]
    autoregressive_correlations: dict[str, float]
    fixed_variances: dict[str, float]
    slope_refit: "_SlopeRefit | None" = None
    spatial: dict[str, _JointSpatial] | None = None
    variance_groups: dict[str, str] | None = None

    def __call__(self, fit, effects, keep):
        inputs = fit._fit_inputs
        subset = np.ix_(keep, keep)
        terms = {
            name: _ReducedOutcomeTerm(
                layout.studies[keep], tuple(layout.levels[i] for i in layout.outcomes[keep]),
                self.structures[name], layout.levels, *self.constraints[name],
                original_correlation=self.autoregressive_correlations.get(name, 0.0),
            ) for name, layout in self.layouts.items()
        }
        slopes = self.slope_refit.subset(keep) if self.slope_refit is not None else {}
        spatial = {name: component.subset(keep) for name, component in (self.spatial or {}).items()}
        model = meta_multivariate_terms(
            effects[keep], inputs.sampling[subset], terms, random_slopes=slopes, spatial_terms=spatial,
            moderators=fit._design[keep, int(inputs.intercept):], intercept=inputs.intercept,
            random_intercepts={name: labels[keep] for name, labels in inputs.groups.items()},
            covariance_components={
                name: kernel[subset] for name, kernel in inputs.kernels.items()
                if name not in terms and name not in slopes and name not in spatial
            },
            fixed_variances=self.fixed_variances, variance_groups=self.variance_groups,
            method=fit.method, test=inputs.test, dfs=inputs.dfs,
            confidence_level=fit.confidence_level, tested_coefficients=fit._tested,
        )
        kernels = {
            name: layout.kernel(model.random_covariances[name])
            for name, layout in self.layouts.items()
        }
        covariances = model.random_covariances
        if self.slope_refit is not None:
            kernels.update(self.slope_refit.kernels(covariances))
        for name, component in (self.spatial or {}).items():
            parameters = model.spatial_parameters[name]
            log_range = np.log(parameters.rho) if parameters.rho > 0 else -np.inf
            correlation = component.geometry.correlation(log_range)
            if parameters.tau2 > 0:
                component.geometry.require_psd(correlation)
            kernels[name] = parameters.tau2 * correlation
            covariances[name] = np.array([parameters.tau2, parameters.rho])
        return model.fit, kernels, covariances


@dataclass(frozen=True)
class MetaMultivariateTermsResult:
    """Named random covariance matrices and the shared fixed-effect fit."""

    outcome_levels: dict[str, tuple[str | Real, ...]]
    structures: dict[str, str]
    random_covariances: dict[str, Array | spmatrix]
    random_correlations: dict[str, Array | spmatrix | None]
    fit: MetaMultilevelResult
    parameter_intervals: dict[str, dict[JointParameter, MetaOutcomeInterval]] | None = None
    spatial_parameters: dict[str, MetaSpatialParameters] | None = None


def _outcomes(values, levels, n, *, allow_unused=False):
    try:
        labels = tuple(values) if not isinstance(values, (str, bytes)) else ()
        ordered = (
            tuple(dict.fromkeys(labels)) if levels is None
            else tuple(levels) if not isinstance(levels, (str, bytes)) else ()
        )
        lookup = {label: i for i, label in enumerate(ordered)}
        valid = all(
            isinstance(label, str) or isinstance(label, Real) and np.isfinite(label)
            for label in (*labels, *ordered)
        )
        observed = set(labels)
        if (
            not valid or len(labels) != n or len(lookup) != len(ordered)
            or not observed <= lookup.keys() or (not allow_unused and lookup.keys() != observed)
        ):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("outcome_levels must list each observed outcome exactly once") from exc
    return ordered, np.array([lookup[label] for label in labels], dtype=np.intp)


def _deletion_constraints(model, layout, variance, correlation, variance_groups, correlation_groups):
    membership = np.zeros((layout.studies.max() + 1, model.size), dtype=bool)
    membership[layout.studies, layout.outcomes] = True
    counts = membership.sum(axis=0)
    paired = membership.T @ membership
    if not model.common_scale:
        if variance_groups is None:
            variance[(counts == 0) | ((counts == 1) & np.isnan(variance))] = 0.0
        else:
            groups = outcome_parameter_groups(variance_groups, model.scale_count, "variance")
            for group in np.unique(groups):
                same_variance = groups == group
                group_count = np.count_nonzero(membership[:, same_variance].any(axis=1))
                if group_count == 0 or (group_count == 1 and np.isnan(variance[same_variance]).all()):
                    variance[same_variance] = 0.0
    if model.structure == "UN":
        rows, cols = np.triu_indices(model.size, 1)
        absent = (counts[rows] == 0) | (counts[cols] == 0)
        if correlation_groups is None:
            correlation[absent | (~paired[rows, cols] & np.isnan(correlation))] = 0.0
        else:
            groups = outcome_parameter_groups(correlation_groups, len(rows), "correlation")
            observed = paired[rows, cols] & ~absent & (variance[rows] != 0) & (variance[cols] != 0)
            unobserved = ~np.isin(groups, groups[observed])
            correlation[unobserved & np.isnan(correlation)] = 0.0
    elif model.correlated and np.isnan(correlation[0]):
        active = variance != 0
        if not np.any(np.triu(paired & active[:, None] & active, 1)):
            correlation[0] = 0.0
    return variance, correlation


class _Structure:
    def __init__(self, structure, levels, outcome=None, within_study=None):
        size = len(levels)
        self.structure = "ID" if size == 1 else structure
        self.size = size
        self.rows, self.cols = np.tril_indices(size)
        self.lags = np.abs(np.arange(size)[:, None] - np.arange(size))
        self.common_scale = self.structure in ("ID", "CS", "AR", "CAR")
        self.linear_variance = self.common_scale or self.structure == "DIAG"
        self.correlated = self.structure in ("CS", "HCS", "AR", "HAR", "CAR")
        self.autoregressive = self.structure in ("AR", "HAR")
        if structure == "CAR":
            times = _real_array(levels, "CAR outcome times")
            if len(np.unique(times)) != size:
                raise ValueError("CAR outcome times must be distinct at floating-point precision")
            if size > 1:
                with np.errstate(over="ignore"):
                    distances = np.abs(times[:, None] - times)
                    self.car_distances = distances
                    r, c = within_study.nonzero()
                    observed = distances[outcome[r], outcome[c]]
                    positive = observed[observed > 0]
                    self.car_unit = np.min(positive) if len(positive) else 1.0
                    self.lags = distances / self.car_unit
                if not np.isfinite(self.lags).all():
                    raise ValueError("CAR outcome times exceed the supported numerical range")
                self.observed_lags = np.zeros_like(self.lags, dtype=bool)
                rows, cols = within_study.nonzero()
                self.observed_lags[outcome[rows], outcome[cols]] = True
        self.scale_count = 1 if self.common_scale else size
        if self.structure == "UN":
            self.bounds = [(0.0, None) if i == j else (None, None)
                           for i, j in zip(self.rows, self.cols, strict=True)]
        else:
            self.bounds = [(0.0, None)] * self.scale_count
            if self.structure == "CAR":
                self.bounds.append((0.0, 1.0))
            elif self.correlated:
                self.bounds.append((-1.0 if self.autoregressive else -1.0 / (size - 1), 1.0))

    def start(self, scale, correlation):
        sd = scale * np.linspace(0.8, 1.2, self.size)
        if self.structure == "UN":
            initial = np.diag(sd) + correlation * scale * np.tril(np.ones_like(self.lags), -1)
            return initial[self.rows, self.cols]
        start = np.array([scale]) if self.common_scale else sd
        if self.linear_variance:
            start = start**2
        if self.structure == "CAR":
            return np.r_[start, np.exp(correlation - 0.7)]
        return np.r_[start, max(correlation, self.bounds[-1][0] / 2)] if self.correlated else start

    def evaluate(self, parameters):
        """Return the covariance and its derivatives with respect to the fitted parameters."""
        n = self.size
        if self.structure == "UN":
            lower = np.zeros((n, n))
            lower[self.rows, self.cols] = parameters
            tensor = np.zeros((len(parameters), n, n))
            tensor[np.arange(len(parameters)), self.rows, :] = lower[:, self.cols].T
            return lower @ lower.T, tensor + tensor.transpose(0, 2, 1)

        corr = np.eye(n)
        derivatives = np.zeros((len(parameters), n, n))
        if self.structure == "DIAG":
            diagonal = np.arange(n)
            derivatives[diagonal, diagonal, diagonal] = 1.0
            return np.diag(parameters), derivatives
        if self.common_scale:
            weights = parameters[0]
        else:
            sd = parameters[:n]
            weights = np.outer(sd, sd)
        if self.structure == "CAR":
            off_diag = self.lags > 0
            observed = off_diag & self.observed_lags
            distance = self.lags[observed]
            rho = parameters[-1]
            with np.errstate(over="ignore", under="ignore"):
                corr[off_diag] = rho ** self.lags[off_diag]
                derivatives[-1, observed] = distance * rho ** (distance - 1) * weights
        elif self.correlated:
            rho = parameters[-1]
            off_diag = self.lags > 0
            powers = self.lags[off_diag] if self.autoregressive else np.ones(off_diag.sum(), dtype=int)
            corr[off_diag] = rho**powers
            off_diagonal_weights = weights if self.common_scale else weights[off_diag]
            derivatives[-1, off_diag] = powers * rho**(powers - 1) * off_diagonal_weights
        if self.common_scale:
            derivatives[0] = corr
        else:
            diagonal = np.arange(n)
            derivatives[diagonal, diagonal, :] = corr * sd
            derivatives[:n] += derivatives[:n].transpose(0, 2, 1).copy()
        return corr * weights, derivatives


def _fit_structured_covariances(
    objective, components, models, fixed, *, spatial=(), projection=None, check_identifiability=True,
):
    all_models = (*models, *spatial)
    parameter_counts = [len(model.bounds) for model in all_models]
    covariance_counts = [len(model.rows) for model in models]
    parameter_ends = np.cumsum([0, *parameter_counts])
    covariance_ends = np.cumsum([0, *covariance_counts])
    parameter_slices = [slice(lo, hi) for lo, hi in zip(parameter_ends[:-1], parameter_ends[1:], strict=True)]
    covariance_slices = [slice(lo, hi) for lo, hi in zip(covariance_ends[:-1], covariance_ends[1:], strict=True)]
    n_parameters = parameter_ends[-1]
    n_cells = covariance_ends[-1]
    free = np.isnan(fixed)
    bounds = [bound for model in all_models for bound in model.bounds] + [(0.0, None)] * int(free.sum())
    static_slices, spatial_slices = parameter_slices[:len(models)], parameter_slices[len(models):]

    def psd_values(position, model, span):
        return model.psd_values(position[span])

    constraints = [
        {"type": "ineq", "fun": partial(psd_values, model=model, span=span)}
        for model, span in zip(all_models, parameter_slices, strict=True)
        if getattr(model, "needs_psd", False)
    ]

    def loss(parameters):
        cells, derivatives = [], []
        for model, span in zip(models, static_slices, strict=True):
            covariance, jacobian = model.evaluate(parameters[span])
            cells.append(covariance[model.rows, model.cols])
            derivatives.append(jacobian[:, model.rows, model.cols])
        additional = fixed.copy()
        additional[free] = parameters[n_parameters:]
        weights = np.concatenate((*cells, additional))
        spatial_gradient = []
        if spatial:
            spatial_covariance = None
            for component, span in zip(spatial, spatial_slices, strict=True):
                covariance, jacobian = component.evaluate(parameters[span], gradient=True)
                spatial_covariance = covariance if spatial_covariance is None else spatial_covariance + covariance
                spatial_gradient.extend(jacobian)
            if isinstance(components, tuple):
                # The spatial matrix contributes once. Derivative matrices
                # enter only the score, with zero weight in the covariance.
                candidate = objective.with_components((*components, spatial_covariance, *spatial_gradient))
                extended = np.r_[weights, 1., np.zeros(len(spatial_gradient))]
                value, scores = candidate.evaluate(extended, gradient=True)
                score = scores[:len(weights)]
                spatial_gradient = scores[len(weights) + 1:]
            else:
                marginal = objective.covariance(weights)
                marginal += spatial_covariance if projection is None else projection.T.dot(spatial_covariance).dot(projection)
                value, matrix_score = objective.evaluate_covariance(marginal, gradient=True)
                if matrix_score is None:
                    return value, np.zeros_like(parameters)
                score = np.einsum("jk,ijk->i", matrix_score, objective.components)
                if projection is not None:
                    matrix_score = projection.dot(matrix_score).dot(projection.T)
                spatial_gradient = [np.einsum("ij,ij->", matrix_score, derivative) for derivative in spatial_gradient]
        else:
            value, score = objective.evaluate(weights, gradient=True)
        gradient = [derivative @ score[span] for derivative, span in zip(derivatives, covariance_slices, strict=True)]
        return value, np.concatenate((*gradient, spatial_gradient, score[n_cells:][free]))

    def values(parameters):
        static_fitted = tuple(model.evaluate(parameters[span])[0] for model, span in zip(models, static_slices, strict=True))
        spatial_fitted = tuple(parameters[span] for span in spatial_slices)
        return static_fitted, spatial_fitted

    if not bounds:
        value, _ = loss(np.empty(0))
        fitted, spatial_fitted = values(np.empty(0)) if np.isfinite(value) else (None, None)
        return fitted, fixed, value, spatial_fitted

    def tangent_kernels(kernels):
        tangent = []
        for model, span in zip(models, covariance_slices, strict=True):
            _, derivative = model.evaluate(model.start(0.7, 0.35))
            tangent.append(np.einsum("ij,jkl->ikl", derivative[:, model.rows, model.cols], kernels[span]))
        return np.concatenate((*tangent, kernels[n_cells:][free]))

    if check_identifiability and isinstance(components, tuple):
        # Combine sparse kernels only for estimable directions on the
        # constrained covariance surface. Avoid dense REML projection.
        tangent = []
        for model, span in zip(models, covariance_slices, strict=True):
            _, derivative = model.evaluate(model.start(.7, .35))
            for coefficients in derivative[:, model.rows, model.cols]:
                tangent.append(sum(a * k for a, k in zip(coefficients, components[span], strict=True)))
        tangent.extend(k for k, active in zip(components[n_cells:], free, strict=True) if active)
        for probe in ((.55, .32, .8) if spatial else (.55,)):
            gradients = [kernel for component in spatial
                         for kernel in component.evaluate(component.start(.5, probe), gradient=True)[1]]
            try:
                objective.require_estimable_kernels([*tangent, *gradients])
            except ValueError as error:
                last_error = error
            else:
                break
        else:
            raise last_error
    elif check_identifiability:
        observed = tangent_kernels(components)
        projected = tangent_kernels(objective.components)
        for probe in ((.55, .32, .8) if spatial else (.55,)):
            derivatives = [
                kernel for component in spatial
                for kernel in component.evaluate(component.start(.5, probe), gradient=True)[1]
            ]
            if not derivatives:
                _require_estimable(projected, observed)
                break
            projected_spatial = derivatives if projection is None else [
                projection.T.dot(kernel).dot(projection) for kernel in derivatives
            ]
            try:
                _require_estimable(np.concatenate((projected, projected_spatial)), np.concatenate((observed, derivatives)))
            except ValueError as error:
                last_error = error
            else:
                break
        else:
            raise last_error
    best = None
    starts = [(0.4, 0, 0.2, .5), (0.8, 0.35, 0, .2), (1.1, -0.2, 0.8, .8)]
    if len(spatial) > 1:
        starts.extend(((0.6, .12, .2, .35), (0.6, .12, .2, .65)))
    for sd, rho, extra_start, range_start in starts:
        start = np.concatenate((
            *[model.start(sd, rho) for model in models],
            *[component.start(.4, range_start if i % 2 == 0 else 1 - range_start)
              for i, component in enumerate(spatial)],
            np.full(free.sum(), extra_start),
        ))
        if constraints:
            result = minimize(loss, start, method="SLSQP", jac=True, bounds=bounds, constraints=constraints,
                              options={"ftol": 2e-12, "maxiter": 1000})
            if (result.success and np.isfinite(result.fun)
                    and (best is None or result.fun < best.fun)
                    and all(np.min(item["fun"](result.x)) >= -5e-11 for item in constraints)):
                best = result
            continue
        result = minimize(loss, start, method="L-BFGS-B", jac=True, bounds=bounds,
                          options={"ftol": 5e-15, "gtol": 2e-9, "maxiter": 800, "maxls": 50})
        score = result.jac.copy()
        for index, (lo, hi) in enumerate(bounds):
            if result.x[index] == lo:
                score[index] = min(score[index], 0)
            elif result.x[index] == hi:
                score[index] = max(score[index], 0)
        if np.isfinite(result.fun) and np.max(np.abs(score)) < 2e-5:
            if best is None or result.fun < best.fun:
                best = result
    additional = fixed.copy()
    if best is None:
        return None, additional, np.inf, None
    additional[free] = best.x[n_parameters:]
    fitted, spatial_fitted = values(best.x)
    return fitted, additional, best.fun, spatial_fitted


def _covariance_correlation(covariance):
    if issparse(covariance):
        # Spatial covariance has a common marginal variance.
        variance = covariance[0, 0]
        return covariance / variance if variance > 0 else None
    sd = np.sqrt(covariance.diagonal())
    denominator = np.outer(sd, sd)
    return np.divide(covariance, denominator, out=np.full_like(covariance, np.nan), where=denominator > 0)


def _profile_structured_loss(objective, components, models, fixed, *, spatial=(), projection=None):
    fitted, _, loss, _ = _fit_structured_covariances(
        objective, components, models, fixed, spatial=spatial, projection=projection, check_identifiability=False,
    )
    if fitted is None and (any(model.bounds for model in (*models, *spatial)) or np.isnan(fixed).any()):
        raise RuntimeError("structured covariance profile refit did not converge")
    return loss


def meta_multivariate(
    effects: ArrayLike,
    sampling_covariance: ArrayLike,
    studies: ArrayLike,
    outcomes: ArrayLike,
    *,
    outcome_levels: ArrayLike | None = None,
    structure: OutcomeStructure = "UN",
    variances: ArrayLike | None = None,
    correlations: ArrayLike | None = None,
    outcome_variance_labels: ArrayLike | None = None,
    outcome_correlation_labels: ArrayLike | None = None,
    moderators: ArrayLike | None = None,
    intercept: bool = True,
    random_intercepts: Mapping[str, ArrayLike] | None = None,
    covariance_components: Mapping[str, ArrayLike] | None = None,
    fixed_variances: Mapping[str, float] | None = None,
    variance_groups: Mapping[str, str] | None = None,
    method: Literal["ML", "REML"] = "REML",
    test: Literal["z", "t", "knha", "adhoc"] = "z",
    dfs: Literal["residual", "contain"] | ArrayLike = "residual",
    confidence_level: float = 0.95,
    tested_coefficients: ArrayLike | None = None,
    profile: bool | Sequence[OutcomeParameter] = False,
    sparse: bool = False,
) -> MetaMultivariateResult:
    """Fit one correlated outcome random-effect term within independent studies.

    Effects in the same study and outcome share a random effect. The full
    sampling covariance is supplied separately and may have cross-study
    entries. Independent random-intercept terms and scaled known covariance
    kernels can be included as in meta_multilevel. AR and HAR use the ordered levels.
    CAR uses the absolute differences between numeric outcome times.
    By default outcomes are ordered by first occurrence in the inputs.
    Supply ``variances`` and ``correlations`` to fix outcome parameters.
    Entries of ``None`` or ``NaN`` are estimated.
    Repeated ``outcome_variance_labels`` share one outcome variance.
    Use ``outcome_correlation_labels`` for equality of UN correlations.
    Set ``profile=True`` for likelihood-ratio intervals, or select outcome
    parameters by kind and zero-based index, e.g. ``[("correlation", 0)]``.
    """
    term_name = "outcomes"
    while term_name in (random_intercepts or {}) or term_name in (covariance_components or {}):
        term_name = "_" + term_name
    selected = profile if isinstance(profile, (bool, np.bool_)) else {term_name: profile}
    result = meta_multivariate_terms(
        effects, sampling_covariance,
        {term_name: MetaOutcomeTerm(studies, outcomes, structure, outcome_levels, variances, correlations,
                                    outcome_variance_labels, outcome_correlation_labels)},
        moderators=moderators, intercept=intercept, random_intercepts=random_intercepts,
        covariance_components=covariance_components, fixed_variances=fixed_variances, variance_groups=variance_groups,
        method=method,
        test=test, dfs=dfs, confidence_level=confidence_level, tested_coefficients=tested_coefficients,
        profile=selected, sparse=sparse,
    )
    return MetaMultivariateResult(
        result.outcome_levels[term_name], structure, result.random_covariances[term_name],
        result.random_correlations[term_name], result.fit,
        None if result.parameter_intervals is None else result.parameter_intervals.get(term_name, {}),
    )


def meta_multivariate_terms(
    effects: ArrayLike,
    sampling_covariance: ArrayLike,
    outcome_terms: Mapping[str, MetaOutcomeTerm],
    *,
    random_slopes: Mapping[str, "MetaRandomSlopeTerm"] | None = None,
    spatial_terms: Mapping[str, MetaSpatialTerm] | None = None,
    moderators: ArrayLike | None = None,
    intercept: bool = True,
    random_intercepts: Mapping[str, ArrayLike] | None = None,
    covariance_components: Mapping[str, ArrayLike] | None = None,
    fixed_variances: Mapping[str, float] | None = None,
    variance_groups: Mapping[str, str] | None = None,
    method: Literal["ML", "REML"] = "REML",
    test: Literal["z", "t", "knha", "adhoc"] = "z",
    dfs: Literal["residual", "contain"] | ArrayLike = "residual",
    confidence_level: float = 0.95,
    tested_coefficients: ArrayLike | None = None,
    profile: bool | Mapping[str, Sequence[JointParameter]] = False,
    sparse: bool = False,
) -> MetaMultivariateTermsResult:
    """Fit independent outcome, slope and spatial terms in a shared model.

    Each term contributes covariance for outcome pairs within the same
    group. Group and outcome labels can differ between terms. Fixed
    heterogeneous variances follow the outcome order. Fixed UN correlations
    use column-wise order below the diagonal. Repeat a label in a term's
    ``variance_groups`` to share an outcome variance, with ``None`` for
    independently estimated variances. For UN terms, ``correlation_groups``
    uses the same pair order as the correlations.
    Named ``random_slopes`` add grouped random coefficients to the same
    likelihood. Their covariance parameters use their original design units.
    ``spatial_terms`` adds named distance-based covariance matrices, with
    fitted variance and range in ``spatial_parameters``. Pass an empty
    ``outcome_terms`` mapping for models containing slopes or spatial terms alone.
    ``variance_groups`` can tie scalar random-intercept and known-kernel
    variance parameters by name, as in ``meta_multilevel``.
    ``profile=True`` calculates likelihood-ratio intervals for all estimated
    parameters. A mapping such as ``{"study": [("variance", 0)]}`` selects
    parameters by term name, kind and zero-based index. A spatial term
    uses ``("variance", 0)`` for its variance and ``("range", 0)`` for its range.
    """
    y = _real_array(effects, "effects")
    if y.ndim != 1 or len(y) < 2:
        raise ValueError("effects must be a vector with at least two observations")
    if method not in ("ML", "REML"):
        raise ValueError("method must be ML or REML")
    if not isinstance(outcome_terms, Mapping):
        raise ValueError("outcome_terms must be a mapping of named terms")
    if random_slopes is None:
        random_slopes = {}
    if not isinstance(random_slopes, Mapping):
        raise ValueError("random_slopes must be a mapping of named terms")
    if spatial_terms is None:
        spatial_terms = {}
    if not isinstance(spatial_terms, Mapping):
        raise ValueError("spatial_terms must be a mapping of named terms")
    if not (outcome_terms or random_slopes or spatial_terms):
        raise ValueError("provide at least one named outcome, slope, or spatial term")
    size = len(y)
    design, design_scale = _design_matrix(moderators, size, intercept)
    sampling, names, groups, individual_extra, individual_fixed = _structured_inputs(
        size, sampling_covariance, random_intercepts, covariance_components, fixed_variances, sparse,
    )
    sparse = issparse(sampling)
    extra, fixed, membership = _group_variance_components(names, individual_extra, individual_fixed, variance_groups)
    if any(not isinstance(name, str) or not name or name in names for name in outcome_terms):
        raise ValueError("outcome-term names must be nonempty and unique across variance terms")
    if any(not isinstance(name, str) or not name or name in names or name in outcome_terms for name in random_slopes):
        raise ValueError("random-slope names must be nonempty and unique across variance terms")
    other_names = set(names) | outcome_terms.keys() | random_slopes.keys()
    if any(not isinstance(name, str) or not name or name in other_names for name in spatial_terms):
        raise ValueError("spatial names must be nonempty and unique across variance terms")

    layouts, models, outcome_components = {}, [], []
    contained = list(groups.values())
    for name, term in outcome_terms.items():
        if not isinstance(term, MetaOutcomeTerm) or term.structure not in _OUTCOME_STRUCTURES:
            raise ValueError("each outcome term must specify UN, CS, HCS, ID, DIAG, AR, HAR, or CAR")
        study = _codes(term.studies, size, "studies")
        levels, outcome = _outcomes(
            term.outcomes, term.outcome_levels, size, allow_unused=isinstance(term, _ReducedOutcomeTerm),
        )
        layout = _OutcomeLayout(study, outcome, levels, sparse)
        within = layout.within()
        model = _Structure(term.structure, levels, outcome, within)
        outcome_components.append(layout.components(within, model))
        models.append(model)
        layouts[name] = layout
        if test != "z" and isinstance(dfs, str) and dfs == "contain":
            contained.extend((study, _codes(zip(study, outcome, strict=True), size, "study outcomes")))

    slope_terms, source_slopes, slope_designs, slope_models, slope_components = {}, {}, {}, [], []
    covariances, random_kernels = {}, {}
    slope_refit = None
    fitted_sampling = sampling
    original_fixed = {name: float(value) for name, value in zip(names, individual_fixed, strict=True) if np.isfinite(value)}
    if random_slopes:
        from .meta_random_slopes import (
            _SlopeRefit, _grouped_covariance, _prepare_slope_term, _slope_components, _unscale_slope_intervals, _within_groups,
        )

        fitted_sampling = sampling.copy()
        for name, raw_term in random_slopes.items():
            term, z, column_scale, model, source = _prepare_slope_term(name, raw_term, size)
            within = _within_groups(term.groups, sparse)
            slope_terms[name] = term
            source_slopes[name] = source
            contained.append(term.groups)
            if model is None:
                if isinstance(profile, Mapping) and name in profile:
                    raise ValueError(f"{name} has a fixed covariance matrix")
                covariances[name] = term.covariance
                kernel = _grouped_covariance(z, term.covariance, within)
                fitted_sampling += kernel
                random_kernels[name] = kernel
            else:
                slope_designs[name] = (z, column_scale)
                slope_models.append(model)
                slope_components.append(_slope_components(z, within, model))
        slope_refit = _SlopeRefit(source_slopes, slope_designs, original_fixed, sparse)

    blocks = (*outcome_components, *slope_components, extra)
    if sparse:
        components = tuple(kernel for block in blocks for kernel in block)
        objective, scale = _variance_objective(y, fitted_sampling, components, design / design_scale, method)
        projection = None
    else:
        components = np.concatenate(blocks)
        objective, scale, projection = _variance_objective_base(y, fitted_sampling, design / design_scale, method)
        objective = objective.with_components(components, projection)
    spatial = {name: _JointSpatial(term, size, scale, sparse) for name, term in spatial_terms.items()}
    if test != "z" and isinstance(dfs, str) and dfs == "contain":
        for component in spatial.values():
            block = component.term.groups
            site = np.unique(component.location_keys, axis=0, return_inverse=True)[1].reshape(-1)
            contained.extend((block, _codes(zip(block, site, strict=True), size, "spatial locations")))
    configured, constraints = [], {}
    for model, (name, term) in zip(models, outcome_terms.items(), strict=True):
        variance_labels, correlation_labels = term.variance_groups, term.correlation_groups
        variance, correlation = outcome_fixed_parameters(
            model, term.variances, term.correlations, variance_groups=variance_labels, correlation_groups=correlation_labels,
        )
        layout = layouts[name]
        if isinstance(term, _ReducedOutcomeTerm):
            variance, correlation = _deletion_constraints(model, layout, variance, correlation, variance_labels, correlation_labels)
        labels = tuple(None if value is None else tuple(np.atleast_1d(np.asarray(value, dtype=object)))
                       for value in (variance_labels, correlation_labels))
        constraints[name] = (variance, correlation, *labels)
        adapted = constrain_outcome_structure(
            model, variance, correlation, scale, variance_groups=variance_labels, correlation_groups=correlation_labels,
        )
        if adapted.autoregressive:
            outcome = layout.outcomes
            r, c = layout.within().nonzero()
            if hasattr(adapted, "active_levels"):
                active = adapted.active_levels[outcome]
                keep = active[r] & active[c]
                r, c = r[keep], c[keep]
            observed_lags = model.lags[outcome[r], outcome[c]]
            if not np.any(observed_lags % 2):
                if not isinstance(term, _ReducedOutcomeTerm):
                    raise ValueError("the AR correlation sign is not identifiable without an observed odd lag")
                adapted.bounds[-1] = (-1., 0.) if term.original_correlation < 0 else (0., 1.)
        configured.append(adapted)
    free_slopes = {name: slope_terms[name] for name in slope_designs}
    configured.extend(
        constrain_outcome_structure(
            model, term.variances, term.correlations, scale, variance_groups=term.variance_groups,
            correlation_groups=term.correlation_groups, variance_scales=slope_designs[name][1],
        )
        for model, (name, term) in zip(slope_models, free_slopes.items(), strict=True)
    )
    scaled_fixed = fixed / scale
    fitted, scales, best_value, fitted_spatial = _fit_structured_covariances(
        objective, components, configured, scaled_fixed, spatial=tuple(spatial.values()), projection=projection,
    )
    if fitted is None:
        raise ValueError("structured covariance optimization did not converge")

    outcome_count = len(layouts)
    for (name, layout), covariance in zip(layouts.items(), fitted[:outcome_count], strict=True):
        covariances[name] = covariance * scale
        random_kernels[name] = layout.kernel(covariances[name])
    if slope_refit is not None:
        for name, covariance in zip(free_slopes, fitted[outcome_count:], strict=True):
            z, column_scale = slope_designs[name]
            code = free_slopes[name].groups
            normalized = covariance * scale
            random_kernels[name] = _grouped_covariance(z, normalized, _within_groups(code, sparse))
            covariances[name] = normalized / column_scale[:, None] / column_scale
    spatial_parameters = {}
    for (name, component), position in zip(spatial.items(), fitted_spatial, strict=True):
        covariance, _ = component.evaluate(position, gradient=False)
        random_kernels[name] = covariances[name] = covariance * scale
        spatial_parameters[name] = component.summarize(position)
    degrees = dfs
    if test != "z" and isinstance(dfs, str) and dfs == "contain":
        degrees = _degrees_of_freedom(dfs, design, contained)
    kernels = {name: individual_extra[i] for i, name in enumerate(names) if name not in groups}
    variances = dict(zip(names, map(float, scales[membership] * scale), strict=True))
    fit = meta_multilevel(
        y, sampling, moderators=moderators, intercept=intercept, method=method, test=test, dfs=degrees,
        confidence_level=confidence_level, tested_coefficients=tested_coefficients,
        random_intercepts=groups, covariance_components={**kernels, **random_kernels},
        fixed_variances={**variances, **dict.fromkeys(random_kernels, 1.0)},
    )
    structures = {
        name: term.structure for name, term in (*outcome_terms.items(), *random_slopes.items(), *spatial_terms.items())
    }
    covariances = {name: covariances[name] for name in structures}
    correlations = {name: _covariance_correlation(value) for name, value in covariances.items()}
    refit = None
    if not any(isinstance(term, _ReducedOutcomeTerm) for term in outcome_terms.values()):
        autoregressive = {
            name: float(outcome_parameter_estimates(model, covariances[name], correlations[name])[1][0])
            for name, model in zip(layouts, models, strict=True) if model.autoregressive
        }
        refit = _OutcomeRefit(
            layouts, structures, constraints, autoregressive, original_fixed, slope_refit, spatial,
            None if variance_groups is None else dict(variance_groups),
        )
    fit = replace(
        fit, variance_components=variances,
        _estimated_variances=(sum(len(model.bounds) for model in (*configured, *spatial.values()))
                              + int(np.isnan(fixed).sum())),
        _fit_inputs=replace(fit._fit_inputs, reestimation_supported=refit is not None, structured_refit=refit),
    )
    intervals = None
    if not isinstance(profile, (bool, np.bool_)) or profile:
        profile_terms = {**outcome_terms, **free_slopes}
        static_profile = spatial_profile = profile
        if isinstance(profile, Mapping):
            static_profile = {name: terms for name, terms in profile.items() if name not in spatial}
            spatial_profile = {name: terms for name, terms in profile.items() if name in spatial}
        profile_loss = partial(_profile_structured_loss, objective, components, projection=projection)
        profile_correlations = {
            name: _covariance_correlation(value) for name, value in zip(profile_terms, fitted, strict=True)
        }
        intervals, extra_intervals = outcome_profile_intervals(
            static_profile, profile_terms, [*models, *slope_models], configured, fitted, profile_correlations, names, scales,
            scaled_fixed, scale, best_value, fit.confidence_level,
            partial(profile_loss, spatial=tuple(spatial.values())),
            extra_membership=membership,
            variance_scales={name: column_scale for name, (_, column_scale) in slope_designs.items()},
        )
        if spatial:
            intervals.update(joint_spatial_intervals(
                spatial_profile, spatial, dict(zip(spatial, fitted_spatial, strict=True)), spatial_parameters,
                best_value, fit.confidence_level, lambda trial: profile_loss(configured, scaled_fixed, spatial=trial),
            ))
        if slope_refit is not None:
            _unscale_slope_intervals(intervals, slope_designs)
        fit = replace(fit, variance_intervals=extra_intervals)
    return MetaMultivariateTermsResult(
        {name: layout.levels for name, layout in layouts.items()},
        structures, covariances,
        correlations, fit, intervals, spatial_parameters or None,
    )
