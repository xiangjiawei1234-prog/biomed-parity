"""Grouped random-coefficient covariance terms for meta-regression."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csc_matrix, issparse

from ._meta_outcome_constraints import constrain_outcome_structure, outcome_fixed_parameters, outcome_parameter_groups
from ._meta_outcome_profiles import MetaOutcomeInterval, OutcomeParameter, outcome_profile_intervals
from .meta_multilevel import (
    Array, MetaMultilevelResult, _codes, _covariance, _degrees_of_freedom, _design_matrix, _structured_inputs,
    _real_array, _variance_objective, meta_multilevel,
)
from .meta_multivariate import (
    _Structure, _covariance_correlation, _fit_structured_covariances, _profile_structured_loss,
)


@dataclass(frozen=True)
class MetaRandomSlopeTerm:
    """One grouped random design, with an optional known covariance matrix."""

    groups: ArrayLike
    predictors: ArrayLike | None = None
    structure: Literal["GEN", "GDIAG"] = "GEN"
    intercept: bool = True
    covariance: ArrayLike | None = None
    variances: ArrayLike | None = None
    correlations: ArrayLike | None = None
    variance_groups: ArrayLike | None = None
    correlation_groups: ArrayLike | None = None


@dataclass(frozen=True)
class MetaRandomSlopesResult:
    """Random-coefficient covariances on their input scale and fixed-effect fit."""

    random_covariances: dict[str, Array]
    random_correlations: dict[str, Array]
    fit: MetaMultilevelResult
    parameter_intervals: dict[str, dict[OutcomeParameter, MetaOutcomeInterval]] | None = None


@dataclass(frozen=True)
class _SlopeRefit:
    terms: dict[str, MetaRandomSlopeTerm]
    scaled_designs: dict[str, tuple[Array, Array]]
    fixed_variances: dict[str, float]
    sparse: bool = False

    def subset(self, keep):
        return {
            name: replace(term, groups=term.groups[keep], predictors=term.predictors[keep])
            for name, term in self.terms.items()
        }

    def kernels(self, covariances):
        kernels = {}
        for name, (design, scale) in self.scaled_designs.items():
            covariance = covariances[name] * scale[:, None] * scale
            groups = self.terms[name].groups
            kernels[name] = _grouped_covariance(design, covariance, _within_groups(groups, self.sparse))
        return kernels

    def __call__(self, fit, effects, keep):
        inputs = fit._fit_inputs
        subset = np.ix_(keep, keep)
        terms = self.subset(keep)
        model = meta_random_slopes(
            effects[keep], inputs.sampling[subset], terms,
            moderators=fit._design[keep, int(inputs.intercept):], intercept=inputs.intercept,
            random_intercepts={name: labels[keep] for name, labels in inputs.groups.items()},
            covariance_components={name: kernel[subset] for name, kernel in inputs.kernels.items() if name not in terms},
            fixed_variances=self.fixed_variances, method=fit.method, test=inputs.test, dfs=inputs.dfs,
            confidence_level=fit.confidence_level, tested_coefficients=fit._tested,
        )
        return model.fit, self.kernels(model.random_covariances), model.random_covariances


def _prepare_slope_term(name, term, size):
    if not isinstance(term, MetaRandomSlopeTerm) or term.structure not in ("GEN", "GDIAG"):
        raise ValueError("each random-slope term must specify GEN or GDIAG")
    if not isinstance(term.intercept, (bool, np.bool_)):
        raise ValueError("a random-slope term's intercept must be Boolean")
    code = _codes(term.groups, size, name)
    design, scale = _design_matrix(term.predictors, size, term.intercept)
    intercept = int(term.intercept)
    if term.covariance is not None:
        if any(value is not None for value in (term.variances, term.correlations, term.variance_groups, term.correlation_groups)):
            raise ValueError("specify a covariance matrix or individual random-slope parameters")
        covariance = _covariance(term.covariance, design.shape[1], f"{name} covariance")
        if term.structure == "GDIAG" and np.any(covariance != np.diag(covariance.diagonal())):
            raise ValueError("a fixed GDIAG covariance must be diagonal")
        source = replace(term, groups=code, predictors=design[:, intercept:], covariance=covariance)
        return source, design, scale, None, source

    model = _Structure("UN" if term.structure == "GEN" else "DIAG", range(design.shape[1]))
    variance, correlation = outcome_fixed_parameters(
        model, term.variances, term.correlations, variance_groups=term.variance_groups,
        correlation_groups=term.correlation_groups,
    )
    variance_groups = None if term.variance_groups is None else outcome_parameter_groups(
        term.variance_groups, len(variance), "variance",
    )
    correlation_groups = None if term.correlation_groups is None else outcome_parameter_groups(
        term.correlation_groups, len(correlation), "correlation",
    )
    source = replace(term, groups=code, predictors=design[:, intercept:], variances=variance, correlations=correlation,
                     variance_groups=variance_groups, correlation_groups=correlation_groups)
    scaled = design / scale
    with np.errstate(over="ignore", under="ignore"):
        scaled_variance = (np.sqrt(variance) * scale)**2
    if np.any(np.isinf(scaled_variance)) or np.any((variance > 0) & (scaled_variance == 0)):
        raise ValueError("fixed random-slope variances exceed the supported design scale")
    return replace(source, predictors=scaled[:, intercept:], variances=scaled_variance), scaled, scale, model, source


def _unscale_slope_intervals(intervals, designs):
    for name, (_, scale) in designs.items():
        entries = intervals.get(name, {})
        for (kind, index), interval in entries.items():
            if kind == "variance":
                column = scale[index]
                entries[kind, index] = MetaOutcomeInterval(
                    interval.estimate / column / column, interval.lower / column / column,
                    interval.upper / column / column,
                )


def _within_groups(code, sparse):
    if sparse:
        from ._meta_sparse import sparse_group_kernel

        return sparse_group_kernel(code).tocoo()
    return code[:, None] == code


def _slope_components(design, within, model):
    if issparse(within):
        r, c = within.row, within.col
        kernels = []
        for i, j in zip(model.rows, model.cols, strict=True):
            data = design[r, i] * design[c, j]
            if i != j:
                data += design[r, j] * design[c, i]
            kernel = csc_matrix((data, (r, c)), shape=within.shape)
            kernel.eliminate_zeros()
            kernels.append(kernel)
        return tuple(kernels)
    result = []
    for i, j in zip(model.rows, model.cols, strict=True):
        kernel = np.outer(design[:, i], design[:, j])
        if i != j:
            kernel = kernel + kernel.T
        result.append(within * kernel)
    return np.stack(result)


def meta_random_slopes(
    effects: ArrayLike,
    sampling_covariance: ArrayLike,
    random_slopes: Mapping[str, MetaRandomSlopeTerm],
    *,
    moderators: ArrayLike | None = None,
    intercept: bool = True,
    random_intercepts: Mapping[str, ArrayLike] | None = None,
    covariance_components: Mapping[str, ArrayLike] | None = None,
    fixed_variances: Mapping[str, float] | None = None,
    method: Literal["ML", "REML"] = "REML",
    test: Literal["z", "t", "knha", "adhoc"] = "z",
    dfs: Literal["residual", "contain"] | ArrayLike = "residual",
    confidence_level: float = 0.95,
    tested_coefficients: ArrayLike | None = None,
    profile: bool | Mapping[str, Sequence[OutcomeParameter]] = False,
    sparse: bool = False,
) -> MetaRandomSlopesResult:
    """Fit independent grouped random-coefficient vectors jointly by ML or REML.

    Each named term contributes Z G Z' within its own groups. GEN estimates
    an unstructured positive semidefinite G; GDIAG estimates only the
    diagonal. Grouping can be nested or crossed across terms. Supplying
    covariance fixes all entries of a term's G on its original design scale.
    Fix selected parameters with variances and correlations, using None or
    NaN for free entries. Set profile=True for likelihood-ratio intervals or
    select parameters by term name, kind and zero-based index.
    Repeat a label in a term's variance_groups or correlation_groups to
    estimate equal parameters in the original predictor units.
    A term's random intercept is independent of the fixed-effect intercept
    option. Additional scalar variance terms follow meta_multilevel.
    Set sparse=True or supply a sparse covariance to construct only
    within-group pairs and use sparse ML or REML factorization.
    """
    y = _real_array(effects, "effects")
    if y.ndim != 1 or len(y) < 2:
        raise ValueError("effects must be a vector with at least two observations")
    if method not in ("ML", "REML"):
        raise ValueError("method must be ML or REML")
    if not isinstance(random_slopes, Mapping) or not random_slopes:
        raise ValueError("random_slopes must contain at least one named term")
    if not isinstance(profile, (bool, np.bool_, Mapping)):
        raise ValueError("profile must be Boolean or a mapping of term names to parameter selectors")
    needs_profile = isinstance(profile, Mapping) or bool(profile)
    n = len(y)
    design, design_scale = _design_matrix(moderators, n, intercept)
    sampling, names, groups, extra, fixed = _structured_inputs(
        n, sampling_covariance, random_intercepts, covariance_components, fixed_variances, sparse,
    )
    sparse = issparse(sampling)
    if any(not isinstance(name, str) or not name or name in names for name in random_slopes):
        raise ValueError("random-slope names must be nonempty and unique across variance terms")

    term_inputs, slope_groups = {}, []
    refit_terms, fitted_terms, scaled_designs = {}, {}, {}
    free_terms, base_models, slopes = [], [], []
    random_covariances, random_kernels = {}, {}
    for name, term in random_slopes.items():
        term, z, z_scale, model, source = _prepare_slope_term(name, term, n)
        code = term.groups
        within = _within_groups(code, sparse)
        slope_groups.append(code)
        term_inputs[name] = (z, z_scale, within)
        refit_terms[name] = source
        if model is not None:
            free_terms.append(name)
            fitted_terms[name] = term
            base_models.append(model)
            slopes.append(_slope_components(z, within, model))
            scaled_designs[name] = (z, z_scale)
        else:
            if isinstance(profile, Mapping) and name in profile:
                raise ValueError(f"{name} has a fixed covariance matrix")
            random_covariances[name] = term.covariance
            random_kernels[name] = _grouped_covariance(z, term.covariance, within)

    extra_variances = fixed
    models = []
    if base_models or needs_profile:
        fitted_sampling = sampling.copy()
        for kernel in random_kernels.values():
            fitted_sampling += kernel
        components = tuple(k for block in (*slopes, extra) for k in block) if sparse else np.concatenate((*slopes, extra))
        objective, scale = _variance_objective(y, fitted_sampling, components, design / design_scale, method)
        profile_terms = fitted_terms
        models = [
            constrain_outcome_structure(
                model, term.variances, term.correlations, scale, variance_groups=term.variance_groups,
                correlation_groups=term.correlation_groups, variance_scales=scaled_designs[name][1],
            )
            for model, (name, term) in zip(base_models, profile_terms.items(), strict=True)
        ]
        scaled_fixed = fixed / scale
        fitted, fitted_extra, best_value, _ = _fit_structured_covariances(objective, components, models, scaled_fixed)
        if fitted is None:
            raise ValueError("random-slope covariance optimization did not converge")
        extra_variances = fitted_extra * scale
        for name, covariance in zip(free_terms, fitted, strict=True):
            scaled, column_scale, within = term_inputs[name]
            random_kernels[name] = _grouped_covariance(scaled, covariance * scale, within)
            random_covariances[name] = covariance * scale / column_scale[:, None] / column_scale

    degrees = dfs
    if test != "z" and isinstance(dfs, str) and dfs == "contain":
        degrees = _degrees_of_freedom(dfs, design, [*slope_groups, *groups.values()])
    kernels = {name: extra[i] for i, name in enumerate(names) if name not in groups}
    variances = {name: float(value) for name, value in zip(names, extra_variances, strict=True)
                 if np.isfinite(value)}
    fit = meta_multilevel(
        y, sampling, moderators=moderators, intercept=intercept, method=method, test=test, dfs=degrees,
        confidence_level=confidence_level, tested_coefficients=tested_coefficients,
        random_intercepts=groups, covariance_components={**kernels, **random_kernels},
        fixed_variances={**variances, **dict.fromkeys(random_kernels, 1.0)},
    )
    refit = None
    fit_inputs = fit._fit_inputs
    original_fixed = {name: float(value) for name, value in zip(names, fixed, strict=True) if np.isfinite(value)}
    if models:
        refit = _SlopeRefit(refit_terms, scaled_designs, original_fixed, sparse)
    elif needs_profile:
        fit_inputs = replace(fit_inputs, fixed_variances={**original_fixed, **dict.fromkeys(random_kernels, 1.0)})
    fit = replace(
        fit,
        variance_components={name: fit.variance_components[name] for name in names},
        _estimated_variances=sum(len(model.bounds) for model in models) + int(np.isnan(fixed).sum()),
        _fit_inputs=replace(fit_inputs, structured_refit=refit),
    )
    covariances = {name: random_covariances[name] for name in random_slopes}
    correlations = {name: _covariance_correlation(g) for name, g in covariances.items()}
    intervals = None
    if needs_profile:
        scaled_correlations = {name: _covariance_correlation(g) for name, g in zip(free_terms, fitted, strict=True)}
        intervals, extra_intervals = outcome_profile_intervals(
            profile, profile_terms, base_models, models, fitted, scaled_correlations, names, fitted_extra,
            scaled_fixed, scale, best_value, fit.confidence_level,
            partial(_profile_structured_loss, objective, components),
            variance_scales={name: column_scale for name, (_, column_scale) in scaled_designs.items()},
        )
        _unscale_slope_intervals(intervals, scaled_designs)
        fit = replace(fit, variance_intervals=extra_intervals)
    return MetaRandomSlopesResult(covariances, correlations, fit, intervals)


def _grouped_covariance(design, covariance, within):
    if issparse(within):
        r, c = within.row, within.col
        transformed = np.einsum("ij,jk->ik", design, covariance)
        data = np.einsum("ij,ij->i", transformed[r], design[c])
        kernel = csc_matrix((data, (r, c)), shape=within.shape)
        return ((kernel + kernel.T) * .5).tocsc()
    kernel = within * np.einsum("ij,jk,lk->il", design, covariance, design)
    return (kernel + kernel.T) / 2
