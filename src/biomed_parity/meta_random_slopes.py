"""Grouped random-coefficient covariance terms for meta-regression."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .meta_multilevel import (
    Array, MetaMultilevelResult, _codes, _covariance, _degrees_of_freedom, _design_matrix, _random_components,
    _real_array, _variance_objective, meta_multilevel,
)
from .meta_multivariate import _Structure, _covariance_correlation, _fit_structured_covariances


@dataclass(frozen=True)
class MetaRandomSlopeTerm:
    """One grouped random design, with an optional known covariance matrix."""

    groups: ArrayLike
    predictors: ArrayLike | None = None
    structure: Literal["GEN", "GDIAG"] = "GEN"
    intercept: bool = True
    covariance: ArrayLike | None = None


@dataclass(frozen=True)
class MetaRandomSlopesResult:
    """Random-coefficient covariances on their input scale and fixed-effect fit."""

    random_covariances: dict[str, Array]
    random_correlations: dict[str, Array]
    fit: MetaMultilevelResult


@dataclass(frozen=True)
class _SlopeRefit:
    terms: dict[str, MetaRandomSlopeTerm]
    scaled_designs: dict[str, tuple[Array, Array]]
    fixed_variances: dict[str, float]

    def __call__(self, fit, effects, keep):
        inputs = fit._fit_inputs
        subset = np.ix_(keep, keep)
        terms = {
            name: replace(term, groups=term.groups[keep], predictors=term.predictors[keep])
            for name, term in self.terms.items()
        }
        model = meta_random_slopes(
            effects[keep], inputs.sampling[subset], terms,
            moderators=fit._design[keep, int(inputs.intercept):], intercept=inputs.intercept,
            random_intercepts={name: labels[keep] for name, labels in inputs.groups.items()},
            covariance_components={name: kernel[subset] for name, kernel in inputs.kernels.items() if name not in terms},
            fixed_variances=self.fixed_variances, method=fit.method, test=inputs.test, dfs=inputs.dfs,
            confidence_level=fit.confidence_level, tested_coefficients=fit._tested,
        )
        covariances, kernels = model.random_covariances.copy(), {}
        for name, (design, scale) in self.scaled_designs.items():
            covariance = covariances[name]
            groups = self.terms[name].groups
            kernels[name] = _grouped_covariance(design, covariance, groups[:, None] == groups)
            covariances[name] = covariance / scale[:, None] / scale
        return model.fit, kernels, covariances


def _slope_components(design, within, model):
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
) -> MetaRandomSlopesResult:
    """Fit independent grouped random-coefficient vectors jointly by ML or REML.

    Each named term contributes Z G Z' within its own groups. GEN estimates
    an unstructured positive semidefinite G; GDIAG estimates only the
    diagonal. Grouping can be nested or crossed across terms. Supplying
    covariance fixes all entries of a term's G on its original design scale.
    A term's random intercept is independent of the fixed-effect intercept
    option. Additional scalar variance terms follow meta_multilevel.
    """
    y = _real_array(effects, "effects")
    if y.ndim != 1 or len(y) < 2:
        raise ValueError("effects must be a vector with at least two observations")
    if method not in ("ML", "REML"):
        raise ValueError("method must be ML or REML")
    if not isinstance(random_slopes, Mapping) or not random_slopes:
        raise ValueError("random_slopes must contain at least one named term")
    n = len(y)
    design, design_scale = _design_matrix(moderators, n, intercept)
    sampling = _covariance(sampling_covariance, n, "sampling_covariance", vector=True)
    names, groups, extra, fixed = _random_components(n, random_intercepts, covariance_components, fixed_variances)
    if any(not isinstance(name, str) or not name or name in names for name in random_slopes):
        raise ValueError("random-slope names must be nonempty and unique across variance terms")

    term_inputs, slope_groups = {}, []
    refit_terms, scaled_designs = {}, {}
    free_terms, models, slopes = [], [], []
    random_covariances, random_kernels = {}, {}
    for name, term in random_slopes.items():
        if not isinstance(term, MetaRandomSlopeTerm) or term.structure not in ("GEN", "GDIAG"):
            raise ValueError("each random-slope term must specify GEN or GDIAG")
        if not isinstance(term.intercept, (bool, np.bool_)):
            raise ValueError("a random-slope term's intercept must be Boolean")
        code = _codes(term.groups, n, name)
        z, z_scale = _design_matrix(term.predictors, n, term.intercept)
        within = code[:, None] == code
        slope_groups.append(code)
        term_inputs[name] = (z, z_scale, within)
        if term.covariance is None:
            model = _Structure("UN" if term.structure == "GEN" else "DIAG", range(z.shape[1]))
            scaled = z / z_scale
            free_terms.append(name)
            models.append(model)
            slopes.append(_slope_components(scaled, within, model))
            refit_terms[name] = replace(term, groups=code, predictors=scaled[:, int(term.intercept):])
            scaled_designs[name] = (scaled, z_scale)
        else:
            covariance = _covariance(term.covariance, z.shape[1], f"{name} covariance")
            if term.structure == "GDIAG" and np.any(covariance != np.diag(covariance.diagonal())):
                raise ValueError("a fixed GDIAG covariance must be diagonal")
            random_covariances[name] = covariance
            random_kernels[name] = _grouped_covariance(z, covariance, within)
            refit_terms[name] = replace(term, groups=code, predictors=z[:, int(term.intercept):], covariance=covariance)

    extra_variances = fixed
    if models:
        fitted_sampling = sampling.copy()
        for kernel in random_kernels.values():
            fitted_sampling += kernel
        components = np.concatenate((*slopes, extra))
        objective, scale = _variance_objective(y, fitted_sampling, components, design / design_scale, method)
        fitted, extra_variances, _ = _fit_structured_covariances(objective, components, models, fixed / scale)
        if fitted is None:
            raise ValueError("random-slope covariance optimization did not converge")
        extra_variances *= scale
        for name, covariance in zip(free_terms, fitted, strict=True):
            z, column_scale, within = term_inputs[name]
            scaled = z / column_scale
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
    if models:
        refit = _SlopeRefit(refit_terms, scaled_designs, {
            name: float(value) for name, value in zip(names, fixed, strict=True) if np.isfinite(value)
        })
    fit = replace(
        fit,
        variance_components={name: fit.variance_components[name] for name in names},
        _estimated_variances=sum(len(model.bounds) for model in models) + int(np.isnan(fixed).sum()),
        _fit_inputs=replace(fit._fit_inputs, structured_refit=refit),
    )
    covariances = {name: random_covariances[name] for name in random_slopes}
    return MetaRandomSlopesResult(covariances, {name: _covariance_correlation(g) for name, g in covariances.items()}, fit)


def _grouped_covariance(design, covariance, within):
    kernel = within * np.einsum("ij,jk,lk->il", design, covariance, design)
    return (kernel + kernel.T) / 2
