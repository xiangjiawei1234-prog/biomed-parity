"""Spatial random effects for Gaussian meta-regression."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize_scalar
from scipy.special import expit

from .meta_multilevel import (
    Array, MetaMultilevelResult, _codes, _covariance, _degrees_of_freedom, _design_matrix,
    _random_components, _real_array, _require_estimable, _variance_objective_base, meta_multilevel,
)


SpatialStructure = Literal["SPEXP", "SPGAU", "SPLIN", "SPRAT", "SPSPH"]
_SPATIAL_STRUCTURES = ("SPEXP", "SPGAU", "SPLIN", "SPRAT", "SPSPH")


@dataclass(frozen=True)
class MetaSpatialResult:
    """Fitted spatial variance, range and row-aligned covariance matrices."""

    structure: str
    tau2: float
    rho: float
    random_covariance: Array
    random_correlation: Array
    fit: MetaMultilevelResult


class _SpatialGeometry:
    def __init__(self, coordinates, groups, structure):
        self.structure = structure
        self.within = groups[:, None] == groups
        rows, cols = np.nonzero(np.tril(self.within, -1))
        with np.errstate(over="ignore"):
            differences = coordinates[rows] - coordinates[cols]
            distances = (np.abs(differences[:, 0]) if coordinates.shape[1] == 1
                         else np.hypot(differences[:, 0], differences[:, 1]))
        if not np.isfinite(distances).all():
            raise ValueError("within-group distances exceed the supported numerical range")
        positive = distances > 0
        self.rows, self.cols = rows[positive], cols[positive]
        self.log_distances = np.log(distances[positive])
        self.coincident = self.within.astype(float)
        self.coincident[self.rows, self.cols] = 0
        self.coincident[self.cols, self.rows] = 0

    def correlation(self, log_range):
        if log_range == np.inf:
            return self.within.astype(float)
        correlation = self.coincident.copy()
        if log_range == -np.inf:
            return correlation
        log_ratio = self.log_distances - log_range
        with np.errstate(over="ignore", under="ignore"):
            if self.structure == "SPRAT":
                values = expit(-2 * log_ratio)
            elif self.structure == "SPEXP":
                values = np.exp(-np.exp(log_ratio))
            elif self.structure == "SPGAU":
                values = np.exp(-np.exp(2 * log_ratio))
            else:
                ratio = np.exp(np.minimum(log_ratio, 0))
                values = -np.expm1(np.minimum(log_ratio, 0))
                if self.structure == "SPSPH":
                    values = values**2 * (1 + ratio / 2)
        correlation[self.rows, self.cols] = values
        correlation[self.cols, self.rows] = values
        return correlation

    def require_psd(self, correlation):
        # The radial linear kernel is not guaranteed to be PSD in two dimensions.
        if self.structure == "SPLIN" and np.linalg.eigvalsh(correlation)[0] < -1e-10:
            raise ValueError("the spatial correlation matrix must be positive semidefinite")


def _profile_range(geometry, objective, projection, extra, fixed):
    free = np.isnan(fixed)
    projected_extra = (
        np.stack([projection.T.dot(kernel).dot(projection) for kernel in extra])
        if projection is not None and len(extra) else extra
    )

    @lru_cache(maxsize=None)
    def at_range(log_range):
        correlation = geometry.correlation(log_range)
        try:
            geometry.require_psd(correlation)
            projected = projection.T.dot(correlation).dot(projection) if projection is not None else correlation
            if len(extra):
                components = np.concatenate((projected[None], projected_extra))
                unprojected = np.concatenate((correlation[None], extra))
            else:
                components, unprojected = projected[None], correlation[None]
            _require_estimable(components[free], unprojected[free])
            return replace(objective, components=components).fit(fixed)
        except ValueError:
            return None, np.inf

    distances = geometry.log_distances
    range_limits = np.log([np.nextafter(0., 1.), np.finfo(float).max])
    grid = np.unique(np.clip(np.r_[
        np.linspace(distances.min() - 4, distances.max() + 18, 25),
        np.quantile(distances, np.linspace(0, 1, 9)),
    ], *range_limits))
    values = np.array([at_range(x)[1] for x in grid])
    candidates = [-np.inf, np.inf, *grid]
    for i in range(1, len(grid) - 1):
        if values[i] <= min(values[i - 1], values[i + 1]) and (
            values[i] < max(values[i - 1], values[i + 1]) - 1e-10
        ):
            result = minimize_scalar(
                lambda x: at_range(x)[1], bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                options={"xatol": 1e-8},
            )
            if result.success:
                candidates.append(result.x)
    best = min(candidates, key=lambda x: at_range(x)[1])
    variances, value = at_range(best)
    if not np.isfinite(value):
        raise ValueError("spatial covariance optimization did not produce an identifiable positive-definite fit")
    finite_values = [at_range(x)[1] for x in candidates if np.isfinite(at_range(x)[1])]
    if variances[0] > 0 and len(finite_values) > 1 and max(finite_values) - value <= 1e-10:
        raise ValueError("rho is not identifiable in the profiled likelihood")
    # Prefer an exact limit when the difference from a numerical tail is negligible.
    for limit in (-np.inf, np.inf):
        boundary_variances, boundary_value = at_range(limit)
        if boundary_value <= value + 1e-10:
            return limit, boundary_variances
    return best, variances


def meta_spatial(
    effects: ArrayLike,
    sampling_covariance: ArrayLike,
    coordinates: ArrayLike,
    *,
    groups: ArrayLike | None = None,
    structure: SpatialStructure = "SPEXP",
    tau2: float | None = None,
    rho: float | None = None,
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
) -> MetaSpatialResult:
    """Fit one spatial covariance term with one- or two-dimensional coordinates.

    Rows in the same group can share spatial effects. The default is one
    group. Provide ``tau2`` or ``rho`` to fix the variance or range, and
    leave either as ``None`` to estimate it. A zero range gives independence
    between distinct locations. An infinite range gives a group intercept.
    Named intercepts or additional fixed covariance kernels may coexist.
    """
    y = _real_array(effects, "effects")
    if y.ndim != 1 or len(y) < 2:
        raise ValueError("effects must be a vector with at least two observations")
    if structure not in _SPATIAL_STRUCTURES:
        raise ValueError("structure must be SPEXP, SPGAU, SPLIN, SPRAT, or SPSPH")
    if method not in ("ML", "REML"):
        raise ValueError("method must be ML or REML")
    if tau2 is not None and (not isinstance(tau2, Real) or not np.isfinite(tau2) or tau2 < 0):
        raise ValueError("tau2 must be finite and nonnegative")
    if rho is not None and (not isinstance(rho, Real) or np.isnan(rho) or rho < 0):
        raise ValueError("rho must be nonnegative or positive infinity")
    size = len(y)
    design, design_scale = _design_matrix(moderators, size, intercept)
    sampling = _covariance(sampling_covariance, size, "sampling_covariance", vector=True)
    sites = _real_array(coordinates, "coordinates")
    if sites.ndim == 1:
        sites = sites[:, None]
    if sites.shape not in ((size, 1), (size, 2)):
        raise ValueError("coordinates must have one row per effect and one or two columns")
    blocks = np.zeros(size, dtype=np.intp) if groups is None else _codes(groups, size, "groups")
    geometry = _SpatialGeometry(sites, blocks, structure)
    names, intercepts, extra, fixed = _random_components(
        size, random_intercepts, covariance_components, fixed_variances,
    )
    fixed_at_fit = {name: float(value) for name, value in zip(names, fixed, strict=True) if np.isfinite(value)}
    spatial_name = "spatial"
    while spatial_name in names:
        spatial_name = "_" + spatial_name

    estimated_range = rho is None and tau2 != 0
    spatial_variance = tau2
    if estimated_range:
        if not len(geometry.log_distances):
            raise ValueError("rho is not identifiable without positive within-group distances")
        objective, scale, projection = _variance_objective_base(y, sampling, design / design_scale, method)
        spatial_fixed = np.nan if tau2 is None else tau2 / scale
        log_range, variances = _profile_range(
            geometry, objective, projection, extra, np.r_[spatial_fixed, fixed / scale],
        )
        spatial_variance = float(variances[0] * scale)
        fixed_at_fit = dict(zip(names, map(float, variances[1:] * scale), strict=True))
    else:
        log_range = -np.inf if rho is None or rho == 0 else np.log(rho)
    correlation = geometry.correlation(log_range)
    geometry.require_psd(correlation)
    if spatial_variance is not None:
        fixed_at_fit[spatial_name] = float(spatial_variance)
    degrees = dfs
    if test != "z" and isinstance(dfs, str) and dfs == "contain":
        site_codes = np.unique(sites, axis=0, return_inverse=True)[1].reshape(-1)
        block_sites = _codes(zip(blocks, site_codes, strict=True), size, "spatial locations")
        degrees = _degrees_of_freedom(dfs, design, [blocks, block_sites, *intercepts.values()])
    kernels = {name: extra[i] for i, name in enumerate(names) if name not in intercepts}
    fit = meta_multilevel(
        y, sampling, moderators=moderators, intercept=intercept, method=method, test=test, dfs=degrees,
        confidence_level=confidence_level, tested_coefficients=tested_coefficients,
        random_intercepts=intercepts, covariance_components={**kernels, spatial_name: correlation},
        fixed_variances=fixed_at_fit,
    )
    if estimated_range:
        fit = replace(
            fit, _estimated_variances=int(np.isnan(fixed).sum()) + int(tau2 is None) + 1,
            _fit_inputs=replace(fit._fit_inputs, reestimation_supported=False),
        )
    spatial_variance = fit.variance_components[spatial_name]
    fitted_range = np.nan if rho is None and spatial_variance == 0 else float(np.exp(log_range))
    if not estimated_range and rho is not None:
        fitted_range = float(rho)
    return MetaSpatialResult(
        structure, spatial_variance, fitted_range, spatial_variance * correlation,
        correlation if spatial_variance > 0 else np.full_like(correlation, np.nan), fit,
    )
