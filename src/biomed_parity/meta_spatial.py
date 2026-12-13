"""Spatial random effects for Gaussian meta-regression."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit
from scipy.sparse import csc_matrix, issparse, spmatrix, tril
from scipy.stats import chi2

from .meta_multilevel import (
    Array, MetaMultilevelResult, _codes, _degrees_of_freedom, _design_matrix,
    _structured_inputs, _real_array, _require_estimable, _variance_objective_base, _variance_objective,
    _variance_profile_interval, meta_multilevel,
)


SpatialStructure = Literal["SPEXP", "SPGAU", "SPLIN", "SPRAT", "SPSPH"]
SpatialDistance = Literal["euclidean", "maximum", "manhattan", "gcd"]
_SPATIAL_STRUCTURES = ("SPEXP", "SPGAU", "SPLIN", "SPRAT", "SPSPH")
_SPATIAL_DISTANCES = ("euclidean", "maximum", "manhattan", "gcd")


@dataclass(frozen=True)
class MetaSpatialTerm:
    """One grouped spatial term in a joint meta-regression."""

    coordinates: ArrayLike | None = None
    groups: ArrayLike | None = None
    structure: SpatialStructure = "SPEXP"
    distance: SpatialDistance | Callable[[Array], ArrayLike] = "euclidean"
    distance_matrix: ArrayLike | None = None
    location_ids: ArrayLike | None = None
    distance_levels: ArrayLike | None = None
    tau2: float | None = None
    rho: float | None = None


@dataclass(frozen=True)
class MetaSpatialParameters:
    """Spatial variance and range in the original distance units."""

    tau2: float
    rho: float


@dataclass(frozen=True)
class MetaSpatialResult:
    """Fitted spatial variance, range and row-aligned covariance matrices."""

    structure: str
    tau2: float
    rho: float
    random_covariance: Array | spmatrix
    random_correlation: Array | spmatrix | None
    fit: MetaMultilevelResult
    tau2_interval: tuple[float, float] | None = None
    rho_interval: tuple[float, float] | None = None


def _wrap_longitudes(longitudes):
    wrapped = np.fmod(longitudes, 360)
    wrapped[wrapped >= 180] -= 360
    wrapped[wrapped < -180] += 360
    return wrapped


def _ellipsoid_distances(first, second):
    """Andoyer–Lambert approximation on WGS84, in kilometers."""
    mean_latitude = np.deg2rad((first[:, 1] + second[:, 1]) * 0.5)
    half_latitude = np.deg2rad((first[:, 1] - second[:, 1]) * 0.5)
    half_longitude = np.deg2rad(_wrap_longitudes(first[:, 0] - second[:, 0]) * 0.5)
    sin_f, cos_f = np.sin(mean_latitude), np.cos(mean_latitude)
    sin_g, cos_g = np.sin(half_latitude), np.cos(half_latitude)
    sin_l, cos_l = np.sin(half_longitude), np.cos(half_longitude)
    s = np.hypot(sin_g * cos_l, cos_f * sin_l)
    c = np.hypot(cos_g * cos_l, sin_f * sin_l)
    angle = np.arctan2(s, c)
    ratio = np.divide(s * c, angle, out=np.zeros_like(angle), where=angle > 0)
    latitude_term = np.divide(sin_f * cos_g, c, out=np.zeros_like(c), where=c > 0)
    longitude_term = np.divide(cos_f * sin_g, s, out=np.zeros_like(s), where=s > 0)
    correction = (3 * ratio - 1) * latitude_term**2 - (3 * ratio + 1) * longitude_term**2
    return (2 * 6378.137) * angle * (1 + correction / (2 * 298.257223563))


def _distance_matrix_inputs(distance_matrix, location_ids, distance_levels, size):
    matrix = _real_array(distance_matrix, "distance_matrix")
    if matrix.ndim != 2 or not len(matrix) or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("distance_matrix must be square and nonempty")
    if np.any(matrix < 0) or np.any(np.diag(matrix) != 0):
        raise ValueError("distance_matrix must be nonnegative with a zero diagonal")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=0):
        raise ValueError("distance_matrix must be symmetric")
    if not np.array_equal(matrix, matrix.T):
        matrix = np.where(matrix == matrix.T, matrix, 0.5 * matrix + 0.5 * matrix.T)
    if location_ids is None and distance_levels is None:
        if len(matrix) != size:
            raise ValueError("distance_matrix must have one row per effect when location IDs are omitted")
        return matrix, np.arange(size)
    try:
        if isinstance(distance_levels, (str, bytes)) or isinstance(location_ids, (str, bytes)):
            raise TypeError
        levels, ids = tuple(distance_levels), tuple(location_ids)
    except TypeError as exc:
        raise ValueError("location_ids and distance_levels must be supplied together as sequences") from exc
    if len(levels) != len(matrix) or len(ids) != size:
        raise ValueError("provide one distance level per matrix row and one location ID per effect")
    codes = _codes(levels + ids, len(matrix) + size, "distance levels and location IDs")
    if len(np.unique(codes[:len(matrix)])) != len(matrix):
        raise ValueError("distance_levels must be unique")
    indices = codes[len(matrix):]
    if np.any(indices >= len(matrix)):
        raise ValueError("all location_ids must appear in distance_levels")
    return matrix, indices


class _SpatialGeometry:
    def __init__(self, sites, matrix, groups, structure, distance, sparse=False):
        self.structure = structure
        self.sparse = sparse
        if sparse:
            from ._meta_sparse import sparse_group_kernel

            self.within = sparse_group_kernel(groups)
            lower = tril(self.within, -1, format="coo")
            rows, cols = lower.row, lower.col
        else:
            self.within = groups[:, None] == groups
            rows, cols = np.nonzero(np.tril(self.within, -1))
        if matrix is not None:
            distances = matrix[sites[rows], sites[cols]]
        elif distance == "gcd":
            distances = _ellipsoid_distances(sites[rows], sites[cols])
        else:
            with np.errstate(over="ignore"):
                differences = np.abs(sites[rows] - sites[cols])
                if distance == "maximum":
                    distances = differences.max(axis=1)
                elif distance == "manhattan":
                    distances = differences.sum(axis=1)
                else:
                    distances = np.hypot.reduce(differences, axis=1)
        if not np.isfinite(distances).all():
            raise ValueError("within-group distances exceed the supported numerical range")
        self.psd_blocks = ()
        # The linear kernel and general distances can yield indefinite correlations.
        if matrix is not None or distance != "euclidean" or structure == "SPLIN" or sites.shape[1] > 3:
            ordering = np.argsort(groups, kind="stable")
            boundaries = np.flatnonzero(np.diff(groups[ordering])) + 1
            self.psd_blocks = tuple(np.ix_(block, block) for block in np.split(ordering, boundaries))
        positive = distances > 0
        self.rows, self.cols = rows[positive], cols[positive]
        self.log_distances = np.log(distances[positive])
        if sparse:
            self.coincident = self.within - self.off_diagonal(np.ones(len(self.rows)))
        else:
            self.coincident = self.within.astype(float)
            self.coincident[self.rows, self.cols] = 0
            self.coincident[self.cols, self.rows] = 0

    def off_diagonal(self, values):
        if self.sparse:
            lower = csc_matrix((values, (self.rows, self.cols)), shape=self.within.shape)
            return (lower + lower.T).tocsc()
        result = np.zeros_like(self.within, dtype=float)
        result[self.rows, self.cols] = result[self.cols, self.rows] = values
        return result

    def _correlation_entries(self, log_range, *, gradient):
        log_ratio = self.log_distances - log_range
        with np.errstate(over="ignore", under="ignore"):
            if self.structure == "SPRAT":
                values = expit(-2 * log_ratio)
                derivative = 2 * values * expit(2 * log_ratio) if gradient else None
            elif self.structure in ("SPEXP", "SPGAU"):
                power = 1 if self.structure == "SPEXP" else 2
                powered = power * log_ratio
                attenuation = np.exp(powered)
                values = np.exp(-attenuation)
                derivative = power * np.exp(powered - attenuation) if gradient else None
            else:
                ratio = np.exp(np.minimum(log_ratio, 0))
                values = -np.expm1(np.minimum(log_ratio, 0))
                derivative = np.where(log_ratio <= 0, ratio, 0) if gradient else None
                if self.structure == "SPSPH":
                    if gradient:
                        derivative *= 1.5 * values * (1 + ratio)
                    values = values**2 * (1 + ratio / 2)
        return values, derivative

    def correlation(self, log_range):
        if log_range == np.inf:
            return self.within.astype(float)
        correlation = self.coincident.copy()
        if log_range == -np.inf:
            return correlation
        values, _ = self._correlation_entries(log_range, gradient=False)
        return correlation + self.off_diagonal(values)

    def psd_values(self, correlation):
        for block in self.psd_blocks:
            local = correlation[block]
            yield np.linalg.eigvalsh(local.toarray() if self.sparse else local)[0]

    def require_psd(self, correlation):
        if any(value < -1e-10 for value in self.psd_values(correlation)):
            raise ValueError("the spatial correlation matrix must be positive semidefinite")


def _prepare_spatial_term(term, size, sparse=False):
    structure, distance = term.structure, term.distance
    tau2, rho = term.tau2, term.rho
    if structure not in _SPATIAL_STRUCTURES:
        raise ValueError("structure must be SPEXP, SPGAU, SPLIN, SPRAT, or SPSPH")
    custom_distance = callable(distance)
    if not custom_distance and distance not in _SPATIAL_DISTANCES:
        raise ValueError("distance must be euclidean, maximum, manhattan, gcd, or a callable")
    if tau2 is not None and (not isinstance(tau2, Real) or not np.isfinite(tau2) or tau2 < 0):
        raise ValueError("tau2 must be finite and nonnegative")
    if rho is not None and (not isinstance(rho, Real) or np.isnan(rho) or rho < 0):
        raise ValueError("rho must be nonnegative or positive infinity")
    matrix = coordinates = None
    if term.distance_matrix is not None:
        if term.coordinates is not None or distance != "euclidean":
            raise ValueError("provide either distance_matrix or coordinates with a distance method")
        matrix, sites = _distance_matrix_inputs(term.distance_matrix, term.location_ids, term.distance_levels, size)
        location_keys = matrix if term.location_ids is None else sites
    else:
        if term.coordinates is None:
            raise ValueError("provide coordinates or distance_matrix")
        if term.location_ids is not None or term.distance_levels is not None:
            raise ValueError("location_ids and distance_levels require distance_matrix")
        sites = _real_array(term.coordinates, "coordinates")
        if sites.ndim == 1:
            sites = sites[:, None]
        if sites.ndim != 2 or len(sites) != size or not sites.shape[1]:
            raise ValueError("coordinates must have one row per effect and at least one column")
        if distance == "gcd":
            if sites.shape[1] != 2 or np.any(np.abs(sites[:, 1]) > 90):
                raise ValueError("gcd coordinates must be longitude and latitude in degrees, with latitude in [-90, 90]")
            sites[:, 0] = _wrap_longitudes(sites[:, 0])
            sites[np.abs(sites[:, 1]) == 90, 0] = 0
        location_keys = coordinates = sites
        if custom_distance:
            matrix, sites = _distance_matrix_inputs(distance(sites.copy()), None, None, size)
    blocks = np.zeros(size, dtype=np.intp) if term.groups is None else _codes(term.groups, size, "groups")
    geometry = _SpatialGeometry(sites, matrix, blocks, structure, distance, sparse)
    normalized = replace(
        term, groups=blocks, coordinates=coordinates, distance_matrix=matrix if coordinates is None else None,
        location_ids=sites if term.location_ids is not None else None,
        distance_levels=np.arange(len(matrix)) if term.location_ids is not None else None,
    )
    return geometry, normalized, location_keys, matrix


@dataclass(frozen=True)
class _SpatialRefit:
    structure: SpatialStructure
    groups: NDArray[np.intp]
    coordinates: Array | None
    distance: SpatialDistance | Callable[[Array], ArrayLike]
    distance_matrix: Array | None
    matrix_indices: NDArray[np.intp] | None
    name: str
    tau2: float | None
    fixed_variances: dict[str, float]

    def __call__(self, fit, effects, keep):
        inputs = fit._fit_inputs
        subset = np.ix_(keep, keep)
        if self.coordinates is not None:
            locations = {"coordinates": self.coordinates[keep], "distance": self.distance}
        elif self.matrix_indices is None:
            locations = {"distance_matrix": self.distance_matrix[subset]}
        else:
            locations = {
                "distance_matrix": self.distance_matrix,
                "location_ids": self.matrix_indices[keep],
                "distance_levels": np.arange(len(self.distance_matrix)),
            }
        model = meta_spatial(
            effects[keep], inputs.sampling[subset], groups=self.groups[keep], structure=self.structure,
            tau2=self.tau2, moderators=fit._design[keep, int(inputs.intercept):], intercept=inputs.intercept,
            random_intercepts={name: labels[keep] for name, labels in inputs.groups.items()},
            covariance_components={name: kernel[subset] for name, kernel in inputs.kernels.items() if name != self.name},
            fixed_variances=self.fixed_variances, method=fit.method, test=inputs.test, dfs=inputs.dfs,
            confidence_level=fit.confidence_level, tested_coefficients=fit._tested, **locations,
        )
        source_sites = self.coordinates
        if self.distance_matrix is not None:
            source_sites = np.arange(len(self.groups)) if self.matrix_indices is None else self.matrix_indices
        geometry = _SpatialGeometry(source_sites, self.distance_matrix, self.groups, self.structure, self.distance,
                                    issparse(inputs.sampling))
        log_range = -np.inf if model.rho == 0 or np.isnan(model.rho) else np.log(model.rho)
        correlation = geometry.correlation(log_range)
        if model.tau2 > 0:
            geometry.require_psd(correlation)
        return model.fit, {self.name: correlation}, {"rho": model.rho}


def _range_evaluator(geometry, objective, projection, extra):
    projected_extra = (
        np.stack([projection.T.dot(kernel).dot(projection) for kernel in extra])
        if projection is not None and len(extra) else extra
    )

    def at_range(log_range, fixed):
        free = np.isnan(fixed)
        correlation = geometry.correlation(log_range)
        try:
            geometry.require_psd(correlation)
            if geometry.sparse:
                candidate = objective.with_components((correlation, *extra))
                candidate.require_estimable(fixed)
                return candidate.fit(fixed)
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

    return at_range


def _range_grid(geometry):
    distances = geometry.log_distances
    range_limits = np.log([np.nextafter(0., 1.), np.finfo(float).max])
    return np.unique(np.clip(np.r_[
        np.linspace(distances.min() - 4, distances.max() + 18, 25),
        np.quantile(distances, np.linspace(0, 1, 9)),
    ], *range_limits))


def _profile_range(geometry, evaluate, fixed, *, check_identifiability=True):
    @lru_cache(maxsize=None)
    def at_range(log_range):
        return evaluate(log_range, fixed)

    grid = _range_grid(geometry)
    values = np.array([at_range(x)[1] for x in grid])
    candidates = [-np.inf, np.inf, *grid]

    def finite_endpoint(valid, invalid):
        while abs(valid - invalid) > 1e-8:
            midpoint = (valid + invalid) / 2
            if np.isfinite(at_range(midpoint)[1]):
                valid = midpoint
            else:
                invalid = midpoint
        return valid

    for i in range(1, len(grid) - 1):
        if np.isfinite(values[i]) and values[i] <= min(values[i - 1], values[i + 1]) and (
            values[i] < max(values[i - 1], values[i + 1]) - 1e-10
        ):
            lower, upper = grid[i - 1], grid[i + 1]
            if not np.isfinite(values[i - 1]):
                lower = finite_endpoint(grid[i], lower)
                candidates.append(lower)
            if not np.isfinite(values[i + 1]):
                upper = finite_endpoint(grid[i], upper)
                candidates.append(upper)

            def bounded_loss(x):
                loss = at_range(x)[1]
                # Keep interpolation finite even if an interior trial is invalid.
                return loss if np.isfinite(loss) else values[i] + max(1., abs(values[i]))

            result = minimize_scalar(
                bounded_loss, bounds=(lower, upper), method="bounded",
                options={"xatol": 1e-8},
            )
            if result.success:
                candidates.append(result.x)
    best = min(candidates, key=lambda x: at_range(x)[1])
    variances, value = at_range(best)
    if not np.isfinite(value):
        raise ValueError("spatial covariance optimization did not produce an identifiable positive-definite fit")
    finite_values = [at_range(x)[1] for x in candidates if np.isfinite(at_range(x)[1])]
    if (check_identifiability and variances[0] > 0 and len(finite_values) > 1
            and max(finite_values) - value <= 1e-10):
        raise ValueError("rho is not identifiable in the profiled likelihood")
    # Prefer an exact limit when the difference from a numerical tail is negligible.
    for limit in (-np.inf, np.inf):
        boundary_variances, boundary_value = at_range(limit)
        if boundary_value <= value + 1e-10:
            return limit, boundary_variances, boundary_value
    return best, variances, value


def _range_profile_interval(geometry, optimum, difference):
    distances = geometry.log_distances
    grid = np.unique(np.r_[
        max(np.log(np.nextafter(0., 1.)), distances.min() - 38),
        _range_grid(geometry),
        min(np.log(np.finfo(float).max), distances.max() + 38),
    ])

    def find_bound(points, boundary):
        inside = optimum
        for point in points:
            if difference(point) > 0:
                if not np.isfinite(inside):
                    return float(np.exp(inside))
                root = brentq(difference, min(inside, point), max(inside, point), xtol=1e-9)
                return float(np.exp(root))
            inside = point
        return boundary

    return find_bound(grid[grid < optimum][::-1], 0.0), find_bound(grid[grid > optimum], np.inf)


def _spatial_profile_intervals(geometry, evaluate, fixed, optimum, variances, value, scale, level):
    cutoff = value + chi2.isf(1 - level, 1) / 2
    intervals = {}
    trial = fixed.copy()
    for i in np.flatnonzero(np.isnan(fixed)):

        def variance_difference(variance):
            trial[i] = variance
            if trial[0] == 0:
                return evaluate(-np.inf, trial)[1] - cutoff
            try:
                return _profile_range(geometry, evaluate, trial, check_identifiability=False)[2] - cutoff
            except ValueError:
                return np.inf

        intervals[i] = tuple(bound * scale for bound in _variance_profile_interval(
            variance_difference, variances[i], allow_unbounded=True,
        ))
        trial[i] = np.nan
    rho_interval = None
    if variances[0] > 0:
        @lru_cache(maxsize=None)
        def range_difference(log_range):
            return evaluate(log_range, fixed)[1] - cutoff

        rho_interval = _range_profile_interval(geometry, optimum, range_difference)
    return intervals, rho_interval


def meta_spatial(
    effects: ArrayLike,
    sampling_covariance: ArrayLike,
    coordinates: ArrayLike | None = None,
    *,
    groups: ArrayLike | None = None,
    distance: SpatialDistance | Callable[[Array], ArrayLike] = "euclidean",
    distance_matrix: ArrayLike | None = None,
    location_ids: ArrayLike | None = None,
    distance_levels: ArrayLike | None = None,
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
    profile: bool = False,
    sparse: bool = False,
) -> MetaSpatialResult:
    """Fit one spatial covariance term from coordinates or a distance matrix.

    Rows in the same group can share spatial effects. The default is one
    group. Geographic coordinates for ``distance="gcd"`` use longitude and
    latitude in degrees and give distances in kilometers. A precomputed
    matrix can be aligned to the effect rows or indexed by location IDs
    using ``distance_levels`` as its shared row and column order.
    A callable ``distance`` takes the coordinate matrix and returns an
    effect-aligned distance matrix.

    Provide ``tau2`` or ``rho`` to fix the variance or range, and
    leave either as ``None`` to estimate it. A zero range gives independence
    between distinct locations. An infinite range gives a group intercept.
    Named intercepts or additional fixed covariance kernels may coexist.
    Set ``profile=True`` for likelihood-ratio intervals for estimated spatial
    parameters, reoptimizing the other free covariance parameters.
    """
    y = _real_array(effects, "effects")
    if y.ndim != 1 or len(y) < 2:
        raise ValueError("effects must be a vector with at least two observations")
    if method not in ("ML", "REML"):
        raise ValueError("method must be ML or REML")
    size = len(y)
    design, design_scale = _design_matrix(moderators, size, intercept)
    sampling, names, intercepts, extra, fixed = _structured_inputs(
        size, sampling_covariance, random_intercepts, covariance_components, fixed_variances, sparse,
    )
    sparse = issparse(sampling)
    geometry, term, location_keys, matrix = _prepare_spatial_term(MetaSpatialTerm(
        coordinates, groups, structure, distance, distance_matrix, location_ids, distance_levels, tau2, rho,
    ), size, sparse)
    blocks = term.groups
    original_fixed = {name: float(value) for name, value in zip(names, fixed, strict=True) if np.isfinite(value)}
    fixed_at_fit = original_fixed.copy()
    spatial_name = "spatial"
    while spatial_name in names:
        spatial_name = "_" + spatial_name

    estimated_range = rho is None and tau2 != 0
    spatial_variance = tau2
    if estimated_range:
        if not len(geometry.log_distances):
            raise ValueError("rho is not identifiable without positive within-group distances")
        if sparse:
            objective, scale = _variance_objective(y, sampling, extra, design / design_scale, method)
            projection = None
        else:
            objective, scale, projection = _variance_objective_base(y, sampling, design / design_scale, method)
        range_fixed = np.r_[np.nan if tau2 is None else tau2 / scale, fixed / scale]
        evaluate_range = _range_evaluator(geometry, objective, projection, extra)
        log_range, variances, profile_value = _profile_range(
            geometry, evaluate_range, range_fixed,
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
        site_codes = np.unique(location_keys, axis=0, return_inverse=True)[1].reshape(-1)
        block_sites = _codes(zip(blocks, site_codes, strict=True), size, "spatial locations")
        degrees = _degrees_of_freedom(dfs, design, [blocks, block_sites, *intercepts.values()])
    kernels = {name: extra[i] for i, name in enumerate(names) if name not in intercepts}
    fit = meta_multilevel(
        y, sampling, moderators=moderators, intercept=intercept, method=method, test=test, dfs=degrees,
        confidence_level=confidence_level, tested_coefficients=tested_coefficients,
        random_intercepts=intercepts, covariance_components={**kernels, spatial_name: correlation},
        fixed_variances=fixed_at_fit,
        profile=profile and not estimated_range,
    )
    if estimated_range:
        refit = _SpatialRefit(
            structure, blocks, term.coordinates, distance, matrix, term.location_ids,
            spatial_name, tau2, original_fixed,
        )
        fit = replace(
            fit, _estimated_variances=int(np.isnan(fixed).sum()) + int(tau2 is None) + 1,
            _fit_inputs=replace(fit._fit_inputs, structured_refit=refit),
        )
    spatial_variance = fit.variance_components[spatial_name]
    fitted_range = np.nan if rho is None and spatial_variance == 0 else float(np.exp(log_range))
    if not estimated_range and rho is not None:
        fitted_range = float(rho)
    tau2_interval = rho_interval = None
    if profile:
        if estimated_range:
            intervals, rho_interval = _spatial_profile_intervals(
                geometry, evaluate_range, range_fixed, log_range, variances, profile_value, scale, confidence_level,
            )
            tau2_interval = intervals.get(0)
            component_names = (spatial_name, *names)
            fit = replace(fit, variance_intervals={component_names[i]: bounds for i, bounds in intervals.items()})
        else:
            tau2_interval = fit.variance_intervals.get(spatial_name)
    return MetaSpatialResult(
        structure, spatial_variance, fitted_range, spatial_variance * correlation,
        correlation if spatial_variance > 0 else (None if sparse else np.full_like(correlation, np.nan)),
        fit, tau2_interval, rho_interval,
    )
