"""Numerical nomogram axes for an explicit prefit regression design."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from math import ceil, floor, isfinite, log10, prod
from numbers import Integral, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri

from .rms_prediction import DataDistribution, prediction_grid


@dataclass(frozen=True)
class NomogramTerm:
    """One set of coefficients evaluated across a predictor and interaction profiles."""

    columns: Sequence[int]
    ticks: ArrayLike | None = None
    by: Mapping[str, ArrayLike | None] = field(default_factory=dict)


@dataclass(frozen=True)
class NomogramConfidence:
    """Point-scale centers, standard errors and pointwise confidence levels."""

    points: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    levels: NDArray[np.float64]
    percentile_bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None

    @property
    def lower(self):
        if self.percentile_bounds is not None:
            return self.percentile_bounds[0]
        return self.points[:, None] + self.standard_error[:, None] * ndtri((1 - self.levels) / 2)

    @property
    def upper(self):
        if self.percentile_bounds is not None:
            return self.percentile_bounds[1]
        return self.points[:, None] - self.standard_error[:, None] * ndtri((1 - self.levels) / 2)


@dataclass(frozen=True)
class PointsAxis:
    predictor: str
    by: dict[str, object]
    ticks: NDArray
    effects: NDArray[np.float64]
    points: NDArray[np.float64]
    confidence: NomogramConfidence | None = None


@dataclass(frozen=True)
class OutcomeAxis:
    ticks: NDArray[np.float64]
    linear_predictor: NDArray[np.float64]
    points: NDArray[np.float64]


@dataclass(frozen=True)
class Nomogram:
    predictor_axes: tuple[PointsAxis, ...]
    linear_axis: OutcomeAxis
    outcome_axes: dict[str, OutcomeAxis]
    points_per_unit: float
    zero_point_predictor: float
    maximum_total_points: float
    total_ticks: NDArray[np.float64] | None = None
    points_ticks: NDArray[np.float64] | None = None
    linear_confidence: NomogramConfidence | None = None

    def to_linear_predictor(self, points: ArrayLike) -> NDArray[np.float64]:
        """Convert total nomogram points to the model's linear predictor."""
        return self.zero_point_predictor + np.asarray(points, dtype=float) / self.points_per_unit


def _numeric_vector(values, name):
    result = np.asarray(values)
    if (result.ndim != 1 or not len(result) or result.dtype.kind not in "biuf"
            or not np.isfinite(result).all()):
        raise ValueError(f"{name} must be a nonempty finite numeric vector")
    return result.astype(float)


def _term_columns(terms, coefficients, intercept_column):
    if intercept_column is not None and (
        not isinstance(intercept_column, Integral) or isinstance(intercept_column, bool)
        or not 0 <= intercept_column < len(coefficients)
    ):
        raise ValueError("intercept_column must be an in-range index or None")
    groups = {}
    available = set(range(len(coefficients)))
    if intercept_column is not None:
        available.remove(intercept_column)
    for name, term in terms.items():
        if not isinstance(term, NomogramTerm):
            raise ValueError("each term must be a NomogramTerm")
        columns = np.asarray(term.columns)
        if (columns.ndim != 1 or not len(columns) or columns.dtype.kind not in "iu"
                or len(set(columns)) != len(columns) or not set(columns) <= available):
            raise ValueError("nomogram terms must partition the non-intercept design columns")
        available.difference_update(columns)
        groups[name] = columns
    if available:
        raise ValueError("nomogram terms must cover all non-intercept design columns")
    return groups


def _pretty_ticks(values, intervals):
    limits = np.asarray(values, dtype=float)
    limits = limits[np.isfinite(limits)]
    if not limits.size:
        return limits
    lower, upper = float(limits.min()), float(limits.max())
    width = upper - lower
    magnitude = max(abs(lower), abs(upper))
    precision = np.finfo(float)
    minimum = intervals // 3
    if width <= 4.2 * precision.eps * intervals * magnitude:
        cell = magnitude or 1.
        cell = (9 + cell / 10 if cell > 10 else cell) * .75 / max(minimum, 1)
    else:
        cell = width / intervals if isfinite(width) else upper / intervals - lower / intervals
    cell = max(precision.tiny / 2 ** 20, min(cell, precision.max / 1.25))
    base = 10. ** floor(log10(cell))
    multiple = (1., 2., 5., 10.)[np.searchsorted((1.4, 2.8, 7.), cell / base)]
    step = base * multiple
    if not isfinite(step):
        step = base
    first, last = floor(lower / step + 1e-10), ceil(upper / step - 1e-10)
    first += int(not isfinite(first * step))
    last -= int(not isfinite(last * step))
    extra = minimum - (last - first)
    if extra > 0:
        if lower == 0 and first == 0 and upper != 0:
            last += extra
        elif upper == 0 and last == 0 and lower != 0:
            first -= extra
        else:
            before = (extra + 1) // 2 if first >= 0 else extra // 2
            first -= before
            last += extra - before
    lower, upper = min(lower, first * step), max(upper, last * step)
    fraction = np.linspace(0., 1., last - first + 1)
    ticks = lower * (1 - fraction) + upper * fraction
    if ticks.size > 1:
        width = upper / (ticks.size - 1) - lower / (ticks.size - 1)
        ticks[np.abs(ticks) < 1e-14 * width] = 0
    return ticks


def _ticks(distribution, name, requested, n_ticks, adjust_to, tick_rule):
    if requested is None and name not in distribution.values and distribution.limits[name].levels is None:
        limits = distribution.limits[name].overall
        requested = _pretty_ticks(limits, n_ticks) if tick_rule == "rms" else np.linspace(*limits, n_ticks)
    return prediction_grid(distribution, {name: requested}, adjust_to=adjust_to)[name]


def _effects(distribution, terms, design, coefficients, columns, intercept, n_ticks, adjust_to, tick_rule, covariance, bootstrap):
    values = []
    ranges = []
    for name, term in terms.items():
        if not isinstance(term.by, Mapping) or name in term.by or not set(term.by) <= distribution.limits.keys():
            raise ValueError("interacting predictors must be valid variables other than their axis predictor")
        base = _ticks(distribution, name, term.ticks, n_ticks, adjust_to, tick_rule)
        levels = []
        for by, supplied in term.by.items():
            if supplied is None and distribution.limits[by].levels is None:
                raise ValueError(f"give interaction levels for numeric predictor {by!r}")
            levels.append(_ticks(distribution, by, supplied, n_ticks, adjust_to, tick_rule))
        if prod(map(len, levels)) * len(base) > 100_000:
            raise ValueError("nomogram term exceeds 100,000 settings")
        low, high = np.inf, -np.inf
        for profile in product(*levels):
            conditioning = dict(zip(term.by, profile, strict=True))
            grid = prediction_grid(distribution, {name: base, **conditioning}, adjust_to=adjust_to)
            matrix = np.asarray(design(grid))
            if (matrix.shape != (len(base), len(coefficients)) or matrix.dtype.kind not in "biuf"
                    or not np.isfinite(matrix).all()):
                raise ValueError("design must return one finite column per coefficient on every axis")
            if intercept is not None and not np.all(matrix[:, intercept] == 1):
                raise ValueError("the nominated intercept column must contain ones")
            indices = columns[name]
            effect = np.einsum("ij,j->i", matrix[:, indices], coefficients[indices])
            low, high = min(low, effect.min()), max(high, effect.max())
            prediction = errors = None
            if covariance is not None or bootstrap:
                prediction = np.einsum("ni,i->n", matrix, coefficients)
            if covariance is not None:
                variance = np.einsum("ni,ij,nj->n", matrix, covariance, matrix)
                errors = np.sqrt(np.maximum(variance, 0.))
            values.append((name, conditioning, base.copy(), effect, matrix.copy() if bootstrap else None, prediction, errors))
        ranges.append((name, low, high))
    return values, ranges


def _outcome_ticks(transform, linear_ticks, n_ticks):
    end = np.array([linear_ticks.min(), linear_ticks.max()])
    labels = _pretty_ticks(transform(end), n_ticks)
    grid = np.linspace(*end, 1000)
    values = np.asarray(transform(grid))
    if values.shape != grid.shape or values.dtype.kind not in "biuf":
        raise ValueError("outcome transform must return one numeric value per input")
    usable = np.isfinite(values)
    values, index, counts = np.unique(values[usable], return_inverse=True, return_counts=True)
    if len(values) < 2:
        raise ValueError("automatic outcome ticks require at least two distinct finite transformed values")
    positions = np.bincount(index, weights=grid[usable]) / counts
    levels = np.interp(labels, values, positions, left=np.nan, right=np.nan)
    inside = np.isfinite(levels)
    return labels[inside], levels[inside]


def _percentiles(points, design, changes, levels):
    # Keep the original point scale fixed. Bound memory for large bootstrap sets.
    tails = (1 - levels) / 2
    bounds = np.empty((2, len(points), len(levels)))
    standard_error = np.empty(len(points))
    size = max(1, 1_000_000 // len(changes))
    for start in range(0, len(points), size):
        block = slice(start, start + size)
        values = points[block] + np.einsum("bi,ni->bn", changes, design[block])
        standard_error[block] = np.std(values, axis=0, ddof=1)
        bounds[:, block] = np.quantile(values, [tails, 1 - tails], axis=0).transpose(0, 2, 1)
    return NomogramConfidence(points, standard_error, levels, (bounds[0], bounds[1]))


def _linear_confidence(values, zero, offset, scale, levels, grouping, changes):
    means = np.concatenate([value[-2] for value in values]) + offset
    source = -1 if changes is None else -3
    profiles = np.concatenate([value[source] for value in values])
    order = np.argsort(means, kind="stable")
    means, profiles = means[order], profiles[order]
    if grouping == "representative":
        _, counts = np.unique(means, return_counts=True)
        cumulative = counts.cumsum()
        cuts = np.searchsorted(cumulative, np.linspace(0, len(means), 11)[1:])
        edges = np.unique(np.r_[0, cumulative[cuts]])
        groups = [slice(start, stop) for start, stop in zip(edges[:-1], edges[1:], strict=True)]
        means = np.array([means[index].mean() for index in groups])
        if changes is not None:
            profiles = np.array([profiles[index].mean(axis=0) for index in groups])
        else:
            profiles = np.array([np.median(profiles[index]) for index in groups])
    if changes is not None:
        return _percentiles((means - zero) * scale, profiles, changes, levels)
    return NomogramConfidence((means - zero) * scale, profiles * scale, levels)


def nomogram(
    distribution: DataDistribution,
    terms: Mapping[str, NomogramTerm],
    design: Callable[[Mapping[str, NDArray]], ArrayLike],
    coefficients: ArrayLike,
    *,
    intercept_column: int | None = 0,
    linear_offset: float = 0,
    adjust_to: Mapping[str, float | str] | None = None,
    max_points: float = 100,
    n_ticks: int = 10,
    linear_ticks: ArrayLike | None = None,
    tick_rule: Literal["even", "rms"] = "even",
    observed_linear_predictor: ArrayLike | None = None,
    outcomes: Mapping[str, tuple[Callable, ArrayLike | None]] | None = None,
    covariance: ArrayLike | None = None,
    bootstrap_coefficients: ArrayLike | None = None,
    confidence_levels: ArrayLike = (.7, .9),
    confidence_linear: Literal["representative", "all", "none"] = "representative",
) -> Nomogram:
    """Construct nomogram scoring axes from a prefit design and its term columns.

    Terms partition non-intercept columns. For an interaction, place the
    relevant main and interaction columns in one term and specify the other
    interacting values in that term's by mapping. Separate profiles share
    the same minimum effect and point scaling for their predictor.
    ``tick_rule="rms"`` rounds automatic axes and uses inverse interpolation
    for automatic outcome ticks. Supply the observed linear predictors to
    set the default linear-axis range from the fitted sample.
    A coefficient ``covariance`` enables model-based normal intervals.
    Alternatively, bootstrap_coefficients supplies one refitted coefficient
    vector per row for percentile intervals on the fixed scoring scale.
    ``confidence_linear`` selects representative groups, all evaluated
    profiles, or no confidence intervals on the linear predictor axis.
    """
    beta = _numeric_vector(coefficients, "coefficients")
    if not isinstance(distribution, DataDistribution):
        raise ValueError("distribution must be a DataDistribution")
    if not isinstance(terms, Mapping) or not terms or not set(terms) <= distribution.limits.keys():
        raise ValueError("terms must map nominal or numeric variables to their scoring terms")
    if not callable(design):
        raise ValueError("design must be callable")
    if not isinstance(max_points, Real) or not np.isfinite(max_points) or max_points <= 0:
        raise ValueError("max_points must be finite and positive")
    if not isinstance(linear_offset, Real) or not np.isfinite(linear_offset):
        raise ValueError("linear_offset must be finite")
    if not isinstance(n_ticks, Integral) or isinstance(n_ticks, bool) or n_ticks < 2:
        raise ValueError("n_ticks must be an integer of at least two")
    if tick_rule not in ("even", "rms"):
        raise ValueError("tick_rule must be even or rms")
    if outcomes is not None and not isinstance(outcomes, Mapping):
        raise ValueError("outcomes must map names to (transform, linear predictor ticks)")
    if confidence_linear not in ("representative", "all", "none"):
        raise ValueError("confidence_linear must be representative, all or none")
    if covariance is not None:
        covariance = np.asarray(covariance)
        if (covariance.shape != (len(beta), len(beta)) or covariance.dtype.kind not in "buif"
                or not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-15)):
            raise ValueError("covariance must be a finite symmetric matrix matching the coefficients")
        if np.linalg.eigvalsh(covariance)[0] < -1e-12 * np.max(np.abs(covariance)):
            raise ValueError("covariance must be positive semidefinite")
    if bootstrap_coefficients is not None:
        if covariance is not None:
            raise ValueError("choose covariance or bootstrap_coefficients")
        draws = np.asarray(bootstrap_coefficients)
        if (draws.ndim != 2 or draws.shape[1] != len(beta) or len(draws) < 2
                or draws.dtype.kind not in "biuf" or not np.isfinite(draws).all()):
            raise ValueError("bootstrap_coefficients requires at least two finite rows matching the coefficients")
    if covariance is not None or bootstrap_coefficients is not None:
        confidence_levels = _numeric_vector(confidence_levels, "confidence_levels")
        if np.any((confidence_levels <= 0) | (confidence_levels >= 1)):
            raise ValueError("confidence_levels must be in (0, 1)")
    columns = _term_columns(terms, beta, intercept_column)
    values, ranges = _effects(distribution, terms, design, beta, columns, intercept_column, n_ticks, adjust_to, tick_rule,
                             covariance, bootstrap_coefficients is not None)
    low = {name: minimum for name, minimum, _ in ranges}
    spans = np.array([maximum - minimum for _, minimum, maximum in ranges])
    if not np.isfinite(spans).all() or spans.max() <= 0:
        raise ValueError("at least one term must have a finite, positive effect range")
    scale = max_points / spans.max()
    zero = linear_offset + sum(low.values()) + (0 if intercept_column is None else beta[intercept_column])
    predictors = []
    changes = None if bootstrap_coefficients is None else (draws - beta) * scale
    for name, by, ticks, effect, matrix, _, errors in values:
        points = (effect - low[name]) * scale
        confidence = None if errors is None else NomogramConfidence(points, scale * errors, confidence_levels)
        if changes is not None:
            confidence = _percentiles(points, matrix, changes, confidence_levels)
        predictors.append(PointsAxis(name, by, ticks, effect, points, confidence))
    if linear_ticks is None:
        if tick_rule == "rms":
            observed = [zero, zero + spans.sum()] if observed_linear_predictor is None else observed_linear_predictor
            linear_ticks = _pretty_ticks(_numeric_vector(observed, "observed_linear_predictor"), n_ticks)
        else:
            linear_ticks = np.linspace(zero, zero + spans.sum(), n_ticks)
    linear_ticks = _numeric_vector(linear_ticks, "linear_ticks")
    axes = {}
    for name, (transform, supplied) in (outcomes or {}).items():
        if not callable(transform):
            raise ValueError("each outcome axis must provide a transform")
        if supplied is None and tick_rule == "rms":
            labels, ticks = _outcome_ticks(transform, linear_ticks, n_ticks)
        else:
            ticks = linear_ticks if supplied is None else _numeric_vector(supplied, "outcome linear ticks")
            labels = _numeric_vector(transform(ticks), "outcome axis labels")
            if labels.shape != ticks.shape:
                raise ValueError("outcome transform must return one value per tick")
        axes[name] = OutcomeAxis(labels, ticks.copy(), (ticks - zero) * scale)
    linear_axis = OutcomeAxis(linear_ticks.copy(), linear_ticks, (linear_ticks - zero) * scale)
    maximum = float(scale * spans.sum())
    total_ticks = None
    points_ticks = None
    if tick_rule == "rms":
        points_ticks = _pretty_ticks([0., max_points], n_ticks)
        display_maximum = max_points if len(terms) == 1 else max(max_points, scale * (linear_ticks.max() - zero))
        total_ticks = _pretty_ticks([0., display_maximum], n_ticks)
    linear_confidence = None
    if (covariance is not None or changes is not None) and confidence_linear != "none":
        linear_confidence = _linear_confidence(values, zero, linear_offset, scale, confidence_levels, confidence_linear, changes)
    return Nomogram(tuple(predictors), linear_axis, axes, float(scale), float(zero), maximum, total_ticks, points_ticks,
                     linear_confidence)
