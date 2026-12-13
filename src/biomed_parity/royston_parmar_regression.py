"""Maximum likelihood regression for the Royston–Parmar survival model."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import erfcx, log_ndtr

from .interval_censoring import _observation_intervals
from .royston_parmar import (
    RoystonParmarResult, RoystonParmarScale, SplineBasis, TimeScale, _DEFAULT_KNOTS, _LOG_MILLS_FACTOR,
    _LOG_TWO, _SQRT_TWO, _as_rp_gamma, _broadcast_inputs, _link_values, _log_complement,
    _real_array, _spline_at, _spline_terms, royston_parmar, royston_parmar_basis_transform,
)


@dataclass(frozen=True)
class SplineFitDiagnostics:
    """Numerical checks for the original design and selected optimizer run."""

    design_condition: dict[int, float]
    orthogonalized: tuple[int, ...]
    attempts: int
    accepted: int
    iterations: int
    scaled_gradient_max: float
    optimizer_message: str
    information_method: str


@dataclass(frozen=True)
class RoystonParmarFit:
    """Estimates in baseline, location, then ascending ancillary-index order."""

    gamma: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    ancillary_coefficients: dict[int, NDArray[np.float64]]
    covariance: NDArray[np.float64] | None
    knots: NDArray[np.float64]
    scale: RoystonParmarScale
    timescale: TimeScale
    log_likelihood: float
    n_observations: int
    relative_survival: bool = False
    spline: SplineBasis = "rp"
    diagnostics: SplineFitDiagnostics | None = None

    def predict(
        self, time: ArrayLike, design: ArrayLike | None = None, *,
        ancillary: Mapping[int, ArrayLike] | None = None, entry: ArrayLike | None = None,
    ) -> RoystonParmarResult:
        """Predict model distribution values, which are net values for a relative fit."""
        ancillary = {} if ancillary is None else ancillary
        if not isinstance(ancillary, Mapping) or set(ancillary) - set(self.ancillary_coefficients):
            raise ValueError("ancillary prediction inputs must use fitted gamma indices")
        location = _prediction_effect(design, self.coefficients, "design")
        effects = {j: _prediction_effect(ancillary.get(j), beta, f"ancillary[{j}]")
            for j, beta in self.ancillary_coefficients.items()}
        shape = np.broadcast_shapes(np.shape(location), *(np.shape(effect) for effect in effects.values()))
        gamma = np.broadcast_to(self.gamma, shape + self.gamma.shape).copy()
        gamma[..., 0] += location
        for j, effect in effects.items():
            gamma[..., j] += effect
        options = dict(knots=self.knots, scale=self.scale, timescale=self.timescale, spline=self.spline)
        if entry is None:
            return royston_parmar(time, gamma, **options)

        entry = _real_array(entry, "entry")
        if not np.isfinite(entry).all() or np.any(entry < 0):
            raise ValueError("prediction entry times must be finite and nonnegative")
        time, entry = np.broadcast_arrays(_real_array(time, "time"), entry)
        result = royston_parmar(time, gamma, **options)
        initial = royston_parmar(entry, gamma, **options).log_survival
        if not np.isfinite(initial).all():
            raise ValueError("conditional predictions require a positive probability of surviving to entry")
        before = time < entry
        log_survival = np.where(before, 0, result.log_survival - initial)
        log_density = np.where(before, -np.inf, result.log_density - initial)
        log_hazard = np.where(before, -np.inf, result.log_hazard)
        with np.errstate(over="ignore"):
            return RoystonParmarResult(np.exp(log_survival), -log_survival, np.exp(log_hazard),
                np.exp(log_density), -np.expm1(log_survival), log_survival, log_hazard, log_density)


def _prediction_effect(design, coefficients, name):
    if design is None:
        return 0.0
    result = _real_array(design, name)
    if result.ndim == 0 or result.shape[-1] != coefficients.size or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain one finite value per fitted coefficient in its final axis")
    return result @ coefficients


class _ObservationIntervals(NamedTuple):
    left: NDArray[np.float64]
    right: NDArray[np.float64]
    entry: NDArray[np.float64]
    exact: NDArray[np.bool_]
    weights: NDArray[np.float64]
    keep: NDArray[np.bool_]


def _normalize_left(left):
    values = np.asarray(left)
    if values.dtype.kind in "iuf":
        return np.where(np.isneginf(values), 0, values)
    return left


def _survival_intervals(left, right, entry, weights):
    left = _normalize_left(left)
    lower, upper, _, weights, keep = _observation_intervals(left, right, (False, True), weights)
    if entry is None:
        entry = np.zeros(lower.shape)
    else:
        try:
            entry = np.broadcast_to(_real_array(entry, "entry"), keep.shape)[keep]
        except ValueError as error:
            raise ValueError("entry must be scalar or contain one time per observation") from error
    exact = lower == upper
    if (not np.isfinite(entry).all() or np.any(entry < 0)
        or np.any((entry >= upper) & np.isfinite(upper)) or np.any(entry[np.isinf(upper)] > lower[np.isinf(upper)])):
        raise ValueError("entry must precede the event or interval upper bound and not exceed a censoring time")
    return _ObservationIntervals(np.maximum(lower, entry), upper, entry, exact, weights, keep)


class _BackgroundHazard(NamedTuple):
    event: NDArray[np.bool_]
    log_event_hazard: NDArray[np.float64]
    interval: NDArray[np.bool_]
    log_interval_survival: NDArray[np.float64]


def _background_hazard(values, intervals):
    if values is None:
        return None
    try:
        values = np.broadcast_to(_real_array(values, "background_hazard"), intervals.keep.shape)[intervals.keep]
    except ValueError as error:
        raise ValueError("background_hazard must be numeric and scalar or have one value per observation") from error
    failures = np.isfinite(intervals.right)
    censored = failures & ~intervals.exact
    if not np.isfinite(values[failures]).all() or np.any(values[failures] < 0) or np.any(values[censored] > 1):
        raise ValueError("background_hazard must give nonnegative event rates and interval probabilities in [0, 1]")
    background_events = intervals.exact & (values > 0)
    background_intervals = censored & (values > 0)
    with np.errstate(divide="ignore"):
        return _BackgroundHazard(
            background_events, np.log(values[background_events]),
            background_intervals, np.log1p(-values[background_intervals]),
        )


class _LinkTerms(NamedTuple):
    log_survival: NDArray[np.float64]
    log_cdf: NDArray[np.float64]
    log_density: NDArray[np.float64]
    survival_score: NDArray[np.float64]
    cdf_score: NDArray[np.float64]
    density_score: NDArray[np.float64]


def _link_terms(eta, scale):
    area, log_hazard, log_density = _link_values(eta, scale)
    if scale == "hazard":
        log_cdf = np.where(eta < -36, eta, _log_complement(-area))
        log_cdf_score = log_density - log_cdf
        density_score = 1 - area
    elif scale == "odds":
        log_cdf = log_hazard
        log_cdf_score = -area
        density_score = 1 - 2 * np.exp(log_cdf)
    else:
        log_cdf = log_ndtr(eta)
        log_cdf_score = np.where(eta < 0, _LOG_MILLS_FACTOR - np.log(erfcx(np.abs(eta) / _SQRT_TWO)),
            log_density - log_cdf)
        density_score = -eta
    finite = np.isfinite(eta)
    return _LinkTerms(-area, log_cdf, log_density, np.where(finite, -np.exp(log_hazard), 0),
        np.where(finite, np.exp(log_cdf_score), 0), density_score)


def _log_likelihood_terms(eta_low, eta_high, eta_entry, sloped, exact, log_jacobian, scale, background=None):
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        low, high, entry = (_link_terms(eta, scale) for eta in (eta_low, eta_high, eta_entry))
        use_cdf = high.log_cdf < -_LOG_TWO
        larger = np.where(use_cdf, high.log_cdf, low.log_survival)
        smaller = np.where(use_cdf, low.log_cdf, high.log_survival)
        delta = np.minimum(smaller - larger, 0)
        log_difference = larger + _log_complement(delta)
        above = -np.expm1(delta)
        below = np.exp(delta)
        score_low = np.where(use_cdf, -low.cdf_score * below, low.survival_score) / above
        score_high = np.where(use_cdf, high.cdf_score, -high.survival_score * below) / above

        log_difference[exact] = (low.log_density[exact] + np.log(sloped[exact]) + log_jacobian[exact])
        score_low[exact] = low.density_score[exact]
        score_high[exact] = 0
        score_slope = np.divide(1, sloped, out=np.zeros_like(sloped), where=exact)
        if background is not None:
            e = background.event
            log_background_density = low.log_survival[e] + background.log_event_hazard
            log_total_density = np.logaddexp(log_difference[e], log_background_density)
            log_derivative = low.log_density[e] + log_jacobian[e]
            score_slope[e] = np.exp(log_derivative - log_total_density)
            score_low[e] = (np.exp(log_difference[e] - log_total_density) * low.density_score[e]
                            + np.exp(log_background_density - log_total_density) * low.survival_score[e])
            log_difference[e] = log_total_density

            c = background.interval
            log_ratio = high.log_survival[c] - low.log_survival[c] + background.log_interval_survival
            log_difference[c] = low.log_survival[c] + _log_complement(np.minimum(log_ratio, 0))
            interval_probability = -np.expm1(log_ratio)
            score_low[c] = low.survival_score[c] / interval_probability
            score_high[c] = -np.exp(log_ratio) * high.survival_score[c] / interval_probability
        value = log_difference - entry.log_survival
    return value, score_low, score_high, -entry.survival_score, score_slope


def _score_at(time, gamma, knots, timescale):
    positive = (time > 0) & np.isfinite(time)
    x = np.log(time[positive]) if timescale == "log" else time[positive]
    eta = np.where(time == 0, -np.inf, np.inf)
    slope = np.zeros_like(time)
    eta[positive], slope[positive] = _spline_at(x, gamma[positive], knots[positive])
    return eta, slope


def _jacobian(intervals, timescale):
    jacobian = np.zeros_like(intervals.left)
    if timescale == "log":
        jacobian[intervals.exact] = -np.log(intervals.left[intervals.exact])
    return jacobian


def royston_parmar_log_likelihood(
    left: ArrayLike, right: ArrayLike, gamma: ArrayLike, *, knots: ArrayLike = _DEFAULT_KNOTS,
    scale: RoystonParmarScale = "hazard", timescale: TimeScale = "log",
    entry: ArrayLike | None = None, weights: ArrayLike | None = None,
    background_hazard: ArrayLike | None = None, spline: SplineBasis = "rp",
) -> float:
    """Weighted likelihood for exact events and left, right, or interval censoring.

    Equal endpoints are exact events, zero lower bounds indicate left
    censoring, and infinite upper bounds indicate right censoring. Entry
    conditions each observation on survival past its entry time. With
    background_hazard, exact events take a known population hazard, finite
    censoring intervals a population death probability, and right-censored
    rows ignore the value. The log likelihood omits population survival
    constants independent of the spline parameters.
    """
    intervals = _survival_intervals(left, right, entry, weights)
    background = _background_hazard(background_hazard, intervals)
    gamma = _as_rp_gamma(gamma, knots, spline)
    _, gamma, knots = _broadcast_inputs(np.zeros(intervals.keep.shape), gamma, knots, scale, timescale)
    if gamma.ndim != 2:
        raise ValueError("gamma and knots require one row per observation or one common vector")
    gamma, knots = gamma[intervals.keep], knots[intervals.keep]
    with np.errstate(over="ignore", invalid="ignore"):
        lower, slopes = _score_at(intervals.left, gamma, knots, timescale)
        upper, _ = _score_at(intervals.right, gamma, knots, timescale)
        at_entry, _ = _score_at(intervals.entry, gamma, knots, timescale)
        values, *_ = _log_likelihood_terms(lower, upper, at_entry, slopes, intervals.exact,
            _jacobian(intervals, timescale), scale, background)
    return float(intervals.weights @ values) if np.isfinite(values).all() else -np.inf


def _design_matrix(design, keep, name):
    if design is None:
        return np.empty((np.count_nonzero(keep), 0))
    matrix = _real_array(design, name)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or len(matrix) != len(keep) or not np.isfinite(matrix[keep]).all():
        raise ValueError(f"{name} must contain one finite design row per observation")
    return matrix[keep]


def _condition_designs(designs, width):
    """Whiten nearly dependent blocks, including their own gamma intercept."""
    conditions, transforms = {}, {}
    start = width
    for j, matrix in designs.items():
        if not matrix.shape[1]:
            continue
        stop = start + matrix.shape[1]
        columns = np.r_[j, start:stop]
        start = stop
        name = "design" if j == 0 else f"ancillary[{j}]"
        augmented = np.column_stack((np.ones(len(matrix)), matrix))
        scales = np.max(np.abs(augmented), axis=0)
        if np.any(scales == 0) or len(matrix) < len(scales):
            raise ValueError(f"{name} must be full rank and exclude an intercept")
        normalized = augmented / scales
        singular = np.linalg.svd(normalized, compute_uv=False)
        if singular[-1] <= singular[0] * max(normalized.shape) * np.finfo(float).eps:
            raise ValueError(f"{name} must be full rank and exclude an intercept")
        conditions[j] = float(singular[0] / singular[-1])
        # A cross product squares the condition number. Trigger before
        # half the significant digits of the information matrix are lost.
        if conditions[j] > np.finfo(float).eps ** (-.25):
            q, r = np.linalg.qr(normalized)
            designs[j] = q[:, 1:] * np.sqrt(len(matrix))
            forward = r * scales / np.sqrt(len(matrix))
            forward[0] *= np.sign(r[0, 0])
            forward[0, 0] = 1.
            transforms[j] = (columns, forward)
    return conditions, transforms


def _time_basis(time, knots, timescale, transform=None):
    positive = (time > 0) & np.isfinite(time)
    x = np.log(time[positive]) if timescale == "log" else time[positive]
    basis = np.zeros((len(time), knots.size))
    derivative = np.zeros_like(basis)
    basis[positive, 0] = 1
    basis[positive, 1] = x
    derivative[positive, 1] = 1
    if knots.size > 2:
        clipped, nonlinear, slopes, _ = _spline_terms(x, np.broadcast_to(knots, (len(x), len(knots))))
        basis[positive, 2:] = nonlinear + slopes * (x - clipped)[:, None]
        derivative[positive, 2:] = slopes
    if transform is None:
        return basis, derivative
    return np.einsum("ij,jk->ik", basis, transform), np.einsum("ij,jk->ik", derivative, transform)


def _expand_basis(basis, designs):
    return np.column_stack((basis, *(design * basis[:, index, None] for index, design in designs.items())))


class _TimeDesign(NamedTuple):
    basis: NDArray[np.float64]
    at_zero: NDArray[np.bool_]
    at_infinity: NDArray[np.bool_]

    def predictor(self, coefficients):
        eta = np.einsum("ij,j->i", self.basis, coefficients)
        eta[self.at_zero], eta[self.at_infinity] = -np.inf, np.inf
        return eta


def _observed_information(loss, parameters, parameter_scale, total):
    steps = np.cbrt(np.finfo(float).eps) * np.maximum(1, np.abs(parameters))
    perturbations = np.diag(steps)
    columns = [(loss(parameters + delta)[1] - loss(parameters - delta)[1]) / (2 * step)
        for delta, step in zip(perturbations, steps, strict=True)]
    information = np.column_stack(columns)
    return _inverse_information(information, parameter_scale, total)


def _hazard_information(beta, low, entry, derivative, exact, weights):
    # Right censoring contributes H(t) - H(entry) to negative log likelihood.
    # An exact event adds the curvature of -log(d eta / d transformed time).
    def cumulative(time):
        mass = weights * np.exp(time.predictor(beta))
        return np.einsum("n,ni,nj->ij", mass, time.basis, time.basis)

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        event = derivative[exact]
        slope = np.einsum("ni,i->n", event, beta)
        scaled = event / slope[:, None]
        return (cumulative(low) - cumulative(entry)
                + np.einsum("n,ni,nj->ij", weights[exact], scaled, scaled))


def _inverse_information(information, parameter_scale, total):
    information = (information + information.T) / 2
    if not np.isfinite(information).all():
        return None
    try:
        inverse = cho_solve(cho_factor(information), np.eye(len(parameter_scale)))
    except np.linalg.LinAlgError:
        return None
    return inverse / total / parameter_scale[:, None] / parameter_scale[None, :]


def _weighted_knots(values, probabilities, weights):
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    with np.errstate(over="ignore"):
        total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("automatic interior knots require positive finite weight on eligible times")
    # flexsurv applies the ordinary type-7 quantile to rounded replication
    # counts. Index the implied sample without allocating its repeated rows.
    counts = np.rint(100 * len(values) * (weights / total)).astype(np.intp)
    cumulative = np.cumsum(counts)
    if cumulative[-1] == 0:
        raise ValueError("the weighted knot sample contains no positions after rounding")
    positions = (cumulative[-1] - 1) * probabilities
    lower_index = np.searchsorted(cumulative, np.floor(positions), side="right")
    upper_index = np.searchsorted(cumulative, np.ceil(positions), side="right")
    fraction = positions - np.floor(positions)
    return values[lower_index] + fraction * (values[upper_index] - values[lower_index])


def royston_parmar_knots(
    left: ArrayLike,
    right: ArrayLike,
    *,
    n_internal_knots: int = 0,
    boundary_knots: ArrayLike | None = None,
    timescale: TimeScale = "log",
    weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Select flexsurv-style boundary and equally spaced quantile knots.

    Finite intervals contribute their arithmetic midpoints. Use -inf in
    left to encode left censoring without including it in the interior-knot
    sample. A zero left endpoint remains a finite interval endpoint.
    """
    if (not isinstance(n_internal_knots, Integral) or isinstance(n_internal_knots, (bool, np.bool_))
            or n_internal_knots < 0):
        raise ValueError("n_internal_knots must be a nonnegative integer")
    if timescale not in ("log", "identity"):
        raise ValueError("timescale must be 'log' or 'identity'")
    normalized = _normalize_left(left)
    lower, upper, _, _, _ = _observation_intervals(normalized, right, (False, True), None)
    if weights is not None:
        _observation_intervals(normalized, right, (False, True), weights)
        weights = np.asarray(weights, dtype=float)
    exact = lower == upper
    eligible = np.isfinite(upper) & ~np.isneginf(np.asarray(left))

    def transform(times):
        if timescale == "log":
            with np.errstate(divide="ignore"):
                return np.log(times)
        return times

    if boundary_knots is None:
        boundary_times = upper[exact] if np.any(exact) else np.r_[lower, upper[np.isfinite(upper)]]
        boundaries = transform(np.array([boundary_times.min(), boundary_times.max()]))
        if not np.isfinite(boundaries).all() or boundaries[0] >= boundaries[1]:
            raise ValueError("supply two finite boundary_knots when default boundary times are invalid")
    else:
        boundaries = _real_array(boundary_knots, "boundary_knots")
        if boundaries.shape != (2,) or not np.isfinite(boundaries).all() or boundaries[0] >= boundaries[1]:
            raise ValueError("boundary_knots must contain two increasing finite values")

    interior = np.empty(0)
    if n_internal_knots:
        if not np.any(eligible):
            raise ValueError("automatic interior knots require exact events or finite intervals")
        values = transform(lower[eligible] / 2 + upper[eligible] / 2)
        if not np.isfinite(values).all():
            raise ValueError("interior-knot times must be finite in the requested timescale")
        probabilities = np.linspace(0, 1, n_internal_knots + 2)[1:-1]
        interior = np.quantile(values, probabilities) if weights is None else _weighted_knots(
            values, probabilities, weights[eligible],
        )
    result = np.r_[boundaries[0], interior, boundaries[1]]
    if np.any(np.diff(result) <= 0):
        raise ValueError("selected knots must strictly increase inside the supplied or default boundaries")
    return result


def fit_royston_parmar(
    left: ArrayLike, right: ArrayLike, design: ArrayLike | None = None, *, knots: ArrayLike | None = None,
    n_internal_knots: int | None = None, boundary_knots: ArrayLike | None = None,
    scale: RoystonParmarScale = "hazard", timescale: TimeScale = "log", entry: ArrayLike | None = None,
    weights: ArrayLike | None = None, ancillary: Mapping[int, ArrayLike] | None = None,
    initial: ArrayLike | None = None, background_hazard: ArrayLike | None = None,
    spline: SplineBasis = "rp",
) -> RoystonParmarFit:
    """Fit an RP regression with common knots supplied in the selected time units.

    The columns of design act on gamma0. Ancillary designs are keyed by
    gamma index, starting at 1, and can model time-varying covariate effects.
    The initial vector follows baseline, location, then ascending ancillary
    index order. Design matrices exclude the intercept. Set
    n_internal_knots to request automatic knot selection. With no knot
    arguments the default no-interior-knot design retains (-10, 10).
    The selected spline basis defines the fitted coefficients and which
    basis column each ancillary design multiplies.
    Supply background_hazard to estimate the excess-risk distribution under
    known population hazards, using the same convention as the log likelihood.
    """
    intervals = _survival_intervals(left, right, entry, weights)
    background = _background_hazard(background_hazard, intervals)
    if not np.isfinite(intervals.right).any():
        raise ValueError("fitting requires at least one observed event or finite censoring interval")
    if n_internal_knots is not None or boundary_knots is not None:
        if knots is not None:
            raise ValueError("provide complete knots or automatic knot options")
        knots = royston_parmar_knots(
            left, right, n_internal_knots=0 if n_internal_knots is None else n_internal_knots,
            boundary_knots=boundary_knots, timescale=timescale, weights=weights,
        )
    knots = _real_array(_DEFAULT_KNOTS if knots is None else knots, "knots")
    if knots.ndim != 1:
        raise ValueError("fitting requires one vector of common knots")
    _broadcast_inputs(np.array(0.0), np.zeros_like(knots), knots, scale, timescale)
    transform = None if spline == "rp" else royston_parmar_basis_transform(knots, source=spline)
    designs = {0: _design_matrix(design, intervals.keep, "design")}
    if ancillary is not None:
        if not isinstance(ancillary, Mapping) or not all(
            isinstance(j, Integral) and not isinstance(j, bool) and 1 <= j < knots.size for j in ancillary
        ):
            raise ValueError("ancillary must map gamma indices from 1 to len(knots) - 1 to designs")
        designs.update({j: _design_matrix(ancillary[j], intervals.keep, f"ancillary[{j}]") for j in sorted(ancillary)})
    conditions, transforms = _condition_designs(designs, len(knots))
    body = []
    with np.errstate(over="ignore", invalid="ignore"):
        for values in (intervals.left, intervals.right, intervals.entry):
            basis, _ = _time_basis(values, knots, timescale, transform)
            body.append(_TimeDesign(_expand_basis(basis, designs), values == 0, np.isinf(values)))
        _, derivative = _time_basis(intervals.left, knots, timescale, transform)
        derivative = _expand_basis(derivative, designs)
        parameter_scale = np.max([np.max(np.abs(t.basis), axis=0) for t in body], axis=0)
        total = float(intervals.weights.sum())
    if not np.isfinite(parameter_scale).all() or np.any(parameter_scale == 0) or not np.isfinite(total):
        raise ValueError("fit requires an estimable finite design and total weight")
    relative_weights = intervals.weights / total
    low, high, at_entry = (_TimeDesign(t.basis / parameter_scale, t.at_zero, t.at_infinity) for t in body)
    derivative /= parameter_scale
    log_jacobian = _jacobian(intervals, timescale)

    def loss(beta):
        values, l, r, e, d = _log_likelihood_terms(low.predictor(beta), high.predictor(beta),
            at_entry.predictor(beta), np.einsum("ij,j->i", derivative, beta),
            intervals.exact, log_jacobian, scale, background)
        if not np.isfinite(values).all() or not all(np.isfinite(a).all() for a in (l, r, e, d)):
            return np.inf, np.full_like(beta, np.nan)
        gradient = sum(np.einsum("ij,i->j", basis, relative_weights * component)
                       for basis, component in ((low.basis, l), (high.basis, r),
                                                (at_entry.basis, e), (derivative, d)))
        return -float(np.dot(relative_weights, values)), -gradient

    if initial is None:
        observed = np.where(np.isfinite(intervals.right), intervals.left / 2 + intervals.right / 2, intervals.left)
        observed = observed[observed > 0]
        transformed = np.log(observed) if timescale == "log" else observed
        center = np.median(transformed)
        spread = np.std(transformed) or 1
        intercept = np.log(_LOG_TWO) if scale == "hazard" else 0.0
        starts = []
        initial_transform = None if transform is None else royston_parmar_basis_transform(knots, source="rp", target=spline)
        for size in (1.0, 0.5, 2.0):
            start = np.zeros_like(parameter_scale)
            start[1] = size / spread
            start[0] = intercept - center * start[1]
            if initial_transform is not None:
                start[:knots.size] = initial_transform @ start[:knots.size]
            starts.append(start)
    else:
        start = _real_array(initial, "initial")
        if start.shape != parameter_scale.shape or not np.isfinite(start).all():
            raise ValueError("initial must be a finite vector with one element per fitted coefficient")
        start = start.copy()
        for indices, forward in transforms.values():
            start[indices] = np.einsum("ij,j->i", forward, start[indices])
        starts = [start]

    best = None
    accepted = 0
    gradients = []
    for start in starts:
        result = minimize(loss, start * parameter_scale, jac=True, method="BFGS",
            options={"gtol": 1e-9, "maxiter": 1000})
        gradients.append(float(np.max(np.abs(result.jac))))
        if np.isfinite(result.fun) and gradients[-1] < 2e-7:
            accepted += 1
            if best is None or result.fun < best.fun:
                best = result
    if best is None:
        finite = [g for g in gradients if np.isfinite(g)]
        detail = f"minimum scaled gradient {min(finite):.3g}" if finite else "no finite gradient"
        attempts = "1 attempt" if len(starts) == 1 else f"{len(starts)} attempts"
        raise ValueError(f"Royston–Parmar likelihood optimization did not converge in {attempts}, "
                         f"{detail}. Last optimizer message was {result.message}")

    if scale == "hazard" and background is None and np.all(intervals.exact | np.isposinf(intervals.right)):
        method = "analytic"
        info = _hazard_information(best.x, low, at_entry, derivative, intervals.exact, relative_weights)
        covariance = _inverse_information(info, parameter_scale, total)
    else:
        method = "score_difference"
        covariance = _observed_information(loss, best.x, parameter_scale, total)
    parameters = best.x / parameter_scale
    for indices, forward in transforms.values():
        inverse = np.linalg.inv(forward)
        parameters[indices] = np.einsum("ij,j->i", inverse, parameters[indices])
        if covariance is not None:
            covariance[indices] = np.einsum("ij,jk->ik", inverse, covariance[indices])
            covariance[:, indices] = np.einsum("ij,kj->ik", covariance[:, indices], inverse)
    if transforms and covariance is not None:
        covariance = (covariance + covariance.T) / 2
    diagnostics = SplineFitDiagnostics(conditions, tuple(transforms), len(starts), accepted,
                                       int(best.nit), float(np.max(np.abs(best.jac))), str(best.message), method)
    location_stop = knots.size + designs[0].shape[1]
    ancillary_coefficients = {}
    start = location_stop
    for j, design in designs.items():
        if j:
            stop = start + design.shape[1]
            ancillary_coefficients[j] = parameters[start:stop]
            start = stop
    return RoystonParmarFit(parameters[:knots.size], parameters[knots.size:location_stop], ancillary_coefficients,
        covariance, knots.copy(), scale, timescale, -total * float(best.fun), intervals.left.size,
        background_hazard is not None, spline, diagnostics)
