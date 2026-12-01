"""Monotone spline proportional odds for mixed censoring and delayed entry."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, ndtri, roots_legendre

from .interval_censoring import _observation_intervals
from .interval_parametric import _times
from .interval_regression import _real_design


class _OddsSplineBasis:
    def __init__(self, knots, order):
        if isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral) or order < 1:
            raise ValueError("order must be a positive integer")
        self.knots = _times(knots, "knots", finite=True).copy()
        if self.knots.ndim != 1 or len(self.knots) < 2 or np.any(np.diff(self.knots) <= 0):
            raise ValueError("knots must be a strictly increasing vector including both boundaries")
        self.order = int(order)
        self.low, self.high = self.knots[[0, -1]]
        padded = np.r_[np.repeat(self.low, order), self.knots[1:-1], np.repeat(self.high, order)]
        self.start, self.stop = padded[:-order], padded[order:]
        mspline = np.diag(order / (self.stop - self.start))
        self.derivative = BSpline(padded, mspline, order - 1, extrapolate=False)
        self.integral = self.derivative.antiderivative()

    def i(self, times):
        values = self.integral(np.clip(times, self.low, self.high))
        values = np.where(times[..., None] >= self.stop, 1.0, values)
        return np.where(times[..., None] <= self.start, 0.0, np.clip(values, 0, 1))

    def m(self, times):
        values = self.derivative(np.clip(times, self.low, self.high))
        return np.where(((times >= self.low) & (times < self.high))[..., None], values, 0.0)

    def difference(self, left, right, left_basis, right_basis):
        delta = right_basis - left_basis
        small = (delta < 1e-10) & (left[:, None] < self.stop) & (right[:, None] > self.start)
        rows = np.flatnonzero(small.any(axis=1))
        if len(rows):
            nodes, weights = roots_legendre((self.order + 1) // 2)
            for i in rows:
                lo, hi = max(left[i], self.low), min(right[i], self.high)
                cuts = np.r_[lo, self.knots[(self.knots > lo) & (self.knots < hi)], hi]
                starts, stops = cuts[:-1, None], cuts[1:, None]
                width = stops - starts
                grid = starts + width * ((nodes + 1) / 2)
                grid = np.minimum(grid, np.nextafter(stops, starts))
                delta[i] = np.einsum("iq,iqk->k", width * (weights / 2), self.m(grid))
        return np.maximum(delta, 0.0)


def interval_odds_spline_basis(
    time: ArrayLike, knots: ArrayLike, *, order: int = 3,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return I-splines and their M-spline derivatives along the last axis."""
    basis = _OddsSplineBasis(knots, order)
    time = _times(time, "time")
    return basis.i(time), basis.m(time)


@dataclass(frozen=True)
class IntervalOddsSplinePrediction:
    """Failure odds, survival, instantaneous hazard, and event density."""

    odds: NDArray[np.float64]
    survival: NDArray[np.float64]
    hazard: NDArray[np.float64]
    density: NDArray[np.float64]


@dataclass(frozen=True)
class IntervalOddsSplineFit:
    """Proportional odds fit at the raw design origin and its local covariance."""

    coefficients: NDArray[np.float64]
    spline_coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64]
    log_likelihood: float
    nobs: int
    _basis: _OddsSplineBasis

    @property
    def knots(self) -> NDArray[np.float64]:
        return self._basis.knots.copy()

    @property
    def order(self) -> int:
        return self._basis.order

    @property
    def aic(self) -> float:
        return 2 * (len(self.covariance) - self.log_likelihood)

    @property
    def bic(self) -> float:
        return np.log(self.nobs) * len(self.covariance) - 2 * self.log_likelihood

    @property
    def standard_error(self) -> NDArray[np.float64]:
        return np.sqrt(self.covariance.diagonal()[:len(self.coefficients)])

    def confidence_interval(self, level: float = 0.95) -> NDArray[np.float64]:
        """Return two-sided Wald intervals for the regression coefficients."""
        if not 0 < level < 1:
            raise ValueError("level must be strictly between zero and one")
        radius = -ndtri((1 - level) / 2) * self.standard_error
        return self.coefficients[:, None] + radius[:, None] * np.array([-1, 1])

    def predict(
        self, time: ArrayLike, moderators: ArrayLike | None = None, *, entry: ArrayLike | None = None,
    ) -> IntervalOddsSplinePrediction:
        """Evaluate the fitted curve, optionally conditional on survival through entry."""
        time = _times(time, "time")
        effect = 0.0
        if moderators is not None:
            values = _real_design(moderators)
            if not values.ndim or values.shape[-1] != len(self.coefficients):
                raise ValueError("moderators must contain one value per fitted coefficient")
            with np.errstate(over="ignore", invalid="ignore"):
                effect = values @ self.coefficients
            if not np.isfinite(effect).all():
                raise ValueError("the linear predictor must be finite")
        if entry is not None:
            entry = _times(entry, "entry", finite=True)
        with np.errstate(divide="ignore", under="ignore", over="ignore"):
            total = np.logaddexp(0.0, effect + np.log(self._basis.i(time) @ self.spline_coefficients))
            log_hazard = effect + np.log(self._basis.m(time) @ self.spline_coefficients) - total
            conditional = total
            if entry is not None:
                initial = np.logaddexp(0.0, effect + np.log(self._basis.i(entry) @ self.spline_coefficients))
                conditional = np.maximum(total - initial, 0.0)
                log_hazard = np.where(time > entry, log_hazard, -np.inf)
            return IntervalOddsSplinePrediction(
                np.expm1(conditional), np.exp(-conditional), np.exp(log_hazard), np.exp(log_hazard - conditional),
            )


def _observations(left, right, moderators, weights, entry):
    right = np.asarray(right)
    if right.dtype.kind in "biuf":
        right = np.where(np.isnan(right), np.inf, right)
    left, right, _, weights, active = _observation_intervals(left, right, (False, True), weights)
    design = np.zeros((len(active), 0)) if moderators is None else _real_design(moderators)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or len(design) != len(active):
        raise ValueError("moderators must have one row per observation")
    truncated = entry is not None
    entry = _times(0.0 if not truncated else entry, "entry", finite=True)
    if entry.shape not in ((), (1,), active.shape):
        raise ValueError("entry must be scalar or have one value per observation")
    entry = np.broadcast_to(entry, active.shape)[active]
    if truncated and np.any(right <= entry):
        raise ValueError("every event or censoring interval must allow an event strictly after entry")
    return np.maximum(left, entry), right, entry, design[active], weights


class _SplineLikelihood:
    def __init__(self, left, right, entry, design, weights, basis):
        self.design, self.weights = design, weights
        self.event = np.isfinite(right)
        exact = left == right
        between = self.event & ~exact
        before = basis.i(left)
        endpoint = np.zeros_like(before)
        endpoint[self.event] = basis.i(right[self.event])
        self.denominators = ((before, -1), (endpoint, -1), (basis.i(entry), 1))
        numerator = np.zeros_like(before)
        numerator[exact] = basis.m(left[exact])
        numerator[between] = basis.difference(left[between], right[between], before[between], endpoint[between])
        if np.any(~(numerator[self.event] > 0).any(axis=1)):
            raise ValueError("the spline knots give an observed event or interval zero probability")
        self.numerator = numerator[self.event]

    def evaluate(self, parameters, *, information=False):
        size = self.design.shape[1]
        spline = parameters[size:]
        with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
            eta = self.design @ parameters[:size]
            event_scale = self.numerator @ spline
            values = np.zeros_like(eta)
            values[self.event] = eta[self.event] + np.log(event_scale)
            linear_score = self.event.astype(float)
            event_score = self.numerator / event_scale[:, None]
            spline_score = self.weights[self.event] @ event_score
            if information:
                n_slopes = len(spline)
                regression = np.zeros((size, size))
                cross = np.zeros((size, n_slopes))
                baseline = event_score.T @ (self.weights[self.event, None] * event_score)
            for basis, sign in self.denominators:
                shifted = eta + np.log(basis @ spline)
                denom = np.logaddexp(0.0, shifted)
                values += sign * denom
                share = expit(shifted)
                linear_score += sign * share
                factor = np.exp(np.where(basis.any(axis=1), eta - denom, -np.inf))
                odds_score = factor[:, None] * basis
                spline_score += sign * (self.weights @ odds_score)
                if information:
                    remainder = expit(-shifted)
                    regression -= sign * (self.design.T @ ((self.weights * share * remainder)[:, None] * self.design))
                    cross -= sign * (self.design.T @ ((self.weights * remainder)[:, None] * odds_score))
                    baseline += sign * (odds_score.T @ (self.weights[:, None] * odds_score))
            score = np.r_[self.design.T @ (self.weights * linear_score), spline_score]
        if information:
            return np.block([[regression, cross], [cross.T, baseline]])
        return values, score

    def objective(self, parameters):
        values, score = self.evaluate(parameters)
        if not np.isfinite(values).all() or not np.isfinite(score).all():
            return np.inf, np.zeros_like(parameters)
        return -float(self.weights @ values), -score


def interval_odds_spline_log_likelihood(
    left: ArrayLike, right: ArrayLike, moderators: ArrayLike | None = None, *,
    knots: ArrayLike, spline_coefficients: ArrayLike, coefficients: ArrayLike | None = None,
    order: int = 3, weights: ArrayLike | None = None, entry: ArrayLike | None = None,
) -> float:
    """Evaluate the mixed-censoring log likelihood on the raw coefficient scale."""
    left, right, entered, design, weights = _observations(left, right, moderators, weights, entry)
    basis = _OddsSplineBasis(knots, order)
    slopes = np.zeros(design.shape[1]) if coefficients is None else _real_design(coefficients)
    spline = _real_design(spline_coefficients)
    if slopes.shape != (design.shape[1],) or spline.shape != basis.start.shape or np.any(spline < 0):
        raise ValueError("coefficients must match the design and nonnegative spline coefficients must match the basis")
    likelihood = _SplineLikelihood(left, right, entered, design, weights, basis)
    values, _ = likelihood.evaluate(np.r_[slopes, spline])
    return float(weights @ values)


def _fit_parameters(likelihood, n_coef, n_spline, initial):
    bounds = [(None, None)] * n_coef + [(0.0, None)] * n_spline
    starts = [np.r_[np.zeros(n_coef), np.full(n_spline, total / n_spline)] for total in (1.0, 4.0, 16.0)]
    if initial is not None:
        starts.insert(0, initial)
    best = None
    for start in starts:
        fit = minimize(likelihood.objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                       options={"maxiter": 4000, "ftol": 2e-15, "gtol": 2e-9, "maxls": 50})
        gradient = fit.jac.copy()
        boundary = fit.x[n_coef:] == 0
        gradient[n_coef:][boundary] = np.minimum(gradient[n_coef:][boundary], 0.0)
        if np.isfinite(fit.fun) and np.max(np.abs(gradient)) < 2e-7 and (best is None or fit.fun < best.fun):
            best = fit
    if best is None:
        raise np.linalg.LinAlgError("interval odds spline likelihood did not converge to a finite stationary estimate")
    return _refine(likelihood, best.x, n_coef)


def _refine(likelihood, parameters, n_coef):
    # Long, sparsely observed tails can give small scores with visible error
    # in their coefficients. Use the observed curvature on the active face.
    value, gradient = likelihood.objective(parameters)
    for _ in range(6):
        active = np.r_[np.ones(n_coef, dtype=bool), (parameters[n_coef:] > 0) | (gradient[n_coef:] < -1e-8)]
        information = likelihood.evaluate(parameters, information=True)[np.ix_(active, active)]
        if not np.isfinite(information).all():
            break
        direction = np.zeros_like(parameters)
        try:
            direction[active] = -cho_solve(cho_factor(information), gradient[active])
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(direction) / np.maximum(1.0, np.abs(parameters))) < 1e-10:
            break
        factor = 1.0
        for _ in range(20):
            proposed = parameters + factor * direction
            proposed[n_coef:] = np.maximum(proposed[n_coef:], 0.0)
            loss, score = likelihood.objective(proposed)
            if loss <= value + 4 * np.finfo(float).eps * max(1.0, abs(value)):
                value, gradient, parameters = loss, score, proposed
                break
            factor *= 0.5
        else:
            break
    return parameters, -value


def _raw_fit(parameters, likelihood, center, scale, total_weight):
    n_coef = len(scale)
    coefficients = parameters[:n_coef] / scale
    with np.errstate(over="ignore", under="ignore"):
        multiplier = np.exp(-center @ coefficients)
        spline = multiplier * parameters[n_coef:]
    if not np.isfinite(spline).all() or np.any((parameters[n_coef:] > 0) & (spline == 0)):
        raise ValueError("the fitted baseline exceeds the numeric range at the zero profile")
    active = np.r_[np.ones(n_coef, dtype=bool), parameters[n_coef:] > 0]
    information = likelihood.evaluate(parameters, information=True)[np.ix_(active, active)]
    covariance = np.full((len(parameters), len(parameters)), np.nan)
    if np.isfinite(information).all():
        try:
            inverse = cho_solve(cho_factor(information), np.eye(len(information))) / total_weight
        except np.linalg.LinAlgError:
            pass
        else:
            jacobian = np.diag(np.r_[1 / scale, np.full(len(spline), multiplier)])
            jacobian[n_coef:, :n_coef] = -spline[:, None] * (center / scale)
            jacobian = jacobian[np.ix_(active, active)]
            with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
                transformed = jacobian @ inverse @ jacobian.T
            if np.isfinite(transformed).all():
                covariance[np.ix_(active, active)] = transformed
    return coefficients, spline, covariance


def fit_interval_odds_spline(
    left: ArrayLike, right: ArrayLike, moderators: ArrayLike | None = None, *,
    order: int = 3, n_knots: int | None = None, knots: ArrayLike | None = None,
    weights: ArrayLike | None = None, entry: ArrayLike | None = None,
    initial_coefficients: ArrayLike | None = None, initial_spline_coefficients: ArrayLike | None = None,
) -> IntervalOddsSplineFit:
    """Fit a monotone failure-odds spline with mixed censoring and delayed entry.

    Equal endpoints represent an exact event, zero may represent left
    censoring, and an infinite or NaN right endpoint represents right
    censoring. Observe each subject conditional on T > entry. Omit zero
    weights and use finite numeric moderators without an intercept.
    Optional initial coefficients are supplied on the raw design scale.
    """
    left, right, entered, design, weights = _observations(left, right, moderators, weights, entry)
    if not np.isfinite(right).any() or not np.any(left > entered):
        raise ValueError("at least one event and some follow-up beyond entry are needed to fit the spline")
    nobs = len(left)
    if knots is None:
        n_knots = 5 if n_knots is None else n_knots
        if isinstance(n_knots, (bool, np.bool_)) or not isinstance(n_knots, Integral) or n_knots < 2:
            raise ValueError("n_knots must be an integer giving at least two boundary knots")
        last_time = max(left.max(), right[np.isfinite(right)].max())
        knots = np.linspace(0, max(last_time + 0.01, np.nextafter(last_time, np.inf)), n_knots)
    elif n_knots is not None:
        raise ValueError("specify either knots or n_knots")
    basis = _OddsSplineBasis(knots, order)
    informative = np.isfinite(right) | (left > entered)
    left, right, entered, design, weights = (
        values[informative] for values in (left, right, entered, design, weights)
    )
    magnitude = np.max(np.abs(design), axis=0)
    magnitude[magnitude == 0] = 1.0
    relative = design / magnitude
    center = relative.mean(axis=0)
    scale = relative.std(axis=0)
    if np.any(scale == 0):
        raise ValueError("moderators must have full rank without an intercept on informative observations")
    normalized = (relative - center) / scale
    if np.linalg.matrix_rank(np.column_stack((np.ones(len(design)), normalized))) < design.shape[1] + 1:
        raise ValueError("moderators must have full rank without an intercept on informative observations")
    with np.errstate(over="ignore"):
        total_weight = weights.sum()
    if not np.isfinite(total_weight) or np.any(weights / total_weight == 0):
        raise ValueError("weights are outside the supported numerical range")
    center, scale = center * magnitude, scale * magnitude
    if np.any(scale == 0):
        raise ValueError("moderators are below the supported numerical scale")
    n_coef, n_spline = design.shape[1], len(basis.start)
    likelihood = _SplineLikelihood(left, right, entered, normalized, weights / total_weight, basis)
    initial = None
    if initial_coefficients is not None or initial_spline_coefficients is not None:
        slopes = np.zeros(n_coef) if initial_coefficients is None else _real_design(initial_coefficients)
        spline = np.full(n_spline, 1.0 / n_spline) if initial_spline_coefficients is None else _real_design(
            initial_spline_coefficients,
        )
        if slopes.shape != (n_coef,) or spline.shape != (n_spline,) or np.any(spline < 0):
            raise ValueError("initial coefficients must match the design and nonnegative spline basis")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            initial = np.r_[slopes * scale, spline * np.exp(center @ slopes)]
        if not np.isfinite(initial).all() or not np.isfinite(likelihood.objective(initial)[0]):
            raise ValueError("initial coefficients must give a finite likelihood")
    parameters, log_likelihood = _fit_parameters(likelihood, n_coef, n_spline, initial)
    coefficients, spline, covariance = _raw_fit(parameters, likelihood, center, scale, total_weight)
    return IntervalOddsSplineFit(coefficients, spline, covariance, log_likelihood * total_weight, nobs, basis)
