"""Semiparametric proportional hazards and survival odds with interval censoring."""

from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import expit, logit

from ._survival_inputs import _encode_labels
from .interval_censoring import (
    IntervalDistribution, _interval_probabilities, _maximal_intersections, _observation_intervals,
)


@dataclass(frozen=True)
class IntervalRegressionFit:
    """Fitted censoring likelihood and distribution at a zero covariate vector."""

    coefficients: NDArray[np.float64]
    baseline: IntervalDistribution
    model: str
    log_likelihood: float
    _reference: NDArray[np.float64]
    _centered_survival: NDArray[np.float64]

    def distribution(self, moderators: ArrayLike) -> IntervalDistribution:
        """Return a fitted interval distribution for one supplied covariate vector."""
        row = _real_design(moderators)
        if row.shape != self.coefficients.shape:
            raise ValueError("moderators must contain one value per fitted coefficient")
        linear = (row - self._reference) @ self.coefficients
        survival = _survival(self._centered_survival, linear, self.model)
        return IntervalDistribution(self.baseline.intervals, self.baseline.closed, -np.diff(survival))


@dataclass(frozen=True)
class StratifiedIntervalRegressionFit:
    """Shared slopes with an independently fitted baseline for each stratum."""

    coefficients: NDArray[np.float64]
    model: str
    log_likelihood: float
    _fits: dict[str | Real, IntervalRegressionFit]

    @property
    def baselines(self) -> dict[str | Real, IntervalDistribution]:
        """Each stratum's fitted distribution at the zero covariate vector."""
        return {level: fit.baseline for level, fit in self._fits.items()}

    def distribution(self, moderators: ArrayLike, *, stratum: str | Real) -> IntervalDistribution:
        """Return a fitted distribution for a profile in one observed stratum."""
        try:
            fit = self._fits[stratum]
        except (KeyError, TypeError):
            raise ValueError(f"unknown fitted stratum {stratum!r}") from None
        return fit.distribution(moderators)


def _real_design(value):
    result = np.asarray(value)
    if result.dtype.kind not in "biuf" or not np.isfinite(result).all():
        raise ValueError("moderators must contain finite real numbers")
    return result.astype(float)


def _survival(baseline, linear, model):
    if model == "ph":
        result = np.empty_like(baseline)
        result[baseline == 0] = 0
        result[baseline == 1] = 1
        inside = (baseline > 0) & (baseline < 1)
        with np.errstate(over="ignore", under="ignore"):
            result[inside] = np.exp(-np.exp(linear + np.log(-np.log(baseline[inside]))))
        return result
    return expit(logit(baseline) + linear)


def _ph_log_probability(left, width, linear):
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        ratio = np.exp(linear)
        cumulative = left * ratio
        scaled = width * ratio
        factor = -np.expm1(-scaled)
        log_probability = -cumulative + np.log(factor)
        inverse = np.exp(-scaled) / factor
        score_linear = -cumulative + np.where(np.isfinite(scaled), scaled * inverse, 0)
        score_width = ratio * inverse
    return log_probability, score_linear, -ratio, score_width


def _odds_log_probability(left, width, linear):
    # Positive coefficients increase log survival odds, as in icenReg.
    eta = -linear
    right = left + width
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        left_denominator = np.logaddexp(-left, eta + np.log(-np.expm1(-left)))
        right_denominator = np.logaddexp(-right, eta + np.log(-np.expm1(-right)))
        log_probability = eta - left + np.log(-np.expm1(-width)) - left_denominator - right_denominator
        log_survival_left, log_survival_right = -left - left_denominator, -right - right_denominator
        survival_left, survival_right = np.exp(log_survival_left), np.exp(log_survival_right)
        derivative_left = np.exp(eta + log_survival_left) - survival_left
        derivative_right = np.exp(eta + log_survival_right) - survival_right
        score_linear = 1 - survival_left - survival_right
        score_left = -1 - derivative_left - derivative_right
        score_width = np.exp(-width) / -np.expm1(-width) - derivative_right
    return log_probability, score_linear, score_left, score_width


def _loss(parameters, design, weights, first, stop, entered, log_probability):
    n_predictors = design.shape[1]
    hazard = parameters[n_predictors:]
    after = stop == len(hazard) + 1
    cumulative = np.r_[0, np.cumsum(hazard)]
    linear = design @ parameters[:n_predictors]
    past_hazard = cumulative[first]
    if entered is not None and log_probability is _ph_log_probability:
        active = entered < first
        past_hazard = np.zeros_like(past_hazard)
        past_hazard[active] = _interval_probabilities(hazard, entered[active], first[active])
    width = np.full_like(past_hazard, np.inf)
    width[~after] = _interval_probabilities(hazard, first[~after], stop[~after])
    values, linear_score, left_score, width_score = log_probability(
        past_hazard, width, linear,
    )
    entered_score = None
    if entered is not None:
        if log_probability is _ph_log_probability:
            entered_score = -left_score
        else:
            hazard_before_entry = cumulative[entered]
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                log_denom = np.logaddexp(
                    -hazard_before_entry, -linear + np.log(-np.expm1(-hazard_before_entry)),
                )
                log_survival = -hazard_before_entry - log_denom
                survival = np.exp(log_survival)
                values -= log_survival
                linear_score -= 1 - survival
                entered_score = 1 + np.exp(-linear + log_survival) - survival
    if not all(np.isfinite(part).all() for part in (values, linear_score, left_score, width_score)) or (
        entered_score is not None and not np.isfinite(entered_score).all()
    ):
        return np.inf, np.zeros_like(parameters)
    # A baseline increment contributes to every later left boundary and to
    # every finite observation interval that contains that increment.
    size = len(hazard) + 1
    accumulated = np.zeros(size)
    accumulated[0] = weights @ left_score
    accumulated -= np.bincount(first, weights * left_score, minlength=size)
    if entered_score is not None:
        contribution = weights * entered_score
        accumulated[0] += contribution.sum()
        accumulated -= np.bincount(entered, contribution, minlength=size)
    local = weights[~after] * width_score[~after]
    accumulated += np.bincount(first[~after], local, minlength=size)
    accumulated -= np.bincount(stop[~after], local, minlength=size)
    score = np.r_[design.T @ (weights * linear_score), np.cumsum(accumulated)[:-1]]
    return -float(weights @ values), -score


def _stratified_loss(parameters, blocks, n_predictors, probability):
    value = 0.0
    score = np.zeros_like(parameters)
    for tail, inputs in blocks:
        local = np.r_[parameters[:n_predictors], parameters[tail]]
        loss, gradient = _loss(local, *inputs, probability)
        if not np.isfinite(loss):
            return np.inf, np.zeros_like(parameters)
        value += loss
        score[:n_predictors] += gradient[:n_predictors]
        score[tail] = gradient[n_predictors:]
    return value, score


def _optimize(loss, args, n_predictors, hazard):
    parameter_bounds = [(None, None)] * n_predictors + [(0.0, None)] * len(hazard)
    starts = [np.r_[np.zeros(n_predictors), multiplier * hazard] for multiplier in (1, 0.5, 2)]
    optimizers = (
        ("L-BFGS-B", {"maxiter": 3000, "ftol": 1e-15, "gtol": 1e-9, "maxls": 50}),
        ("SLSQP", {"maxiter": 2000, "ftol": 5e-14}),
    )
    best = None
    for optimizer, options in optimizers:
        for start in starts:
            result = minimize(
                loss, start, args=args, jac=True, method=optimizer, bounds=parameter_bounds, options=options,
            )
            at_boundary = (result.x[n_predictors:] <= 1e-10) & (result.jac[n_predictors:] > 0)
            if np.any(at_boundary & (result.x[n_predictors:] != 0)):
                result.x[n_predictors:][at_boundary] = 0
                result.fun, result.jac = loss(result.x, *args)
            gradient = result.jac.copy()
            inactive = result.x[n_predictors:] == 0
            gradient[n_predictors:][inactive] = np.minimum(gradient[n_predictors:][inactive], 0)
            if np.isfinite(result.fun) and np.max(np.abs(gradient)) < 1e-6:
                if best is None or result.fun < best.fun:
                    best = result
        if best is not None:
            return best
    raise ValueError("interval regression likelihood optimization did not converge")


def _initial_hazard(size, first, stop, entered, model):
    hazard = -np.diff(np.log(np.arange(size, 0, -1, dtype=float) / size))
    if entered is not None and model == "ph":
        # PH increments outside finite event windows can only reduce the
        # likelihood or leave it unchanged. Start at the zero increment.
        finite = stop < size
        changes = np.bincount(first[finite], minlength=size) - np.bincount(stop[finite], minlength=size)
        hazard[np.cumsum(changes)[:-1] == 0] = 0
    return hazard


def _fitted_baseline(coefficients, center, hazard, intervals, closed, model, likelihood):
    centered_survival = np.r_[1, np.exp(-np.cumsum(hazard)), 0]
    survival = _survival(centered_survival, -center @ coefficients, model)
    baseline = IntervalDistribution(intervals, closed, -np.diff(survival))
    return IntervalRegressionFit(coefficients, baseline, model, likelihood, center, centered_survival)


def _scale_design(design, informative):
    active = design[informative]
    scale = np.max(np.abs(active), axis=0, initial=0)
    if np.any(scale == 0) or np.linalg.matrix_rank(active / scale) != design.shape[1]:
        raise ValueError("moderators must form a full-rank design without an intercept within the fitted strata")
    return scale


def _entry_support(left, right, closed, entry, model):
    finite = np.isfinite(right)
    exact = left == right
    times = np.unique(np.r_[0, left, right[finite], entry])
    # At each finite time use two ordered slots: the singleton and the
    # following open gap. Each numerator and inclusion set is contiguous.
    entered = 2 * np.searchsorted(times, entry) + 1
    include_left = exact | (closed[0] & (left > entry))
    first = 2 * np.searchsorted(times, left) + ~include_left
    stop = np.full(len(right), 2 * len(times), dtype=int)
    stop[finite] = 2 * np.searchsorted(times, right[finite]) + (closed[1] | exact[finite])
    begin = entered.min() if model == "ph" else 1
    cuts = np.unique(np.r_[begin, entered, first, stop])
    first, stop, entered = (np.searchsorted(cuts, index) for index in (first, stop, entered))

    if model == "ph":
        # A finite-width event at a cell with no prior survivors benefits
        # monotonically from an infinite hazard. Later entrants then prevent
        # an ordinary unconditional survival distribution from attaining it.
        size = len(cuts)
        penalty = np.cumsum(np.bincount(entered, minlength=size) - np.bincount(first, minlength=size))
        bounded = stop < size - 1
        event = np.cumsum(np.bincount(first[bounded], minlength=size) - np.bincount(stop[bounded], minlength=size))
        saturating = np.flatnonzero((event > 0) & (penalty == 0))
        if len(saturating):
            last = saturating[0]
            if np.any(entered > last):
                raise ValueError("disconnected entry risk sets give no finite unconditional baseline maximum")
            cuts = cuts[:last + 2]
            stop = np.minimum(stop, last + 1)

    lower = cuts[:-1]
    upper = cuts[1:] - 1
    ends = np.r_[times, np.inf]
    intervals = np.column_stack((times[lower // 2], ends[(upper + 1) // 2]))
    endpoints = np.column_stack((lower % 2 == 0, upper % 2 == 0))
    return intervals, endpoints, first, stop, entered


def _fit_support(left, right, closed, entry, model):
    if entry is not None:
        return _entry_support(left, right, closed, entry, model)
    return (*_maximal_intersections(left, right, closed), None)


def fit_interval_regression(
    left: ArrayLike,
    right: ArrayLike,
    moderators: ArrayLike,
    *,
    model: Literal["ph", "po"] = "ph",
    bounds: tuple[bool, bool] = (False, True),
    weights: ArrayLike | None = None,
    strata: ArrayLike | None = None,
    entry: ArrayLike | None = None,
) -> IntervalRegressionFit | StratifiedIntervalRegressionFit:
    """Estimate shared coefficients and a Turnbull baseline in each stratum.

    Omitting strata gives a single baseline. Otherwise, positive-weight
    rows in each observed group have their own baseline and support. The
    covariate contrasts within the informative strata must identify the slopes.
    With entry, fit each row through its conditional probability given survival
    strictly past that time. A scalar entry applies to every row.
    """
    if model not in ("ph", "po"):
        raise ValueError("model must be 'ph' or 'po'")
    left, right, closed, weights, positive = _observation_intervals(left, right, bounds, weights)
    design = _real_design(moderators)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or len(design) != len(positive) or design.shape[1] == 0:
        raise ValueError("moderators require one design row per observation and at least one column")
    design = design[positive]
    kept = slice(None)
    if entry is not None:
        value = np.asarray(entry)
        if (value.shape not in ((), (1,), positive.shape) or value.dtype.kind not in "biuf"
                or not np.isfinite(value).all() or np.any(value < 0)):
            raise ValueError("entry must be scalar or provide one finite nonnegative time per observation")
        entry = np.broadcast_to(value, positive.shape)[positive].astype(float)
        if np.any(right <= entry):
            raise ValueError("each observation must allow an event strictly after entry")
        left = np.maximum(left, entry)
        kept = (left > entry) | np.isfinite(right)
        if not kept.any():
            raise ValueError("every observation spans its entire inclusion window")
        left, right, entry, design, weights = (v[kept] for v in (left, right, entry, design, weights))
        if not np.isfinite(right).any():
            raise ValueError("at least one finite event interval is needed to identify the regression coefficients")
    with np.errstate(over="ignore"):
        total = float(weights.sum())
    if not np.isfinite(total):
        raise ValueError("total weight exceeds the supported numerical range")
    weights /= total
    if np.any(weights == 0):
        raise ValueError("relative weights exceed the supported numerical range")
    probability = _ph_log_probability if model == "ph" else _odds_log_probability

    if strata is not None:
        levels, codes = _encode_labels(strata, None, len(positive), "strata")
        return _fit_stratified(left, right, closed, design, weights, levels, codes[positive][kept],
                               model, probability, total, entry)

    center = design.mean(axis=0)
    design -= center
    scale = _scale_design(design, slice(None))
    design /= scale
    intervals, closed, first, stop, entered = _fit_support(left, right, closed, entry, model)
    if len(intervals) < 2:
        raise ValueError("at least two maximal intersections are needed for regression")
    n_predictors = design.shape[1]
    best = _optimize(_loss, (design, weights, first, stop, entered, probability), n_predictors,
                     _initial_hazard(len(intervals), first, stop, entered, model))
    return _fitted_baseline(
        best.x[:n_predictors] / scale, center, best.x[n_predictors:], intervals, closed, model, -total * float(best.fun),
    )


def _fit_stratified(left, right, closed, design, weights, levels, codes, model, probability, total, entry):
    n_predictors = design.shape[1]
    offset = n_predictors
    groups, starts = [], []
    informative = np.zeros(len(design), dtype=bool)
    for code in np.unique(codes):
        rows = np.flatnonzero(codes == code)
        local_entry = None if entry is None else entry[rows]
        intervals, endpoint_closed, first, stop, entered = _fit_support(left[rows], right[rows], closed, local_entry, model)
        center = design[rows].mean(axis=0)
        design[rows] -= center
        start = _initial_hazard(len(intervals), first, stop, entered, model)
        informative[rows] = bool(start.size) and (local_entry is None or np.isfinite(right[rows]).any())
        tail = slice(offset, offset + start.size)
        groups.append((levels[code], rows, center, tail, intervals, endpoint_closed, first, stop, entered))
        starts.append(start)
        offset += start.size

    scale = _scale_design(design, informative)
    design /= scale
    blocks = [(tail, (design[rows], weights[rows], first, stop, entered))
              for _, rows, _, tail, _, _, first, stop, entered in groups]
    best = _optimize(_stratified_loss, (blocks, n_predictors, probability), n_predictors, np.concatenate(starts))
    coefficients = best.x[:n_predictors] / scale
    fits = {}
    for (level, _, center, tail, intervals, closed, _, _, _), (_, inputs) in zip(groups, blocks):
        loss, _ = _loss(np.r_[best.x[:n_predictors], best.x[tail]], *inputs, probability)
        fits[level] = _fitted_baseline(coefficients, center, best.x[tail], intervals, closed, model, -total * loss)
    return StratifiedIntervalRegressionFit(coefficients, model, -total * float(best.fun), fits)
