"""Clock-forward Markov state probabilities from transition-specific spline fits."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, csc_matrix, eye, kron

from .royston_parmar import _as_rp_gamma, _link_values, _monotone_grid, _real_array, _spline_at
from .royston_parmar_regression import RoystonParmarFit
from .royston_parmar_standardization import RoystonParmarScenario, _profiles


@dataclass(frozen=True)
class RoystonParmarMultistate:
    """Matrices with axes for prediction time, initial state, and final state."""

    states: tuple[str, ...]
    times: NDArray[np.float64]
    entry: float
    transition_probabilities: NDArray[np.float64]
    time_in_state: NDArray[np.float64]


@dataclass(frozen=True)
class _Intensity:
    origin: int
    destination: int
    fit: RoystonParmarFit
    gamma: NDArray[np.float64]
    left_slope: float

    def transformed_rate(self, time, log_time, log_jacobian):
        coordinate = log_time if self.fit.timescale == "log" else time
        eta, derivative = _spline_at(np.array([coordinate]), self.gamma, self.fit.knots[None, :])
        if derivative[0] <= 0:
            return 0.0
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            _, log_link_slope, _ = _link_values(eta, self.fit.scale)
            log_rate = log_jacobian + np.log(derivative[0]) + log_link_slope[0]
            if self.fit.timescale == "log":
                log_rate -= log_time
            return float(np.exp(log_rate))


def _intensities(models, profiles, count):
    if not isinstance(models, Mapping):
        raise ValueError("models must map (from, to) state index pairs to spline fits")
    profiles = {} if profiles is None else profiles
    if not isinstance(profiles, Mapping) or profiles.keys() - models.keys():
        raise ValueError("profiles must be keyed by fitted transitions")
    default = RoystonParmarScenario()
    intensities = []
    for edge, fit in models.items():
        if (not isinstance(edge, tuple) or len(edge) != 2 or edge[0] == edge[1]
            or any(not isinstance(index, Integral) or isinstance(index, (bool, np.bool_))
                   or not 0 <= index < count for index in edge)):
            raise ValueError("each transition needs distinct zero-based state indices in range")
        if not isinstance(fit, RoystonParmarFit):
            raise ValueError("each transition needs a RoystonParmarFit")
        profile = profiles.get(edge, default)
        if (not isinstance(profile, RoystonParmarScenario) or profile.weights is not None
            or profile.population_mortality is not None):
            raise ValueError("each transition profile may specify design and ancillary values")
        gamma, _, _, _ = _profiles(fit, profile)
        if len(gamma) != 1:
            raise ValueError("each transition requires exactly one covariate profile")
        try:
            gamma = _as_rp_gamma(gamma, fit.knots, fit.spline)
            _, _, slopes = _monotone_grid(gamma[0], fit.knots, fit.timescale, require_positive_tail=False)
        except ValueError as error:
            raise ValueError(f"transition {edge} must have a nonnegative intensity") from error
        left_slope = float(slopes[0]) if fit.timescale == "log" and slopes[0] > 0 else 1.0
        intensities.append(_Intensity(*edge, fit, gamma, left_slope))
    return intensities


def _integration_breaks(intensities, entry, duration, power):
    points = [0.0, 1.0]
    log_horizon = np.log(entry + duration)
    for item in intensities:
        knots = item.fit.knots
        if item.fit.timescale == "log":
            knots = knots[knots < log_horizon]
            if entry == 0:
                points.extend(np.exp((knots - log_horizon) / power))
                continue
            knots = np.exp(knots[knots > np.log(entry)])
        knots = knots[(knots > entry) & (knots < entry + duration)]
        points.extend(((knots - entry) / duration) ** (1 / power))
    return np.unique(points)


def _integrate(intensities, count, entry, times, rtol, atol):
    identity = np.eye(count)
    elapsed = times - entry
    duration = elapsed[-1]
    if duration == 0 or not intensities:
        return np.broadcast_to(identity, (len(times), count, count)).copy(), elapsed[:, None, None] * identity

    # At entry zero, a log-time hazard can diverge as t^(slope-1). The power
    # coordinate makes the transformed rate vanish at zero while retaining the
    # complete interval. Compute in log time so small real times can underflow.
    slope = min(1.0, *(item.left_slope for item in intensities))
    if entry == 0 and slope < np.finfo(float).eps:
        raise ValueError("left-tail slope is too small to resolve a time grid at entry zero")
    power = 2.0 / slope if entry == 0 else 1.0
    log_duration = np.log(duration)
    if power == 1:
        evaluation = elapsed / duration
    else:
        with np.errstate(divide="ignore"):
            evaluation = np.exp((np.log(elapsed) - log_duration) / power)
    evaluation[-1] = 1
    evaluation, time_rows = np.unique(evaluation, return_inverse=True)
    shape = (2, count, count)

    def generator(point):
        if point == 0 and power != 1:
            return np.zeros_like(identity), 0.0
        if power == 1:
            time = entry + duration * point
            log_time = np.log(time)
            log_jacobian = log_duration
            time_fraction_rate = 1.0
        else:
            log_point = np.log(point)
            log_time = log_duration + power * log_point
            time = np.exp(log_time)
            log_fraction_rate = np.log(power) + (power - 1) * log_point
            log_jacobian = log_duration + log_fraction_rate
            time_fraction_rate = np.exp(log_fraction_rate)
        rates = np.zeros_like(identity)
        for item in intensities:
            rates[item.origin, item.destination] = item.transformed_rate(time, log_time, log_jacobian)
        with np.errstate(over="ignore"):
            np.fill_diagonal(rates, -rates.sum(axis=1))
        if not np.isfinite(rates).all():
            raise ValueError("the transformed transition intensities must be finite")
        return rates, time_fraction_rate

    def derivative(point, vector):
        probability = vector.reshape(shape)[0]
        rates, time_fraction_rate = generator(point)
        probability_rate = np.einsum("ij,jk->ik", probability, rates)
        # Integrate the deviation from the initial occupation rather than the
        # occupation itself so the identity contribution is exact at all times.
        return np.stack((probability_rate, time_fraction_rate * (probability - identity))).ravel()

    row_identity = eye(count, format="csc")
    occupation_identity = eye(count**2, format="csc")
    zero = csc_matrix((count**2, count**2))

    def jacobian(point, _):
        rates, time_fraction_rate = generator(point)
        transition_block = kron(row_identity, rates.T, format="csc")
        return bmat([[transition_block, zero], [time_fraction_rate * occupation_identity, zero]], format="csc")

    state = np.stack((identity, np.zeros_like(identity))).ravel()
    breaks = _integration_breaks(intensities, entry, duration, power)
    sampled = np.empty((len(evaluation), len(state)))
    position = 0
    for start, stop in zip(breaks[:-1], breaks[1:], strict=True):
        end = np.searchsorted(evaluation, stop, side="right")
        targets = evaluation[position:end]
        if not len(targets) or targets[-1] != stop:
            targets = np.r_[targets, stop]
        solution = solve_ivp(derivative, (start, stop), state, method="Radau", jac=jacobian,
                             t_eval=targets, rtol=rtol, atol=atol)
        if not solution.success:
            raise ValueError(f"transition probability integration failed: {solution.message}")
        sampled[position:end] = solution.y.T[:end-position]
        state = solution.y[:, -1]
        position = end
    estimate = sampled[time_rows].reshape((-1, *shape))
    probabilities = estimate[:, 0]
    dwell_fraction = estimate[:, 1] + (elapsed / duration)[:, None, None] * identity
    tolerance = 32 * (atol + rtol)
    expected_mass = (elapsed / duration)[:, None]
    if (not np.isfinite(estimate).all() or np.any(probabilities < -tolerance)
        or np.any(dwell_fraction < -tolerance)
        or np.any(np.abs(probabilities.sum(axis=2) - 1) > tolerance)
        or np.any(np.abs(dwell_fraction.sum(axis=2) - expected_mass) > tolerance)):
        raise ValueError("integrated transition probabilities or state times are invalid")
    probabilities = probabilities.clip(0)
    probabilities /= probabilities.sum(axis=2, keepdims=True)
    dwell_fraction = dwell_fraction.clip(0)
    sums = dwell_fraction.sum(axis=2, keepdims=True)
    fractions = np.divide(dwell_fraction, sums, out=np.broadcast_to(identity, dwell_fraction.shape).copy(), where=sums > 0)
    return probabilities, fractions * elapsed[:, None, None]


def predict_royston_parmar_multistate(
    states: Sequence[str],
    models: Mapping[tuple[int, int], RoystonParmarFit],
    times: ArrayLike,
    *,
    entry: float = 0.0,
    profiles: Mapping[tuple[int, int], RoystonParmarScenario] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> RoystonParmarMultistate:
    """Predict occupancy and expected time since entry for every starting state.

    Transition indices are zero based in ``states``. Each spline uses the
    common follow-up clock, with its own design and ancillary profile if given.
    States without outgoing transitions are absorbing. The returned time axis
    follows the caller's order, including repeated times.
    """
    if isinstance(states, str):
        raise ValueError("states must be a sequence of labels")
    labels = tuple(states)
    if not labels or any(not isinstance(x, str) or not x for x in labels) or len(set(labels)) != len(labels):
        raise ValueError("state labels must be unique, nonempty strings")
    entry = _real_array(entry, "entry")
    if entry.ndim or not np.isfinite(entry) or entry < 0:
        raise ValueError("entry must be a finite nonnegative scalar")
    entry = float(entry)
    times = np.atleast_1d(_real_array(times, "times"))
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any(times < entry):
        raise ValueError("times must be a nonempty vector of finite values at or after entry")
    if not 100 * np.finfo(float).eps <= rtol < 1 or not 0 < atol < 1:
        raise ValueError("integration tolerances must be positive and below 1, with rtol >= 100 machine epsilons")
    intensities = _intensities(models, profiles, len(labels))
    requested, order = np.unique(times, return_inverse=True)
    probability, duration = _integrate(intensities, len(labels), entry, requested, rtol, atol)
    return RoystonParmarMultistate(labels, times.copy(), entry, probability[order], duration[order])
