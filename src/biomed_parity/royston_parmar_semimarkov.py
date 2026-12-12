"""Clock-reset multi-state simulation from transition-specific survival splines."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .royston_parmar import _as_rp_gamma, _link_values, _monotone_grid, _quantile_target, _real_array, _spline_at
from .royston_parmar_competing import _Cause
from .royston_parmar_multistate import _intensities
from .royston_parmar_regression import RoystonParmarFit
from .royston_parmar_standardization import RoystonParmarScenario, _profiles


@dataclass(frozen=True)
class RoystonParmarSemiMarkov:
    """Matrices with axes for elapsed prediction time, starting and current state."""

    states: tuple[str, ...]
    times: NDArray[np.float64]
    initial_durations: NDArray[np.float64]
    transition_probabilities: NDArray[np.float64]
    time_in_state: NDArray[np.float64]
    probability_monte_carlo_error: NDArray[np.float64]
    time_monte_carlo_error: NDArray[np.float64]
    n_paths: int


class _PathStepExhaustion(ValueError):
    """A simulated trajectory still needed a transition draw at the step limit."""


_EntryProfile = Callable[[NDArray[np.float64]], RoystonParmarScenario]


def _entry_profile(function, elapsed):
    profile = function(elapsed.copy())
    if (not isinstance(profile, RoystonParmarScenario) or profile.weights is not None
            or profile.population_mortality is not None):
        raise ValueError("entry profiles must return an unweighted design and ancillary scenario")
    return profile


@dataclass(frozen=True)
class _ClockRates:
    gamma: NDArray[np.float64]
    predictor: NDArray[np.float64]
    slope: NDArray[np.float64]


@dataclass(frozen=True)
class _Clock:
    destination: int
    edge_index: int
    cause: _Cause
    grid: NDArray[np.float64]
    predictor: NDArray[np.float64]
    slope: NDArray[np.float64]
    at_origin: float
    at_initial_age: float
    rates: _ClockRates | None = None
    entry_profile: _EntryProfile | None = None

    def wait(self, uniforms, age, first, elapsed):
        gamma = self.cause.gamma
        predictor, slope = self.predictor, self.slope
        cumulative = self.at_initial_age if first else self.at_origin
        updating = not first and (self.rates is not None or self.entry_profile is not None)
        if updating and self.entry_profile is not None:
            fit = self.cause.fit
            profile = _entry_profile(self.entry_profile, elapsed)
            gamma, _, _, _ = _profiles(fit, profile)
            if len(gamma) != len(elapsed):
                raise ValueError("entry profiles require one design row per elapsed time")
            gamma = _as_rp_gamma(gamma, fit.knots, fit.spline)
            _, predictor, slope = _monotone_grid(gamma, fit.knots, fit.timescale)
        elif updating:
            interval = elapsed[:, None]
            gamma = gamma + interval * self.rates.gamma
            predictor = predictor + interval * self.rates.predictor
            slope = slope + interval * self.rates.slope
        if updating:
            origin = predictor[:, 0]
            if self.cause.fit.timescale == "log":
                origin = np.where(slope[:, 0] > 0, -np.inf, origin)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                cumulative, _, _ = _link_values(origin, self.cause.fit.scale)
            if not np.isfinite(cumulative).all():
                raise ValueError("updated profiles must have finite cumulative hazards at the state origin")

        shape = (len(uniforms), len(self.grid))
        curve = np.broadcast_to(predictor, shape)
        slope = np.broadcast_to(slope, shape)
        target = _quantile_target(-cumulative + np.log1p(-uniforms), self.cause.fit.scale, False, True)
        target = np.where(slope[:, 0] > 0, target, np.maximum(target, curve[:, 0]))
        segment = (np.count_nonzero(target[:, None] >= curve, axis=1) if updating
                   else np.searchsorted(self.predictor, target, side="right"))
        left = segment == 0
        right = segment == len(self.grid)
        interior = ~(left | right)
        coordinate = np.empty_like(target)
        if left.any():
            coordinate[left] = self.grid[0] + (target[left] - curve[left, 0]) / slope[left, 0]
        coordinate[right] = self.grid[-1] + (target[right] - curve[right, -1]) / slope[right, -1]
        if interior.any():
            index = segment[interior]
            lo, hi = self.grid[index - 1], self.grid[index]
            value = target[interior]
            gamma = np.broadcast_to(gamma, (len(uniforms), gamma.shape[-1]))[interior]
            if gamma.shape[-1] == 2:
                coordinate[interior] = (value - gamma[:, 0]) / gamma[:, 1]
            else:
                knots = np.broadcast_to(self.cause.fit.knots, gamma.shape)
                for _ in range(52):
                    midpoint = lo + (hi - lo) / 2
                    score, _ = _spline_at(midpoint, gamma, knots)
                    below = score < value
                    lo = np.where(below, midpoint, lo)
                    hi = np.where(below, hi, midpoint)
                coordinate[interior] = lo + (hi - lo) / 2
        with np.errstate(over="ignore"):
            event_age = np.exp(coordinate) if self.cause.fit.timescale == "log" else coordinate
        return np.maximum(0, event_age - age)


def _clock_rates(fit, profile, gamma, grid, horizon):
    if (not isinstance(profile, RoystonParmarScenario) or profile.weights is not None
        or profile.population_mortality is not None):
        raise ValueError("covariate rates must specify one encoded design and ancillary profile per transition")
    rate, _, _, _ = _profiles(replace(fit, gamma=np.zeros_like(fit.gamma)), profile)
    if len(rate) != 1:
        raise ValueError("covariate rates must specify exactly one profile per transition")
    rate = _as_rp_gamma(rate, fit.knots, fit.spline)[0]
    if not rate.any():
        return None
    # The spline derivative is affine in calendar time, so monotonicity at
    # both endpoints also holds for state entries between those endpoints.
    with np.errstate(over="ignore", invalid="ignore"):
        final_gamma = gamma + horizon * rate
        predictor, slope = _spline_at(grid, np.broadcast_to(rate, (len(grid), len(rate))),
                                    np.broadcast_to(fit.knots, (len(grid), len(fit.knots))))
    try:
        _monotone_grid(final_gamma, fit.knots, fit.timescale)
    except ValueError as error:
        raise ValueError("updated profiles must define nondecreasing splines through the horizon") from error
    if not np.isfinite(predictor).all() or not np.isfinite(slope).all():
        raise ValueError("covariate rates must give finite spline changes")
    return _ClockRates(rate, predictor, slope)


def _clocks(models, profiles, ages, covariate_rates, horizon, entry_profiles):
    functions = {} if entry_profiles is None else entry_profiles
    if not isinstance(functions, Mapping) or not all(callable(f) for f in functions.values()):
        raise ValueError("entry_profiles must map fitted transitions to callable functions")
    if functions:
        if not isinstance(models, Mapping) or functions.keys() - models.keys():
            raise ValueError("entry_profiles must be keyed by fitted transitions")
        if profiles is not None and (not isinstance(profiles, Mapping) or functions.keys() & profiles.keys()):
            raise ValueError("entry_profiles cannot replace explicit profiles on the same transition")
        profiles = dict(profiles or {})
        profiles.update({edge: _entry_profile(f, np.zeros(1)) for edge, f in functions.items()})
    intensities = sorted(_intensities(models, profiles, len(ages)), key=lambda x: (x.origin, x.destination))
    rates = {} if covariate_rates is None else covariate_rates
    if not isinstance(rates, Mapping) or set(rates) - models.keys():
        raise ValueError("covariate_rates must be keyed by fitted transitions")
    if rates.keys() & functions.keys():
        raise ValueError("choose covariate_rates or entry_profiles for each transition")
    grouped = [[] for _ in ages]
    for index, intensity in enumerate(intensities):
        cause = _Cause(intensity.fit, intensity.gamma)
        fit, gamma = intensity.fit, intensity.gamma[0]
        grid, predictor, slope = _monotone_grid(gamma, fit.knots, fit.timescale)
        at_origin = -cause.initial_log_survival(0).item()
        at_initial_age = -cause.initial_log_survival(ages[intensity.origin]).item()
        if not np.isfinite(at_origin) or not np.isfinite(at_initial_age):
            raise ValueError("all transitions require finite cumulative hazards at the starting duration")
        edge = (intensity.origin, intensity.destination)
        updating = _clock_rates(fit, rates[edge], gamma, grid, horizon) if edge in rates else None
        grouped[intensity.origin].append(_Clock(intensity.destination, index, cause, grid, predictor, slope,
                                               at_origin, at_initial_age, updating, functions.get(edge)))
    return grouped, len(intensities)


def _path_summaries(clocks, times, from_state, initial_age, size, depth, draws, rng):
    count = len(clocks)
    horizon = times[-1]
    occupation = np.zeros((len(times), count))
    dwell = np.zeros((size, len(times), count))
    current = np.zeros(size)
    state = np.full(size, from_state, dtype=np.intp)
    active = np.arange(size)
    for step in range(depth + 1):
        if not len(active):
            break
        origin = state[active].copy()
        continued = []
        for j in np.unique(origin):
            rows = active[origin == j]
            start = current[rows]
            end = np.full(len(rows), np.inf)
            destination = np.full(len(rows), -1, dtype=np.intp)
            edges = clocks[j]
            if edges:
                if step == depth:
                    raise _PathStepExhaustion("a simulated path exhausted the available jump steps before the horizon")
                if draws is None:
                    uniforms = np.maximum(rng.random((len(rows), len(edges))), np.nextafter(0., 1.))
                else:
                    uniforms = draws[rows, step][:, [edge.edge_index for edge in edges]]
                for i, edge in enumerate(edges):
                    waits = edge.wait(uniforms[:, i], initial_age if step == 0 else 0., step == 0, start)
                    with np.errstate(over="ignore"):
                        event = np.maximum(start + waits, np.nextafter(start, np.inf))
                    earlier = event < end
                    end[earlier], destination[earlier] = event[earlier], edge.destination

            occupation[:, j] += np.count_nonzero((times >= start[:, None]) & (times < end[:, None]), axis=0)
            if horizon > 0:
                dwell[rows, :, j] += np.maximum(0, np.minimum(times, end[:, None]) - start[:, None]) / horizon
            boundary = end == horizon
            np.add.at(occupation[-1], destination[boundary], 1)
            jumping = end < horizon
            next_rows = rows[jumping]
            current[next_rows], state[next_rows] = end[jumping], destination[jumping]
            continued.append(next_rows)
        active = np.concatenate(continued)
    return occupation, dwell.sum(axis=0), np.square(dwell).sum(axis=0)


def simulate_royston_parmar_semimarkov(
    states: Sequence[str],
    models: Mapping[tuple[int, int], RoystonParmarFit],
    times: ArrayLike,
    *,
    initial_durations: ArrayLike = 0.,
    profiles: Mapping[tuple[int, int], RoystonParmarScenario] | None = None,
    covariate_rates: Mapping[tuple[int, int], RoystonParmarScenario] | None = None,
    entry_profiles: Mapping[tuple[int, int], _EntryProfile] | None = None,
    n_paths: int | None = None,
    max_steps: int = 1000,
    seed: int | np.random.Generator | None = None,
    uniforms: ArrayLike | None = None,
) -> RoystonParmarSemiMarkov:
    """Simulate occupancy and time in state using the clock since last transition.

    Each starting state can begin at a known age on its first state clock.
    After a jump, the age resets to zero. The default uses 10,000 paths per
    starting state. Fixed CDF uniforms replace the RNG and determine the path
    and step counts, with axes path, step, and edge sorted by (from, to). An
    optional leading axis supplies different uniform arrays by starting state.
    Covariate rates give the change per unit elapsed time in each encoded
    design column. Covariate values update on arrival at a state and stay
    fixed during its simulated stay. Alternatively, entry_profiles maps edges
    to functions of elapsed calendar times returning one complete encoded
    profile per time, including the initial profile at time zero.
    """
    if isinstance(states, str):
        raise ValueError("states must be a sequence of labels")
    labels = tuple(states)
    if not labels or any(not isinstance(s, str) or not s for s in labels) or len(set(labels)) != len(labels):
        raise ValueError("state labels must be unique, nonempty strings")
    elapsed = np.atleast_1d(_real_array(times, "times"))
    ages = _real_array(initial_durations, "initial_durations")
    if elapsed.ndim != 1 or not elapsed.size or not np.isfinite(elapsed).all() or np.any(elapsed < 0):
        raise ValueError("times must be a nonempty vector of finite nonnegative elapsed times")
    if ages.shape not in ((), (len(labels),)) or not np.isfinite(ages).all() or np.any(ages < 0):
        raise ValueError("initial_durations must be a nonnegative finite scalar or one value per state")
    ages = np.broadcast_to(ages, (len(labels),)).copy()
    grid, order = np.unique(elapsed, return_inverse=True)
    clocks, count = _clocks(models, profiles, ages, covariate_rates, grid[-1], entry_profiles)
    if not isinstance(max_steps, Integral) or isinstance(max_steps, (bool, np.bool_)) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if n_paths is not None and (not isinstance(n_paths, Integral) or isinstance(n_paths, (bool, np.bool_)) or n_paths < 1):
        raise ValueError("n_paths must be a positive integer")
    depth = max_steps
    draws = None
    if uniforms is not None:
        draws = _real_array(uniforms, "uniforms")
        if draws.ndim == 3:
            draws = np.broadcast_to(draws, (len(labels), *draws.shape))
        if (draws.ndim != 4 or draws.shape[0] != len(labels) or draws.shape[-1] != count
            or not draws.shape[1] or not draws.shape[2] or (n_paths is not None and n_paths != draws.shape[1])):
            raise ValueError("uniforms must align with starting states, paths, steps, and fitted edges")
        if not np.isfinite(draws).all() or np.any((draws <= 0) | (draws >= 1)):
            raise ValueError("uniforms must be strictly between zero and one")
        n_paths, depth = draws.shape[1:3]
    elif n_paths is None:
        n_paths = 10_000
    rng = np.random.default_rng(seed) if draws is None else None

    accumulators = np.zeros((3, len(grid), len(labels), len(labels)))
    batch = min(2048, max(1, 500_000 // (len(grid) * len(labels))))
    for start in range(len(labels)):
        for first in range(0, n_paths, batch):
            stop = min(first + batch, n_paths)
            selection = None if draws is None else draws[start, first:stop]
            accumulators[:, :, start, :] += _path_summaries(
                clocks, grid, start, ages[start], stop - first, depth, selection, rng,
            )
    probability, time_mean, time_second = accumulators / n_paths
    time_error = np.full_like(time_mean, np.nan)
    probability_error = time_error.copy()
    if n_paths > 1:
        probability_error = np.sqrt(probability * (1 - probability) / (n_paths - 1))
        time_error = np.sqrt(np.maximum(0, time_second - time_mean**2) / (n_paths - 1))
    return RoystonParmarSemiMarkov(labels, elapsed.copy(), ages, probability[order],
                                 time_mean[order] * grid[-1], probability_error[order], time_error[order] * grid[-1],
                                 n_paths)
