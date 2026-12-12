"""Parameter uncertainty for clock-reset spline multi-state simulation."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .royston_parmar_bootstrap import _bootstrap_curve, _coefficient_draws, _replace_coefficients
from .royston_parmar_regression import RoystonParmarFit
from .royston_parmar_semimarkov import (
    RoystonParmarSemiMarkov, _EntryProfile, _PathStepExhaustion, simulate_royston_parmar_semimarkov,
)
from .royston_parmar_standardization import RoystonParmarScenario, StandardizedCurve


@dataclass(frozen=True)
class RoystonParmarSemiMarkovBootstrap:
    """Aligned parameter draws and cellwise uncertainty summaries."""

    point: RoystonParmarSemiMarkov
    transition_probability_draws: NDArray[np.float64]
    time_in_state_draws: NDArray[np.float64]
    transition_probability_standard_error: NDArray[np.float64]
    time_in_state_standard_error: NDArray[np.float64]
    transition_probability_intervals: NDArray[np.float64]
    time_in_state_intervals: NDArray[np.float64]
    probability_monte_carlo_error_draws: NDArray[np.float64]
    time_monte_carlo_error_draws: NDArray[np.float64]
    valid_draws: NDArray[np.bool_]
    coefficient_draws: dict[tuple[int, int], NDArray[np.float64]]


def _cellwise_summary(estimate, draws, tail):
    flat = StandardizedCurve(estimate.ravel(), None, None)
    summary = _bootstrap_curve(flat, draws.reshape(len(draws), -1), tail)
    return summary.standard_error.reshape(estimate.shape), summary.confidence_intervals.reshape(estimate.shape + (2,))


def bootstrap_royston_parmar_semimarkov(
    states: Sequence[str],
    models: Mapping[tuple[int, int], RoystonParmarFit],
    times: ArrayLike,
    *,
    initial_durations: ArrayLike = 0.0,
    profiles: Mapping[tuple[int, int], RoystonParmarScenario] | None = None,
    covariate_rates: Mapping[tuple[int, int], RoystonParmarScenario] | None = None,
    entry_profiles: Mapping[tuple[int, int], _EntryProfile] | None = None,
    coefficient_draws: Mapping[tuple[int, int], ArrayLike] | None = None,
    n_resamples: int | None = None,
    n_paths: int | None = None,
    max_steps: int = 1000,
    seed: int | np.random.Generator | None = None,
    uniforms: ArrayLike | None = None,
    confidence_level: float = 0.95,
) -> RoystonParmarSemiMarkovBootstrap:
    """Simulate fitted and resampled semi-Markov parameter sets.

    Coefficient draw rows are paired across edges. When omitted, draws come
    from the fitted normal distributions independently by edge. Fixed CDF
    uniforms are shared between the point fit and every draw. Otherwise the
    point and draws use independent path streams derived from the seed.
    The reported percentile bounds and sample SD use valid draw estimates;
    path Monte Carlo errors are reported separately for the point and draws.
    """
    if (isinstance(confidence_level, (bool, np.bool_)) or not isinstance(confidence_level, Real)
            or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must be strictly between zero and one")
    if n_resamples is not None and (
        isinstance(n_resamples, (bool, np.bool_)) or not isinstance(n_resamples, Integral) or n_resamples < 1
    ):
        raise ValueError("n_resamples must be a positive integer")
    if coefficient_draws is not None and n_resamples is not None:
        raise ValueError("n_resamples applies when coefficient_draws is omitted")

    parameter_seed, path_seed = np.random.default_rng(seed).integers(0, 2**63, size=2)
    parameter_rng = np.random.default_rng(parameter_seed)
    path_rng = np.random.default_rng(path_seed)
    options = dict(initial_durations=initial_durations, profiles=profiles, covariate_rates=covariate_rates,
                   entry_profiles=entry_profiles, n_paths=n_paths,
                   max_steps=max_steps, uniforms=uniforms)

    def simulate(labels, fits, elapsed):
        inner_seed = None if uniforms is not None else path_rng.integers(0, 2**63)
        return simulate_royston_parmar_semimarkov(labels, fits, elapsed, seed=inner_seed, **options)

    point = simulate(states, models, times)
    if coefficient_draws is not None and (
        not models or not isinstance(coefficient_draws, Mapping) or coefficient_draws.keys() != models.keys()
        or any(draws is None for draws in coefficient_draws.values())
    ):
        raise ValueError("coefficient_draws must supply a draw matrix for each modeled transition")
    samples = {}
    for edge in sorted(models):
        fixed = None if coefficient_draws is None else coefficient_draws[edge]
        samples[edge] = _coefficient_draws(models[edge], fixed, n_resamples,
                                           parameter_rng if coefficient_draws is None else None)
    counts = {len(draws) for draws in samples.values()}
    if len(counts) > 1:
        raise ValueError("coefficient draw matrices must have the same number of rows")
    count = counts.pop() if counts else (1000 if n_resamples is None else n_resamples)

    probabilities = np.full((count, *point.transition_probabilities.shape), np.nan)
    state_times = np.full_like(probabilities, np.nan)
    probability_mc = np.full_like(probabilities, np.nan)
    time_mc = np.full_like(probabilities, np.nan)
    valid = np.zeros(count, dtype=bool)
    if not samples:
        probabilities[:] = point.transition_probabilities
        state_times[:] = point.time_in_state
        probability_mc[:] = point.probability_monte_carlo_error
        time_mc[:] = point.time_monte_carlo_error
        valid[:] = True
    else:
        for index in range(count):
            sampled = {edge: _replace_coefficients(fit, samples[edge][index]) for edge, fit in models.items()}
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    estimate = simulate(point.states, sampled, point.times)
            except _PathStepExhaustion:
                raise
            except (ValueError, FloatingPointError):
                continue
            if not (np.isfinite(estimate.transition_probabilities).all() and np.isfinite(estimate.time_in_state).all()):
                continue
            probabilities[index] = estimate.transition_probabilities
            state_times[index] = estimate.time_in_state
            probability_mc[index] = estimate.probability_monte_carlo_error
            time_mc[index] = estimate.time_monte_carlo_error
            valid[index] = True
    if not np.any(valid):
        raise ValueError("no coefficient draw yielded a valid semi-Markov prediction")

    tail = (1 - confidence_level) / 2
    probability_error, probability_intervals = _cellwise_summary(point.transition_probabilities, probabilities, tail)
    time_error, time_intervals = _cellwise_summary(point.time_in_state, state_times, tail)
    return RoystonParmarSemiMarkovBootstrap(
        point=point, transition_probability_draws=probabilities, time_in_state_draws=state_times,
        transition_probability_standard_error=probability_error, time_in_state_standard_error=time_error,
        transition_probability_intervals=probability_intervals, time_in_state_intervals=time_intervals,
        probability_monte_carlo_error_draws=probability_mc, time_monte_carlo_error_draws=time_mc,
        valid_draws=valid, coefficient_draws=samples,
    )
