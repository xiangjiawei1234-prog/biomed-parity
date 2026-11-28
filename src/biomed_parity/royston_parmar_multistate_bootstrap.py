"""Parametric bootstrap for clock-forward spline multi-state predictions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .royston_parmar_bootstrap import _bootstrap_curve, _coefficient_draws, _replace_coefficients
from .royston_parmar_multistate import RoystonParmarMultistate, predict_royston_parmar_multistate
from .royston_parmar_regression import RoystonParmarFit
from .royston_parmar_standardization import RoystonParmarScenario, StandardizedCurve


@dataclass(frozen=True)
class RoystonParmarMultistateBootstrap:
    """Point matrices, aligned draws and their cellwise uncertainty summaries."""

    point: RoystonParmarMultistate
    transition_probability_draws: NDArray[np.float64]
    time_in_state_draws: NDArray[np.float64]
    transition_probability_standard_error: NDArray[np.float64]
    time_in_state_standard_error: NDArray[np.float64]
    transition_probability_intervals: NDArray[np.float64]
    time_in_state_intervals: NDArray[np.float64]
    valid_draws: NDArray[np.bool_]
    coefficient_draws: dict[tuple[int, int], NDArray[np.float64]]


def bootstrap_royston_parmar_multistate(
    states: Sequence[str],
    models: Mapping[tuple[int, int], RoystonParmarFit],
    times: ArrayLike,
    *,
    entry: float = 0.0,
    profiles: Mapping[tuple[int, int], RoystonParmarScenario] | None = None,
    coefficient_draws: Mapping[tuple[int, int], ArrayLike] | None = None,
    n_resamples: int | None = None,
    seed: int | np.random.Generator | None = None,
    confidence_level: float = 0.95,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> RoystonParmarMultistateBootstrap:
    """Compute pointwise percentile intervals for transition probabilities and state time.

    Generated parameter draws are independent between transition fits. Supply
    one draw matrix per transition to retain any dependence across fits. Rows
    in these matrices are paired across transitions. Invalid prediction draws
    retain their input row with NaN matrices and are excluded from inference.
    """
    if (isinstance(confidence_level, (bool, np.bool_)) or not isinstance(confidence_level, Real)
            or not 0 < confidence_level < 1):
        raise ValueError("confidence_level must be strictly between zero and one")
    if n_resamples is not None and (
        isinstance(n_resamples, (bool, np.bool_)) or not isinstance(n_resamples, Integral) or n_resamples < 1
    ):
        raise ValueError("n_resamples must be a positive integer")
    options = dict(profiles=profiles, entry=entry, rtol=rtol, atol=atol)
    point = predict_royston_parmar_multistate(states, models, times, **options)
    if coefficient_draws is None:
        generator = np.random.default_rng(seed)
        samples = {
            edge: _coefficient_draws(fit, None, n_resamples, generator)
            for edge, fit in models.items()
        }
    else:
        if (not models or not isinstance(coefficient_draws, Mapping) or coefficient_draws.keys() != models.keys()
                or any(draws is None for draws in coefficient_draws.values())):
            raise ValueError("coefficient_draws must supply a draw matrix for each modeled transition")
        samples = {
            edge: _coefficient_draws(fit, coefficient_draws[edge], n_resamples, seed)
            for edge, fit in models.items()
        }
    counts = {len(draws) for draws in samples.values()}
    if len(counts) > 1:
        raise ValueError("coefficient draw matrices must have the same number of rows")
    count = counts.pop() if counts else (1000 if n_resamples is None else n_resamples)
    probabilities = np.full((count, *point.transition_probabilities.shape), np.nan)
    state_times = np.full_like(probabilities, np.nan)
    valid = np.zeros(count, dtype=bool)
    if not samples:
        probabilities[:] = point.transition_probabilities
        state_times[:] = point.time_in_state
        valid[:] = True
    else:
        for index in range(count):
            sampled = {edge: _replace_coefficients(fit, samples[edge][index]) for edge, fit in models.items()}
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    estimate = predict_royston_parmar_multistate(point.states, sampled, point.times, **options)
            except (ValueError, FloatingPointError):
                continue
            except RuntimeError as error:
                # SuperLU raises RuntimeError if a Radau factorization is singular.
                if str(error) != "Factor is exactly singular":
                    raise
                continue
            probabilities[index] = estimate.transition_probabilities
            state_times[index] = estimate.time_in_state
            valid[index] = True
    if not np.any(valid):
        raise ValueError("no coefficient draw yielded a valid multi-state prediction")

    tail = (1 - confidence_level) / 2

    def summarize(estimate, draws):
        flat = StandardizedCurve(estimate.ravel(), None, None)
        summary = _bootstrap_curve(flat, draws.reshape(count, -1), tail)
        return summary.standard_error.reshape(estimate.shape), summary.confidence_intervals.reshape(estimate.shape + (2,))

    probability_error, probability_intervals = summarize(point.transition_probabilities, probabilities)
    state_time_error, state_time_intervals = summarize(point.time_in_state, state_times)
    return RoystonParmarMultistateBootstrap(
        point, probabilities, state_times, probability_error, state_time_error,
        probability_intervals, state_time_intervals, valid, samples,
    )
